//! Dynamic rendering on render pass objects.
//!
//! A pass of `vkCmdBeginRendering` / `vkCmdEndRendering` is one render pass of one subpass: the
//! attachments become the render pass's attachments (formats and sample counts from the image
//! views, which the adapter records as they are made), the load and store operations and layouts
//! carry over unchanged (a layout in, the same layout out, as dynamic rendering leaves it), and
//! a resolve becomes the subpass's resolve attachment. The render pass objects and the
//! framebuffers are cached by their description for the life of the device.
//!
//! A pipeline made for dynamic rendering names its attachments' formats instead of a render pass
//! (`VkPipelineRenderingCreateInfo`); it takes a render pass built from those formats, which is
//! compatible with every pass that renders to attachments of the same formats and samples (two
//! render passes of one subpass are compatible whatever their resolves, which the pipeline cannot
//! know, and whatever their operations and layouts).
//!
//! What this cannot do, and refuses (the command buffer's `vkEndCommandBuffer` fails): suspending
//! and resuming a pass, a pass that records secondary command buffers, a depth/stencil resolve on
//! a driver without `VK_KHR_depth_stencil_resolve`, a depth and a stencil attachment of different
//! layouts or views, and fragment shading rate and density map attachments.

use crate::chain::{self, Edit, Node};
use crate::layer::DeviceInfo;
use crate::sync::{has_depth_or_stencil, layout, slice};
use ash::vk;
use ash::vk::Handle;
use std::ptr;
use std::sync::Arc;

/// What the adapter keeps of an image.
#[derive(Clone, Copy)]
pub struct ImageInfo {
    pub samples: vk::SampleCountFlags,
}

/// What the adapter keeps of an image view.
#[derive(Clone, Copy)]
pub struct ViewInfo {
    pub format: vk::Format,
    pub samples: vk::SampleCountFlags,
}

const UNUSED: u32 = vk::ATTACHMENT_UNUSED;

#[derive(Clone, PartialEq, Eq, Hash, Debug)]
struct AttDesc {
    format: i32,
    samples: u32,
    load: i32,
    store: i32,
    stencil_load: i32,
    stencil_store: i32,
    initial: i32,
    last: i32,
}

type Ref = (u32, i32);

/// One render pass of one subpass, as the objects need it.
#[derive(Clone, PartialEq, Eq, Hash, Debug, Default)]
pub struct PassDesc {
    atts: Vec<AttDesc>,
    colors: Vec<Ref>,
    resolves: Vec<Ref>,
    depth: Option<Ref>,
    depth_resolve: Option<(Ref, i32, i32)>,
    view_mask: u32,
}

/// A framebuffer's identity.
#[derive(Clone, PartialEq, Eq, Hash)]
pub struct FbKey {
    pass: u64,
    views: Vec<u64>,
    extent: (u32, u32, u32),
}

impl FbKey {
    pub(crate) fn views(&self) -> &[u64] {
        &self.views
    }
}

fn att(format: vk::Format, samples: vk::SampleCountFlags, l: vk::ImageLayout) -> AttDesc {
    AttDesc {
        format: format.as_raw(),
        samples: samples.as_raw(),
        load: vk::AttachmentLoadOp::LOAD.as_raw(),
        store: vk::AttachmentStoreOp::STORE.as_raw(),
        stencil_load: vk::AttachmentLoadOp::LOAD.as_raw(),
        stencil_store: vk::AttachmentStoreOp::STORE.as_raw(),
        initial: l.as_raw(),
        last: l.as_raw(),
    }
}

impl PassDesc {
    /// The render pass a pipeline of these attachments is made against.
    pub fn for_formats(
        colors: &[vk::Format],
        depth: vk::Format,
        stencil: vk::Format,
        samples: vk::SampleCountFlags,
        view_mask: u32,
    ) -> PassDesc {
        let mut d = PassDesc {
            view_mask,
            ..PassDesc::default()
        };
        for &f in colors {
            if f == vk::Format::UNDEFINED {
                d.colors.push((UNUSED, vk::ImageLayout::UNDEFINED.as_raw()));
            } else {
                let l = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
                d.colors.push((d.atts.len() as u32, l.as_raw()));
                d.atts.push(att(f, samples, l));
            }
        }
        let ds = if depth != vk::Format::UNDEFINED { depth } else { stencil };
        if ds != vk::Format::UNDEFINED {
            let l = vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL;
            d.depth = Some((d.atts.len() as u32, l.as_raw()));
            d.atts.push(att(ds, samples, l));
        }
        d
    }

    /// The render pass object's creation, run through `create`.
    unsafe fn create(
        &self,
        dev: &DeviceInfo,
    ) -> Result<vk::RenderPass, vk::Result> {
        let create = dev.fns.create_render_pass2.ok_or(vk::Result::ERROR_FEATURE_NOT_PRESENT)?;
        let atts: Vec<vk::AttachmentDescription2> = self
            .atts
            .iter()
            .map(|a| {
                vk::AttachmentDescription2::default()
                    .format(vk::Format::from_raw(a.format))
                    .samples(vk::SampleCountFlags::from_raw(a.samples))
                    .load_op(vk::AttachmentLoadOp::from_raw(a.load))
                    .store_op(vk::AttachmentStoreOp::from_raw(a.store))
                    .stencil_load_op(vk::AttachmentLoadOp::from_raw(a.stencil_load))
                    .stencil_store_op(vk::AttachmentStoreOp::from_raw(a.stencil_store))
                    .initial_layout(vk::ImageLayout::from_raw(a.initial))
                    .final_layout(vk::ImageLayout::from_raw(a.last))
            })
            .collect();
        let aspect = |index: u32| {
            if index == UNUSED {
                return vk::ImageAspectFlags::empty();
            }
            let format = vk::Format::from_raw(self.atts[index as usize].format);
            match has_depth_or_stencil(format) {
                true => vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
                false => vk::ImageAspectFlags::COLOR,
            }
        };
        let reference = |(index, l): Ref| {
            vk::AttachmentReference2::default()
                .attachment(index)
                .layout(vk::ImageLayout::from_raw(l))
                .aspect_mask(aspect(index))
        };
        let colors: Vec<_> = self.colors.iter().copied().map(reference).collect();
        let resolves: Vec<_> = self.resolves.iter().copied().map(reference).collect();
        let depth = self.depth.map(reference);
        let depth_resolve = self.depth_resolve.map(|(r, ..)| reference(r));
        let mut resolve_info = vk::SubpassDescriptionDepthStencilResolve::default();
        if let (Some((_, d, s)), Some(r)) = (self.depth_resolve, depth_resolve.as_ref()) {
            resolve_info = resolve_info
                .depth_resolve_mode(vk::ResolveModeFlags::from_raw(d as u32))
                .stencil_resolve_mode(vk::ResolveModeFlags::from_raw(s as u32))
                .depth_stencil_resolve_attachment(r);
        }
        let mut subpass = vk::SubpassDescription2::default()
            .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
            .view_mask(self.view_mask)
            .color_attachments(&colors);
        if !resolves.is_empty() {
            subpass = subpass.resolve_attachments(&resolves);
        }
        if let Some(d) = depth.as_ref() {
            subpass = subpass.depth_stencil_attachment(d);
        }
        if depth_resolve.is_some() {
            subpass = subpass.push_next(&mut resolve_info);
        }
        // Dynamic rendering lets a command buffer put a barrier inside a pass; a render pass lets
        // it only against a dependency of the subpass on itself.
        let dependency = [vk::SubpassDependency2::default()
            .src_subpass(0)
            .dst_subpass(0)
            .src_stage_mask(vk::PipelineStageFlags::ALL_GRAPHICS)
            .dst_stage_mask(vk::PipelineStageFlags::ALL_GRAPHICS)
            .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE)
            .dependency_flags(vk::DependencyFlags::BY_REGION)];
        let subpasses = [subpass];
        let info = vk::RenderPassCreateInfo2::default()
            .attachments(&atts)
            .subpasses(&subpasses)
            .dependencies(&dependency);
        let mut pass = vk::RenderPass::null();
        // SAFETY: `info` and what it points to live through the call.
        let r = unsafe { create(dev.handle, &info, ptr::null(), &mut pass) };
        match r {
            vk::Result::SUCCESS => Ok(pass),
            e => Err(e),
        }
    }
}

/// The cached render pass of `desc`.
unsafe fn pass_of(dev: &DeviceInfo, desc: &PassDesc) -> Result<vk::RenderPass, vk::Result> {
    if let Some(p) = dev.state.lock().unwrap().passes.get(desc) {
        return Ok(*p);
    }
    // SAFETY: the device is live.
    let pass = unsafe { desc.create(dev) }?;
    let mut state = dev.state.lock().unwrap();
    match state.passes.get(desc) {
        // Another thread made it first.
        Some(&other) => {
            drop(state);
            // SAFETY: `pass` was never used.
            unsafe { (dev.fns.destroy_render_pass.unwrap())(dev.handle, pass, ptr::null()) };
            Ok(other)
        }
        None => {
            state.passes.insert(desc.clone(), pass);
            Ok(pass)
        }
    }
}

/// `vkCmdBeginRendering`.
///
/// # Safety
/// The arguments of the command.
pub unsafe fn begin(dev: &Arc<DeviceInfo>, cb: vk::CommandBuffer, info: &vk::RenderingInfo<'_>) {
    // SAFETY: by the caller.
    let result = unsafe { try_begin(dev, cb, info) };
    if let Err(why) = result {
        dev.poison(cb, why);
    }
}

unsafe fn try_begin(
    dev: &Arc<DeviceInfo>,
    cb: vk::CommandBuffer,
    info: &vk::RenderingInfo<'_>,
) -> Result<(), &'static str> {
    if info
        .flags
        .intersects(vk::RenderingFlags::SUSPENDING | vk::RenderingFlags::RESUMING)
    {
        return Err("a suspended or resumed rendering pass");
    }
    if info.flags.contains(vk::RenderingFlags::CONTENTS_SECONDARY_COMMAND_BUFFERS) {
        return Err("a rendering pass of secondary command buffers");
    }
    // SAFETY: by the caller, the arrays are valid for their counts.
    let colors = unsafe { slice(info.p_color_attachments, info.color_attachment_count) };
    // SAFETY: as above, null or valid.
    let (depth, stencil) = unsafe { (info.p_depth_attachment.as_ref(), info.p_stencil_attachment.as_ref()) };
    let views = |v: vk::ImageView| -> Result<ViewInfo, &'static str> {
        dev.state
            .lock()
            .unwrap()
            .views
            .get(&v.as_raw())
            .copied()
            .ok_or("an image view the adapter did not see made")
    };
    let mut desc = PassDesc {
        view_mask: info.view_mask,
        ..PassDesc::default()
    };
    let mut fb_views: Vec<vk::ImageView> = Vec::new();
    let mut clears: Vec<vk::ClearValue> = Vec::new();
    let mut resolve_views: Vec<(usize, vk::ImageView, vk::ImageLayout)> = Vec::new();
    // Colour attachments, each followed (after all of them) by its resolve target.
    let mut resolve_refs: Vec<Ref> = Vec::new();
    for a in colors {
        if a.image_view == vk::ImageView::null() {
            desc.colors.push((UNUSED, vk::ImageLayout::UNDEFINED.as_raw()));
            resolve_refs.push((UNUSED, vk::ImageLayout::UNDEFINED.as_raw()));
            continue;
        }
        let v = views(a.image_view)?;
        let l = layout(a.image_layout, vk::ImageAspectFlags::COLOR);
        let index = desc.atts.len() as u32;
        let mut d = att(v.format, v.samples, l);
        d.load = a.load_op.as_raw();
        d.store = a.store_op.as_raw();
        desc.atts.push(d);
        desc.colors.push((index, l.as_raw()));
        fb_views.push(a.image_view);
        clears.push(a.clear_value);
        if a.resolve_mode != vk::ResolveModeFlags::NONE && a.resolve_image_view != vk::ImageView::null() {
            resolve_views.push((resolve_refs.len(), a.resolve_image_view, a.resolve_image_layout));
            resolve_refs.push((UNUSED, 0));
        } else {
            resolve_refs.push((UNUSED, vk::ImageLayout::UNDEFINED.as_raw()));
        }
    }
    // Depth and stencil share one attachment.
    let ds_view = [depth, stencil]
        .into_iter()
        .flatten()
        .map(|a| a.image_view)
        .find(|v| *v != vk::ImageView::null());
    let mut ds_resolve: Option<(vk::ImageView, vk::ImageLayout, i32, i32)> = None;
    if let Some(view) = ds_view {
        if [depth, stencil].into_iter().flatten().any(|a| a.image_view != vk::ImageView::null() && a.image_view != view) {
            return Err("depth and stencil attachments of different image views");
        }
        let v = views(view)?;
        let first = depth.or(stencil).unwrap();
        let l = layout(first.image_layout, vk::ImageAspectFlags::DEPTH);
        if let (Some(d), Some(s)) = (depth, stencil) {
            if layout(d.image_layout, vk::ImageAspectFlags::DEPTH) != layout(s.image_layout, vk::ImageAspectFlags::DEPTH) {
                return Err("depth and stencil attachments of different layouts");
            }
        }
        let index = desc.atts.len() as u32;
        let mut d = att(v.format, v.samples, l);
        if let Some(a) = depth {
            d.load = a.load_op.as_raw();
            d.store = a.store_op.as_raw();
        }
        if let Some(a) = stencil {
            d.stencil_load = a.load_op.as_raw();
            d.stencil_store = a.store_op.as_raw();
        }
        desc.atts.push(d);
        desc.depth = Some((index, l.as_raw()));
        fb_views.push(view);
        clears.push(
            depth
                .map(|a| a.clear_value)
                .or(stencil.map(|a| a.clear_value))
                .unwrap_or_default(),
        );
        // `VkClearValue` of a depth/stencil attachment carries both; merge the stencil's.
        if let (Some(d), Some(s)) = (depth, stencil) {
            let last = clears.last_mut().unwrap();
            // SAFETY: both are depth/stencil clears, read through the depth_stencil member.
            let (dv, sv) = unsafe { (d.clear_value.depth_stencil, s.clear_value.depth_stencil) };
            *last = vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: dv.depth,
                    stencil: sv.stencil,
                },
            };
        }
        let d_mode = depth.map_or(vk::ResolveModeFlags::NONE, |a| a.resolve_mode);
        let s_mode = stencil.map_or(vk::ResolveModeFlags::NONE, |a| a.resolve_mode);
        if d_mode != vk::ResolveModeFlags::NONE || s_mode != vk::ResolveModeFlags::NONE {
            if !dev.plan.depth_stencil_resolve {
                return Err("a depth/stencil resolve without VK_KHR_depth_stencil_resolve");
            }
            let target = depth
                .filter(|a| a.resolve_mode != vk::ResolveModeFlags::NONE)
                .or(stencil)
                .map(|a| (a.resolve_image_view, a.resolve_image_layout))
                .unwrap();
            ds_resolve = Some((target.0, target.1, d_mode.as_raw() as i32, s_mode.as_raw() as i32));
        }
    }
    // The resolve targets follow every attachment.
    for (slot, view, resolve_layout) in resolve_views {
        let v = views(view)?;
        let l = layout(resolve_layout, vk::ImageAspectFlags::COLOR);
        let index = desc.atts.len() as u32;
        let mut d = att(v.format, vk::SampleCountFlags::TYPE_1, l);
        d.load = vk::AttachmentLoadOp::DONT_CARE.as_raw();
        resolve_refs[slot] = (index, l.as_raw());
        desc.atts.push(d);
        fb_views.push(view);
        clears.push(vk::ClearValue::default());
    }
    if resolve_refs.iter().any(|r| r.0 != UNUSED) {
        desc.resolves = resolve_refs;
    }
    if let Some((view, resolve_layout, depth_mode, stencil_mode)) = ds_resolve {
        let v = views(view)?;
        let l = layout(resolve_layout, vk::ImageAspectFlags::DEPTH);
        let index = desc.atts.len() as u32;
        let mut d = att(v.format, vk::SampleCountFlags::TYPE_1, l);
        d.load = vk::AttachmentLoadOp::DONT_CARE.as_raw();
        d.stencil_load = vk::AttachmentLoadOp::DONT_CARE.as_raw();
        desc.atts.push(d);
        desc.depth_resolve = Some(((index, l.as_raw()), depth_mode, stencil_mode));
        fb_views.push(view);
        clears.push(vk::ClearValue::default());
    }
    // SAFETY: the device is live.
    let pass = unsafe { pass_of(dev, &desc) }.map_err(|_| "a render pass the driver refused")?;
    let area = info.render_area;
    let layers = if info.view_mask != 0 { 1 } else { info.layer_count.max(1) };
    let key = FbKey {
        pass: pass.as_raw(),
        views: fb_views.iter().map(|v| v.as_raw()).collect(),
        extent: (area.offset.x as u32 + area.extent.width, area.offset.y as u32 + area.extent.height, layers),
    };
    let framebuffer = {
        let cached = dev.state.lock().unwrap().framebuffers.get(&key).copied();
        match cached {
            Some(f) => f,
            None => {
                let create = dev.fns.create_framebuffer.ok_or("no vkCreateFramebuffer")?;
                let fi = vk::FramebufferCreateInfo::default()
                    .render_pass(pass)
                    .attachments(&fb_views)
                    .width(key.extent.0)
                    .height(key.extent.1)
                    .layers(key.extent.2);
                let mut f = vk::Framebuffer::null();
                // SAFETY: `fi` and `fb_views` live through the call.
                let r = unsafe { create(dev.handle, &fi, ptr::null(), &mut f) };
                if r != vk::Result::SUCCESS {
                    return Err("a framebuffer the driver refused");
                }
                dev.state.lock().unwrap().framebuffers.insert(key, f);
                f
            }
        }
    };
    let begin = vk::RenderPassBeginInfo::default()
        .render_pass(pass)
        .framebuffer(framebuffer)
        .render_area(area)
        .clear_values(&clears);
    let contents = vk::SubpassBeginInfo::default().contents(vk::SubpassContents::INLINE);
    // SAFETY: the command buffer is recording, by the caller; `begin` and its arrays live through
    // the call.
    unsafe { (dev.fns.cmd_begin_render_pass2.ok_or("no vkCmdBeginRenderPass2")?)(cb, &begin, &contents) };
    Ok(())
}

/// `vkCmdEndRendering`.
///
/// # Safety
/// The arguments of the command.
pub unsafe fn end(dev: &Arc<DeviceInfo>, cb: vk::CommandBuffer) {
    if dev.is_poisoned(cb) {
        return;
    }
    let end = vk::SubpassEndInfo::default();
    // SAFETY: by the caller, inside the pass `begin` opened.
    unsafe { (dev.fns.cmd_end_render_pass2.unwrap())(cb, &end) };
}

/// `vkCreateGraphicsPipelines` for pipelines made for dynamic rendering.
///
/// # Safety
/// The arguments of the command.
pub unsafe fn create_pipelines(
    dev: &Arc<DeviceInfo>,
    cache: vk::PipelineCache,
    count: u32,
    infos: *const vk::GraphicsPipelineCreateInfo<'_>,
    alloc: *const vk::AllocationCallbacks<'_>,
    out: *mut vk::Pipeline,
) -> vk::Result {
    let real = dev.fns.create_graphics_pipelines.unwrap();
    // SAFETY: by the caller.
    let mut copies: Vec<vk::GraphicsPipelineCreateInfo<'_>> =
        unsafe { slice(infos, count) }.to_vec();
    let mut edit = Edit::new();
    for c in &mut copies {
        // SAFETY: the chain is the caller's, valid for the call.
        let node = unsafe {
            chain::find(c.p_next, vk::StructureType::PIPELINE_RENDERING_CREATE_INFO)
        };
        if node.is_null() || c.render_pass != vk::RenderPass::null() {
            continue;
        }
        // SAFETY: the node is a `VkPipelineRenderingCreateInfo`.
        let r = unsafe { &*(node as *const vk::PipelineRenderingCreateInfo<'_>) };
        // SAFETY: by the structure's contract.
        let formats = unsafe { slice(r.p_color_attachment_formats, r.color_attachment_count) };
        let samples = if c.p_multisample_state.is_null() {
            vk::SampleCountFlags::TYPE_1
        } else {
            // SAFETY: by the caller.
            unsafe { (*c.p_multisample_state).rasterization_samples }
        };
        let desc = PassDesc::for_formats(
            formats,
            r.depth_attachment_format,
            r.stencil_attachment_format,
            samples,
            r.view_mask,
        );
        // SAFETY: the device is live.
        let pass = match unsafe { pass_of(dev, &desc) } {
            Ok(p) => p,
            Err(e) => return e,
        };
        c.render_pass = pass;
        c.subpass = 0;
        // The structure names the formats the render pass now holds; the render pass is the form
        // the driver knows.
        // SAFETY: `c.p_next` is a slot of the copy, which lives here.
        unsafe {
            edit.detach(
                ptr::addr_of_mut!(c.p_next).cast::<*mut Node>(),
                &[vk::StructureType::PIPELINE_RENDERING_CREATE_INFO],
            );
        }
    }
    // SAFETY: the copies and their chains live through the call.
    let r = unsafe { real(dev.handle, cache, count, copies.as_ptr(), alloc, out) };
    drop(edit);
    r
}
