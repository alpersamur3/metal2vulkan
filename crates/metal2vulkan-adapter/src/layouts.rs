//! The two image layouts Vulkan 1.3 added (`ATTACHMENT_OPTIMAL`, `READ_ONLY_OPTIMAL`) where the
//! driver does not know them: they came with synchronization 2, so a device on which that is
//! emulated has to hand the driver the old layout the specification says each is equivalent to
//! (the colour or depth/stencil layout of the image's aspects, see [`sync::layout`]).
//!
//! Every place a layout is passed that this crate can see is translated when synchronization 2 is
//! emulated:
//!
//! * barriers and events: `sync` (the dependency conversion);
//! * `vkCmdBeginRendering` with dynamic rendering taken from its extension: here, in a copy of the
//!   attachment infos (when dynamic rendering is emulated as well, `render` translates the same
//!   layouts while it builds the render pass, so this module's command is not installed then);
//! * `vkCreateRenderPass2`: here, in a copy of the attachments and of every reference of every
//!   subpass, by the format of the attachment, including the stencil layout structures and the
//!   depth/stencil resolve reference;
//! * descriptor writes (`vkUpdateDescriptorSets`, push descriptors) and descriptor update
//!   templates: here, by the format of the image view named.
//!
//! Not translated: the layouts of the old `vkCmdPipelineBarrier` / `vkCmdWaitEvents` (a consumer of
//! Vulkan 1.3 uses the new commands), and any layout inside a structure this crate does not know.

use crate::chain::{self, Node};
use crate::layer::{DeviceInfo, EmuState};
use crate::plan::Route;
use crate::sync::{self, slice};
use ash::vk;
use ash::vk::Handle;
use std::ffi::c_void;
use std::ptr;
use std::sync::Arc;

/// Whether `l` is one of the two layouts this module translates.
fn is_new(l: vk::ImageLayout) -> bool {
    l == vk::ImageLayout::ATTACHMENT_OPTIMAL || l == vk::ImageLayout::READ_ONLY_OPTIMAL
}

fn has_both(format: vk::Format) -> bool {
    matches!(
        format,
        vk::Format::D16_UNORM_S8_UINT | vk::Format::D24_UNORM_S8_UINT | vk::Format::D32_SFLOAT_S8_UINT
    )
}

/// The old layout for an image of `format`, all aspects together.
pub fn by_format(l: vk::ImageLayout, format: vk::Format) -> vk::ImageLayout {
    let aspect = if sync::has_depth_or_stencil(format) {
        vk::ImageAspectFlags::DEPTH
    } else {
        vk::ImageAspectFlags::COLOR
    };
    sync::layout(l, aspect)
}

/// The layout of the depth aspect alone (`VK_KHR_separate_depth_stencil_layouts`).
fn depth_only(l: vk::ImageLayout) -> vk::ImageLayout {
    match l {
        vk::ImageLayout::ATTACHMENT_OPTIMAL => vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL,
        vk::ImageLayout::READ_ONLY_OPTIMAL => vk::ImageLayout::DEPTH_READ_ONLY_OPTIMAL,
        other => other,
    }
}

/// The layout of the stencil aspect alone.
fn stencil_only(l: vk::ImageLayout) -> vk::ImageLayout {
    match l {
        vk::ImageLayout::ATTACHMENT_OPTIMAL => vk::ImageLayout::STENCIL_ATTACHMENT_OPTIMAL,
        vk::ImageLayout::READ_ONLY_OPTIMAL => vk::ImageLayout::STENCIL_READ_ONLY_OPTIMAL,
        other => other,
    }
}

// -- the commands --------------------------------------------------------------------------------

macro_rules! address {
    ($f:expr) => {
        Some(
            // SAFETY: a function pointer is as wide as the generic one; the caller casts it
            // back to its own signature.
            unsafe { std::mem::transmute::<*const (), unsafe extern "system" fn()>($f as *const ()) },
        )
    };
}

/// The commands of this module, where the plan says synchronization 2 is emulated.
pub fn shim(dev: &DeviceInfo, name: &str) -> vk::PFN_vkVoidFunction {
    if dev.plan.synchronization2 != Route::Emulated {
        return None;
    }
    let rendering = dev.plan.dynamic_rendering == Route::Emulated;
    match name {
        "vkCmdBeginRendering" | "vkCmdBeginRenderingKHR" if !rendering && dev.fns.cmd_begin_rendering.is_some() => {
            address!(cmd_begin_rendering as unsafe extern "system" fn(_, _))
        }
        "vkCreateRenderPass2" | "vkCreateRenderPass2KHR" if dev.fns.create_render_pass2.is_some() => {
            address!(create_render_pass2 as unsafe extern "system" fn(_, _, _, _) -> _)
        }
        "vkUpdateDescriptorSets" => address!(update_descriptor_sets as unsafe extern "system" fn(_, _, _, _, _)),
        "vkCreateDescriptorUpdateTemplate" | "vkCreateDescriptorUpdateTemplateKHR"
            if dev.fns.create_descriptor_update_template.is_some() =>
        {
            address!(create_template as unsafe extern "system" fn(_, _, _, _) -> _)
        }
        "vkDestroyDescriptorUpdateTemplate" | "vkDestroyDescriptorUpdateTemplateKHR"
            if dev.fns.destroy_descriptor_update_template.is_some() =>
        {
            address!(destroy_template as unsafe extern "system" fn(_, _, _))
        }
        "vkUpdateDescriptorSetWithTemplate" | "vkUpdateDescriptorSetWithTemplateKHR"
            if dev.fns.update_descriptor_set_with_template.is_some() =>
        {
            address!(update_with_template as unsafe extern "system" fn(_, _, _, _))
        }
        "vkCmdPushDescriptorSet" | "vkCmdPushDescriptorSetKHR" if dev.fns.cmd_push_descriptor_set.is_some() => {
            address!(cmd_push_descriptor_set as unsafe extern "system" fn(_, _, _, _, _, _))
        }
        "vkCmdPushDescriptorSetWithTemplate" | "vkCmdPushDescriptorSetWithTemplateKHR"
            if dev.fns.cmd_push_descriptor_set_with_template.is_some() =>
        {
            address!(cmd_push_descriptor_set_with_template as unsafe extern "system" fn(_, _, _, _, _))
        }
        _ => None,
    }
}

fn dev_of(device: vk::Device) -> Option<Arc<DeviceInfo>> {
    crate::layer::device_of(device)
}

// -- dynamic rendering from its extension --------------------------------------------------------

/// Layouts of one rendering's depth and stencil attachments: combined when they agree (or one is
/// absent), per aspect when they differ (which a consumer can only ask with separate layouts).
fn depth_stencil_layouts(
    depth: Option<&vk::RenderingAttachmentInfo<'_>>,
    stencil: Option<&vk::RenderingAttachmentInfo<'_>>,
) -> (Option<vk::ImageLayout>, Option<vk::ImageLayout>, Option<vk::ImageLayout>, Option<vk::ImageLayout>) {
    // (depth, depth resolve, stencil, stencil resolve)
    let combined = |l: vk::ImageLayout| sync::layout(l, vk::ImageAspectFlags::DEPTH);
    let both = depth.is_some() && stencil.is_some();
    let differ = both && depth.unwrap().image_layout != stencil.unwrap().image_layout;
    let d = depth.map(|a| if differ { depth_only(a.image_layout) } else { combined(a.image_layout) });
    let dr = depth.map(|a| {
        if differ {
            depth_only(a.resolve_image_layout)
        } else {
            combined(a.resolve_image_layout)
        }
    });
    let s = stencil.map(|a| if differ { stencil_only(a.image_layout) } else { combined(a.image_layout) });
    let sr = stencil.map(|a| {
        if differ {
            stencil_only(a.resolve_image_layout)
        } else {
            combined(a.resolve_image_layout)
        }
    });
    (d, dr, s, sr)
}

unsafe extern "system" fn cmd_begin_rendering(cb: vk::CommandBuffer, info: *const vk::RenderingInfo<'_>) {
    let Some(dev) = crate::layer::device_of_cb(cb) else { return };
    let f = dev.fns.cmd_begin_rendering.unwrap();
    // SAFETY: by the contract of the command.
    let i = unsafe { &*info };
    // SAFETY: by the contract of the command, the array is valid for its count.
    let colors: Vec<vk::RenderingAttachmentInfo<'_>> = unsafe { slice(i.p_color_attachments, i.color_attachment_count) }
        .iter()
        .map(|a| {
            let mut a = *a;
            a.image_layout = sync::layout(a.image_layout, vk::ImageAspectFlags::COLOR);
            a.resolve_image_layout = sync::layout(a.resolve_image_layout, vk::ImageAspectFlags::COLOR);
            a
        })
        .collect();
    // SAFETY: null or valid, by the contract.
    let (depth, stencil) = unsafe { (i.p_depth_attachment.as_ref(), i.p_stencil_attachment.as_ref()) };
    let (d, dr, s, sr) = depth_stencil_layouts(depth, stencil);
    let mut depth_copy = depth.copied();
    let mut stencil_copy = stencil.copied();
    if let Some(a) = depth_copy.as_mut() {
        a.image_layout = d.unwrap();
        a.resolve_image_layout = dr.unwrap();
    }
    if let Some(a) = stencil_copy.as_mut() {
        a.image_layout = s.unwrap();
        a.resolve_image_layout = sr.unwrap();
    }
    let mut copy = *i;
    if !colors.is_empty() {
        copy.p_color_attachments = colors.as_ptr();
    }
    if let Some(a) = depth_copy.as_ref() {
        copy.p_depth_attachment = ptr::from_ref(a);
    }
    if let Some(a) = stencil_copy.as_ref() {
        copy.p_stencil_attachment = ptr::from_ref(a);
    }
    // SAFETY: the driver's own command; the copies live through it.
    unsafe { f(cb, &copy) };
}

// -- render passes -------------------------------------------------------------------------------

#[derive(Default)]
struct Arena {
    refs: Vec<Vec<vk::AttachmentReference2<'static>>>,
    stencil_refs: Vec<Box<vk::AttachmentReferenceStencilLayout<'static>>>,
    stencil_atts: Vec<Box<vk::AttachmentDescriptionStencilLayout<'static>>>,
    resolves: Vec<Box<vk::SubpassDescriptionDepthStencilResolve<'static>>>,
}

/// Links of the consumer's chains changed for the length of one call, put back on drop (the
/// links of the adapter's own copies are not recorded: they are written once and dropped).
#[derive(Default)]
struct Undo(Vec<(*mut *mut Node, *mut Node)>);

impl Drop for Undo {
    fn drop(&mut self) {
        while let Some((slot, original)) = self.0.pop() {
            // SAFETY: the slot was valid when recorded, and the consumer's chain lives through
            // the call this guards.
            unsafe { *slot = original };
        }
    }
}

/// Replace the node of type `ty` in the chain whose first link is `head` (a field of one of the
/// adapter's copies) by `new`, which takes over the old node's `pNext`.
///
/// # Safety
/// `head` is the first link of a valid chain; `new` is a valid node that outlives `undo`.
unsafe fn replace(head: *mut *mut Node, ty: vk::StructureType, new: *mut Node, undo: &mut Undo) {
    let mut slot = head;
    let mut ours = true;
    // SAFETY: by the caller.
    unsafe {
        while !(*slot).is_null() {
            let n = *slot;
            if (*n).s_type == ty {
                (*new).p_next = (*n).p_next;
                if !ours {
                    undo.0.push((slot, n));
                }
                *slot = new;
                return;
            }
            slot = ptr::addr_of_mut!((*n).p_next);
            ours = false;
        }
    }
}

/// One attachment reference of a render pass.
///
/// # Safety
/// The chain of `r` is valid.
unsafe fn reference(
    r: &vk::AttachmentReference2<'_>,
    formats: &[vk::Format],
    arena: &mut Arena,
    edit: &mut Undo,
) -> vk::AttachmentReference2<'static> {
    // SAFETY: a copy of a plain structure; the lifetime only ties its pointers to the consumer's.
    let mut out: vk::AttachmentReference2<'static> = unsafe { std::mem::transmute(*r) };
    let Some(&format) = formats.get(r.attachment as usize) else { return out };
    // SAFETY: by the caller.
    let node = unsafe { chain::find(r.p_next, vk::StructureType::ATTACHMENT_REFERENCE_STENCIL_LAYOUT) };
    let split = !node.is_null() && has_both(format);
    out.layout = if split { depth_only(r.layout) } else { by_format(r.layout, format) };
    if !node.is_null() {
        // SAFETY: the node is the structure its type names.
        let old = unsafe { *node.cast::<vk::AttachmentReferenceStencilLayout<'static>>() };
        if is_new(old.stencil_layout) {
            let mut new = Box::new(old);
            new.stencil_layout = stencil_only(old.stencil_layout);
            let at = ptr::from_mut(&mut *new).cast::<Node>();
            arena.stencil_refs.push(new);
            // SAFETY: the copy's own head; the box lives in the arena.
            unsafe { replace(ptr::addr_of_mut!(out.p_next).cast(), vk::StructureType::ATTACHMENT_REFERENCE_STENCIL_LAYOUT, at, edit) };
        }
    }
    out
}

fn refs(
    p: *const vk::AttachmentReference2<'_>,
    n: u32,
    formats: &[vk::Format],
    arena: &mut Arena,
    edit: &mut Undo,
) -> *const vk::AttachmentReference2<'static> {
    if p.is_null() || n == 0 {
        return ptr::null();
    }
    // SAFETY: by the contract of the command, valid for their counts.
    let list: Vec<_> = unsafe { slice(p, n) }
        .iter()
        .map(|r| unsafe { reference(r, formats, arena, edit) })
        .collect();
    let at = list.as_ptr();
    arena.refs.push(list);
    at
}

unsafe extern "system" fn create_render_pass2(
    device: vk::Device,
    info: *const vk::RenderPassCreateInfo2<'_>,
    alloc: *const vk::AllocationCallbacks<'_>,
    out: *mut vk::RenderPass,
) -> vk::Result {
    let Some(dev) = dev_of(device) else { return vk::Result::ERROR_INITIALIZATION_FAILED };
    let f = dev.fns.create_render_pass2.unwrap();
    // SAFETY: by the contract of the command.
    let i = unsafe { &*info };
    // SAFETY: valid for their counts.
    let attachments = unsafe { slice(i.p_attachments, i.attachment_count) };
    let formats: Vec<vk::Format> = attachments.iter().map(|a| a.format).collect();
    let mut arena = Arena::default();
    let mut edit = Undo::default();
    // SAFETY: copies of plain structures; the lifetime only ties their pointers to the consumer's.
    let mut new_attachments: Vec<vk::AttachmentDescription2<'static>> =
        attachments.iter().map(|a| unsafe { std::mem::transmute(*a) }).collect();
    for a in &mut new_attachments {
        // SAFETY: the consumer's chain, valid for the call.
        let node = unsafe { chain::find(a.p_next, vk::StructureType::ATTACHMENT_DESCRIPTION_STENCIL_LAYOUT) };
        let split = !node.is_null() && has_both(a.format);
        if split {
            a.initial_layout = depth_only(a.initial_layout);
            a.final_layout = depth_only(a.final_layout);
        } else {
            a.initial_layout = by_format(a.initial_layout, a.format);
            a.final_layout = by_format(a.final_layout, a.format);
        }
        if !node.is_null() {
            // SAFETY: the node is the structure its type names.
            let old = unsafe { *node.cast::<vk::AttachmentDescriptionStencilLayout<'static>>() };
            if is_new(old.stencil_initial_layout) || is_new(old.stencil_final_layout) {
                let mut new = Box::new(old);
                new.stencil_initial_layout = stencil_only(old.stencil_initial_layout);
                new.stencil_final_layout = stencil_only(old.stencil_final_layout);
                    let at = ptr::from_mut(&mut *new).cast::<Node>();
                arena.stencil_atts.push(new);
                // SAFETY: the copy's own head; the box lives in the arena.
                unsafe {
                    replace(ptr::addr_of_mut!(a.p_next).cast(),
                        vk::StructureType::ATTACHMENT_DESCRIPTION_STENCIL_LAYOUT,
                        at,
                        &mut edit,
                    )
                };
            }
        }
    }
    // SAFETY: valid for their counts.
    let subpasses_in = unsafe { slice(i.p_subpasses, i.subpass_count) };
    let mut subpasses: Vec<vk::SubpassDescription2<'static>> = Vec::with_capacity(subpasses_in.len());
    for s in subpasses_in {
        // SAFETY: as above.
        let mut n: vk::SubpassDescription2<'static> = unsafe { std::mem::transmute(*s) };
        n.p_input_attachments = ptr::null();
        n.p_color_attachments = ptr::null();
        n.p_resolve_attachments = ptr::null();
        n.p_depth_stencil_attachment = ptr::null();
        n.p_input_attachments = refs(s.p_input_attachments, s.input_attachment_count, &formats, &mut arena, &mut edit);
        n.p_color_attachments = refs(s.p_color_attachments, s.color_attachment_count, &formats, &mut arena, &mut edit);
        n.p_resolve_attachments = refs(s.p_resolve_attachments, s.color_attachment_count, &formats, &mut arena, &mut edit);
        n.p_depth_stencil_attachment = refs(s.p_depth_stencil_attachment, 1, &formats, &mut arena, &mut edit);
        // The depth/stencil resolve reference rides a structure of the chain.
        // SAFETY: the consumer's chain, valid for the call.
        let node = unsafe { chain::find(s.p_next, vk::StructureType::SUBPASS_DESCRIPTION_DEPTH_STENCIL_RESOLVE) };
        if !node.is_null() {
            // SAFETY: the node is the structure its type names.
            let old = unsafe { *node.cast::<vk::SubpassDescriptionDepthStencilResolve<'static>>() };
            if !old.p_depth_stencil_resolve_attachment.is_null() {
                let mut new = Box::new(old);
                    new.p_depth_stencil_resolve_attachment =
                    refs(old.p_depth_stencil_resolve_attachment, 1, &formats, &mut arena, &mut edit);
                let at = ptr::from_mut(&mut *new).cast::<Node>();
                arena.resolves.push(new);
                // SAFETY: the copy's own head; the box lives in the arena.
                unsafe {
                    replace(ptr::addr_of_mut!(n.p_next).cast(),
                        vk::StructureType::SUBPASS_DESCRIPTION_DEPTH_STENCIL_RESOLVE,
                        at,
                        &mut edit,
                    )
                };
            }
        }
        subpasses.push(n);
    }
    let mut copy = *i;
    copy.p_attachments = new_attachments.as_ptr();
    copy.p_subpasses = subpasses.as_ptr();
    // SAFETY: the driver's own command; every copy lives through it.
    let r = unsafe { f(device, &copy, alloc, out) };
    drop(edit);
    r
}

// -- descriptors ---------------------------------------------------------------------------------

fn takes_image_info(t: vk::DescriptorType) -> bool {
    matches!(
        t,
        vk::DescriptorType::SAMPLER
            | vk::DescriptorType::COMBINED_IMAGE_SAMPLER
            | vk::DescriptorType::SAMPLED_IMAGE
            | vk::DescriptorType::STORAGE_IMAGE
            | vk::DescriptorType::INPUT_ATTACHMENT
    )
}

/// The layout a descriptor of `view` takes for the layout the consumer named.
fn for_view(state: &EmuState, view: vk::ImageView, l: vk::ImageLayout) -> vk::ImageLayout {
    if !is_new(l) {
        return l;
    }
    let depth = state.views.get(&view.as_raw()).is_some_and(|v| sync::has_depth_or_stencil(v.format));
    sync::layout(
        l,
        if depth { vk::ImageAspectFlags::DEPTH } else { vk::ImageAspectFlags::COLOR },
    )
}

/// The writes with their image layouts translated; `None` where nothing changes.
///
/// # Safety
/// The arrays are valid for their counts, and an image info is read only where the type takes one.
unsafe fn translate_writes(
    dev: &DeviceInfo,
    writes: &[vk::WriteDescriptorSet<'_>],
) -> Option<(Vec<vk::WriteDescriptorSet<'static>>, Vec<Vec<vk::DescriptorImageInfo>>)> {
    let wants = |w: &vk::WriteDescriptorSet<'_>| {
        takes_image_info(w.descriptor_type)
            && !w.p_image_info.is_null()
            // SAFETY: by the caller.
            && unsafe { slice(w.p_image_info, w.descriptor_count) }.iter().any(|i| is_new(i.image_layout))
    };
    if !writes.iter().any(wants) {
        return None;
    }
    let state = dev.state.lock().unwrap();
    let mut infos: Vec<Vec<vk::DescriptorImageInfo>> = Vec::new();
    let mut out: Vec<vk::WriteDescriptorSet<'static>> = Vec::with_capacity(writes.len());
    for w in writes {
        // SAFETY: as above.
        let mut c: vk::WriteDescriptorSet<'static> = unsafe { std::mem::transmute(*w) };
        if wants(w) {
            // SAFETY: by the caller.
            let list: Vec<vk::DescriptorImageInfo> = unsafe { slice(w.p_image_info, w.descriptor_count) }
                .iter()
                .map(|i| {
                    let mut i = *i;
                    i.image_layout = for_view(&state, i.image_view, i.image_layout);
                    i
                })
                .collect();
            c.p_image_info = list.as_ptr();
            infos.push(list);
        }
        out.push(c);
    }
    Some((out, infos))
}

unsafe extern "system" fn update_descriptor_sets(
    device: vk::Device,
    write_count: u32,
    writes: *const vk::WriteDescriptorSet<'_>,
    copy_count: u32,
    copies: *const vk::CopyDescriptorSet<'_>,
) {
    let Some(dev) = dev_of(device) else { return };
    let f = dev.fns.update_descriptor_sets.unwrap();
    // SAFETY: by the contract of the command.
    let ws = unsafe { slice(writes, write_count) };
    // SAFETY: as above.
    match unsafe { translate_writes(&dev, ws) } {
        // SAFETY: the driver's own command; the copies live through it.
        Some((w, _keep)) => unsafe { f(device, write_count, w.as_ptr(), copy_count, copies) },
        // SAFETY: the driver's own command.
        None => unsafe { f(device, write_count, writes, copy_count, copies) },
    }
}

unsafe extern "system" fn cmd_push_descriptor_set(
    cb: vk::CommandBuffer,
    bind_point: vk::PipelineBindPoint,
    layout: vk::PipelineLayout,
    set: u32,
    write_count: u32,
    writes: *const vk::WriteDescriptorSet<'_>,
) {
    let Some(dev) = crate::layer::device_of_cb(cb) else { return };
    let f = dev.fns.cmd_push_descriptor_set.unwrap();
    // SAFETY: by the contract of the command.
    let ws = unsafe { slice(writes, write_count) };
    // SAFETY: as above.
    match unsafe { translate_writes(&dev, ws) } {
        // SAFETY: the driver's own command; the copies live through it.
        Some((w, _keep)) => unsafe { f(cb, bind_point, layout, set, write_count, w.as_ptr()) },
        // SAFETY: the driver's own command.
        None => unsafe { f(cb, bind_point, layout, set, write_count, writes) },
    }
}

/// What the adapter keeps of a descriptor update template.
#[derive(Clone)]
pub struct Template {
    entries: Vec<vk::DescriptorUpdateTemplateEntry>,
}

unsafe extern "system" fn create_template(
    device: vk::Device,
    info: *const vk::DescriptorUpdateTemplateCreateInfo<'_>,
    alloc: *const vk::AllocationCallbacks<'_>,
    out: *mut vk::DescriptorUpdateTemplate,
) -> vk::Result {
    let Some(dev) = dev_of(device) else { return vk::Result::ERROR_INITIALIZATION_FAILED };
    // SAFETY: the driver's own command.
    let r = unsafe { (dev.fns.create_descriptor_update_template.unwrap())(device, info, alloc, out) };
    if r == vk::Result::SUCCESS {
        // SAFETY: valid, by the contract.
        let (entries, handle) = unsafe {
            let i = &*info;
            (slice(i.p_descriptor_update_entries, i.descriptor_update_entry_count).to_vec(), *out)
        };
        dev.state.lock().unwrap().templates.insert(handle.as_raw(), Template { entries });
    }
    r
}

unsafe extern "system" fn destroy_template(
    device: vk::Device,
    template: vk::DescriptorUpdateTemplate,
    alloc: *const vk::AllocationCallbacks<'_>,
) {
    let Some(dev) = dev_of(device) else { return };
    dev.state.lock().unwrap().templates.remove(&template.as_raw());
    // SAFETY: the driver's own command.
    unsafe { (dev.fns.destroy_descriptor_update_template.unwrap())(device, template, alloc) };
}

/// The size of one element of a descriptor type in template data, where the adapter knows it.
fn element_size(t: vk::DescriptorType) -> Option<usize> {
    match t {
        vk::DescriptorType::SAMPLER
        | vk::DescriptorType::COMBINED_IMAGE_SAMPLER
        | vk::DescriptorType::SAMPLED_IMAGE
        | vk::DescriptorType::STORAGE_IMAGE
        | vk::DescriptorType::INPUT_ATTACHMENT => Some(std::mem::size_of::<vk::DescriptorImageInfo>()),
        vk::DescriptorType::UNIFORM_BUFFER
        | vk::DescriptorType::STORAGE_BUFFER
        | vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC
        | vk::DescriptorType::STORAGE_BUFFER_DYNAMIC => Some(std::mem::size_of::<vk::DescriptorBufferInfo>()),
        vk::DescriptorType::UNIFORM_TEXEL_BUFFER | vk::DescriptorType::STORAGE_TEXEL_BUFFER => {
            Some(std::mem::size_of::<vk::BufferView>())
        }
        vk::DescriptorType::ACCELERATION_STRUCTURE_KHR | vk::DescriptorType::ACCELERATION_STRUCTURE_NV => Some(8),
        _ => None,
    }
}

/// A copy of the template data with the image layouts translated: `None` where nothing changes
/// (or where an entry has a type whose data size is not known, which is left as it is). The
/// copy holds only the bytes the entries read, at the offsets they read them.
///
/// # Safety
/// `data` is valid for what the template's entries read.
unsafe fn translate_template_data(dev: &DeviceInfo, template: u64, data: *const c_void) -> Option<Vec<u64>> {
    let state = dev.state.lock().unwrap();
    let t = state.templates.get(&template)?;
    let stride_of = |e: &vk::DescriptorUpdateTemplateEntry| e.stride;
    let mut end = 0usize;
    let mut changes = false;
    for e in &t.entries {
        let size = if e.descriptor_type == vk::DescriptorType::INLINE_UNIFORM_BLOCK {
            // The count is bytes, there is one element.
            end = end.max(e.offset + e.descriptor_count as usize);
            continue;
        } else {
            element_size(e.descriptor_type)?
        };
        if e.descriptor_count > 0 {
            end = end.max(e.offset + stride_of(e) * (e.descriptor_count as usize - 1) + size);
        }
        if takes_image_info(e.descriptor_type) {
            for k in 0..e.descriptor_count as usize {
                // SAFETY: by the caller; the element may not be aligned.
                let at = unsafe { data.cast::<u8>().add(e.offset + stride_of(e) * k) };
                let i = unsafe { ptr::read_unaligned(at.cast::<vk::DescriptorImageInfo>()) };
                if is_new(i.image_layout) {
                    changes = true;
                }
            }
        }
    }
    if !changes {
        return None;
    }
    let mut buffer = vec![0u64; end.div_ceil(8)];
    let base = buffer.as_mut_ptr().cast::<u8>();
    for e in &t.entries {
        let inline = e.descriptor_type == vk::DescriptorType::INLINE_UNIFORM_BLOCK;
        let (count, size) = if inline {
            (1, e.descriptor_count as usize)
        } else {
            (e.descriptor_count as usize, element_size(e.descriptor_type)?)
        };
        for k in 0..count {
            let off = e.offset + stride_of(e) * k;
            // SAFETY: by the caller; the buffer is `end` bytes and `off + size <= end`.
            unsafe { ptr::copy_nonoverlapping(data.cast::<u8>().add(off), base.add(off), size) };
            if takes_image_info(e.descriptor_type) {
                // SAFETY: as above; the layout's offset is within the element.
                unsafe {
                    let mut i = ptr::read_unaligned(base.add(off).cast::<vk::DescriptorImageInfo>());
                    i.image_layout = for_view(&state, i.image_view, i.image_layout);
                    ptr::write_unaligned(base.add(off).cast::<vk::DescriptorImageInfo>(), i);
                }
            }
        }
    }
    Some(buffer)
}

unsafe extern "system" fn update_with_template(
    device: vk::Device,
    set: vk::DescriptorSet,
    template: vk::DescriptorUpdateTemplate,
    data: *const c_void,
) {
    let Some(dev) = dev_of(device) else { return };
    let f = dev.fns.update_descriptor_set_with_template.unwrap();
    // SAFETY: by the contract of the command.
    let copy = unsafe { translate_template_data(&dev, template.as_raw(), data) };
    let at = copy.as_ref().map_or(data, |c| c.as_ptr().cast());
    // SAFETY: the driver's own command; the copy lives through it.
    unsafe { f(device, set, template, at) };
}

unsafe extern "system" fn cmd_push_descriptor_set_with_template(
    cb: vk::CommandBuffer,
    template: vk::DescriptorUpdateTemplate,
    layout: vk::PipelineLayout,
    set: u32,
    data: *const c_void,
) {
    let Some(dev) = crate::layer::device_of_cb(cb) else { return };
    let f = dev.fns.cmd_push_descriptor_set_with_template.unwrap();
    // SAFETY: by the contract of the command.
    let copy = unsafe { translate_template_data(&dev, template.as_raw(), data) };
    let at = copy.as_ref().map_or(data, |c| c.as_ptr().cast());
    // SAFETY: the driver's own command; the copy lives through it.
    unsafe { f(cb, template, layout, set, at) };
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layouts_follow_the_format() {
        let a = vk::ImageLayout::ATTACHMENT_OPTIMAL;
        let r = vk::ImageLayout::READ_ONLY_OPTIMAL;
        assert_eq!(by_format(a, vk::Format::R8G8B8A8_UNORM), vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);
        assert_eq!(by_format(r, vk::Format::R8G8B8A8_UNORM), vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
        assert_eq!(by_format(a, vk::Format::D32_SFLOAT), vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
        assert_eq!(by_format(r, vk::Format::D24_UNORM_S8_UINT), vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL);
        assert_eq!(by_format(r, vk::Format::S8_UINT), vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL);
        assert_eq!(by_format(vk::ImageLayout::GENERAL, vk::Format::D32_SFLOAT), vk::ImageLayout::GENERAL);
        assert_eq!(depth_only(a), vk::ImageLayout::DEPTH_ATTACHMENT_OPTIMAL);
        assert_eq!(stencil_only(r), vk::ImageLayout::STENCIL_READ_ONLY_OPTIMAL);
        assert!(has_both(vk::Format::D32_SFLOAT_S8_UINT) && !has_both(vk::Format::D32_SFLOAT));
        }

    #[test]
    fn depth_stencil_layouts_split_only_when_they_differ() {
        let make = |l| vk::RenderingAttachmentInfo::default().image_layout(l).resolve_image_layout(l);
        let a = make(vk::ImageLayout::ATTACHMENT_OPTIMAL);
        let r = make(vk::ImageLayout::READ_ONLY_OPTIMAL);
        let (d, _, s, _) = depth_stencil_layouts(Some(&a), Some(&a));
        assert_eq!((d, s), (Some(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL), Some(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)));
        let (d, _, s, _) = depth_stencil_layouts(Some(&r), Some(&a));
        assert_eq!((d, s), (Some(vk::ImageLayout::DEPTH_READ_ONLY_OPTIMAL), Some(vk::ImageLayout::STENCIL_ATTACHMENT_OPTIMAL)));
        let (d, _, s, _) = depth_stencil_layouts(Some(&r), None);
        assert_eq!((d, s), (Some(vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL), None));
    }
}
