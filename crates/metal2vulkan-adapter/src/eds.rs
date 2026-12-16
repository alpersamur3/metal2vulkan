//! Extended dynamic state 1 and 2 on a driver that has neither extension.
//!
//! Without `VK_EXT_extended_dynamic_state` and `VK_EXT_extended_dynamic_state2` the state they make
//! dynamic is fixed when a pipeline is made. The adapter therefore keeps such a pipeline as a
//! description and makes the driver's pipelines later, at the draw, for the values the command
//! buffer holds then:
//!
//! * A pipeline whose dynamic state list names a state the plan emulates ([`Emu`]) is not given to
//!   the driver. `vkCreateGraphicsPipelines` deep-copies its create information (every structure of
//!   the chains it knows, the specialization data, the names) and returns an adapter-owned handle
//!   ([`TAG`] in the top byte, which no driver hands out). A structure it does not know, in such a
//!   pipeline, fails the creation (`ERROR_FEATURE_NOT_PRESENT`): it cannot be copied, and a pipeline
//!   made from a half copy would be wrong. A pipeline that names no emulated state is made by the
//!   driver as before.
//! * `vkCmdSet*` of an emulated state only records the value in the command buffer's state, which
//!   `vkBeginCommandBuffer` and `vkResetCommandBuffer` reset. `vkCmdBindPipeline` of a deferred
//!   pipeline records the pipeline.
//! * Before each draw the values the pipeline names become a [`Key`]; the pipeline's variant for
//!   the key is looked up, or made: the values are written into copies of the fixed-function
//!   structures, the emulated states leave the dynamic state list, and the driver makes the
//!   pipeline (through the same dynamic rendering conversion as any other, `render`). The variant
//!   is bound if it is not the pipeline bound already. A state the command buffer never set keeps
//!   the value the create information holds.
//! * Viewport and scissor with count: the variant fixes the count and takes the old `VIEWPORT` and
//!   `SCISSOR` dynamic state; the values `vkCmdSetViewportWithCount` and `vkCmdSetScissorWithCount`
//!   gave are forwarded as `vkCmdSetViewport` and `vkCmdSetScissor` before the draw that needs them
//!   (after each pipeline bind and each new values).
//! * Rasterizer discard: a variant with discard baked in has no fragment shader state, so it takes
//!   no fragment stage, and a validation layer then holds the draw's attachments against no formats
//!   (`dynamicRenderingUnusedAttachments`). Where the pipeline's scissors with count are dynamic and
//!   the adapter can give them (it emulates them, or the driver has them and the adapter records
//!   the consumer's), a discarding draw instead uses the variant for no discard and empty scissors,
//!   which rasterize nothing, and the consumer's scissors go back at the next draw that does not
//!   discard. The vertex stages run in both. Otherwise the discard is baked in.
//! * `vkCmdBindVertexBuffers2` binds as the old command and records the strides, which a pipeline
//!   with `VERTEX_INPUT_BINDING_STRIDE` dynamic bakes into its variant. Its sizes are dropped (a
//!   size is a bound on what the draw may read, so dropping it only widens what is allowed).
//!
//! Shader modules must outlive the consumer's `vkDestroyShaderModule`: each deferred pipeline holds
//! a count on its modules, the destruction is kept until the last holder goes, and then made with
//! the allocation callbacks it was asked with. The consumer's pipeline cache cannot be kept
//! (the driver never sees the consumer's create information); variants are made through the
//! adapter's own cache, one per device. A cache the consumer saves therefore holds none of the
//! variants, and a cache it loads is not consulted for them. The create flags
//! `FAIL_ON_PIPELINE_COMPILE_REQUIRED` and `EARLY_RETURN_ON_FAILURE` are dropped from the variants'
//! (a pipeline made at the draw cannot be refused for needing compilation), and so is the
//! derivative relation (a hint only).
//!
//! What it cannot do:
//!
//! * The handles the create information names (pipeline layout, render pass) must outlive the
//!   deferred pipeline, not only its creation.
//! * Pipeline libraries (`VK_KHR_graphics_pipeline_library`) and every structure outside the
//!   known tables ([`copy_node`]) are refused.
//! * A draw whose values cannot be resolved (viewport or scissor with count never set, or counts
//!   that differ) or whose variant the driver refuses poisons the command buffer; the draw is
//!   skipped and `vkEndCommandBuffer` returns `ERROR_FEATURE_NOT_PRESENT`.
//! * Secondary command buffers record their own state and bind their own pipelines, which works.
//!   They do not inherit dynamic state, as the specification has it, so a secondary buffer that
//!   draws with a deferred pipeline sets every state it names before the draw (a state it does not
//!   set takes the create information's). After `vkCmdExecuteCommands` the primary buffer's pipeline
//!   and dynamic state are undefined by the specification, and a consumer that relies on them
//!   gets what the specification gives it. Draws of `VK_NV_mesh_shader`, device generated commands,
//!   and execution graphs are not intercepted: they draw with what is bound.
//! * `VK_EXT_extended_dynamic_state2`'s logic operation and patch control points have no core
//!   command, so they stay the driver's.
//! * The first draw with new values waits for the driver's compile: a consumer sees the pipeline
//!   cost at the draw, not at the creation.
//!
//! Nothing here reads a vendor, device or driver identifier.

use crate::chain::Node;
use crate::layer::{device_of, device_of_cb, DeviceInfo};
use crate::plan::{Plan, Route};
use crate::render;
use ash::vk;
use ash::vk::Handle;
use std::collections::HashMap;
use std::ffi::{c_char, c_void, CStr, CString};
use std::mem::size_of;
use std::ptr;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex, RwLock};

/// The top byte of every handle the adapter makes for a deferred pipeline. A driver's
/// non-dispatchable handles are pointers (below 2^48) or small counters.
const TAG: u64 = 0xAD << 56;

/// Which groups of states the adapter emulates for a device.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Emu {
    /// `VK_EXT_extended_dynamic_state`'s states.
    pub eds1: bool,
    /// `VK_EXT_extended_dynamic_state2`'s states of Vulkan 1.3.
    pub eds2: bool,
}

impl Emu {
    /// The groups a plan emulates.
    pub fn of(plan: &Plan) -> Emu {
        Emu {
            eds1: plan.extended_dynamic_state == Route::Emulated,
            eds2: plan.extended_dynamic_state2 == Route::Emulated,
        }
    }

    /// Whether either group is emulated.
    pub fn any(self) -> bool {
        self.eds1 || self.eds2
    }

    /// Whether `state` is one the adapter takes over.
    pub fn covers(self, state: vk::DynamicState) -> bool {
        use vk::DynamicState as D;
        match state {
            D::CULL_MODE
            | D::FRONT_FACE
            | D::PRIMITIVE_TOPOLOGY
            | D::VIEWPORT_WITH_COUNT
            | D::SCISSOR_WITH_COUNT
            | D::VERTEX_INPUT_BINDING_STRIDE
            | D::DEPTH_TEST_ENABLE
            | D::DEPTH_WRITE_ENABLE
            | D::DEPTH_COMPARE_OP
            | D::DEPTH_BOUNDS_TEST_ENABLE
            | D::STENCIL_TEST_ENABLE
            | D::STENCIL_OP => self.eds1,
            D::RASTERIZER_DISCARD_ENABLE | D::DEPTH_BIAS_ENABLE | D::PRIMITIVE_RESTART_ENABLE => self.eds2,
            _ => false,
        }
    }
}

/// What a test can observe of the emulation.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Stats {
    /// Deferred pipelines made.
    pub deferred: u64,
    /// Driver pipelines made for them (variants).
    pub variants: u64,
    /// Draws that found their variant made.
    pub reused: u64,
}

// ---- an arena for the copies ------------------------------------------------------------------

/// Memory the copies live in. Blocks never move once made, so pointers into them stay valid for
/// the arena's life.
#[derive(Default)]
struct Arena {
    blocks: Vec<Vec<u64>>,
}

impl Arena {
    fn raw(&mut self, bytes: usize) -> *mut u8 {
        let mut block = vec![0u64; bytes.div_ceil(8).max(1)];
        let p = block.as_mut_ptr().cast::<u8>();
        self.blocks.push(block);
        p
    }

    /// # Safety
    /// `T` is a plain structure of alignment at most 8.
    unsafe fn put<T: Copy>(&mut self, v: T) -> *mut T {
        debug_assert!(std::mem::align_of::<T>() <= 8);
        let p = self.raw(size_of::<T>()).cast::<T>();
        // SAFETY: fresh memory of the size and alignment of `T`.
        unsafe { p.write(v) };
        p
    }

    /// # Safety
    /// `src` is null or `n` valid elements.
    unsafe fn slice<T: Copy>(&mut self, src: *const T, n: usize) -> *mut T {
        if src.is_null() || n == 0 {
            return ptr::null_mut();
        }
        let p = self.raw(size_of::<T>() * n).cast::<T>();
        // SAFETY: by the caller; the destination is fresh.
        unsafe { ptr::copy_nonoverlapping(src, p, n) };
        p
    }

    /// # Safety
    /// `s` is null or a NUL-terminated string.
    unsafe fn cstr(&mut self, s: *const c_char) -> *const c_char {
        if s.is_null() {
            return s;
        }
        // SAFETY: by the caller.
        let bytes = unsafe { CStr::from_ptr(s) }.to_bytes_with_nul();
        let p = self.raw(bytes.len());
        // SAFETY: the destination is `bytes.len()` long.
        unsafe { ptr::copy_nonoverlapping(bytes.as_ptr(), p, bytes.len()) };
        p.cast()
    }
}

/// Where a chain hangs, which says which structures it may hold.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Ctx {
    Root,
    Stage,
    VertexInput,
    Tessellation,
    Viewport,
    Raster,
    Multisample,
    Blend,
    /// No structure is known to hang here.
    Plain,
}

/// Copy one structure of a chain, deeply, or `None` for one the copy drops, or the reason it
/// cannot be copied. The tables here are the whole of what the adapter knows; a structure outside
/// them refuses the pipeline.
///
/// # Safety
/// `n` is a valid structure of a valid chain.
unsafe fn copy_node(a: &mut Arena, n: *const Node, ctx: Ctx) -> Result<Option<*mut Node>, String> {
    use vk::StructureType as S;
    // SAFETY: by the caller.
    let ty = unsafe { (*n).s_type };
    macro_rules! pod {
        ($t:ty) => {{
            let p = a.raw(size_of::<$t>());
            // SAFETY: `n` is a `$t`, by its type.
            unsafe { ptr::copy_nonoverlapping(n.cast::<u8>(), p, size_of::<$t>()) };
            Some(p.cast::<Node>())
        }};
    }
    let copy = match (ctx, ty) {
        // The consumer's feedback structure is an output the copy cannot fill (nothing is made
        // yet); the structure stays the consumer's, unwritten.
        (Ctx::Root, S::PIPELINE_CREATION_FEEDBACK_CREATE_INFO) => None,
        (Ctx::Root, S::PIPELINE_ROBUSTNESS_CREATE_INFO_EXT) => pod!(vk::PipelineRobustnessCreateInfoEXT<'static>),
        (Ctx::Root, S::PIPELINE_RENDERING_CREATE_INFO) => {
            // SAFETY: `n` is a `VkPipelineRenderingCreateInfo`.
            let c = unsafe { a.put(*n.cast::<vk::PipelineRenderingCreateInfo<'static>>()) };
            // SAFETY: the structure is ours; the array is the consumer's, by the structure's contract.
            unsafe {
                (*c).p_color_attachment_formats =
                    a.slice((*c).p_color_attachment_formats, (*c).color_attachment_count as usize)
            };
            Some(c.cast())
        }
        (Ctx::Stage, S::PIPELINE_SHADER_STAGE_REQUIRED_SUBGROUP_SIZE_CREATE_INFO) => {
            pod!(vk::PipelineShaderStageRequiredSubgroupSizeCreateInfo<'static>)
        }
        (Ctx::VertexInput, S::PIPELINE_VERTEX_INPUT_DIVISOR_STATE_CREATE_INFO_KHR) => {
            // SAFETY: as above.
            let c = unsafe { a.put(*n.cast::<vk::PipelineVertexInputDivisorStateCreateInfoKHR<'static>>()) };
            // SAFETY: as above.
            unsafe {
                (*c).p_vertex_binding_divisors =
                    a.slice((*c).p_vertex_binding_divisors, (*c).vertex_binding_divisor_count as usize)
            };
            Some(c.cast())
        }
        (Ctx::Tessellation, S::PIPELINE_TESSELLATION_DOMAIN_ORIGIN_STATE_CREATE_INFO) => {
            pod!(vk::PipelineTessellationDomainOriginStateCreateInfo<'static>)
        }
        (Ctx::Viewport, S::PIPELINE_VIEWPORT_DEPTH_CLIP_CONTROL_CREATE_INFO_EXT) => {
            pod!(vk::PipelineViewportDepthClipControlCreateInfoEXT<'static>)
        }
        (Ctx::Raster, S::PIPELINE_RASTERIZATION_LINE_STATE_CREATE_INFO_KHR) => {
            pod!(vk::PipelineRasterizationLineStateCreateInfoKHR<'static>)
        }
        (Ctx::Raster, S::PIPELINE_RASTERIZATION_DEPTH_CLIP_STATE_CREATE_INFO_EXT) => {
            pod!(vk::PipelineRasterizationDepthClipStateCreateInfoEXT<'static>)
        }
        (Ctx::Raster, S::PIPELINE_RASTERIZATION_CONSERVATIVE_STATE_CREATE_INFO_EXT) => {
            pod!(vk::PipelineRasterizationConservativeStateCreateInfoEXT<'static>)
        }
        (Ctx::Raster, S::PIPELINE_RASTERIZATION_PROVOKING_VERTEX_STATE_CREATE_INFO_EXT) => {
            pod!(vk::PipelineRasterizationProvokingVertexStateCreateInfoEXT<'static>)
        }
        (Ctx::Raster, S::PIPELINE_RASTERIZATION_STATE_STREAM_CREATE_INFO_EXT) => {
            pod!(vk::PipelineRasterizationStateStreamCreateInfoEXT<'static>)
        }
        (Ctx::Raster, S::PIPELINE_RASTERIZATION_STATE_RASTERIZATION_ORDER_AMD) => {
            pod!(vk::PipelineRasterizationStateRasterizationOrderAMD<'static>)
        }
        (Ctx::Multisample, S::PIPELINE_SAMPLE_LOCATIONS_STATE_CREATE_INFO_EXT) => {
            // SAFETY: as above.
            let c = unsafe { a.put(*n.cast::<vk::PipelineSampleLocationsStateCreateInfoEXT<'static>>()) };
            // SAFETY: as above; the count is the structure's own (`sampleLocationsPerPixel` samples
            // over the grid).
            unsafe {
                let info = &mut (*c).sample_locations_info;
                let count = (info.sample_locations_per_pixel.as_raw() as usize)
                    * (info.sample_location_grid_size.width as usize)
                    * (info.sample_location_grid_size.height as usize);
                info.p_sample_locations = a.slice(info.p_sample_locations, count);
            }
            Some(c.cast())
        }
        (Ctx::Blend, S::PIPELINE_COLOR_BLEND_ADVANCED_STATE_CREATE_INFO_EXT) => {
            pod!(vk::PipelineColorBlendAdvancedStateCreateInfoEXT<'static>)
        }
        (Ctx::Blend, S::PIPELINE_COLOR_WRITE_CREATE_INFO_EXT) => {
            // SAFETY: as above.
            let c = unsafe { a.put(*n.cast::<vk::PipelineColorWriteCreateInfoEXT<'static>>()) };
            // SAFETY: as above.
            unsafe { (*c).p_color_write_enables = a.slice((*c).p_color_write_enables, (*c).attachment_count as usize) };
            Some(c.cast())
        }
        _ => return Err(format!("the structure type {} at {ctx:?} is not one the adapter can copy", ty.as_raw())),
    };
    Ok(copy)
}

/// Copy a chain, structure by structure, in order.
///
/// # Safety
/// `head` is null or the head of a valid chain.
unsafe fn chain(a: &mut Arena, head: *const c_void, ctx: Ctx) -> Result<*const c_void, String> {
    let mut first: *mut Node = ptr::null_mut();
    let mut last: *mut Node = ptr::null_mut();
    let mut at = head.cast::<Node>();
    while !at.is_null() {
        // SAFETY: by the caller.
        let copy = unsafe { copy_node(a, at, ctx) }?;
        if let Some(c) = copy {
            // SAFETY: the copy is ours.
            unsafe { (*c).p_next = ptr::null_mut() };
            if first.is_null() {
                first = c;
            } else {
                // SAFETY: `last` is a copy of ours.
                unsafe { (*last).p_next = c };
            }
            last = c;
        }
        // SAFETY: by the caller.
        at = unsafe { (*at).p_next };
    }
    Ok(first.cast())
}

/// A state structure, copied, whose own fields `fix` then makes ours.
///
/// # Safety
/// `p` is null or a valid structure.
unsafe fn state<T: Copy>(
    a: &mut Arena,
    p: *const T,
    fix: impl FnOnce(&mut Arena, *mut T) -> Result<(), String>,
) -> Result<*const T, String> {
    if p.is_null() {
        return Ok(ptr::null());
    }
    // SAFETY: by the caller.
    let c = unsafe { a.put(*p) };
    fix(a, c)?;
    Ok(c)
}

/// Copy a graphics pipeline's create information. `dynamic` is its dynamic state list.
///
/// # Safety
/// `i` is a valid create information, and its chains are valid.
unsafe fn deep_copy(
    a: &mut Arena,
    i: &vk::GraphicsPipelineCreateInfo<'_>,
    dynamic: &[vk::DynamicState],
) -> Result<vk::GraphicsPipelineCreateInfo<'static>, String> {
    // SAFETY: the lifetime is only a marker; the pointers it stands for are replaced below.
    let i = unsafe { &*ptr::from_ref(i).cast::<vk::GraphicsPipelineCreateInfo<'static>>() };
    let mut c = *i;
    // SAFETY: by the caller, in each step below.
    unsafe {
        c.p_next = chain(a, i.p_next, Ctx::Root)?;
        let n = i.stage_count as usize;
        let stages = a.slice(i.p_stages, n);
        for k in 0..n {
            let s = &mut *stages.add(k);
            s.p_next = chain(a, s.p_next, Ctx::Stage)?;
            s.p_name = a.cstr(s.p_name);
            if !s.p_specialization_info.is_null() {
                let sp = a.put(*s.p_specialization_info);
                (*sp).p_map_entries = a.slice((*sp).p_map_entries, (*sp).map_entry_count as usize);
                (*sp).p_data = a.slice((*sp).p_data.cast::<u8>(), (*sp).data_size).cast();
                s.p_specialization_info = sp;
            }
        }
        c.p_stages = stages;
        c.p_vertex_input_state = state(a, i.p_vertex_input_state, |a, s| {
            (*s).p_next = chain(a, (*s).p_next, Ctx::VertexInput)?;
            (*s).p_vertex_binding_descriptions =
                a.slice((*s).p_vertex_binding_descriptions, (*s).vertex_binding_description_count as usize);
            (*s).p_vertex_attribute_descriptions =
                a.slice((*s).p_vertex_attribute_descriptions, (*s).vertex_attribute_description_count as usize);
            Ok(())
        })?;
        c.p_input_assembly_state = state(a, i.p_input_assembly_state, |a, s| {
            (*s).p_next = chain(a, (*s).p_next, Ctx::Plain)?;
            Ok(())
        })?;
        c.p_tessellation_state = state(a, i.p_tessellation_state, |a, s| {
            (*s).p_next = chain(a, (*s).p_next, Ctx::Tessellation)?;
            Ok(())
        })?;
        let dynamic_viewports = dynamic.contains(&vk::DynamicState::VIEWPORT)
            || dynamic.contains(&vk::DynamicState::VIEWPORT_WITH_COUNT);
        let dynamic_scissors =
            dynamic.contains(&vk::DynamicState::SCISSOR) || dynamic.contains(&vk::DynamicState::SCISSOR_WITH_COUNT);
        c.p_viewport_state = state(a, i.p_viewport_state, |a, s| {
            (*s).p_next = chain(a, (*s).p_next, Ctx::Viewport)?;
            // A dynamic array is ignored, and may be anything.
            (*s).p_viewports = if dynamic_viewports {
                ptr::null()
            } else {
                a.slice((*s).p_viewports, (*s).viewport_count as usize)
            };
            (*s).p_scissors = if dynamic_scissors {
                ptr::null()
            } else {
                a.slice((*s).p_scissors, (*s).scissor_count as usize)
            };
            Ok(())
        })?;
        c.p_rasterization_state = state(a, i.p_rasterization_state, |a, s| {
            (*s).p_next = chain(a, (*s).p_next, Ctx::Raster)?;
            Ok(())
        })?;
        c.p_multisample_state = state(a, i.p_multisample_state, |a, s| {
            (*s).p_next = chain(a, (*s).p_next, Ctx::Multisample)?;
            let words = ((*s).rasterization_samples.as_raw() as usize).div_ceil(32);
            (*s).p_sample_mask = a.slice((*s).p_sample_mask, words);
            Ok(())
        })?;
        c.p_depth_stencil_state = state(a, i.p_depth_stencil_state, |a, s| {
            (*s).p_next = chain(a, (*s).p_next, Ctx::Plain)?;
            Ok(())
        })?;
        c.p_color_blend_state = state(a, i.p_color_blend_state, |a, s| {
            (*s).p_next = chain(a, (*s).p_next, Ctx::Blend)?;
            (*s).p_attachments = a.slice((*s).p_attachments, (*s).attachment_count as usize);
            Ok(())
        })?;
        // The dynamic state list is rebuilt for each variant.
        c.p_dynamic_state = ptr::null();
    }
    Ok(c)
}

// ---- the state a command buffer holds -------------------------------------------------------

/// The values of the emulated states a command buffer was given.
#[derive(Default)]
struct CbState {
    cull: Option<vk::CullModeFlags>,
    front: Option<vk::FrontFace>,
    topology: Option<vk::PrimitiveTopology>,
    restart: Option<bool>,
    discard: Option<bool>,
    bias_enable: Option<bool>,
    depth_test: Option<bool>,
    depth_write: Option<bool>,
    depth_compare: Option<vk::CompareOp>,
    depth_bounds: Option<bool>,
    stencil_test: Option<bool>,
    /// Front and back: fail, pass, depth fail, compare.
    stencil_op: [Option<[i32; 4]>; 2],
    viewports: Option<Vec<vk::Viewport>>,
    scissors: Option<Vec<vk::Rect2D>>,
    strides: HashMap<u32, u64>,
    /// The deferred pipeline bound, if the one bound is.
    bound: Option<Arc<Deferred>>,
    /// The driver's pipeline bound at the last bind or draw.
    bound_real: Option<vk::Pipeline>,
    /// The viewports and scissors have to be given to the driver again.
    forward: bool,
    /// What the driver holds as scissors: the consumer's, or the empty ones of a discarding draw.
    scissor_sent: Sent,
}

#[derive(Clone, Copy, Default, PartialEq, Eq)]
enum Sent {
    #[default]
    Unknown,
    Real,
    Empty,
}

/// What a variant is made for: the values of the states a pipeline names, resolved. A state the
/// pipeline does not name is left at its default, so that pipelines share no more than they use.
#[derive(Clone, Debug, Default, PartialEq, Eq, Hash)]
struct Key {
    cull: u32,
    front: i32,
    topology: i32,
    restart: bool,
    discard: bool,
    bias: bool,
    depth_test: bool,
    depth_write: bool,
    depth_compare: i32,
    depth_bounds: bool,
    stencil_test: bool,
    stencil: [[i32; 4]; 2],
    viewports: u32,
    scissors: u32,
    strides: Vec<u32>,
    /// With restart emulated and the topology the driver's: the topology the draw has, which the
    /// variant's own (ignored, as the topology is dynamic) must not contradict where restart is on
    /// (VUID-VkPipelineInputAssemblyStateCreateInfo-topology-06252).
    restart_topology: Option<i32>,
}

/// A pipeline the adapter holds as a description.
struct Deferred {
    /// The create information, whose pointers lead into `_arena`.
    ci: vk::GraphicsPipelineCreateInfo<'static>,
    _arena: Arena,
    /// The consumer's whole dynamic state list.
    dynamic: Vec<vk::DynamicState>,
    dynamic_flags: vk::PipelineDynamicStateCreateFlags,
    /// The part of it the adapter takes over.
    emulated: Vec<vk::DynamicState>,
    /// Rasterizer discard is carried out by hiding the scissors (see the module docs), not baked.
    scissor_hide: bool,
    /// The shader modules it holds a count on.
    modules: Vec<vk::ShaderModule>,
    variants: Mutex<HashMap<Key, vk::Pipeline>>,
    /// One variant is made at a time per pipeline.
    build: Mutex<()>,
}

// SAFETY: the pointers of `ci` lead into `_arena`, which is never written after the copy; the
// handles are plain values.
unsafe impl Send for Deferred {}
// SAFETY: as above.
unsafe impl Sync for Deferred {}

impl Deferred {
    fn has(&self, state: vk::DynamicState) -> bool {
        self.emulated.contains(&state)
    }

    /// The values the pipeline names, from the command buffer, or the create information's.
    fn resolve(&self, s: &CbState) -> Result<(Key, bool), &'static str> {
        use vk::DynamicState as D;
        let ci = &self.ci;
        let mut k = Key::default();
        // SAFETY: the create information's pointers are null or lead into the arena.
        unsafe {
            let raster = ci.p_rasterization_state.as_ref();
            let mut discard = raster.is_some_and(|r| r.rasterizer_discard_enable != 0);
            if let Some(r) = raster {
                if self.has(D::CULL_MODE) {
                    k.cull = s.cull.unwrap_or(r.cull_mode).as_raw();
                }
                if self.has(D::FRONT_FACE) {
                    k.front = s.front.unwrap_or(r.front_face).as_raw();
                }
                if self.has(D::RASTERIZER_DISCARD_ENABLE) {
                    discard = s.discard.unwrap_or(discard);
                    // Baked into the variant, unless the scissors are hidden for it.
                    k.discard = discard && !self.scissor_hide;
                }
                if self.has(D::DEPTH_BIAS_ENABLE) {
                    k.bias = s.bias_enable.unwrap_or(r.depth_bias_enable != 0);
                }
            }
            if let Some(ia) = ci.p_input_assembly_state.as_ref() {
                if self.has(D::PRIMITIVE_TOPOLOGY) {
                    k.topology = s.topology.unwrap_or(ia.topology).as_raw();
                }
                if self.has(D::PRIMITIVE_RESTART_ENABLE) {
                    k.restart = s.restart.unwrap_or(ia.primitive_restart_enable != 0);
                    if k.restart && !self.has(D::PRIMITIVE_TOPOLOGY) {
                        k.restart_topology = s.topology.map(|t| t.as_raw());
                    }
                }
            }
            if let Some(ds) = ci.p_depth_stencil_state.as_ref() {
                if self.has(D::DEPTH_TEST_ENABLE) {
                    k.depth_test = s.depth_test.unwrap_or(ds.depth_test_enable != 0);
                }
                if self.has(D::DEPTH_WRITE_ENABLE) {
                    k.depth_write = s.depth_write.unwrap_or(ds.depth_write_enable != 0);
                }
                if self.has(D::DEPTH_COMPARE_OP) {
                    k.depth_compare = s.depth_compare.unwrap_or(ds.depth_compare_op).as_raw();
                }
                if self.has(D::DEPTH_BOUNDS_TEST_ENABLE) {
                    k.depth_bounds = s.depth_bounds.unwrap_or(ds.depth_bounds_test_enable != 0);
                }
                if self.has(D::STENCIL_TEST_ENABLE) {
                    k.stencil_test = s.stencil_test.unwrap_or(ds.stencil_test_enable != 0);
                }
                if self.has(D::STENCIL_OP) {
                    for (face, st) in [ds.front, ds.back].iter().enumerate() {
                        k.stencil[face] = s.stencil_op[face].unwrap_or([
                            st.fail_op.as_raw(),
                            st.pass_op.as_raw(),
                            st.depth_fail_op.as_raw(),
                            st.compare_op.as_raw(),
                        ]);
                    }
                }
            }
            if let Some(vi) = ci.p_vertex_input_state.as_ref() {
                if self.has(D::VERTEX_INPUT_BINDING_STRIDE) {
                    let bindings = std::slice::from_raw_parts(
                        vi.p_vertex_binding_descriptions,
                        if vi.p_vertex_binding_descriptions.is_null() { 0 } else { vi.vertex_binding_description_count as usize },
                    );
                    for b in bindings {
                        k.strides.push(s.strides.get(&b.binding).map_or(b.stride, |v| *v as u32));
                    }
                }
            }
            let counts = |dynamic: bool, given: Option<usize>, fixed: u32| -> Result<u32, &'static str> {
                if !dynamic {
                    return Ok(0);
                }
                match given {
                    Some(n) => Ok(n as u32),
                    None if discard && !self.scissor_hide => Ok(0),
                    None if fixed > 0 => Ok(fixed),
                    None => Err("a draw before the viewports or scissors were given with a count"),
                }
            };
            let (fv, fs) = ci
                .p_viewport_state
                .as_ref()
                .map_or((0, 0), |v| (v.viewport_count, v.scissor_count));
            k.viewports = counts(self.has(D::VIEWPORT_WITH_COUNT), s.viewports.as_ref().map(Vec::len), fv)?;
            k.scissors = counts(self.has(D::SCISSOR_WITH_COUNT), s.scissors.as_ref().map(Vec::len), fs)?;
            if self.has(D::VIEWPORT_WITH_COUNT) && self.has(D::SCISSOR_WITH_COUNT) && k.viewports != k.scissors && !(discard && !self.scissor_hide) {
                return Err("viewport and scissor counts differ");
            }
        }
        let hide = self.scissor_hide && self.has(D::RASTERIZER_DISCARD_ENABLE) && s.discard == Some(true);
        Ok((k, hide))
    }
}

struct ModuleRef {
    refs: usize,
    /// The consumer destroyed it while held: the callbacks it asked with.
    pending: Option<Option<vk::AllocationCallbacks<'static>>>,
}

/// The device's loaded commands, beyond those `DeviceInfo` carries.
struct Fns {
    destroy_pipeline: vk::PFN_vkDestroyPipeline,
    destroy_shader_module: vk::PFN_vkDestroyShaderModule,
    create_pipeline_cache: vk::PFN_vkCreatePipelineCache,
    destroy_pipeline_cache: vk::PFN_vkDestroyPipelineCache,
    cmd_bind_pipeline: vk::PFN_vkCmdBindPipeline,
    cmd_set_viewport: vk::PFN_vkCmdSetViewport,
    cmd_set_scissor: vk::PFN_vkCmdSetScissor,
    /// The driver's own, where it has the extension that makes the count dynamic.
    cmd_set_scissor_with_count: Option<vk::PFN_vkCmdSetScissorWithCount>,
    /// The driver's own, likewise (restart is only valid for some topologies).
    cmd_set_primitive_topology: Option<vk::PFN_vkCmdSetPrimitiveTopology>,
    cmd_bind_vertex_buffers: vk::PFN_vkCmdBindVertexBuffers,
    draw: Option<vk::PFN_vkCmdDraw>,
    draw_indexed: Option<vk::PFN_vkCmdDrawIndexed>,
    draw_indirect: Option<vk::PFN_vkCmdDrawIndirect>,
    draw_indexed_indirect: Option<vk::PFN_vkCmdDrawIndexedIndirect>,
    draw_indirect_count: Option<vk::PFN_vkCmdDrawIndirectCount>,
    draw_indexed_indirect_count: Option<vk::PFN_vkCmdDrawIndexedIndirectCount>,
    draw_indirect_byte_count: Option<vk::PFN_vkCmdDrawIndirectByteCountEXT>,
    draw_multi: Option<vk::PFN_vkCmdDrawMultiEXT>,
    draw_multi_indexed: Option<vk::PFN_vkCmdDrawMultiIndexedEXT>,
    draw_mesh_tasks: Option<vk::PFN_vkCmdDrawMeshTasksEXT>,
    draw_mesh_tasks_indirect: Option<vk::PFN_vkCmdDrawMeshTasksIndirectEXT>,
    draw_mesh_tasks_indirect_count: Option<vk::PFN_vkCmdDrawMeshTasksIndirectCountEXT>,
}

/// # Safety
/// `device` is live and `gdpa` is its driver's.
unsafe fn load<T: Copy>(gdpa: vk::PFN_vkGetDeviceProcAddr, device: vk::Device, names: &[&str]) -> Option<T> {
    for n in names {
        let c = CString::new(*n).unwrap();
        // SAFETY: the driver's own answer for a NUL-terminated name.
        if let Some(f) = unsafe { gdpa(device, c.as_ptr()) } {
            // SAFETY: the name's signature is `T`'s.
            return Some(unsafe { std::mem::transmute_copy::<unsafe extern "system" fn(), T>(&f) });
        }
    }
    None
}

/// The emulation's state for one device.
pub struct Eds {
    /// What is emulated.
    pub emu: Emu,
    fns: Fns,
    device: vk::Device,
    /// The adapter's own pipeline cache, which variants are made through.
    cache: vk::PipelineCache,
    pipelines: RwLock<HashMap<u64, Arc<Deferred>>>,
    modules: Mutex<HashMap<u64, ModuleRef>>,
    cbs: Mutex<HashMap<u64, Arc<Mutex<CbState>>>>,
    next: AtomicU64,
    deferred: AtomicU64,
    variants: AtomicU64,
    reused: AtomicU64,
}

impl Eds {
    /// The emulation for a device made under `plan`, or `None` where nothing is emulated.
    ///
    /// # Safety
    /// `device` is the live device `gdpa` belongs to.
    pub unsafe fn new(plan: &Plan, gdpa: vk::PFN_vkGetDeviceProcAddr, device: vk::Device) -> Option<Eds> {
        let emu = Emu::of(plan);
        if !emu.any() {
            return None;
        }
        // SAFETY: by the caller, for each load.
        unsafe {
            macro_rules! need {
                ($($n:literal),+) => {
                    load(gdpa, device, &[$($n),+])?
                };
            }
            let fns = Fns {
                destroy_pipeline: need!("vkDestroyPipeline"),
                destroy_shader_module: need!("vkDestroyShaderModule"),
                create_pipeline_cache: need!("vkCreatePipelineCache"),
                destroy_pipeline_cache: need!("vkDestroyPipelineCache"),
                cmd_bind_pipeline: need!("vkCmdBindPipeline"),
                cmd_set_viewport: need!("vkCmdSetViewport"),
                cmd_set_scissor: need!("vkCmdSetScissor"),
                cmd_set_primitive_topology: if emu.eds1 {
                    None
                } else {
                    load(gdpa, device, &["vkCmdSetPrimitiveTopology", "vkCmdSetPrimitiveTopologyEXT"])
                },
                cmd_set_scissor_with_count: if emu.eds1 {
                    None
                } else {
                    load(gdpa, device, &["vkCmdSetScissorWithCount", "vkCmdSetScissorWithCountEXT"])
                },
                cmd_bind_vertex_buffers: need!("vkCmdBindVertexBuffers"),
                draw: load(gdpa, device, &["vkCmdDraw"]),
                draw_indexed: load(gdpa, device, &["vkCmdDrawIndexed"]),
                draw_indirect: load(gdpa, device, &["vkCmdDrawIndirect"]),
                draw_indexed_indirect: load(gdpa, device, &["vkCmdDrawIndexedIndirect"]),
                draw_indirect_count: load(
                    gdpa,
                    device,
                    &["vkCmdDrawIndirectCount", "vkCmdDrawIndirectCountKHR", "vkCmdDrawIndirectCountAMD"],
                ),
                draw_indexed_indirect_count: load(
                    gdpa,
                    device,
                    &["vkCmdDrawIndexedIndirectCount", "vkCmdDrawIndexedIndirectCountKHR", "vkCmdDrawIndexedIndirectCountAMD"],
                ),
                draw_indirect_byte_count: load(gdpa, device, &["vkCmdDrawIndirectByteCountEXT"]),
                draw_multi: load(gdpa, device, &["vkCmdDrawMultiEXT"]),
                draw_multi_indexed: load(gdpa, device, &["vkCmdDrawMultiIndexedEXT"]),
                draw_mesh_tasks: load(gdpa, device, &["vkCmdDrawMeshTasksEXT"]),
                draw_mesh_tasks_indirect: load(gdpa, device, &["vkCmdDrawMeshTasksIndirectEXT"]),
                draw_mesh_tasks_indirect_count: load(gdpa, device, &["vkCmdDrawMeshTasksIndirectCountEXT"]),
            };
            let mut cache = vk::PipelineCache::null();
            let info = vk::PipelineCacheCreateInfo::default();
            if (fns.create_pipeline_cache)(device, &info, ptr::null(), &mut cache) != vk::Result::SUCCESS {
                return None;
            }
            Some(Eds {
                emu,
                fns,
                device,
                cache,
                pipelines: RwLock::default(),
                modules: Mutex::default(),
                cbs: Mutex::default(),
                next: AtomicU64::new(1),
                deferred: AtomicU64::new(0),
                variants: AtomicU64::new(0),
                reused: AtomicU64::new(0),
            })
        }
    }

    /// What the emulation has done so far.
    pub fn stats(&self) -> Stats {
        Stats {
            deferred: self.deferred.load(Ordering::Relaxed),
            variants: self.variants.load(Ordering::Relaxed),
            reused: self.reused.load(Ordering::Relaxed),
        }
    }

    /// A command buffer begins or is reset: it holds no state.
    pub fn reset_cb(&self, cb: vk::CommandBuffer) {
        self.cbs.lock().unwrap().remove(&cb.as_raw());
    }

    /// A command buffer is freed.
    pub fn forget_cb(&self, cb: u64) {
        self.cbs.lock().unwrap().remove(&cb);
    }

    fn cb(&self, cb: vk::CommandBuffer) -> Arc<Mutex<CbState>> {
        self.cbs.lock().unwrap().entry(cb.as_raw()).or_default().clone()
    }

    /// The device is going: nothing is in use.
    ///
    /// # Safety
    /// The consumer's work on the device is done.
    pub unsafe fn teardown(&self) {
        let pipelines: Vec<Arc<Deferred>> = self.pipelines.write().unwrap().drain().map(|(_, d)| d).collect();
        for d in pipelines {
            // SAFETY: by the caller.
            unsafe { self.release(&d) };
        }
        let left: Vec<(u64, ModuleRef)> = self.modules.lock().unwrap().drain().collect();
        for (module, r) in left {
            if let Some(alloc) = r.pending {
                // SAFETY: by the caller.
                unsafe {
                    (self.fns.destroy_shader_module)(
                        self.device,
                        vk::ShaderModule::from_raw(module),
                        alloc.as_ref().map_or(ptr::null(), ptr::from_ref),
                    )
                };
            }
        }
        // SAFETY: by the caller.
        unsafe { (self.fns.destroy_pipeline_cache)(self.device, self.cache, ptr::null()) };
    }

    /// A deferred pipeline goes: its variants and its counts on modules.
    unsafe fn release(&self, d: &Deferred) {
        for (_, p) in d.variants.lock().unwrap().drain() {
            // SAFETY: by the caller, no pending work uses the variant.
            unsafe { (self.fns.destroy_pipeline)(self.device, p, ptr::null()) };
        }
        for &m in &d.modules {
            // SAFETY: by the caller.
            unsafe { self.release_module(m) };
        }
    }

    fn retain_module(&self, m: vk::ShaderModule) {
        self.modules
            .lock()
            .unwrap()
            .entry(m.as_raw())
            .or_insert(ModuleRef { refs: 0, pending: None })
            .refs += 1;
    }

    unsafe fn release_module(&self, m: vk::ShaderModule) {
        let gone = {
            let mut map = self.modules.lock().unwrap();
            let Some(r) = map.get_mut(&m.as_raw()) else { return };
            r.refs -= 1;
            if r.refs > 0 {
                return;
            }
            map.remove(&m.as_raw())
        };
        if let Some(ModuleRef { pending: Some(alloc), .. }) = gone {
            // SAFETY: the consumer asked for this destruction, and nothing holds the module now.
            unsafe {
                (self.fns.destroy_shader_module)(self.device, m, alloc.as_ref().map_or(ptr::null(), ptr::from_ref))
            };
        }
    }

    /// Whether a create information needs the deferral: it names an emulated state.
    unsafe fn needs_deferral(&self, i: &vk::GraphicsPipelineCreateInfo<'_>) -> bool {
        // SAFETY: by the contract of the command.
        unsafe { i.p_dynamic_state.as_ref() }.is_some_and(|d| {
            // SAFETY: as above.
            unsafe { crate::sync::slice(d.p_dynamic_states, d.dynamic_state_count) }
                .iter()
                .any(|&s| self.emu.covers(s))
        })
    }

    /// Whether an information's base pipeline is one of the adapter's.
    fn base_is_deferred(&self, i: &vk::GraphicsPipelineCreateInfo<'_>) -> bool {
        i.base_pipeline_handle != vk::Pipeline::null()
            && self.pipelines.read().unwrap().contains_key(&i.base_pipeline_handle.as_raw())
    }

    unsafe fn defer(&self, i: &vk::GraphicsPipelineCreateInfo<'_>) -> Result<vk::Pipeline, vk::Result> {
        let refuse = |why: &str| {
            eprintln!("metal2vulkan-adapter: vkCreateGraphicsPipelines refused: {why}");
            vk::Result::ERROR_FEATURE_NOT_PRESENT
        };
        if i.flags.contains(vk::PipelineCreateFlags::LIBRARY_KHR) {
            return Err(refuse("pipeline libraries cannot be deferred"));
        }
        // SAFETY: by the contract of the command.
        let (dynamic, dynamic_flags) = unsafe {
            let d = &*i.p_dynamic_state;
            (crate::sync::slice(d.p_dynamic_states, d.dynamic_state_count).to_vec(), d.flags)
        };
        let mut arena = Arena::default();
        // SAFETY: by the contract of the command.
        let mut ci = unsafe { deep_copy(&mut arena, i, &dynamic) }.map_err(|why| refuse(&why))?;
        ci.flags &= !(vk::PipelineCreateFlags::DERIVATIVE
            | vk::PipelineCreateFlags::FAIL_ON_PIPELINE_COMPILE_REQUIRED
            | vk::PipelineCreateFlags::EARLY_RETURN_ON_FAILURE);
        ci.base_pipeline_handle = vk::Pipeline::null();
        ci.base_pipeline_index = -1;
        // SAFETY: the copy's stages are ours.
        let modules: Vec<vk::ShaderModule> = unsafe { crate::sync::slice(ci.p_stages, ci.stage_count) }
            .iter()
            .map(|s| s.module)
            .filter(|m| *m != vk::ShaderModule::null())
            .collect();
        for &m in &modules {
            self.retain_module(m);
        }
        let raw = TAG | self.next.fetch_add(1, Ordering::Relaxed);
        let emulated = dynamic.iter().copied().filter(|&s| self.emu.covers(s)).collect();
        let scissor_hide = self.emu.eds2
            && dynamic.contains(&vk::DynamicState::SCISSOR_WITH_COUNT)
            && (self.emu.eds1 || self.fns.cmd_set_scissor_with_count.is_some());
        let d = Arc::new(Deferred {
            ci,
            _arena: arena,
            dynamic,
            dynamic_flags,
            emulated,
            scissor_hide,
            modules,
            variants: Mutex::default(),
            build: Mutex::default(),
        });
        self.pipelines.write().unwrap().insert(raw, d);
        self.deferred.fetch_add(1, Ordering::Relaxed);
        Ok(vk::Pipeline::from_raw(raw))
    }

    /// The driver's pipeline of `d` for `key`, made if it is not.
    unsafe fn variant(&self, dev: &Arc<DeviceInfo>, d: &Deferred, key: &Key) -> Result<vk::Pipeline, vk::Result> {
        if let Some(p) = d.variants.lock().unwrap().get(key) {
            self.reused.fetch_add(1, Ordering::Relaxed);
            return Ok(*p);
        }
        let _one = d.build.lock().unwrap();
        // Another thread may have made it while this one waited.
        if let Some(p) = d.variants.lock().unwrap().get(key) {
            self.reused.fetch_add(1, Ordering::Relaxed);
            return Ok(*p);
        }
        use vk::DynamicState as D;
        let mut ci = d.ci;
        // SAFETY: the copy's pointers lead into the arena; the structures copied here live to the
        // end of the function, as does everything the driver reads.
        let made = unsafe {
            let mut raster = ci.p_rasterization_state.as_ref().copied();
            if let Some(r) = raster.as_mut() {
                if d.has(D::CULL_MODE) {
                    r.cull_mode = vk::CullModeFlags::from_raw(key.cull);
                }
                if d.has(D::FRONT_FACE) {
                    r.front_face = vk::FrontFace::from_raw(key.front);
                }
                if d.has(D::RASTERIZER_DISCARD_ENABLE) {
                    r.rasterizer_discard_enable = key.discard.into();
                }
                if d.has(D::DEPTH_BIAS_ENABLE) {
                    r.depth_bias_enable = key.bias.into();
                }
                ci.p_rasterization_state = r;
            }
            let mut assembly = ci.p_input_assembly_state.as_ref().copied();
            if let Some(a) = assembly.as_mut() {
                if d.has(D::PRIMITIVE_TOPOLOGY) {
                    a.topology = vk::PrimitiveTopology::from_raw(key.topology);
                }
                if d.has(D::PRIMITIVE_RESTART_ENABLE) {
                    a.primitive_restart_enable = key.restart.into();
                    if let Some(t) = key.restart_topology {
                        a.topology = vk::PrimitiveTopology::from_raw(t);
                    }
                }
                ci.p_input_assembly_state = a;
            }
            let mut depth = ci.p_depth_stencil_state.as_ref().copied();
            if let Some(s) = depth.as_mut() {
                if d.has(D::DEPTH_TEST_ENABLE) {
                    s.depth_test_enable = key.depth_test.into();
                }
                if d.has(D::DEPTH_WRITE_ENABLE) {
                    s.depth_write_enable = key.depth_write.into();
                }
                if d.has(D::DEPTH_COMPARE_OP) {
                    s.depth_compare_op = vk::CompareOp::from_raw(key.depth_compare);
                }
                if d.has(D::DEPTH_BOUNDS_TEST_ENABLE) {
                    s.depth_bounds_test_enable = key.depth_bounds.into();
                }
                if d.has(D::STENCIL_TEST_ENABLE) {
                    s.stencil_test_enable = key.stencil_test.into();
                }
                if d.has(D::STENCIL_OP) {
                    for (face, st) in [&mut s.front, &mut s.back].into_iter().enumerate() {
                        let [fail, pass, depth_fail, compare] = key.stencil[face];
                        st.fail_op = vk::StencilOp::from_raw(fail);
                        st.pass_op = vk::StencilOp::from_raw(pass);
                        st.depth_fail_op = vk::StencilOp::from_raw(depth_fail);
                        st.compare_op = vk::CompareOp::from_raw(compare);
                    }
                }
                ci.p_depth_stencil_state = s;
            }
            let mut input = ci.p_vertex_input_state.as_ref().copied();
            let mut bindings: Vec<vk::VertexInputBindingDescription>;
            if let Some(v) = input.as_mut() {
                if d.has(D::VERTEX_INPUT_BINDING_STRIDE) {
                    bindings = crate::sync::slice(v.p_vertex_binding_descriptions, v.vertex_binding_description_count).to_vec();
                    for (b, stride) in bindings.iter_mut().zip(&key.strides) {
                        b.stride = *stride;
                    }
                    v.p_vertex_binding_descriptions = bindings.as_ptr();
                }
                ci.p_vertex_input_state = v;
            }
            let mut viewport = ci.p_viewport_state.as_ref().copied();
            if let Some(v) = viewport.as_mut() {
                if d.has(D::VIEWPORT_WITH_COUNT) {
                    v.viewport_count = key.viewports;
                }
                if d.has(D::SCISSOR_WITH_COUNT) {
                    v.scissor_count = key.scissors;
                }
                ci.p_viewport_state = v;
            }
            // A pipeline that discards at rasterization has no fragment shader state, and so no
            // fragment stage (VUID-VkGraphicsPipelineCreateInfo-pStages-06894).
            let mut kept: Vec<vk::PipelineShaderStageCreateInfo<'static>> = Vec::new();
            if key.discard && d.has(D::RASTERIZER_DISCARD_ENABLE) {
                kept.extend(
                    crate::sync::slice(ci.p_stages, ci.stage_count)
                        .iter()
                        .filter(|s| s.stage != vk::ShaderStageFlags::FRAGMENT)
                        .copied(),
                );
                ci.stage_count = kept.len() as u32;
                ci.p_stages = kept.as_ptr();
            }
            let states: Vec<D> = d
                .dynamic
                .iter()
                .filter_map(|&s| match s {
                    D::VIEWPORT_WITH_COUNT if d.has(s) => Some(D::VIEWPORT),
                    D::SCISSOR_WITH_COUNT if d.has(s) => Some(D::SCISSOR),
                    s if d.has(s) => None,
                    s => Some(s),
                })
                .collect();
            let mut dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&states);
            dynamic.flags = d.dynamic_flags;
            ci.p_dynamic_state = &dynamic;
            let mut out = vk::Pipeline::null();
            let r = make_directly(dev, self.cache, 1, &ci, ptr::null(), &mut out);
            if r == vk::Result::SUCCESS { Ok(out) } else { Err(r) }
        };
        let p = made?;
        d.variants.lock().unwrap().insert(key.clone(), p);
        self.variants.fetch_add(1, Ordering::Relaxed);
        Ok(p)
    }

    /// Everything a draw needs before it is recorded: its variant bound and its viewports and
    /// scissors given. `false` when the draw cannot be made (the command buffer is poisoned).
    unsafe fn before_draw(&self, dev: &Arc<DeviceInfo>, cb: vk::CommandBuffer) -> bool {
        let state = self.cb(cb);
        let mut s = state.lock().unwrap();
        let Some(d) = s.bound.clone() else { return true };
        let (key, hide) = match d.resolve(&s) {
            Ok(k) => k,
            Err(why) => {
                dev.poison(cb, why);
                return false;
            }
        };
        // SAFETY: by the contract of the draw commands.
        let p = match unsafe { self.variant(dev, &d, &key) } {
            Ok(p) => p,
            Err(_) => {
                dev.poison(cb, "the driver refused a pipeline made for a draw (extended dynamic state emulation)");
                return false;
            }
        };
        // SAFETY: the command buffer is recording; the pipeline is the device's.
        unsafe {
            if s.bound_real != Some(p) {
                (self.fns.cmd_bind_pipeline)(cb, vk::PipelineBindPoint::GRAPHICS, p);
                s.bound_real = Some(p);
                s.forward = true;
            }
            use vk::DynamicState as D;
            if s.forward {
                if d.has(D::VIEWPORT_WITH_COUNT) {
                    if let Some(v) = s.viewports.as_ref().filter(|v| !v.is_empty()) {
                        (self.fns.cmd_set_viewport)(cb, 0, v.len() as u32, v.as_ptr());
                    }
                }
                s.scissor_sent = Sent::Unknown;
                s.forward = false;
            }
            // The scissors the driver holds are the consumer's, or empty for a discarding draw.
            let want = if hide { Sent::Empty } else { Sent::Real };
            if d.dynamic.contains(&D::SCISSOR_WITH_COUNT) && s.scissor_sent != want {
                let rects: Option<Vec<vk::Rect2D>> = match want {
                    Sent::Empty => s
                        .scissors
                        .as_ref()
                        .filter(|v| !v.is_empty())
                        .map(|v| vec![vk::Rect2D::default(); v.len()]),
                    _ => s.scissors.clone().filter(|v| !v.is_empty()),
                };
                if let Some(v) = rects {
                    if d.has(D::SCISSOR_WITH_COUNT) {
                        (self.fns.cmd_set_scissor)(cb, 0, v.len() as u32, v.as_ptr());
                    } else if let Some(f) = self.fns.cmd_set_scissor_with_count {
                        f(cb, v.len() as u32, v.as_ptr());
                    }
                }
                s.scissor_sent = want;
            }
        }
        true
    }
}

// ---- the commands -----------------------------------------------------------------------------

macro_rules! address {
    ($f:expr) => {
        Some(
            // SAFETY: a function pointer is as wide as the generic one; the caller casts it back
            // to its own signature.
            unsafe { std::mem::transmute::<*const (), unsafe extern "system" fn()>($f as *const ()) },
        )
    };
}

/// The adapter's answer to a command, where the device emulates extended dynamic state.
pub fn shim(dev: &DeviceInfo, name: &str) -> vk::PFN_vkVoidFunction {
    let e = dev.eds.as_ref()?;
    let (g1, g2) = (e.emu.eds1, e.emu.eds2);
    match name {
        "vkCreateGraphicsPipelines" => address!(create_graphics_pipelines as unsafe extern "system" fn(_, _, _, _, _, _) -> _),
        "vkDestroyPipeline" => address!(destroy_pipeline as unsafe extern "system" fn(_, _, _)),
        "vkDestroyShaderModule" => address!(destroy_shader_module as unsafe extern "system" fn(_, _, _)),
        "vkCmdBindPipeline" => address!(cmd_bind_pipeline as unsafe extern "system" fn(_, _, _)),
        "vkCmdSetCullMode" | "vkCmdSetCullModeEXT" if g1 => address!(set_cull_mode as unsafe extern "system" fn(_, _)),
        "vkCmdSetFrontFace" | "vkCmdSetFrontFaceEXT" if g1 => address!(set_front_face as unsafe extern "system" fn(_, _)),
        "vkCmdSetPrimitiveTopology" | "vkCmdSetPrimitiveTopologyEXT" if g1 => {
            address!(set_topology as unsafe extern "system" fn(_, _))
        }
        "vkCmdSetViewportWithCount" | "vkCmdSetViewportWithCountEXT" if g1 => {
            address!(set_viewports as unsafe extern "system" fn(_, _, _))
        }
        "vkCmdSetScissorWithCount" | "vkCmdSetScissorWithCountEXT" if g1 => {
            address!(set_scissors as unsafe extern "system" fn(_, _, _))
        }
        "vkCmdSetPrimitiveTopology" | "vkCmdSetPrimitiveTopologyEXT" if g2 && e.fns.cmd_set_primitive_topology.is_some() => {
            address!(set_topology_through as unsafe extern "system" fn(_, _))
        }
        "vkCmdSetScissorWithCount" | "vkCmdSetScissorWithCountEXT" if g2 && e.fns.cmd_set_scissor_with_count.is_some() => {
            address!(set_scissors_through as unsafe extern "system" fn(_, _, _))
        }
        "vkCmdBindVertexBuffers2" | "vkCmdBindVertexBuffers2EXT" if g1 => {
            address!(bind_vertex_buffers2 as unsafe extern "system" fn(_, _, _, _, _, _, _))
        }
        "vkCmdSetDepthTestEnable" | "vkCmdSetDepthTestEnableEXT" if g1 => {
            address!(set_depth_test as unsafe extern "system" fn(_, _))
        }
        "vkCmdSetDepthWriteEnable" | "vkCmdSetDepthWriteEnableEXT" if g1 => {
            address!(set_depth_write as unsafe extern "system" fn(_, _))
        }
        "vkCmdSetDepthCompareOp" | "vkCmdSetDepthCompareOpEXT" if g1 => {
            address!(set_depth_compare as unsafe extern "system" fn(_, _))
        }
        "vkCmdSetDepthBoundsTestEnable" | "vkCmdSetDepthBoundsTestEnableEXT" if g1 => {
            address!(set_depth_bounds as unsafe extern "system" fn(_, _))
        }
        "vkCmdSetStencilTestEnable" | "vkCmdSetStencilTestEnableEXT" if g1 => {
            address!(set_stencil_test as unsafe extern "system" fn(_, _))
        }
        "vkCmdSetStencilOp" | "vkCmdSetStencilOpEXT" if g1 => {
            address!(set_stencil_op as unsafe extern "system" fn(_, _, _, _, _, _))
        }
        "vkCmdSetRasterizerDiscardEnable" | "vkCmdSetRasterizerDiscardEnableEXT" if g2 => {
            address!(set_discard as unsafe extern "system" fn(_, _))
        }
        "vkCmdSetDepthBiasEnable" | "vkCmdSetDepthBiasEnableEXT" if g2 => {
            address!(set_bias_enable as unsafe extern "system" fn(_, _))
        }
        "vkCmdSetPrimitiveRestartEnable" | "vkCmdSetPrimitiveRestartEnableEXT" if g2 => {
            address!(set_restart as unsafe extern "system" fn(_, _))
        }
        // A draw the driver has no command for is not offered.
        "vkCmdDraw" if e.fns.draw.is_some() => address!(draw as unsafe extern "system" fn(_, _, _, _, _)),
        "vkCmdDrawIndexed" if e.fns.draw_indexed.is_some() => {
            address!(draw_indexed as unsafe extern "system" fn(_, _, _, _, _, _))
        }
        "vkCmdDrawIndirect" if e.fns.draw_indirect.is_some() => {
            address!(draw_indirect as unsafe extern "system" fn(_, _, _, _, _))
        }
        "vkCmdDrawIndexedIndirect" if e.fns.draw_indexed_indirect.is_some() => {
            address!(draw_indexed_indirect as unsafe extern "system" fn(_, _, _, _, _))
        }
        "vkCmdDrawIndirectCount" | "vkCmdDrawIndirectCountKHR" | "vkCmdDrawIndirectCountAMD"
            if e.fns.draw_indirect_count.is_some() =>
        {
            address!(draw_indirect_count as unsafe extern "system" fn(_, _, _, _, _, _, _))
        }
        "vkCmdDrawIndexedIndirectCount" | "vkCmdDrawIndexedIndirectCountKHR" | "vkCmdDrawIndexedIndirectCountAMD"
            if e.fns.draw_indexed_indirect_count.is_some() =>
        {
            address!(draw_indexed_indirect_count as unsafe extern "system" fn(_, _, _, _, _, _, _))
        }
        "vkCmdDrawIndirectByteCountEXT" if e.fns.draw_indirect_byte_count.is_some() => {
            address!(draw_indirect_byte_count as unsafe extern "system" fn(_, _, _, _, _, _, _))
        }
        "vkCmdDrawMultiEXT" if e.fns.draw_multi.is_some() => {
            address!(draw_multi as unsafe extern "system" fn(_, _, _, _, _, _))
        }
        "vkCmdDrawMultiIndexedEXT" if e.fns.draw_multi_indexed.is_some() => {
            address!(draw_multi_indexed as unsafe extern "system" fn(_, _, _, _, _, _, _))
        }
        "vkCmdDrawMeshTasksEXT" if e.fns.draw_mesh_tasks.is_some() => {
            address!(draw_mesh_tasks as unsafe extern "system" fn(_, _, _, _))
        }
        "vkCmdDrawMeshTasksIndirectEXT" if e.fns.draw_mesh_tasks_indirect.is_some() => {
            address!(draw_mesh_tasks_indirect as unsafe extern "system" fn(_, _, _, _, _))
        }
        "vkCmdDrawMeshTasksIndirectCountEXT" if e.fns.draw_mesh_tasks_indirect_count.is_some() => {
            address!(draw_mesh_tasks_indirect_count as unsafe extern "system" fn(_, _, _, _, _, _, _))
        }
        _ => None,
    }
}

/// The driver's own pipeline creation, through the dynamic rendering conversion where the adapter
/// builds that.
///
/// # Safety
/// The arguments of the command.
unsafe fn make_directly(
    dev: &Arc<DeviceInfo>,
    cache: vk::PipelineCache,
    count: u32,
    infos: *const vk::GraphicsPipelineCreateInfo<'_>,
    alloc: *const vk::AllocationCallbacks<'_>,
    out: *mut vk::Pipeline,
) -> vk::Result {
    if dev.plan.dynamic_rendering == Route::Emulated {
        // SAFETY: by the caller.
        unsafe { render::create_pipelines(dev, cache, count, infos, alloc, out) }
    } else {
        // SAFETY: by the caller.
        unsafe { (dev.fns.create_graphics_pipelines.unwrap())(dev.handle, cache, count, infos, alloc, out) }
    }
}

/// Make the pipelines of a batch: those that name an emulated state are deferred, the rest go to
/// the driver one by one (as a batch of one, which the specification's batch semantics allow:
/// each pipeline is made on its own).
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
    let direct = |cache, n, infos, out| {
        // SAFETY: by the caller.
        unsafe { make_directly(dev, cache, n, infos, alloc, out) }
    };
    let Some(e) = dev.eds.as_ref() else { return direct(cache, count, infos, out) };
    // SAFETY: by the contract of the command.
    let list = unsafe { crate::sync::slice(infos, count) };
    // SAFETY: as above.
    if !list.iter().any(|i| unsafe { e.needs_deferral(i) } || e.base_is_deferred(i)) {
        return direct(cache, count, infos, out);
    }
    let mut result = vk::Result::SUCCESS;
    for (k, info) in list.iter().enumerate() {
        // SAFETY: `out` holds `count` handles.
        let slot = unsafe { out.add(k) };
        // SAFETY: by the contract of the command.
        let made = if unsafe { e.needs_deferral(info) } {
            // SAFETY: as above.
            unsafe { e.defer(info) }
        } else {
            // A derivative's base may be a deferred pipeline, or an index into the batch: both
            // are hints, and neither survives making the pipelines singly.
            let mut one = *info;
            if one.flags.contains(vk::PipelineCreateFlags::DERIVATIVE) {
                one.flags &= !vk::PipelineCreateFlags::DERIVATIVE;
                one.base_pipeline_handle = vk::Pipeline::null();
                one.base_pipeline_index = -1;
            }
            let mut p = vk::Pipeline::null();
            match direct(cache, 1, &one, &mut p) {
                vk::Result::SUCCESS => Ok(p),
                r => Err(r),
            }
        };
        match made {
            // SAFETY: as above.
            Ok(p) => unsafe { *slot = p },
            Err(r) => {
                // SAFETY: as above.
                unsafe { *slot = vk::Pipeline::null() };
                if result == vk::Result::SUCCESS {
                    result = r;
                }
            }
        }
    }
    result
}

unsafe extern "system" fn create_graphics_pipelines(
    device: vk::Device,
    cache: vk::PipelineCache,
    count: u32,
    infos: *const vk::GraphicsPipelineCreateInfo<'_>,
    alloc: *const vk::AllocationCallbacks<'_>,
    out: *mut vk::Pipeline,
) -> vk::Result {
    let Some(dev) = device_of(device) else { return vk::Result::ERROR_INITIALIZATION_FAILED };
    // SAFETY: by the contract of the command.
    unsafe { create_pipelines(&dev, cache, count, infos, alloc, out) }
}

unsafe extern "system" fn destroy_pipeline(device: vk::Device, pipeline: vk::Pipeline, alloc: *const vk::AllocationCallbacks<'_>) {
    let Some(dev) = device_of(device) else { return };
    let Some(e) = dev.eds.as_ref() else { return };
    let mine = e.pipelines.write().unwrap().remove(&pipeline.as_raw());
    match mine {
        // SAFETY: the consumer destroys a pipeline only when no pending work uses it.
        Some(d) => unsafe { e.release(&d) },
        // SAFETY: the driver's own command.
        None => unsafe { (e.fns.destroy_pipeline)(device, pipeline, alloc) },
    }
}

unsafe extern "system" fn destroy_shader_module(
    device: vk::Device,
    module: vk::ShaderModule,
    alloc: *const vk::AllocationCallbacks<'_>,
) {
    let Some(dev) = device_of(device) else { return };
    let Some(e) = dev.eds.as_ref() else { return };
    {
        let mut map = e.modules.lock().unwrap();
        if let Some(r) = map.get_mut(&module.as_raw()) {
            // A deferred pipeline needs it at its draws: the destruction waits for the last one.
            // SAFETY: the callbacks are the consumer's, valid for this call; the copy is kept.
            r.pending = Some(unsafe { alloc.as_ref() }.map(|a| {
                // SAFETY: the structure's lifetime is a marker.
                unsafe { std::mem::transmute::<vk::AllocationCallbacks<'_>, vk::AllocationCallbacks<'static>>(*a) }
            }));
            return;
        }
    }
    // SAFETY: the driver's own command.
    unsafe { (e.fns.destroy_shader_module)(device, module, alloc) };
}

unsafe extern "system" fn cmd_bind_pipeline(cb: vk::CommandBuffer, point: vk::PipelineBindPoint, pipeline: vk::Pipeline) {
    let Some(dev) = device_of_cb(cb) else { return };
    let Some(e) = dev.eds.as_ref() else { return };
    if point == vk::PipelineBindPoint::GRAPHICS {
        let mine = e.pipelines.read().unwrap().get(&pipeline.as_raw()).cloned();
        let state = e.cb(cb);
        let mut s = state.lock().unwrap();
        s.forward = true;
        match mine {
            Some(d) => {
                s.bound = Some(d);
                // The driver's binding is rebound at the next draw.
                s.bound_real = None;
                return;
            }
            None => {
                s.bound = None;
                s.bound_real = Some(pipeline);
            }
        }
    }
    // SAFETY: the driver's own command.
    unsafe { (e.fns.cmd_bind_pipeline)(cb, point, pipeline) };
}

/// Record a value in a command buffer's state.
fn with(cb: vk::CommandBuffer, f: impl FnOnce(&mut CbState)) {
    let Some(dev) = device_of_cb(cb) else { return };
    let Some(e) = dev.eds.as_ref() else { return };
    let state = e.cb(cb);
    f(&mut state.lock().unwrap());
}

unsafe extern "system" fn set_cull_mode(cb: vk::CommandBuffer, v: vk::CullModeFlags) {
    with(cb, |s| s.cull = Some(v));
}
unsafe extern "system" fn set_front_face(cb: vk::CommandBuffer, v: vk::FrontFace) {
    with(cb, |s| s.front = Some(v));
}
unsafe extern "system" fn set_topology(cb: vk::CommandBuffer, v: vk::PrimitiveTopology) {
    with(cb, |s| s.topology = Some(v));
}
unsafe extern "system" fn set_depth_test(cb: vk::CommandBuffer, v: vk::Bool32) {
    with(cb, |s| s.depth_test = Some(v != 0));
}
unsafe extern "system" fn set_depth_write(cb: vk::CommandBuffer, v: vk::Bool32) {
    with(cb, |s| s.depth_write = Some(v != 0));
}
unsafe extern "system" fn set_depth_compare(cb: vk::CommandBuffer, v: vk::CompareOp) {
    with(cb, |s| s.depth_compare = Some(v));
}
unsafe extern "system" fn set_depth_bounds(cb: vk::CommandBuffer, v: vk::Bool32) {
    with(cb, |s| s.depth_bounds = Some(v != 0));
}
unsafe extern "system" fn set_stencil_test(cb: vk::CommandBuffer, v: vk::Bool32) {
    with(cb, |s| s.stencil_test = Some(v != 0));
}
unsafe extern "system" fn set_discard(cb: vk::CommandBuffer, v: vk::Bool32) {
    with(cb, |s| s.discard = Some(v != 0));
}
unsafe extern "system" fn set_bias_enable(cb: vk::CommandBuffer, v: vk::Bool32) {
    with(cb, |s| s.bias_enable = Some(v != 0));
}
unsafe extern "system" fn set_restart(cb: vk::CommandBuffer, v: vk::Bool32) {
    with(cb, |s| s.restart = Some(v != 0));
}
unsafe extern "system" fn set_stencil_op(
    cb: vk::CommandBuffer,
    face: vk::StencilFaceFlags,
    fail: vk::StencilOp,
    pass: vk::StencilOp,
    depth_fail: vk::StencilOp,
    compare: vk::CompareOp,
) {
    let v = Some([fail.as_raw(), pass.as_raw(), depth_fail.as_raw(), compare.as_raw()]);
    with(cb, |s| {
        if face.contains(vk::StencilFaceFlags::FRONT) {
            s.stencil_op[0] = v;
        }
        if face.contains(vk::StencilFaceFlags::BACK) {
            s.stencil_op[1] = v;
        }
    });
}
unsafe extern "system" fn set_viewports(cb: vk::CommandBuffer, count: u32, p: *const vk::Viewport) {
    // SAFETY: by the contract of the command.
    let v = unsafe { crate::sync::slice(p, count) }.to_vec();
    with(cb, |s| {
        s.viewports = Some(v);
        s.forward = true;
    });
}
unsafe extern "system" fn set_scissors(cb: vk::CommandBuffer, count: u32, p: *const vk::Rect2D) {
    // SAFETY: by the contract of the command.
    let v = unsafe { crate::sync::slice(p, count) }.to_vec();
    with(cb, |s| {
        s.scissors = Some(v);
        s.forward = true;
    });
}

/// The driver's own primitive topology, which restart's variants have to know.
unsafe extern "system" fn set_topology_through(cb: vk::CommandBuffer, v: vk::PrimitiveTopology) {
    let Some(dev) = device_of_cb(cb) else { return };
    let Some(e) = dev.eds.as_ref() else { return };
    with(cb, |s| s.topology = Some(v));
    if let Some(f) = e.fns.cmd_set_primitive_topology {
        // SAFETY: the driver's own command.
        unsafe { f(cb, v) };
    }
}

/// The driver's own scissors with count, which the adapter has to know of to hide them for a
/// discarding draw.
unsafe extern "system" fn set_scissors_through(cb: vk::CommandBuffer, count: u32, p: *const vk::Rect2D) {
    let Some(dev) = device_of_cb(cb) else { return };
    let Some(e) = dev.eds.as_ref() else { return };
    // SAFETY: by the contract of the command.
    let v = unsafe { crate::sync::slice(p, count) }.to_vec();
    {
        let state = e.cb(cb);
        let mut s = state.lock().unwrap();
        s.scissors = Some(v);
        s.scissor_sent = Sent::Real;
    }
    if let Some(f) = e.fns.cmd_set_scissor_with_count {
        // SAFETY: the driver's own command.
        unsafe { f(cb, count, p) };
    }
}

unsafe extern "system" fn bind_vertex_buffers2(
    cb: vk::CommandBuffer,
    first: u32,
    count: u32,
    buffers: *const vk::Buffer,
    offsets: *const vk::DeviceSize,
    _sizes: *const vk::DeviceSize,
    strides: *const vk::DeviceSize,
) {
    let Some(dev) = device_of_cb(cb) else { return };
    let Some(e) = dev.eds.as_ref() else { return };
    {
        let state = e.cb(cb);
        let mut s = state.lock().unwrap();
        for k in 0..count {
            if strides.is_null() {
                s.strides.remove(&(first + k));
            } else {
                // SAFETY: `strides` holds `count` values, by the contract of the command.
                s.strides.insert(first + k, unsafe { *strides.add(k as usize) });
            }
        }
    }
    // SAFETY: the driver's own command.
    unsafe { (e.fns.cmd_bind_vertex_buffers)(cb, first, count, buffers, offsets) };
}

/// A draw command: the variant is bound first.
macro_rules! draws {
    ($($name:ident, $field:ident : ( $($arg:ident : $ty:ty),* );)*) => {$(
        unsafe extern "system" fn $name(cb: vk::CommandBuffer, $($arg: $ty),*) {
            let Some(dev) = device_of_cb(cb) else { return };
            let Some(e) = dev.eds.as_ref() else { return };
            let Some(real) = e.fns.$field else { return };
            // SAFETY: by the contract of the command.
            unsafe {
                if e.before_draw(&dev, cb) {
                    real(cb, $($arg),*);
                }
            }
        }
    )*};
}

draws! {
    draw, draw: (vertex_count: u32, instance_count: u32, first_vertex: u32, first_instance: u32);
    draw_indexed, draw_indexed: (index_count: u32, instance_count: u32, first_index: u32, vertex_offset: i32, first_instance: u32);
    draw_indirect, draw_indirect: (buffer: vk::Buffer, offset: vk::DeviceSize, draw_count: u32, stride: u32);
    draw_indexed_indirect, draw_indexed_indirect: (buffer: vk::Buffer, offset: vk::DeviceSize, draw_count: u32, stride: u32);
    draw_indirect_count, draw_indirect_count: (buffer: vk::Buffer, offset: vk::DeviceSize, count_buffer: vk::Buffer, count_offset: vk::DeviceSize, max_draw_count: u32, stride: u32);
    draw_indexed_indirect_count, draw_indexed_indirect_count: (buffer: vk::Buffer, offset: vk::DeviceSize, count_buffer: vk::Buffer, count_offset: vk::DeviceSize, max_draw_count: u32, stride: u32);
    draw_indirect_byte_count, draw_indirect_byte_count: (instance_count: u32, first_instance: u32, counter: vk::Buffer, counter_offset: vk::DeviceSize, counter_offset_bytes: u32, vertex_stride: u32);
    draw_multi, draw_multi: (draw_count: u32, vertices: *const vk::MultiDrawInfoEXT, instance_count: u32, first_instance: u32, stride: u32);
    draw_multi_indexed, draw_multi_indexed: (draw_count: u32, indices: *const vk::MultiDrawIndexedInfoEXT, instance_count: u32, first_instance: u32, stride: u32, vertex_offset: *const i32);
    draw_mesh_tasks, draw_mesh_tasks: (x: u32, y: u32, z: u32);
    draw_mesh_tasks_indirect, draw_mesh_tasks_indirect: (buffer: vk::Buffer, offset: vk::DeviceSize, draw_count: u32, stride: u32);
    draw_mesh_tasks_indirect_count, draw_mesh_tasks_indirect_count: (buffer: vk::Buffer, offset: vk::DeviceSize, count_buffer: vk::Buffer, count_offset: vk::DeviceSize, max_draw_count: u32, stride: u32);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_groups_cover_their_states() {
        let one = Emu { eds1: true, eds2: false };
        let two = Emu { eds1: false, eds2: true };
        assert!(one.covers(vk::DynamicState::CULL_MODE));
        assert!(one.covers(vk::DynamicState::VIEWPORT_WITH_COUNT));
        assert!(!one.covers(vk::DynamicState::DEPTH_BIAS_ENABLE));
        assert!(two.covers(vk::DynamicState::DEPTH_BIAS_ENABLE));
        assert!(two.covers(vk::DynamicState::PRIMITIVE_RESTART_ENABLE));
        assert!(!two.covers(vk::DynamicState::CULL_MODE));
        // States of the original Vulkan stay the driver's.
        for s in [vk::DynamicState::VIEWPORT, vk::DynamicState::DEPTH_BIAS, vk::DynamicState::BLEND_CONSTANTS] {
            assert!(!one.covers(s) && !two.covers(s));
        }
        assert!(!Emu::default().any());
    }

    #[test]
    fn the_arena_copies_survive_the_source() {
        let mut a = Arena::default();
        let (copy, text) = {
            let source = vec![1u32, 2, 3];
            let name = CString::new("main").unwrap();
            // SAFETY: valid sources.
            unsafe { (a.slice(source.as_ptr(), 3), a.cstr(name.as_ptr())) }
        };
        // SAFETY: the arena's own memory.
        unsafe {
            assert_eq!(std::slice::from_raw_parts(copy, 3), [1, 2, 3]);
            assert_eq!(CStr::from_ptr(text).to_str().unwrap(), "main");
            assert!(a.slice::<u32>(ptr::null(), 4).is_null());
        }
    }

    #[test]
    fn a_chain_is_copied_and_an_unknown_structure_refuses() {
        let formats = [vk::Format::R8G8B8A8_UNORM, vk::Format::B8G8R8A8_UNORM];
        let mut rendering = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats);
        let mut robust = vk::PipelineRobustnessCreateInfoEXT::default();
        rendering.p_next = ptr::from_mut(&mut robust).cast();
        let mut a = Arena::default();
        // SAFETY: a valid chain.
        let copy = unsafe { chain(&mut a, ptr::from_ref(&rendering).cast(), Ctx::Root) }.unwrap();
        // SAFETY: the arena's memory.
        unsafe {
            let first = &*copy.cast::<vk::PipelineRenderingCreateInfo<'_>>();
            assert_ne!(copy, ptr::from_ref(&rendering).cast());
            assert_eq!(std::slice::from_raw_parts(first.p_color_attachment_formats, 2), formats);
            assert_ne!(first.p_color_attachment_formats, formats.as_ptr());
            assert_eq!((*first.p_next.cast::<Node>()).s_type, vk::StructureType::PIPELINE_ROBUSTNESS_CREATE_INFO_EXT);
        }
        // A structure that is not in the tables refuses.
        let mut stranger = vk::PipelineLibraryCreateInfoKHR::default();
        // SAFETY: a valid chain of one.
        let err = unsafe { chain(&mut a, ptr::from_mut(&mut stranger).cast(), Ctx::Root) };
        assert!(err.is_err());
        // The same structure at another place in the pipeline is not known there.
        // SAFETY: a valid chain of one.
        assert!(unsafe { chain(&mut a, ptr::from_ref(&rendering).cast(), Ctx::Raster) }.is_err());
    }

    #[test]
    fn the_feedback_structure_is_dropped() {
        let mut feedback = vk::PipelineCreationFeedbackCreateInfo::default();
        let mut a = Arena::default();
        // SAFETY: a valid chain of one.
        let copy = unsafe { chain(&mut a, ptr::from_mut(&mut feedback).cast(), Ctx::Root) }.unwrap();
        assert!(copy.is_null());
    }

    #[test]
    fn a_pipeline_copy_keeps_what_the_consumer_frees() {
        let words = [0u32; 4];
        let _ = words;
        let entries = [vk::SpecializationMapEntry { constant_id: 1, offset: 0, size: 4 }];
        let data = [7u32];
        let spec = vk::SpecializationInfo::default().map_entries(&entries).data(unsafe {
            std::slice::from_raw_parts(data.as_ptr().cast::<u8>(), 4)
        });
        let stages = [vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::VERTEX)
            .name(c"main")
            .specialization_info(&spec)];
        let bindings = [vk::VertexInputBindingDescription { binding: 0, stride: 16, input_rate: vk::VertexInputRate::VERTEX }];
        let input = vk::PipelineVertexInputStateCreateInfo::default().vertex_binding_descriptions(&bindings);
        let viewport = vk::PipelineViewportStateCreateInfo::default();
        let info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&input)
            .viewport_state(&viewport);
        let mut a = Arena::default();
        // SAFETY: valid create information.
        let c = unsafe { deep_copy(&mut a, &info, &[vk::DynamicState::VIEWPORT_WITH_COUNT]) }.unwrap();
        // SAFETY: the arena's memory.
        unsafe {
            let s = &*c.p_stages;
            assert_ne!(c.p_stages, stages.as_ptr());
            assert_eq!(CStr::from_ptr(s.p_name).to_str().unwrap(), "main");
            assert_ne!(s.p_name, c"main".as_ptr());
            let sp = &*s.p_specialization_info;
            assert_eq!(std::slice::from_raw_parts(sp.p_data.cast::<u32>(), 1), [7]);
            assert_eq!((*sp.p_map_entries).constant_id, 1);
            let vi = &*c.p_vertex_input_state;
            assert_eq!((*vi.p_vertex_binding_descriptions).stride, 16);
            assert_ne!(vi.p_vertex_binding_descriptions, bindings.as_ptr());
            assert!(c.p_dynamic_state.is_null());
        }
    }
}
