//! The adapter's entry points: a `vkGetInstanceProcAddr` that stands in front of a driver's,
//! the objects it keeps per instance, physical device and device, and the commands it answers
//! itself.

use crate::chain::{self, Edit, Node};
use crate::feat::{self, Ext11, Ext12, Ext13, Props11, Props12, Props13};
use crate::plan::{self, DeviceView, Plan, RasterOrder, Route};
use crate::layouts;
use crate::render::{self, ImageInfo, ViewInfo};
use crate::shader;
use crate::spirv;
use crate::sync;
use ash::vk;
use ash::vk::Handle;
use std::collections::{BTreeSet, HashMap};
use std::ffi::{c_char, c_void, CStr, CString};
use std::ptr;
use std::sync::{Arc, Mutex, OnceLock, RwLock};

const ARM_RASTER_ORDER: &str = "VK_ARM_rasterization_order_attachment_access";
const EXT_RASTER_ORDER: &str = "VK_EXT_rasterization_order_attachment_access";

/// What a test hides of the driver to make it look older than it is. The default hides nothing.
/// The adapter never calls what is hidden, so a validation layer on the real driver, created at
/// the lower version and without the hidden extensions, checks that it does not.
#[derive(Clone, Debug)]
pub struct Mask {
    /// The highest Vulkan version the driver is allowed to show (instance and device).
    pub max_version: u32,
    /// Device extensions the driver does not list.
    pub hidden_extensions: Vec<String>,
    /// Core features the driver does not report (a member set to `VK_TRUE` is hidden), for tests
    /// that take a feature away from a driver that has it.
    pub hidden_features: vk::PhysicalDeviceFeatures,
    /// The consumer's word for core features a driver does not report but runs correctly: called
    /// once per physical device with the driver's properties; each member it sets is reported as
    /// present, and left out of what `vkCreateDevice` asks the driver for. The adapter itself
    /// reads no vendor, device or driver identity: the decision is the consumer's.
    pub vouch: Option<Vouch>,
}

/// See [`Mask::vouch`].
pub type Vouch = fn(&vk::PhysicalDeviceProperties) -> vk::PhysicalDeviceFeatures;

impl Default for Mask {
    fn default() -> Mask {
        Mask {
            max_version: u32::MAX,
            hidden_extensions: Vec::new(),
            hidden_features: vk::PhysicalDeviceFeatures::default(),
            vouch: None,
        }
    }
}

struct Config {
    real: vk::PFN_vkGetInstanceProcAddr,
    mask: Mask,
}

/// Why an adapter could not be installed.
#[derive(Debug)]
pub enum Error {
    /// Every one of the process's adapter slots is taken.
    NoSlot,
}

impl std::fmt::Display for Error {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Error::NoSlot => write!(f, "the process already holds {SLOTS} adapters"),
        }
    }
}

impl std::error::Error for Error {}

/// An installed adapter: one driver's entry point, seen through the adapter.
pub struct Adapter {
    slot: usize,
}

impl Adapter {
    /// The adapter's `vkGetInstanceProcAddr`, for `Instance::from_driver` and the like.
    pub fn get_instance_proc_addr(&self) -> vk::PFN_vkGetInstanceProcAddr {
        SLOT_FNS[self.slot]
    }

    /// The decision for a physical device the adapter listed.
    pub fn plan(&self, physical: vk::PhysicalDevice) -> Option<Plan> {
        phys(physical).map(|p| p.plan())
    }

    /// What the extended dynamic state emulation has done on a device the adapter made, where the
    /// plan emulates any of it.
    pub fn eds_stats(&self, device: vk::Device) -> Option<crate::eds::Stats> {
        device_of(device)?.eds.as_ref().map(|e| e.stats())
    }
}

/// Put the adapter in front of the driver whose `vkGetInstanceProcAddr` is `real`. At most
/// [`SLOTS`] adapters per process; a slot stays taken for the life of the process.
pub fn install(real: vk::PFN_vkGetInstanceProcAddr, mask: Mask) -> Result<Adapter, Error> {
    let mut slots = reg().slots.lock().unwrap();
    if slots.len() >= SLOTS {
        return Err(Error::NoSlot);
    }
    slots.push(Arc::new(Config { real, mask }));
    Ok(Adapter { slot: slots.len() - 1 })
}

/// How many adapters one process holds.
pub const SLOTS: usize = 16;

// ---- the registry ------------------------------------------------------------------------

struct Registry {
    slots: Mutex<Vec<Arc<Config>>>,
    instances: RwLock<HashMap<u64, Arc<InstanceInfo>>>,
    physical: RwLock<HashMap<u64, Arc<PhysInfo>>>,
    devices: RwLock<HashMap<u64, Arc<DeviceInfo>>>,
    queues: RwLock<HashMap<u64, Arc<DeviceInfo>>>,
    buffers: RwLock<HashMap<u64, Arc<DeviceInfo>>>,
}

fn reg() -> &'static Registry {
    static REG: OnceLock<Registry> = OnceLock::new();
    REG.get_or_init(|| Registry {
        slots: Mutex::default(),
        instances: RwLock::default(),
        physical: RwLock::default(),
        devices: RwLock::default(),
        queues: RwLock::default(),
        buffers: RwLock::default(),
    })
}

struct InstanceInfo {
    slot: usize,
    cfg: Arc<Config>,
    handle: vk::Instance,
    fp: ash::Instance,
    /// The version the real instance was made at.
    api: u32,
}

struct PhysInfo {
    inst: Arc<InstanceInfo>,
    handle: vk::PhysicalDevice,
    view: OnceLock<(DeviceView, Plan)>,
    features: OnceLock<FeatureEdit>,
}

/// The core features the mask hides and the consumer vouches for, as `VkBool32` arrays.
struct FeatureEdit {
    hide: Vec<bool>,
    /// Vouched for and not reported by the driver itself.
    vouched: Vec<bool>,
}

const FEATURE_COUNT: usize = std::mem::size_of::<vk::PhysicalDeviceFeatures>() / 4;

fn bools(f: &mut vk::PhysicalDeviceFeatures) -> &mut [vk::Bool32; FEATURE_COUNT] {
    // SAFETY: `VkPhysicalDeviceFeatures` is `FEATURE_COUNT` `VkBool32` members, `repr(C)`.
    unsafe { &mut *ptr::from_mut(f).cast::<[vk::Bool32; FEATURE_COUNT]>() }
}

impl FeatureEdit {
    /// Apply to what the driver reports.
    fn report(&self, f: &mut vk::PhysicalDeviceFeatures) {
        for (i, b) in bools(f).iter_mut().enumerate() {
            if self.hide[i] {
                *b = vk::FALSE;
            } else if self.vouched[i] {
                *b = vk::TRUE;
            }
        }
    }

    /// Apply to what device creation asks the driver for.
    fn strip(&self, f: &mut vk::PhysicalDeviceFeatures) {
        for (i, b) in bools(f).iter_mut().enumerate() {
            if self.vouched[i] {
                *b = vk::FALSE;
            }
        }
    }

    fn any(&self) -> bool {
        self.hide.iter().chain(&self.vouched).any(|&b| b)
    }
}

impl PhysInfo {
    fn plan(&self) -> Plan {
        self.view().1
    }

    fn feature_edit(&self) -> &FeatureEdit {
        self.features.get_or_init(|| {
            let mask = &self.inst.cfg.mask;
            let mut hide = mask.hidden_features;
            let hide: Vec<bool> = bools(&mut hide).iter().map(|&b| b != 0).collect();
            let mut vouched = vec![false; FEATURE_COUNT];
            if let Some(vouch) = mask.vouch {
                // SAFETY: the physical device belongs to the live instance.
                let (props, mut real) = unsafe {
                    (
                        self.inst.fp.get_physical_device_properties(self.handle),
                        self.inst.fp.get_physical_device_features(self.handle),
                    )
                };
                let mut said = vouch(&props);
                let real = *bools(&mut real);
                for (i, &b) in bools(&mut said).iter().enumerate() {
                    vouched[i] = b != 0 && real[i] == 0 && !hide[i];
                }
            }
            FeatureEdit { hide, vouched }
        })
    }

    fn listed(&self) -> &BTreeSet<String> {
        &self.view().0.extensions
    }

    fn view(&self) -> &(DeviceView, Plan) {
        self.view.get_or_init(|| {
            // SAFETY: the physical device belongs to the live instance.
            let v = unsafe { view_of(self) };
            let p = plan::decide(&v);
            (v, p)
        })
    }
}

fn adapted(plan: &Plan) -> bool {
    plan.viable && !plan.native()
}

fn phys(h: vk::PhysicalDevice) -> Option<Arc<PhysInfo>> {
    reg().physical.read().unwrap().get(&h.as_raw()).cloned()
}

fn instance_of(h: vk::Instance) -> Option<Arc<InstanceInfo>> {
    reg().instances.read().unwrap().get(&h.as_raw()).cloned()
}

pub(crate) fn device_of(h: vk::Device) -> Option<Arc<DeviceInfo>> {
    reg().devices.read().unwrap().get(&h.as_raw()).cloned()
}

pub(crate) fn device_of_cb(h: vk::CommandBuffer) -> Option<Arc<DeviceInfo>> {
    reg().buffers.read().unwrap().get(&h.as_raw()).cloned()
}

/// What the adapter reads of a physical device from the driver.
unsafe fn view_of(p: &PhysInfo) -> DeviceView {
    let fp = &p.inst.fp;
    let mask = &p.inst.cfg.mask;
    // SAFETY: the handle is a physical device of the instance.
    let props = unsafe { fp.get_physical_device_properties(p.handle) };
    let api = props.api_version.min(p.inst.api).min(mask.max_version);
    // SAFETY: as above.
    let listed = unsafe { fp.enumerate_device_extension_properties(p.handle) }.unwrap_or_default();
    let extensions: BTreeSet<String> = listed
        .iter()
        .filter_map(|e| e.extension_name_as_c_str().ok())
        .map(|n| n.to_string_lossy().into_owned())
        .filter(|n| !mask.hidden_extensions.contains(n))
        .collect();
    let mut view = DeviceView {
        api,
        extensions,
        ..DeviceView::default()
    };
    if api < vk::API_VERSION_1_1 {
        return view;
    }
    let mut ext13 = Ext13::new();
    let has = |n: &str| view.extensions.contains(n);
    let mut head = ext13.link(&has);
    let mut eds = vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT::default();
    let mut eds2 = vk::PhysicalDeviceExtendedDynamicState2FeaturesEXT::default();
    let mut timeline = vk::PhysicalDeviceTimelineSemaphoreFeatures::default();
    let mut texel = vk::PhysicalDeviceTexelBufferAlignmentFeaturesEXT::default();
    for (listed, node) in [
        (has("VK_EXT_texel_buffer_alignment"), ptr::from_mut(&mut texel).cast::<Node>()),
        (has("VK_EXT_extended_dynamic_state"), ptr::from_mut(&mut eds).cast::<Node>()),
        (has("VK_EXT_extended_dynamic_state2"), ptr::from_mut(&mut eds2).cast::<Node>()),
        (api >= vk::API_VERSION_1_2 || has("VK_KHR_timeline_semaphore"), ptr::from_mut(&mut timeline).cast::<Node>()),
    ] {
        if listed {
            // SAFETY: the structures live here and are linked for the one query below.
            unsafe { (*node).p_next = head };
            head = node;
        }
    }
    let mut f2 = vk::PhysicalDeviceFeatures2::default();
    f2.p_next = head.cast();
    // SAFETY: the chain is valid, and the device is 1.1 or later.
    unsafe { (fp.fp_v1_1().get_physical_device_features2)(p.handle, &mut f2) };
    view.ext_dynamic_rendering = ext13.dynamic_rendering.dynamic_rendering != 0;
    view.ext_synchronization2 = ext13.synchronization2.synchronization2 != 0;
    view.ext_maintenance4 = ext13.maintenance4.maintenance4 != 0;
    view.ext_extended_dynamic_state = eds.extended_dynamic_state != 0;
    view.ext_extended_dynamic_state2 = eds2.extended_dynamic_state2 != 0;
    view.timeline_semaphore = timeline.timeline_semaphore != 0;
    view.texel_buffer_alignment = has("VK_EXT_texel_buffer_alignment") && texel.texel_buffer_alignment != 0;
    view.ext_shader_terminate_invocation = ext13.terminate.shader_terminate_invocation != 0;
    view.ext_zero_initialize_workgroup_memory = ext13.zero_init.shader_zero_initialize_workgroup_memory != 0;
    view
}

// ---- the device ------------------------------------------------------------------------------

macro_rules! fns {
    ($($field:ident : $ty:ty = [$($name:literal),+];)*) => {
        /// The driver's commands the adapter calls, each under the first of its names the driver
        /// answers.
        pub struct Fns {
            $( pub $field: Option<$ty>, )*
        }

        impl Fns {
            unsafe fn load(gdpa: vk::PFN_vkGetDeviceProcAddr, device: vk::Device) -> Fns {
                Fns {
                    $( $field: {
                        let mut f: vk::PFN_vkVoidFunction = None;
                        $( if f.is_none() {
                            // SAFETY: a NUL-terminated name, on a live device.
                            f = unsafe { gdpa(device, concat!($name, "\0").as_ptr().cast()) };
                        } )+
                        // SAFETY: the name's signature is `$ty`'s.
                        f.map(|f| unsafe { std::mem::transmute::<unsafe extern "system" fn(), $ty>(f) })
                    }, )*
                }
            }
        }
    };
}

fns! {
    destroy_device: vk::PFN_vkDestroyDevice = ["vkDestroyDevice"];
    create_shader_module: vk::PFN_vkCreateShaderModule = ["vkCreateShaderModule"];
    get_device_queue: vk::PFN_vkGetDeviceQueue = ["vkGetDeviceQueue"];
    get_device_queue2: vk::PFN_vkGetDeviceQueue2 = ["vkGetDeviceQueue2"];
    create_image: vk::PFN_vkCreateImage = ["vkCreateImage"];
    destroy_image: vk::PFN_vkDestroyImage = ["vkDestroyImage"];
    create_image_view: vk::PFN_vkCreateImageView = ["vkCreateImageView"];
    destroy_image_view: vk::PFN_vkDestroyImageView = ["vkDestroyImageView"];
    create_buffer: vk::PFN_vkCreateBuffer = ["vkCreateBuffer"];
    destroy_buffer: vk::PFN_vkDestroyBuffer = ["vkDestroyBuffer"];
    create_graphics_pipelines: vk::PFN_vkCreateGraphicsPipelines = ["vkCreateGraphicsPipelines"];
    allocate_command_buffers: vk::PFN_vkAllocateCommandBuffers = ["vkAllocateCommandBuffers"];
    free_command_buffers: vk::PFN_vkFreeCommandBuffers = ["vkFreeCommandBuffers"];
    destroy_command_pool: vk::PFN_vkDestroyCommandPool = ["vkDestroyCommandPool"];
    begin_command_buffer: vk::PFN_vkBeginCommandBuffer = ["vkBeginCommandBuffer"];
    end_command_buffer: vk::PFN_vkEndCommandBuffer = ["vkEndCommandBuffer"];
    reset_command_buffer: vk::PFN_vkResetCommandBuffer = ["vkResetCommandBuffer"];
    create_render_pass2: vk::PFN_vkCreateRenderPass2 = ["vkCreateRenderPass2", "vkCreateRenderPass2KHR"];
    destroy_render_pass: vk::PFN_vkDestroyRenderPass = ["vkDestroyRenderPass"];
    create_framebuffer: vk::PFN_vkCreateFramebuffer = ["vkCreateFramebuffer"];
    destroy_framebuffer: vk::PFN_vkDestroyFramebuffer = ["vkDestroyFramebuffer"];
    cmd_begin_render_pass2: vk::PFN_vkCmdBeginRenderPass2 = ["vkCmdBeginRenderPass2", "vkCmdBeginRenderPass2KHR"];
    cmd_end_render_pass2: vk::PFN_vkCmdEndRenderPass2 = ["vkCmdEndRenderPass2", "vkCmdEndRenderPass2KHR"];
    cmd_pipeline_barrier: vk::PFN_vkCmdPipelineBarrier = ["vkCmdPipelineBarrier"];
    cmd_write_timestamp: vk::PFN_vkCmdWriteTimestamp = ["vkCmdWriteTimestamp"];
    cmd_set_event: vk::PFN_vkCmdSetEvent = ["vkCmdSetEvent"];
    cmd_reset_event: vk::PFN_vkCmdResetEvent = ["vkCmdResetEvent"];
    cmd_wait_events: vk::PFN_vkCmdWaitEvents = ["vkCmdWaitEvents"];
    queue_submit: vk::PFN_vkQueueSubmit = ["vkQueueSubmit"];
    cmd_copy_buffer: vk::PFN_vkCmdCopyBuffer = ["vkCmdCopyBuffer"];
    cmd_copy_image: vk::PFN_vkCmdCopyImage = ["vkCmdCopyImage"];
    cmd_copy_buffer_to_image: vk::PFN_vkCmdCopyBufferToImage = ["vkCmdCopyBufferToImage"];
    cmd_copy_image_to_buffer: vk::PFN_vkCmdCopyImageToBuffer = ["vkCmdCopyImageToBuffer"];
    cmd_blit_image: vk::PFN_vkCmdBlitImage = ["vkCmdBlitImage"];
    cmd_resolve_image: vk::PFN_vkCmdResolveImage = ["vkCmdResolveImage"];
    get_buffer_memory_requirements2: vk::PFN_vkGetBufferMemoryRequirements2 = ["vkGetBufferMemoryRequirements2", "vkGetBufferMemoryRequirements2KHR"];
    get_image_memory_requirements2: vk::PFN_vkGetImageMemoryRequirements2 = ["vkGetImageMemoryRequirements2", "vkGetImageMemoryRequirements2KHR"];
    get_image_sparse_memory_requirements2: vk::PFN_vkGetImageSparseMemoryRequirements2 = ["vkGetImageSparseMemoryRequirements2", "vkGetImageSparseMemoryRequirements2KHR"];
    cmd_begin_rendering: vk::PFN_vkCmdBeginRendering = ["vkCmdBeginRendering", "vkCmdBeginRenderingKHR"];
    update_descriptor_sets: vk::PFN_vkUpdateDescriptorSets = ["vkUpdateDescriptorSets"];
    create_descriptor_update_template: vk::PFN_vkCreateDescriptorUpdateTemplate = ["vkCreateDescriptorUpdateTemplate", "vkCreateDescriptorUpdateTemplateKHR"];
    destroy_descriptor_update_template: vk::PFN_vkDestroyDescriptorUpdateTemplate = ["vkDestroyDescriptorUpdateTemplate", "vkDestroyDescriptorUpdateTemplateKHR"];
    update_descriptor_set_with_template: vk::PFN_vkUpdateDescriptorSetWithTemplate = ["vkUpdateDescriptorSetWithTemplate", "vkUpdateDescriptorSetWithTemplateKHR"];
    cmd_push_descriptor_set: vk::PFN_vkCmdPushDescriptorSetKHR = ["vkCmdPushDescriptorSet", "vkCmdPushDescriptorSetKHR"];
    cmd_push_descriptor_set_with_template: vk::PFN_vkCmdPushDescriptorSetWithTemplateKHR = ["vkCmdPushDescriptorSetWithTemplate", "vkCmdPushDescriptorSetWithTemplateKHR"];
}

/// What the emulations keep for a device.
#[derive(Default)]
pub struct EmuState {
    pub images: HashMap<u64, ImageInfo>,
    pub views: HashMap<u64, ViewInfo>,
    pub passes: HashMap<render::PassDesc, vk::RenderPass>,
    pub framebuffers: HashMap<render::FbKey, vk::Framebuffer>,
    /// Command buffers that took a command the adapter cannot carry out: why.
    pub failed: HashMap<u64, &'static str>,
    /// The command buffers of each pool.
    pub pools: HashMap<u64, Vec<u64>>,
    /// The descriptor update templates (kept while synchronization 2 is emulated).
    pub templates: HashMap<u64, crate::layouts::Template>,
}

/// A logical device the adapter made.
pub struct DeviceInfo {
    phys: Arc<PhysInfo>,
    /// The real device.
    pub handle: vk::Device,
    /// The plan it was made under.
    pub plan: Plan,
    /// Whether mesh shader stages are enabled (`VK_EXT_mesh_shader`).
    pub mesh: bool,
    /// The driver's commands.
    pub fns: Fns,
    gdpa: vk::PFN_vkGetDeviceProcAddr,
    /// Emulation state.
    pub state: Mutex<EmuState>,
    /// Extended dynamic state emulation, where the plan has any (`eds`).
    pub eds: Option<crate::eds::Eds>,
    /// What the device takes of SPIR-V: modules are rewritten for it at `vkCreateShaderModule`.
    pub spirv: spirv::Target,
}

impl DeviceInfo {
    /// Record that a command buffer took a command the adapter cannot carry out.
    pub fn poison(&self, cb: vk::CommandBuffer, why: &'static str) {
        eprintln!("metal2vulkan-adapter: unsupported: {why}");
        self.state.lock().unwrap().failed.entry(cb.as_raw()).or_insert(why);
    }

    /// Whether the command buffer took such a command.
    pub fn is_poisoned(&self, cb: vk::CommandBuffer) -> bool {
        self.state.lock().unwrap().failed.contains_key(&cb.as_raw())
    }
}

// ---- instance-level entry points ---------------------------------------------------------

macro_rules! address {
    ($f:expr) => {
        Some(
            // SAFETY: a function pointer is as wide as the generic one; the caller casts it
            // back to its own signature.
            unsafe { std::mem::transmute::<*const (), unsafe extern "system" fn()>($f as *const ()) },
        )
    };
}

unsafe fn name_of<'a>(name: *const c_char) -> Option<&'a str> {
    if name.is_null() {
        return None;
    }
    // SAFETY: a NUL-terminated string, by the Vulkan contract.
    unsafe { CStr::from_ptr(name) }.to_str().ok()
}

unsafe extern "system" fn get_instance_proc_addr<const N: usize>(
    instance: vk::Instance,
    name: *const c_char,
) -> vk::PFN_vkVoidFunction {
    let cfg = reg().slots.lock().unwrap().get(N).cloned();
    let Some(cfg) = cfg else { return None };
    // SAFETY: by the contract of the command.
    let Some(text) = (unsafe { name_of(name) }) else { return None };
    match text {
        "vkGetInstanceProcAddr" => return address!(SLOT_FNS[N]),
        "vkCreateInstance" => return address!(create_instance::<N> as unsafe extern "system" fn(_, _, _) -> _),
        "vkEnumerateInstanceVersion" => {
            return address!(enumerate_instance_version::<N> as unsafe extern "system" fn(_) -> _)
        }
        _ => {}
    }
    if instance == vk::Instance::null() {
        // SAFETY: the driver's own answer for a global command.
        return unsafe { (cfg.real)(instance, name) };
    }
    match text {
        "vkDestroyInstance" => address!(destroy_instance as unsafe extern "system" fn(_, _)),
        "vkEnumeratePhysicalDevices" => address!(enumerate_physical_devices as unsafe extern "system" fn(_, _, _) -> _),
        "vkGetPhysicalDeviceProperties" => address!(get_properties as unsafe extern "system" fn(_, _)),
        "vkGetPhysicalDeviceProperties2" | "vkGetPhysicalDeviceProperties2KHR" => {
            address!(get_properties2 as unsafe extern "system" fn(_, _))
        }
        "vkGetPhysicalDeviceFeatures" => address!(get_features as unsafe extern "system" fn(_, _)),
        "vkGetPhysicalDeviceFeatures2" | "vkGetPhysicalDeviceFeatures2KHR" => {
            address!(get_features2 as unsafe extern "system" fn(_, _))
        }
        "vkGetPhysicalDeviceFormatProperties2" | "vkGetPhysicalDeviceFormatProperties2KHR" => {
            address!(get_format_properties2 as unsafe extern "system" fn(_, _, _))
        }
        "vkEnumerateDeviceExtensionProperties" => {
            address!(enumerate_device_extension_properties as unsafe extern "system" fn(_, _, _, _) -> _)
        }
        "vkCreateDevice" => address!(create_device as unsafe extern "system" fn(_, _, _, _) -> _),
        "vkGetDeviceProcAddr" => address!(get_device_proc_addr as unsafe extern "system" fn(_, _) -> _),
        "vkGetPhysicalDeviceToolProperties" | "vkGetPhysicalDeviceToolPropertiesEXT" => {
            address!(get_tool_properties as unsafe extern "system" fn(_, _, _) -> _)
        }
        // SAFETY: the driver's own answer.
        _ => unsafe { (cfg.real)(instance, name) },
    }
}

unsafe extern "system" fn enumerate_instance_version<const N: usize>(version: *mut u32) -> vk::Result {
    let cfg = reg().slots.lock().unwrap()[N].clone();
    // SAFETY: a global command.
    let real = unsafe { (cfg.real)(vk::Instance::null(), c"vkEnumerateInstanceVersion".as_ptr()) };
    let real_version = match real {
        // SAFETY: the signature of the command.
        Some(f) => {
            let f: vk::PFN_vkEnumerateInstanceVersion = unsafe { std::mem::transmute(f) };
            let mut v = 0;
            // SAFETY: `v` is a valid out pointer.
            unsafe { let _ = f(&mut v); };
            v
        }
        None => vk::API_VERSION_1_0,
    };
    // The instance-level part of Vulkan 1.3 is one command, which the adapter answers itself.
    let shown = if real_version.min(cfg.mask.max_version) >= vk::API_VERSION_1_1 {
        vk::API_VERSION_1_3
    } else {
        real_version
    };
    // SAFETY: by the contract of the command.
    unsafe { *version = shown };
    vk::Result::SUCCESS
}

unsafe extern "system" fn create_instance<const N: usize>(
    info: *const vk::InstanceCreateInfo<'_>,
    alloc: *const vk::AllocationCallbacks<'_>,
    out: *mut vk::Instance,
) -> vk::Result {
    let cfg = reg().slots.lock().unwrap()[N].clone();
    // SAFETY: a global command.
    let real_version = match unsafe { (cfg.real)(vk::Instance::null(), c"vkEnumerateInstanceVersion".as_ptr()) } {
        Some(f) => {
            // SAFETY: the signature of the command.
            let f: vk::PFN_vkEnumerateInstanceVersion = unsafe { std::mem::transmute(f) };
            let mut v = 0;
            // SAFETY: `v` is valid.
            unsafe { let _ = f(&mut v); };
            v
        }
        None => vk::API_VERSION_1_0,
    }
    .min(cfg.mask.max_version);
    if real_version < vk::API_VERSION_1_1 {
        return vk::Result::ERROR_INCOMPATIBLE_DRIVER;
    }
    // SAFETY: by the contract of the command.
    let mut copy = unsafe { *info };
    let mut app = vk::ApplicationInfo::default();
    // SAFETY: by the contract, null or valid.
    if let Some(a) = unsafe { copy.p_application_info.as_ref() } {
        app = *a;
    }
    // The instance is made at the version the driver has: its commands for a higher version
    // would answer null.
    let wanted = app.api_version.max(vk::API_VERSION_1_1);
    app.api_version = wanted.min(real_version);
    copy.p_application_info = &app;
    // SAFETY: the driver's own command, with a copy of the consumer's arguments.
    let create = unsafe { (cfg.real)(vk::Instance::null(), c"vkCreateInstance".as_ptr()) };
    let Some(create) = create else { return vk::Result::ERROR_INITIALIZATION_FAILED };
    // SAFETY: the signature of the command.
    let create: vk::PFN_vkCreateInstance = unsafe { std::mem::transmute(create) };
    let mut handle = vk::Instance::null();
    // SAFETY: `copy` and `app` live through the call.
    let r = unsafe { create(&copy, alloc, &mut handle) };
    if r != vk::Result::SUCCESS {
        return r;
    }
    // SAFETY: the instance was just made by this driver.
    let fp = unsafe {
        ash::Instance::load(
            &ash::StaticFn {
                get_instance_proc_addr: cfg.real,
            },
            handle,
        )
    };
    let info = Arc::new(InstanceInfo {
        slot: N,
        cfg,
        handle,
        fp,
        api: app.api_version,
    });
    reg().instances.write().unwrap().insert(handle.as_raw(), info);
    // SAFETY: a valid out pointer.
    unsafe { *out = handle };
    vk::Result::SUCCESS
}

unsafe extern "system" fn destroy_instance(instance: vk::Instance, alloc: *const vk::AllocationCallbacks<'_>) {
    let Some(info) = instance_of(instance) else { return };
    reg().instances.write().unwrap().remove(&instance.as_raw());
    reg()
        .physical
        .write()
        .unwrap()
        .retain(|_, p| p.inst.handle != instance);
    // SAFETY: the driver's own command.
    unsafe { (info.fp.fp_v1_0().destroy_instance)(instance, alloc) };
}

unsafe extern "system" fn enumerate_physical_devices(
    instance: vk::Instance,
    count: *mut u32,
    out: *mut vk::PhysicalDevice,
) -> vk::Result {
    let Some(info) = instance_of(instance) else { return vk::Result::ERROR_INITIALIZATION_FAILED };
    // SAFETY: the driver's own command.
    let r = unsafe { (info.fp.fp_v1_0().enumerate_physical_devices)(instance, count, out) };
    if !out.is_null() && (r == vk::Result::SUCCESS || r == vk::Result::INCOMPLETE) {
        // SAFETY: the driver wrote `*count` handles.
        let listed = unsafe { std::slice::from_raw_parts(out, *count as usize) };
        let mut map = reg().physical.write().unwrap();
        for &h in listed {
            map.entry(h.as_raw()).or_insert_with(|| {
                Arc::new(PhysInfo {
                    inst: info.clone(),
                    handle: h,
                    view: OnceLock::new(),
                    features: OnceLock::new(),
                })
            });
        }
    }
    r
}

unsafe extern "system" fn get_properties(pd: vk::PhysicalDevice, out: *mut vk::PhysicalDeviceProperties) {
    let Some(p) = phys(pd) else { return };
    // SAFETY: the driver's own command.
    unsafe { (p.inst.fp.fp_v1_0().get_physical_device_properties)(pd, out) };
    if adapted(&p.plan()) {
        // SAFETY: a valid out pointer.
        unsafe { (*out).api_version = vk::API_VERSION_1_3 };
    }
}

unsafe extern "system" fn get_properties2(pd: vk::PhysicalDevice, out: *mut vk::PhysicalDeviceProperties2<'_>) {
    let Some(p) = phys(pd) else { return };
    let real = p.inst.fp.fp_v1_1().get_physical_device_properties2;
    let plan = p.plan();
    if !adapted(&plan) {
        // SAFETY: the driver's own command.
        return unsafe { real(pd, out) };
    }
    let synth12 = plan.real_api < vk::API_VERSION_1_2;
    let mut types = vec![vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES];
    if synth12 {
        types.push(vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES);
        types.push(vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES);
    }
    if plan.maintenance4 == Route::Emulated {
        types.push(vk::StructureType::PHYSICAL_DEVICE_MAINTENANCE_4_PROPERTIES);
    }
    let mut edit = Edit::new();
    // SAFETY: the consumer's chain, valid for the call.
    let removed = unsafe { edit.detach(ptr::addr_of_mut!((*out).p_next).cast(), &types) };
    // SAFETY: the driver's own command, on a chain it knows.
    unsafe { real(pd, out) };
    // SAFETY: a valid out pointer.
    unsafe { (*out).properties.api_version = vk::API_VERSION_1_3 };
    if removed.is_empty() {
        return;
    }
    let listed = p.listed();
    let want = |n: &str| listed.contains(n);
    let query = |head: *mut Node| {
        let mut q = vk::PhysicalDeviceProperties2::default();
        q.p_next = head.cast();
        // SAFETY: the driver's own command on our chain.
        unsafe { real(pd, &mut q) };
    };
    let mut p13 = Props13::new();
    let h13 = p13.link(&want);
    query(h13);
    if !p.view().0.texel_buffer_alignment {
        // The driver's rule without the feature on: the limit, not relaxed to a texel.
        // SAFETY: the driver filled the properties above.
        p13.use_limits(unsafe { (*out).properties.limits.min_texel_buffer_offset_alignment });
    }
    let mut p12 = Props12::new();
    if synth12 {
        let h12 = p12.link(&want);
        query(h12);
    }
    let mut p11 = Props11::new();
    if synth12 {
        let h11 = p11.link();
        query(h11);
    }
    for node in removed {
        // SAFETY: the node is the structure its type names, the consumer's.
        unsafe {
            match (*node).s_type {
                vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_1_PROPERTIES => {
                    p11.write(&mut *node.cast::<vk::PhysicalDeviceVulkan11Properties<'_>>())
                }
                vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_3_PROPERTIES => {
                    p13.write(&mut *node.cast::<vk::PhysicalDeviceVulkan13Properties<'_>>())
                }
                vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_2_PROPERTIES => {
                    p12.write(&mut *node.cast::<vk::PhysicalDeviceVulkan12Properties<'_>>())
                }
                vk::StructureType::PHYSICAL_DEVICE_MAINTENANCE_4_PROPERTIES => {
                    (*node.cast::<vk::PhysicalDeviceMaintenance4Properties<'_>>()).max_buffer_size =
                        p13.max_buffer_size()
                }
                _ => {}
            }
        }
    }
}

unsafe extern "system" fn get_features(pd: vk::PhysicalDevice, out: *mut vk::PhysicalDeviceFeatures) {
    let Some(p) = phys(pd) else { return };
    // SAFETY: the driver's own command.
    unsafe { (p.inst.fp.fp_v1_0().get_physical_device_features)(pd, out) };
    // SAFETY: a valid out pointer.
    p.feature_edit().report(unsafe { &mut *out });
}

unsafe extern "system" fn get_features2(pd: vk::PhysicalDevice, out: *mut vk::PhysicalDeviceFeatures2<'_>) {
    // SAFETY: by the contract of the command.
    unsafe { get_features2_inner(pd, out) };
    if let Some(p) = phys(pd) {
        // SAFETY: a valid out pointer.
        p.feature_edit().report(unsafe { &mut (*out).features });
    }
}

unsafe fn get_features2_inner(pd: vk::PhysicalDevice, out: *mut vk::PhysicalDeviceFeatures2<'_>) {
    let Some(p) = phys(pd) else { return };
    let real = p.inst.fp.fp_v1_1().get_physical_device_features2;
    let plan = p.plan();
    if !adapted(&plan) {
        // SAFETY: the driver's own command.
        return unsafe { real(pd, out) };
    }
    let synth12 = plan.real_api < vk::API_VERSION_1_2;
    let mut types = vec![vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_3_FEATURES];
    if synth12 {
        types.push(vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_2_FEATURES);
        types.push(vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_1_FEATURES);
    }
    if plan.extended_dynamic_state == Route::Emulated {
        types.push(vk::StructureType::PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT);
    }
    if plan.extended_dynamic_state2 == Route::Emulated {
        types.push(vk::StructureType::PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_2_FEATURES_EXT);
    }
    // The two features a shader rewrite stands for are always there.
    types.extend(shader::STRUCTURE_TYPES);
    let mut edit = Edit::new();
    // SAFETY: the consumer's chain, valid for the call.
    let removed = unsafe { edit.detach(ptr::addr_of_mut!((*out).p_next).cast(), &types) };
    // SAFETY: the driver's own command, on a chain it knows.
    unsafe { real(pd, out) };
    let listed = p.listed();
    let want = |n: &str| listed.contains(n);
    for node in removed {
        // SAFETY: the node is the structure its type names, the consumer's.
        unsafe {
            match (*node).s_type {
                vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_3_FEATURES => {
                    let mut set = Ext13::new();
                    let head = set.link(&want);
                    let mut q = vk::PhysicalDeviceFeatures2::default();
                    q.p_next = head.cast();
                    real(pd, &mut q);
                    let mut v = vk::PhysicalDeviceVulkan13Features::default();
                    set.read_into(&mut v);
                    // What the adapter builds, it reports.
                    v.dynamic_rendering = plan.dynamic_rendering.available().into();
                    v.synchronization2 = plan.synchronization2.available().into();
                    v.maintenance4 = plan.maintenance4.available().into();
                    v.shader_terminate_invocation = vk::TRUE;
                    v.shader_zero_initialize_workgroup_memory = vk::TRUE;
                    let target = &mut *node.cast::<vk::PhysicalDeviceVulkan13Features<'_>>();
                    let (s_type, p_next) = (target.s_type, target.p_next);
                    *target = v;
                    target.s_type = s_type;
                    target.p_next = p_next;
                }
                // What the adapter emulates, it reports.
                vk::StructureType::PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT => {
                    (*node.cast::<vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT<'_>>()).extended_dynamic_state = vk::TRUE
                }
                vk::StructureType::PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_2_FEATURES_EXT => {
                    (*node.cast::<vk::PhysicalDeviceExtendedDynamicState2FeaturesEXT<'_>>()).extended_dynamic_state2 =
                        vk::TRUE
                }
                vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_1_FEATURES => {
                    let mut set = Ext11::new();
                    let head = set.link();
                    let mut q = vk::PhysicalDeviceFeatures2::default();
                    q.p_next = head.cast();
                    real(pd, &mut q);
                    let mut v = vk::PhysicalDeviceVulkan11Features::default();
                    set.read_into(&mut v);
                    let target = &mut *node.cast::<vk::PhysicalDeviceVulkan11Features<'_>>();
                    let (s_type, p_next) = (target.s_type, target.p_next);
                    *target = v;
                    target.s_type = s_type;
                    target.p_next = p_next;
                }
                vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_2_FEATURES => {
                    let mut set = Ext12::new();
                    let head = set.link(&want);
                    let mut q = vk::PhysicalDeviceFeatures2::default();
                    q.p_next = head.cast();
                    real(pd, &mut q);
                    let mut v = vk::PhysicalDeviceVulkan12Features::default();
                    set.read_into(&mut v);
                    feat::read_extension_only_12(listed, &mut v);
                    let target = &mut *node.cast::<vk::PhysicalDeviceVulkan12Features<'_>>();
                    let (s_type, p_next) = (target.s_type, target.p_next);
                    *target = v;
                    target.s_type = s_type;
                    target.p_next = p_next;
                }
                _ => shader::report(node),
            }
        }
    }
}

unsafe extern "system" fn get_format_properties2(
    pd: vk::PhysicalDevice,
    format: vk::Format,
    out: *mut vk::FormatProperties2<'_>,
) {
    let Some(p) = phys(pd) else { return };
    // SAFETY: the driver's own command.
    unsafe { (p.inst.fp.fp_v1_1().get_physical_device_format_properties2)(pd, format, out) };
    let plan = p.plan();
    if !adapted(&plan) || p.listed().contains("VK_KHR_format_feature_flags2") {
        return;
    }
    // SAFETY: the consumer's chain.
    let node = unsafe { chain::find((*out).p_next, vk::StructureType::FORMAT_PROPERTIES_3) };
    if node.is_null() {
        return;
    }
    // SAFETY: the node is a `VkFormatProperties3`.
    let f3 = unsafe { &mut *node.cast::<vk::FormatProperties3<'_>>() };
    // SAFETY: a valid out pointer.
    let f1 = unsafe { (*out).format_properties };
    // SAFETY: the driver's own command.
    let device = unsafe { p.inst.fp.get_physical_device_features(pd) };
    let widen = |f: vk::FormatFeatureFlags| {
        let mut w = vk::FormatFeatureFlags2::from_raw(u64::from(f.as_raw()));
        if f.contains(vk::FormatFeatureFlags::STORAGE_IMAGE) || f.contains(vk::FormatFeatureFlags::STORAGE_TEXEL_BUFFER) {
            if device.shader_storage_image_read_without_format != 0 {
                w |= vk::FormatFeatureFlags2::STORAGE_READ_WITHOUT_FORMAT;
            }
            if device.shader_storage_image_write_without_format != 0 {
                w |= vk::FormatFeatureFlags2::STORAGE_WRITE_WITHOUT_FORMAT;
            }
        }
        if f.contains(vk::FormatFeatureFlags::SAMPLED_IMAGE) && sync::has_depth_or_stencil(format) {
            w |= vk::FormatFeatureFlags2::SAMPLED_IMAGE_DEPTH_COMPARISON;
        }
        w
    };
    f3.linear_tiling_features = widen(f1.linear_tiling_features);
    f3.optimal_tiling_features = widen(f1.optimal_tiling_features);
    f3.buffer_features = widen(f1.buffer_features);
}

unsafe extern "system" fn get_tool_properties(
    pd: vk::PhysicalDevice,
    count: *mut u32,
    out: *mut vk::PhysicalDeviceToolProperties<'_>,
) -> vk::Result {
    let Some(p) = phys(pd) else { return vk::Result::ERROR_INITIALIZATION_FAILED };
    for name in [c"vkGetPhysicalDeviceToolProperties", c"vkGetPhysicalDeviceToolPropertiesEXT"] {
        // SAFETY: the driver's own answer.
        if let Some(f) = unsafe { (p.inst.cfg.real)(p.inst.handle, name.as_ptr()) } {
            // SAFETY: the signature of the command.
            let f: vk::PFN_vkGetPhysicalDeviceToolProperties = unsafe { std::mem::transmute(f) };
            // SAFETY: the driver's own command.
            return unsafe { f(pd, count, out) };
        }
    }
    // A driver with no tooling extension has no tools.
    // SAFETY: a valid out pointer.
    unsafe { *count = 0 };
    vk::Result::SUCCESS
}

unsafe extern "system" fn enumerate_device_extension_properties(
    pd: vk::PhysicalDevice,
    layer: *const c_char,
    count: *mut u32,
    out: *mut vk::ExtensionProperties,
) -> vk::Result {
    let Some(p) = phys(pd) else { return vk::Result::ERROR_INITIALIZATION_FAILED };
    // SAFETY: the driver's own command, run twice for the whole list.
    let mut all: Vec<vk::ExtensionProperties> = {
        let f = p.inst.fp.fp_v1_0().enumerate_device_extension_properties;
        let mut n = 0u32;
        let r = unsafe { f(pd, layer, &mut n, ptr::null_mut()) };
        if r != vk::Result::SUCCESS {
            return r;
        }
        let mut v = vec![vk::ExtensionProperties::default(); n as usize];
        let r = unsafe { f(pd, layer, &mut n, v.as_mut_ptr()) };
        if r != vk::Result::SUCCESS && r != vk::Result::INCOMPLETE {
            return r;
        }
        v.truncate(n as usize);
        v
    };
    if layer.is_null() {
        let mask = &p.inst.cfg.mask;
        all.retain(|e| {
            e.extension_name_as_c_str()
                .map(|n| !mask.hidden_extensions.iter().any(|h| h.as_str() == n.to_string_lossy()))
                .unwrap_or(true)
        });
        // The extension the EXT one was promoted from is listed under the EXT name too.
        if p.plan().raster_order == RasterOrder::Bridged {
            let mut e = vk::ExtensionProperties::default();
            for (d, s) in e.extension_name.iter_mut().zip(EXT_RASTER_ORDER.bytes()) {
                *d = s as c_char;
            }
            e.spec_version = 1;
            all.push(e);
        }
    }
    // SAFETY: valid pointers, by the contract of the command.
    unsafe {
        if out.is_null() {
            *count = all.len() as u32;
            return vk::Result::SUCCESS;
        }
        let room = *count as usize;
        let n = room.min(all.len());
        ptr::copy_nonoverlapping(all.as_ptr(), out, n);
        *count = n as u32;
        if n < all.len() {
            vk::Result::INCOMPLETE
        } else {
            vk::Result::SUCCESS
        }
    }
}

unsafe extern "system" fn create_device(
    pd: vk::PhysicalDevice,
    info: *const vk::DeviceCreateInfo<'_>,
    alloc: *const vk::AllocationCallbacks<'_>,
    out: *mut vk::Device,
) -> vk::Result {
    let Some(p) = phys(pd) else { return vk::Result::ERROR_INITIALIZATION_FAILED };
    let (_, plan) = p.view();
    let plan = *plan;
    let fp = &p.inst.fp;
    // SAFETY: by the contract of the command.
    let mut ci = unsafe { *info };
    // The names: the consumer's, the bridged one under the driver's name, then the adapter's.
    let mut names: Vec<CString> = unsafe { sync::slice(ci.pp_enabled_extension_names, ci.enabled_extension_count) }
        .iter()
        // SAFETY: NUL-terminated names.
        .map(|&n| unsafe { CStr::from_ptr(n) }.to_owned())
        .collect();
    if plan.raster_order == RasterOrder::Bridged {
        for n in &mut names {
            if n.to_bytes() == EXT_RASTER_ORDER.as_bytes() {
                *n = CString::new(ARM_RASTER_ORDER).unwrap();
            }
        }
    }
    let mut edit = Edit::new();
    let mut keep: (Option<Box<Ext13>>, Option<Box<Ext12>>) = (None, None);
    let mut keep11: Option<Box<Ext11>> = None;
    // Core Vulkan 1.3 has the extended dynamic state commands with no feature to enable; the
    // driver's extension wants its features enabled, which the adapter does on the consumer's
    // behalf (the consumer's own structure, where it chained one, is set for the call).
    let mut eds1 = Box::new(vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT::default().extended_dynamic_state(true));
    let mut eds2 = Box::new(vk::PhysicalDeviceExtendedDynamicState2FeaturesEXT::default().extended_dynamic_state2(true));
    // `VK_EXT_texel_buffer_alignment`'s feature is how a driver is told to use the relaxed
    // alignment rules that Vulkan 1.3 always has (and its properties are the values of them).
    let mut texel1 = Box::new(vk::PhysicalDeviceTexelBufferAlignmentFeaturesEXT::default().texel_buffer_alignment(true));
    let mut forced: Vec<(*mut vk::Bool32, vk::Bool32)> = Vec::new();
    let mut shader_features = shader::Features::none();
    if adapted(&plan) {
        let listed = p.listed();
        let want = |n: &str| listed.contains(n);
        let add = |n: &str, names: &mut Vec<CString>| {
            let c = CString::new(n).unwrap();
            if !names.contains(&c) {
                names.push(c);
            }
        };
        let head_slot: *mut *mut Node = ptr::addr_of_mut!(ci.p_next).cast();
        // SAFETY: the consumer's chain, valid for the call.
        let (v13, v12) = unsafe {
            (
                chain::find(ci.p_next, vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_3_FEATURES),
                chain::find(ci.p_next, vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_2_FEATURES),
            )
        };
        let mut asked: Vec<&'static str> = Vec::new();
        let refuse = |why: String| -> vk::Result {
            eprintln!("metal2vulkan-adapter: vkCreateDevice refused: {why}");
            vk::Result::ERROR_FEATURE_NOT_PRESENT
        };
        if !v13.is_null() {
            // SAFETY: the node is the structure its type names.
            let v = unsafe { *v13.cast::<vk::PhysicalDeviceVulkan13Features<'static>>() };
            let mut missing = Ext13::uncovered(&v, &want);
            missing.retain(|m| match *m {
                "dynamic_rendering" => plan.dynamic_rendering != Route::Emulated,
                "synchronization2" => plan.synchronization2 != Route::Emulated,
                "maintenance4" => plan.maintenance4 != Route::Emulated,
                // The two shader features are rewrites where the driver lacks them (`shader`).
                "shader_terminate_invocation" | "shader_zero_initialize_workgroup_memory" => false,
                _ => true,
            });
            if !missing.is_empty() {
                return refuse(format!("the driver cannot provide {missing:?}"));
            }
            let mut set = Ext13::new();
            asked.extend(set.set_from(&v));
            asked.retain(|n| *n != shader::TERMINATE_EXTENSION && *n != shader::ZERO_INIT_EXTENSION);
            // SAFETY: the chain is the consumer's; the structures of `set` outlive the call.
            unsafe {
                edit.detach(head_slot, &[vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_3_FEATURES]);
                let linked = set.link(&|n| asked.contains(&n) && want(n));
                edit.append(head_slot, linked);
            }
            keep.0 = Some(set);
        }
        // The shader features: the driver's where it has them, the SPIR-V rewrite otherwise.
        let mut shader_names = Vec::new();
        let native = (
            plan.shader_terminate_invocation == Route::Extension,
            plan.zero_initialize_workgroup_memory == Route::Extension,
        );
        // SAFETY: the consumer's chain, valid for the call; `shader_features` outlives it.
        shader_features = unsafe { shader::Features::prepare(head_slot, &mut edit, v13, native, &mut shader_names) };
        for n in shader_names {
            add(n, &mut names);
        }
        if !v12.is_null() && plan.real_api < vk::API_VERSION_1_2 {
            // SAFETY: the node is the structure its type names.
            let v = unsafe { *v12.cast::<vk::PhysicalDeviceVulkan12Features<'static>>() };
            let mut missing = Ext12::uncovered(&v, &want);
            let (ext_names, absent) = feat::extension_only_12(&v, listed);
            missing.extend(absent);
            if v.subgroup_broadcast_dynamic_id != 0 {
                missing.push("subgroup_broadcast_dynamic_id");
            }
            if !missing.is_empty() {
                return refuse(format!("the driver cannot provide {missing:?}"));
            }
            let mut set = Ext12::new();
            let mut more = set.set_from(&v);
            more.extend(ext_names);
            for n in &more {
                add(n, &mut names);
            }
            // SAFETY: as above.
            unsafe {
                edit.detach(head_slot, &[vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_2_FEATURES]);
                let linked = set.link(&|n| more.contains(&n) && want(n));
                edit.append(head_slot, linked);
            }
            keep.1 = Some(set);
        }
        if plan.real_api < vk::API_VERSION_1_2 {
            // SAFETY: the consumer's chain, valid for the call.
            let v11 = unsafe { chain::find(ci.p_next, vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_1_FEATURES) };
            if !v11.is_null() {
                // SAFETY: the node is the structure its type names.
                let v = unsafe { *v11.cast::<vk::PhysicalDeviceVulkan11Features<'static>>() };
                let mut set = Ext11::new();
                set.set_from(&v);
                // SAFETY: as above; the structures of `set` outlive the call.
                unsafe {
                    edit.detach(head_slot, &[vk::StructureType::PHYSICAL_DEVICE_VULKAN_1_1_FEATURES]);
                    let linked = set.link();
                    edit.append(head_slot, linked);
                }
                keep11 = Some(set);
            }
        }
        for n in &asked {
            if want(n) {
                add(n, &mut names);
            }
        }
        // What the emulations call.
        if plan.dynamic_rendering == Route::Emulated && plan.real_api < vk::API_VERSION_1_2 {
            for n in ["VK_KHR_create_renderpass2", "VK_KHR_multiview", "VK_KHR_maintenance2", "VK_KHR_depth_stencil_resolve"] {
                if want(n) {
                    add(n, &mut names);
                }
            }
        }
        if plan.synchronization2 == Route::Emulated && plan.real_api < vk::API_VERSION_1_2 && want("VK_KHR_timeline_semaphore") {
            add("VK_KHR_timeline_semaphore", &mut names);
        }
        let texel_on = p.view().0.texel_buffer_alignment;
        if plan.real_api < vk::API_VERSION_1_3 && texel_on && want("VK_EXT_texel_buffer_alignment") {
            add("VK_EXT_texel_buffer_alignment", &mut names);
        }
        // The extended dynamic state extensions, where the plan takes them (a driver without them,
        // or without their features, has the adapter's emulation instead: see `eds`).
        for (route, n) in [
            (plan.extended_dynamic_state, "VK_EXT_extended_dynamic_state"),
            (plan.extended_dynamic_state2, "VK_EXT_extended_dynamic_state2"),
        ] {
            if plan.real_api < vk::API_VERSION_1_3 && route == Route::Extension && want(n) {
                add(n, &mut names);
            }
        }
        // The feature structures of what is emulated are not the driver's to see.
        let mut emulated_features = Vec::new();
        if plan.extended_dynamic_state == Route::Emulated {
            emulated_features.push(vk::StructureType::PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT);
        }
        if plan.extended_dynamic_state2 == Route::Emulated {
            emulated_features.push(vk::StructureType::PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_2_FEATURES_EXT);
        }
        if !emulated_features.is_empty() {
            // SAFETY: the consumer's chain, valid for the call.
            unsafe { edit.detach(head_slot, &emulated_features) };
        }
        if plan.real_api < vk::API_VERSION_1_3 {
            let own: [(&str, vk::StructureType, *mut Node, *mut vk::Bool32); 3] = [
                (
                    "VK_EXT_extended_dynamic_state",
                    vk::StructureType::PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_FEATURES_EXT,
                    ptr::from_mut(&mut *eds1).cast(),
                    ptr::from_mut(&mut eds1.extended_dynamic_state),
                ),
                (
                    "VK_EXT_extended_dynamic_state2",
                    vk::StructureType::PHYSICAL_DEVICE_EXTENDED_DYNAMIC_STATE_2_FEATURES_EXT,
                    ptr::from_mut(&mut *eds2).cast(),
                    ptr::from_mut(&mut eds2.extended_dynamic_state2),
                ),
                (
                    "VK_EXT_texel_buffer_alignment",
                    vk::StructureType::PHYSICAL_DEVICE_TEXEL_BUFFER_ALIGNMENT_FEATURES_EXT,
                    ptr::from_mut(&mut *texel1).cast(),
                    ptr::from_mut(&mut texel1.texel_buffer_alignment),
                ),
            ];
            for (k, (name, ty, node, flag)) in own.into_iter().enumerate() {
                let taken = match k {
                    0 => plan.extended_dynamic_state == Route::Extension,
                    1 => plan.extended_dynamic_state2 == Route::Extension,
                    _ => texel_on,
                };
                if !want(name) || !taken {
                    continue;
                }
                // SAFETY: the consumer's chain, valid for the call; the node is ours.
                unsafe {
                    let theirs = chain::find(ci.p_next, ty);
                    if theirs.is_null() {
                        edit.append(head_slot, node);
                    } else {
                        // The first `VkBool32` after the header is the feature.
                        let flag = theirs.cast::<u8>().add(std::mem::size_of::<Node>()).cast::<vk::Bool32>();
                        forced.push((flag, *flag));
                        *flag = vk::TRUE;
                    }
                }
                let _ = flag;
            }
        }
        // A facility taken through its extension needs the extension enabled, whatever the
        // consumer asked for (copy commands 2 has no feature to ask by).
        for (route, n) in [
            (plan.synchronization2, "VK_KHR_synchronization2"),
            (plan.dynamic_rendering, "VK_KHR_dynamic_rendering"),
            (plan.maintenance4, "VK_KHR_maintenance4"),
            (plan.copy_commands2, "VK_KHR_copy_commands2"),
            (plan.timeline_semaphore, "VK_KHR_timeline_semaphore"),
            (plan.spirv, "VK_KHR_spirv_1_4"),
        ] {
            if route == Route::Extension {
                add(n, &mut names);
            }
        }
        // The extensions each needs.
        let mut i = 0;
        while i < names.len() {
            let n = names[i].to_string_lossy().into_owned();
            if let Some((_, deps)) = plan::EXTENSION_DEPENDENCIES.iter().find(|(e, _)| *e == n) {
                for d in *deps {
                    if want(d) {
                        add(d, &mut names);
                    }
                }
            }
            i += 1;
        }
    }
    // Vouched-for features are the consumer's word, not the driver's: left out of the request.
    let edit_features = p.feature_edit();
    let mut enabled_copy: Option<Box<vk::PhysicalDeviceFeatures>> = None;
    if edit_features.any() {
        if !ci.p_enabled_features.is_null() {
            // SAFETY: the consumer's structure, read only.
            let mut f = Box::new(unsafe { *ci.p_enabled_features });
            edit_features.strip(&mut f);
            ci.p_enabled_features = ptr::from_ref(&*f);
            enabled_copy = Some(f);
        }
        // SAFETY: the consumer's chain, valid for the call.
        let f2 = unsafe { chain::find(ci.p_next, vk::StructureType::PHYSICAL_DEVICE_FEATURES_2) };
        if !f2.is_null() {
            // SAFETY: the node is a `VkPhysicalDeviceFeatures2`; each member changed is restored.
            let features = unsafe { &mut (*f2.cast::<vk::PhysicalDeviceFeatures2<'_>>()).features };
            let before = *bools(features);
            edit_features.strip(features);
            for (i, b) in bools(features).iter_mut().enumerate() {
                if *b != before[i] {
                    forced.push((ptr::from_mut(b), before[i]));
                }
            }
        }
    }
    let pointers: Vec<*const c_char> = names.iter().map(|n| n.as_ptr()).collect();
    ci.enabled_extension_count = pointers.len() as u32;
    ci.pp_enabled_extension_names = pointers.as_ptr();
    // SAFETY: the driver's own command; `ci`, the names and the edited chain live through it.
    let r = unsafe { (fp.fp_v1_0().create_device)(pd, &ci, alloc, out) };
    drop(edit);
    drop(keep);
    drop(keep11);
    drop(enabled_copy);
    for (flag, old) in forced {
        // SAFETY: the consumer's structure, set above.
        unsafe { *flag = old };
    }
    if r != vk::Result::SUCCESS {
        return r;
    }
    // SAFETY: the device was just made.
    let handle = unsafe { *out };
    let gdpa = fp.fp_v1_0().get_device_proc_addr;
    // SAFETY: the device is live.
    let fns = unsafe { Fns::load(gdpa, handle) };
    let mesh = names.iter().any(|n| n.to_bytes() == b"VK_EXT_mesh_shader");
    // SAFETY: the device is live.
    let eds = if adapted(&plan) { unsafe { crate::eds::Eds::new(&plan, gdpa, handle) } } else { None };
    let dev = Arc::new(DeviceInfo {
        phys: p.clone(),
        handle,
        plan,
        mesh,
        fns,
        gdpa,
        state: Mutex::default(),
        eds,
        spirv: shader_features.target(&plan),
    });
    reg().devices.write().unwrap().insert(handle.as_raw(), dev);
    vk::Result::SUCCESS
}

// ---- device-level entry points -------------------------------------------------------------------

unsafe extern "system" fn get_device_proc_addr(device: vk::Device, name: *const c_char) -> vk::PFN_vkVoidFunction {
    let Some(dev) = device_of(device) else { return None };
    // SAFETY: by the contract of the command.
    let Some(text) = (unsafe { name_of(name) }) else { return None };
    if text == "vkGetDeviceProcAddr" {
        return address!(get_device_proc_addr as unsafe extern "system" fn(_, _) -> _);
    }
    if adapted(&dev.plan) {
        if let Some(f) = shim(&dev, text) {
            return Some(f);
        }
        if let Some((minor, aliases)) = plan::alias(text) {
            if dev.plan.real_api < vk::make_api_version(0, 1, minor, 0) {
                for a in aliases {
                    let c = CString::new(*a).unwrap();
                    // SAFETY: the driver's own answer.
                    if let Some(f) = unsafe { (dev.gdpa)(device, c.as_ptr()) } {
                        return Some(f);
                    }
                }
                return None;
            }
        }
    }
    // SAFETY: the driver's own answer.
    unsafe { (dev.gdpa)(device, name) }
}

/// The adapter's own answer to a command, where the plan says it builds it.
fn shim(dev: &DeviceInfo, name: &str) -> vk::PFN_vkVoidFunction {
    if let Some(f) = crate::eds::shim(dev, name) {
        return Some(f);
    }
    let p = &dev.plan;
    let sync2 = p.synchronization2 == Route::Emulated;
    let rendering = p.dynamic_rendering == Route::Emulated;
    let m4 = p.maintenance4 == Route::Emulated;
    let copy2 = p.copy_commands2 == Route::Emulated;
    let tracked = sync2 || rendering || copy2 || dev.eds.is_some();
    // The image views are recorded while either facility needs their formats.
    let views = rendering || sync2;
    if let f @ Some(_) = layouts::shim(dev, name) {
        return f;
    }
    match name {
        "vkCreateShaderModule" => address!(create_shader_module as unsafe extern "system" fn(_, _, _, _) -> _),
        "vkCmdPipelineBarrier2" if sync2 => address!(cmd_pipeline_barrier2 as unsafe extern "system" fn(_, _)),
        "vkQueueSubmit2" if sync2 => address!(queue_submit2 as unsafe extern "system" fn(_, _, _, _) -> _),
        "vkCmdWriteTimestamp2" if sync2 => address!(cmd_write_timestamp2 as unsafe extern "system" fn(_, _, _, _)),
        "vkCmdSetEvent2" if sync2 => address!(cmd_set_event2 as unsafe extern "system" fn(_, _, _)),
        "vkCmdResetEvent2" if sync2 => address!(cmd_reset_event2 as unsafe extern "system" fn(_, _, _)),
        "vkCmdWaitEvents2" if sync2 => address!(cmd_wait_events2 as unsafe extern "system" fn(_, _, _, _)),
        "vkGetDeviceQueue" if sync2 => address!(get_device_queue as unsafe extern "system" fn(_, _, _, _)),
        "vkGetDeviceQueue2" if sync2 => address!(get_device_queue2 as unsafe extern "system" fn(_, _, _)),
        "vkCmdBeginRendering" if rendering => address!(cmd_begin_rendering as unsafe extern "system" fn(_, _)),
        "vkCmdEndRendering" if rendering => address!(cmd_end_rendering as unsafe extern "system" fn(_)),
        "vkCreateImage" if views => address!(create_image as unsafe extern "system" fn(_, _, _, _) -> _),
        "vkDestroyImage" if views => address!(destroy_image as unsafe extern "system" fn(_, _, _)),
        "vkCreateImageView" if views => address!(create_image_view as unsafe extern "system" fn(_, _, _, _) -> _),
        "vkDestroyImageView" if views => address!(destroy_image_view as unsafe extern "system" fn(_, _, _)),
        "vkCreateGraphicsPipelines" if rendering => {
            address!(create_graphics_pipelines as unsafe extern "system" fn(_, _, _, _, _, _) -> _)
        }
        "vkAllocateCommandBuffers" if tracked => address!(allocate_command_buffers as unsafe extern "system" fn(_, _, _) -> _),
        "vkFreeCommandBuffers" if tracked => address!(free_command_buffers as unsafe extern "system" fn(_, _, _, _)),
        "vkDestroyCommandPool" if tracked => address!(destroy_command_pool as unsafe extern "system" fn(_, _, _)),
        "vkBeginCommandBuffer" if tracked => address!(begin_command_buffer as unsafe extern "system" fn(_, _) -> _),
        "vkEndCommandBuffer" if tracked => address!(end_command_buffer as unsafe extern "system" fn(_) -> _),
        "vkResetCommandBuffer" if tracked => address!(reset_command_buffer as unsafe extern "system" fn(_, _) -> _),
        "vkGetDeviceBufferMemoryRequirements" if m4 => {
            address!(get_device_buffer_memory_requirements as unsafe extern "system" fn(_, _, _))
        }
        "vkGetDeviceImageMemoryRequirements" if m4 => {
            address!(get_device_image_memory_requirements as unsafe extern "system" fn(_, _, _))
        }
        "vkGetDeviceImageSparseMemoryRequirements" if m4 => {
            address!(get_device_image_sparse_memory_requirements as unsafe extern "system" fn(_, _, _, _))
        }
        "vkCmdCopyBuffer2" if copy2 => address!(cmd_copy_buffer2 as unsafe extern "system" fn(_, _)),
        "vkCmdCopyImage2" if copy2 => address!(cmd_copy_image2 as unsafe extern "system" fn(_, _)),
        "vkCmdCopyBufferToImage2" if copy2 => address!(cmd_copy_buffer_to_image2 as unsafe extern "system" fn(_, _)),
        "vkCmdCopyImageToBuffer2" if copy2 => address!(cmd_copy_image_to_buffer2 as unsafe extern "system" fn(_, _)),
        "vkCmdBlitImage2" if copy2 => address!(cmd_blit_image2 as unsafe extern "system" fn(_, _)),
        "vkCmdResolveImage2" if copy2 => address!(cmd_resolve_image2 as unsafe extern "system" fn(_, _)),
        "vkDestroyDevice" if p.emulates() => address!(destroy_device as unsafe extern "system" fn(_, _)),
        _ => None,
    }
}

// -- SPIR-V --

unsafe extern "system" fn create_shader_module(
    device: vk::Device,
    info: *const vk::ShaderModuleCreateInfo<'_>,
    alloc: *const vk::AllocationCallbacks<'_>,
    out: *mut vk::ShaderModule,
) -> vk::Result {
    let Some(dev) = device_of(device) else { return vk::Result::ERROR_INITIALIZATION_FAILED };
    let Some(create) = dev.fns.create_shader_module else { return vk::Result::ERROR_INITIALIZATION_FAILED };
    // SAFETY: by the contract of the command.
    let ci = unsafe { *info };
    // SAFETY: `pCode` holds `codeSize` bytes of words, by the contract.
    let code = unsafe { sync::slice(ci.p_code, (ci.code_size / 4) as u32) };
    match spirv::rewrite(code, &dev.spirv) {
        Ok(Some(words)) => {
            let mut copy = ci;
            copy.p_code = words.as_ptr();
            copy.code_size = words.len() * 4;
            // SAFETY: the driver's own command, with a copy of the consumer's arguments that
            // lives through the call.
            unsafe { create(device, &copy, alloc, out) }
        }
        Ok(None) => {
            // SAFETY: the driver's own command.
            unsafe { create(device, info, alloc, out) }
        }
        Err(why) => {
            // The driver judges the module as it is.
            eprintln!("metal2vulkan-adapter: {why}");
            // SAFETY: the driver's own command.
            unsafe { create(device, info, alloc, out) }
        }
    }
}

macro_rules! cb_dev {
    ($cb:expr) => {
        match device_of_cb($cb) {
            Some(d) => d,
            None => return,
        }
    };
}

// -- synchronization 2 --

unsafe extern "system" fn cmd_pipeline_barrier2(cb: vk::CommandBuffer, dep: *const vk::DependencyInfo<'_>) {
    let dev = cb_dev!(cb);
    let f = dev.fns.cmd_pipeline_barrier.unwrap();
    // SAFETY: by the contract of the command.
    let dep = unsafe { &*dep };
    // SAFETY: by the contract of the command.
    for g in unsafe { sync::dependency(dep, dev.mesh) } {
        // SAFETY: the arrays live through the call.
        unsafe {
            f(
                cb,
                g.src,
                g.dst,
                dep.dependency_flags,
                g.memory.len() as u32,
                g.memory.as_ptr(),
                g.buffer.len() as u32,
                g.buffer.as_ptr(),
                g.image.len() as u32,
                g.image.as_ptr(),
            )
        };
    }
}

unsafe extern "system" fn queue_submit2(
    queue: vk::Queue,
    count: u32,
    submits: *const vk::SubmitInfo2<'_>,
    fence: vk::Fence,
) -> vk::Result {
    let Some(dev) = reg().queues.read().unwrap().get(&queue.as_raw()).cloned() else {
        return vk::Result::ERROR_INITIALIZATION_FAILED;
    };
    // SAFETY: by the contract of the command.
    let s = unsafe { sync::Submits::new(sync::slice(submits, count), dev.mesh) };
    // SAFETY: the arrays live in `s`.
    unsafe { (dev.fns.queue_submit.unwrap())(queue, s.infos().len() as u32, s.infos().as_ptr(), fence) }
}

unsafe extern "system" fn cmd_write_timestamp2(
    cb: vk::CommandBuffer,
    stage: vk::PipelineStageFlags2,
    pool: vk::QueryPool,
    query: u32,
) {
    let dev = cb_dev!(cb);
    let mut s = sync::stages(stage, false, dev.mesh);
    // The old command takes one stage; several (pre-rasterization shaders) are all done when
    // every command is.
    if s.as_raw().count_ones() > 1 {
        s = vk::PipelineStageFlags::ALL_COMMANDS;
    }
    // SAFETY: by the contract of the command.
    unsafe { (dev.fns.cmd_write_timestamp.unwrap())(cb, s, pool, query) };
}

unsafe extern "system" fn cmd_set_event2(cb: vk::CommandBuffer, event: vk::Event, dep: *const vk::DependencyInfo<'_>) {
    let dev = cb_dev!(cb);
    // SAFETY: by the contract of the command.
    let mask = unsafe { sync::union_stages(&*dep, false, dev.mesh) };
    // SAFETY: as above.
    unsafe { (dev.fns.cmd_set_event.unwrap())(cb, event, mask) };
}

unsafe extern "system" fn cmd_reset_event2(cb: vk::CommandBuffer, event: vk::Event, stage: vk::PipelineStageFlags2) {
    let dev = cb_dev!(cb);
    // SAFETY: by the contract of the command.
    unsafe { (dev.fns.cmd_reset_event.unwrap())(cb, event, sync::stages(stage, false, dev.mesh)) };
}

unsafe extern "system" fn cmd_wait_events2(
    cb: vk::CommandBuffer,
    count: u32,
    events: *const vk::Event,
    deps: *const vk::DependencyInfo<'_>,
) {
    let dev = cb_dev!(cb);
    let (mut src, mut dst) = (vk::PipelineStageFlags::empty(), vk::PipelineStageFlags::empty());
    let (mut memory, mut buffer, mut image) = (Vec::new(), Vec::new(), Vec::new());
    // SAFETY: by the contract of the command.
    for dep in unsafe { sync::slice(deps, count) } {
        // SAFETY: as above.
        unsafe {
            src |= sync::union_stages(dep, false, dev.mesh);
            dst |= sync::union_stages(dep, true, dev.mesh);
            for g in sync::dependency(dep, dev.mesh) {
                memory.extend(g.memory);
                buffer.extend(g.buffer);
                image.extend(g.image);
            }
        }
    }
    // SAFETY: the arrays live through the call.
    unsafe {
        (dev.fns.cmd_wait_events.unwrap())(
            cb,
            count,
            events,
            src,
            dst,
            memory.len() as u32,
            memory.as_ptr(),
            buffer.len() as u32,
            buffer.as_ptr(),
            image.len() as u32,
            image.as_ptr(),
        )
    };
}

unsafe extern "system" fn get_device_queue(device: vk::Device, family: u32, index: u32, out: *mut vk::Queue) {
    let Some(dev) = device_of(device) else { return };
    // SAFETY: the driver's own command.
    unsafe { (dev.fns.get_device_queue.unwrap())(device, family, index, out) };
    // SAFETY: the driver wrote the handle.
    let q = unsafe { *out };
    reg().queues.write().unwrap().insert(q.as_raw(), dev);
}

unsafe extern "system" fn get_device_queue2(device: vk::Device, info: *const vk::DeviceQueueInfo2<'_>, out: *mut vk::Queue) {
    let Some(dev) = device_of(device) else { return };
    let Some(f) = dev.fns.get_device_queue2 else { return };
    // SAFETY: the driver's own command.
    unsafe { f(device, info, out) };
    // SAFETY: the driver wrote the handle.
    let q = unsafe { *out };
    if q != vk::Queue::null() {
        reg().queues.write().unwrap().insert(q.as_raw(), dev);
    }
}

// -- dynamic rendering --

unsafe extern "system" fn cmd_begin_rendering(cb: vk::CommandBuffer, info: *const vk::RenderingInfo<'_>) {
    let dev = cb_dev!(cb);
    // SAFETY: by the contract of the command.
    unsafe { render::begin(&dev, cb, &*info) };
}

unsafe extern "system" fn cmd_end_rendering(cb: vk::CommandBuffer) {
    let dev = cb_dev!(cb);
    // SAFETY: by the contract of the command.
    unsafe { render::end(&dev, cb) };
}

unsafe extern "system" fn create_image(
    device: vk::Device,
    info: *const vk::ImageCreateInfo<'_>,
    alloc: *const vk::AllocationCallbacks<'_>,
    out: *mut vk::Image,
) -> vk::Result {
    let Some(dev) = device_of(device) else { return vk::Result::ERROR_INITIALIZATION_FAILED };
    // SAFETY: the driver's own command.
    let r = unsafe { (dev.fns.create_image.unwrap())(device, info, alloc, out) };
    if r == vk::Result::SUCCESS {
        // SAFETY: valid, by the contract.
        let (samples, image) = unsafe { ((*info).samples, *out) };
        dev.state.lock().unwrap().images.insert(image.as_raw(), ImageInfo { samples });
    }
    r
}

unsafe extern "system" fn destroy_image(device: vk::Device, image: vk::Image, alloc: *const vk::AllocationCallbacks<'_>) {
    let Some(dev) = device_of(device) else { return };
    dev.state.lock().unwrap().images.remove(&image.as_raw());
    // SAFETY: the driver's own command.
    unsafe { (dev.fns.destroy_image.unwrap())(device, image, alloc) };
}

unsafe extern "system" fn create_image_view(
    device: vk::Device,
    info: *const vk::ImageViewCreateInfo<'_>,
    alloc: *const vk::AllocationCallbacks<'_>,
    out: *mut vk::ImageView,
) -> vk::Result {
    let Some(dev) = device_of(device) else { return vk::Result::ERROR_INITIALIZATION_FAILED };
    // SAFETY: the driver's own command.
    let r = unsafe { (dev.fns.create_image_view.unwrap())(device, info, alloc, out) };
    if r == vk::Result::SUCCESS {
        // SAFETY: valid, by the contract.
        let (format, image, view) = unsafe { ((*info).format, (*info).image, *out) };
        let mut state = dev.state.lock().unwrap();
        // An image the adapter did not see made (a swapchain's) has one sample.
        let samples = state.images.get(&image.as_raw()).map_or(vk::SampleCountFlags::TYPE_1, |i| i.samples);
        state.views.insert(view.as_raw(), ViewInfo { format, samples });
    }
    r
}

unsafe extern "system" fn destroy_image_view(device: vk::Device, view: vk::ImageView, alloc: *const vk::AllocationCallbacks<'_>) {
    let Some(dev) = device_of(device) else { return };
    let dead: Vec<vk::Framebuffer> = {
        let mut state = dev.state.lock().unwrap();
        state.views.remove(&view.as_raw());
        let keys: Vec<_> = state.framebuffers.keys().filter(|k| k.uses(view.as_raw())).cloned().collect();
        keys.iter().filter_map(|k| state.framebuffers.remove(k)).collect()
    };
    for f in dead {
        // SAFETY: a framebuffer of this device, whose view is being destroyed, so no pending work
        // uses it.
        unsafe { (dev.fns.destroy_framebuffer.unwrap())(device, f, ptr::null()) };
    }
    // SAFETY: the driver's own command.
    unsafe { (dev.fns.destroy_image_view.unwrap())(device, view, alloc) };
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
    unsafe { render::create_pipelines(&dev, cache, count, infos, alloc, out) }
}

// -- command buffers --

unsafe extern "system" fn allocate_command_buffers(
    device: vk::Device,
    info: *const vk::CommandBufferAllocateInfo<'_>,
    out: *mut vk::CommandBuffer,
) -> vk::Result {
    let Some(dev) = device_of(device) else { return vk::Result::ERROR_INITIALIZATION_FAILED };
    // SAFETY: the driver's own command.
    let r = unsafe { (dev.fns.allocate_command_buffers.unwrap())(device, info, out) };
    if r == vk::Result::SUCCESS {
        // SAFETY: valid, by the contract.
        let (pool, n) = unsafe { ((*info).command_pool, (*info).command_buffer_count) };
        let mut buffers = reg().buffers.write().unwrap();
        let mut state = dev.state.lock().unwrap();
        for i in 0..n as usize {
            // SAFETY: the driver wrote `n` handles.
            let cb = unsafe { *out.add(i) };
            buffers.insert(cb.as_raw(), dev.clone());
            state.pools.entry(pool.as_raw()).or_default().push(cb.as_raw());
        }
    }
    r
}

fn forget(dev: &DeviceInfo, cb: u64) {
    reg().buffers.write().unwrap().remove(&cb);
    if let Some(e) = &dev.eds {
        e.forget_cb(cb);
    }
    let mut state = dev.state.lock().unwrap();
    state.failed.remove(&cb);
    for list in state.pools.values_mut() {
        list.retain(|c| *c != cb);
    }
}

unsafe extern "system" fn free_command_buffers(
    device: vk::Device,
    pool: vk::CommandPool,
    count: u32,
    buffers: *const vk::CommandBuffer,
) {
    let Some(dev) = device_of(device) else { return };
    // SAFETY: by the contract of the command.
    for cb in unsafe { sync::slice(buffers, count) } {
        forget(&dev, cb.as_raw());
    }
    // SAFETY: the driver's own command.
    unsafe { (dev.fns.free_command_buffers.unwrap())(device, pool, count, buffers) };
}

unsafe extern "system" fn destroy_command_pool(device: vk::Device, pool: vk::CommandPool, alloc: *const vk::AllocationCallbacks<'_>) {
    let Some(dev) = device_of(device) else { return };
    let list = dev.state.lock().unwrap().pools.remove(&pool.as_raw()).unwrap_or_default();
    for cb in list {
        forget(&dev, cb);
    }
    // SAFETY: the driver's own command.
    unsafe { (dev.fns.destroy_command_pool.unwrap())(device, pool, alloc) };
}

unsafe extern "system" fn begin_command_buffer(cb: vk::CommandBuffer, info: *const vk::CommandBufferBeginInfo<'_>) -> vk::Result {
    let Some(dev) = device_of_cb(cb) else { return vk::Result::ERROR_INITIALIZATION_FAILED };
    dev.state.lock().unwrap().failed.remove(&cb.as_raw());
    if let Some(e) = &dev.eds {
        e.reset_cb(cb);
    }
    // SAFETY: the driver's own command.
    unsafe { (dev.fns.begin_command_buffer.unwrap())(cb, info) }
}

unsafe extern "system" fn end_command_buffer(cb: vk::CommandBuffer) -> vk::Result {
    let Some(dev) = device_of_cb(cb) else { return vk::Result::ERROR_INITIALIZATION_FAILED };
    // SAFETY: the driver's own command.
    let r = unsafe { (dev.fns.end_command_buffer.unwrap())(cb) };
    if r == vk::Result::SUCCESS && dev.is_poisoned(cb) {
        return vk::Result::ERROR_FEATURE_NOT_PRESENT;
    }
    r
}

unsafe extern "system" fn reset_command_buffer(cb: vk::CommandBuffer, flags: vk::CommandBufferResetFlags) -> vk::Result {
    let Some(dev) = device_of_cb(cb) else { return vk::Result::ERROR_INITIALIZATION_FAILED };
    dev.state.lock().unwrap().failed.remove(&cb.as_raw());
    if let Some(e) = &dev.eds {
        e.reset_cb(cb);
    }
    // SAFETY: the driver's own command.
    unsafe { (dev.fns.reset_command_buffer.unwrap())(cb, flags) }
}

unsafe extern "system" fn destroy_device(device: vk::Device, alloc: *const vk::AllocationCallbacks<'_>) {
    let Some(dev) = device_of(device) else { return };
    if let Some(e) = &dev.eds {
        // SAFETY: the consumer destroys a device only when its work is done.
        unsafe { e.teardown() };
    }
    let (passes, framebuffers) = {
        let mut s = dev.state.lock().unwrap();
        (
            s.passes.drain().map(|(_, p)| p).collect::<Vec<_>>(),
            s.framebuffers.drain().map(|(_, f)| f).collect::<Vec<_>>(),
        )
    };
    // SAFETY: the consumer destroys a device only when its work is done.
    unsafe {
        for f in framebuffers {
            (dev.fns.destroy_framebuffer.unwrap())(device, f, ptr::null());
        }
        for p in passes {
            (dev.fns.destroy_render_pass.unwrap())(device, p, ptr::null());
        }
    }
    reg().devices.write().unwrap().remove(&device.as_raw());
    reg().queues.write().unwrap().retain(|_, d| d.handle != device);
    reg().buffers.write().unwrap().retain(|_, d| d.handle != device);
    // SAFETY: the driver's own command.
    unsafe { (dev.fns.destroy_device.unwrap())(device, alloc) };
}

// -- maintenance 4 --

unsafe extern "system" fn get_device_buffer_memory_requirements(
    device: vk::Device,
    info: *const vk::DeviceBufferMemoryRequirements<'_>,
    out: *mut vk::MemoryRequirements2<'_>,
) {
    let Some(dev) = device_of(device) else { return };
    // The specification defines the query as the requirements of the buffer that creating it with
    // this information would make.
    let mut buffer = vk::Buffer::null();
    // SAFETY: by the contract of the command.
    unsafe {
        if (dev.fns.create_buffer.unwrap())(device, (*info).p_create_info, ptr::null(), &mut buffer) != vk::Result::SUCCESS {
            return;
        }
        let q = vk::BufferMemoryRequirementsInfo2::default().buffer(buffer);
        (dev.fns.get_buffer_memory_requirements2.unwrap())(device, &q, out);
        (dev.fns.destroy_buffer.unwrap())(device, buffer, ptr::null());
    }
}

unsafe extern "system" fn get_device_image_memory_requirements(
    device: vk::Device,
    info: *const vk::DeviceImageMemoryRequirements<'_>,
    out: *mut vk::MemoryRequirements2<'_>,
) {
    let Some(dev) = device_of(device) else { return };
    let mut image = vk::Image::null();
    // SAFETY: by the contract of the command.
    unsafe {
        if (dev.fns.create_image.unwrap())(device, (*info).p_create_info, ptr::null(), &mut image) != vk::Result::SUCCESS {
            return;
        }
        let mut plane = vk::ImagePlaneMemoryRequirementsInfo::default().plane_aspect((*info).plane_aspect);
        let mut q = vk::ImageMemoryRequirementsInfo2::default().image(image);
        if (*(*info).p_create_info).flags.contains(vk::ImageCreateFlags::DISJOINT) {
            q = q.push_next(&mut plane);
        }
        (dev.fns.get_image_memory_requirements2.unwrap())(device, &q, out);
        (dev.fns.destroy_image.unwrap())(device, image, ptr::null());
    }
}

unsafe extern "system" fn get_device_image_sparse_memory_requirements(
    device: vk::Device,
    info: *const vk::DeviceImageMemoryRequirements<'_>,
    count: *mut u32,
    out: *mut vk::SparseImageMemoryRequirements2<'_>,
) {
    let Some(dev) = device_of(device) else { return };
    let mut image = vk::Image::null();
    // SAFETY: by the contract of the command.
    unsafe {
        if (dev.fns.create_image.unwrap())(device, (*info).p_create_info, ptr::null(), &mut image) != vk::Result::SUCCESS {
            *count = 0;
            return;
        }
        let q = vk::ImageSparseMemoryRequirementsInfo2::default().image(image);
        (dev.fns.get_image_sparse_memory_requirements2.unwrap())(device, &q, count, out);
        (dev.fns.destroy_image.unwrap())(device, image, ptr::null());
    }
}

// -- copy commands 2: the old copies with their regions unpacked --

unsafe extern "system" fn cmd_copy_buffer2(cb: vk::CommandBuffer, info: *const vk::CopyBufferInfo2<'_>) {
    let dev = cb_dev!(cb);
    // SAFETY: by the contract of the command.
    unsafe {
        let i = &*info;
        let r: Vec<vk::BufferCopy> = sync::slice(i.p_regions, i.region_count)
            .iter()
            .map(|r| vk::BufferCopy { src_offset: r.src_offset, dst_offset: r.dst_offset, size: r.size })
            .collect();
        (dev.fns.cmd_copy_buffer.unwrap())(cb, i.src_buffer, i.dst_buffer, r.len() as u32, r.as_ptr());
    }
}

unsafe extern "system" fn cmd_copy_image2(cb: vk::CommandBuffer, info: *const vk::CopyImageInfo2<'_>) {
    let dev = cb_dev!(cb);
    // SAFETY: by the contract of the command.
    unsafe {
        let i = &*info;
        let r: Vec<vk::ImageCopy> = sync::slice(i.p_regions, i.region_count)
            .iter()
            .map(|r| vk::ImageCopy {
                src_subresource: r.src_subresource,
                src_offset: r.src_offset,
                dst_subresource: r.dst_subresource,
                dst_offset: r.dst_offset,
                extent: r.extent,
            })
            .collect();
        (dev.fns.cmd_copy_image.unwrap())(cb, i.src_image, i.src_image_layout, i.dst_image, i.dst_image_layout, r.len() as u32, r.as_ptr());
    }
}

fn buffer_image(r: &vk::BufferImageCopy2<'_>) -> vk::BufferImageCopy {
    vk::BufferImageCopy {
        buffer_offset: r.buffer_offset,
        buffer_row_length: r.buffer_row_length,
        buffer_image_height: r.buffer_image_height,
        image_subresource: r.image_subresource,
        image_offset: r.image_offset,
        image_extent: r.image_extent,
    }
}

unsafe extern "system" fn cmd_copy_buffer_to_image2(cb: vk::CommandBuffer, info: *const vk::CopyBufferToImageInfo2<'_>) {
    let dev = cb_dev!(cb);
    // SAFETY: by the contract of the command.
    unsafe {
        let i = &*info;
        let r: Vec<_> = sync::slice(i.p_regions, i.region_count).iter().map(buffer_image).collect();
        (dev.fns.cmd_copy_buffer_to_image.unwrap())(cb, i.src_buffer, i.dst_image, i.dst_image_layout, r.len() as u32, r.as_ptr());
    }
}

unsafe extern "system" fn cmd_copy_image_to_buffer2(cb: vk::CommandBuffer, info: *const vk::CopyImageToBufferInfo2<'_>) {
    let dev = cb_dev!(cb);
    // SAFETY: by the contract of the command.
    unsafe {
        let i = &*info;
        let r: Vec<_> = sync::slice(i.p_regions, i.region_count).iter().map(buffer_image).collect();
        (dev.fns.cmd_copy_image_to_buffer.unwrap())(cb, i.src_image, i.src_image_layout, i.dst_buffer, r.len() as u32, r.as_ptr());
    }
}

unsafe extern "system" fn cmd_blit_image2(cb: vk::CommandBuffer, info: *const vk::BlitImageInfo2<'_>) {
    let dev = cb_dev!(cb);
    // SAFETY: by the contract of the command.
    unsafe {
        let i = &*info;
        let r: Vec<vk::ImageBlit> = sync::slice(i.p_regions, i.region_count)
            .iter()
            .map(|r| vk::ImageBlit {
                src_subresource: r.src_subresource,
                src_offsets: r.src_offsets,
                dst_subresource: r.dst_subresource,
                dst_offsets: r.dst_offsets,
            })
            .collect();
        (dev.fns.cmd_blit_image.unwrap())(cb, i.src_image, i.src_image_layout, i.dst_image, i.dst_image_layout, r.len() as u32, r.as_ptr(), i.filter);
    }
}

unsafe extern "system" fn cmd_resolve_image2(cb: vk::CommandBuffer, info: *const vk::ResolveImageInfo2<'_>) {
    let dev = cb_dev!(cb);
    // SAFETY: by the contract of the command.
    unsafe {
        let i = &*info;
        let r: Vec<vk::ImageResolve> = sync::slice(i.p_regions, i.region_count)
            .iter()
            .map(|r| vk::ImageResolve {
                src_subresource: r.src_subresource,
                src_offset: r.src_offset,
                dst_subresource: r.dst_subresource,
                dst_offset: r.dst_offset,
                extent: r.extent,
            })
            .collect();
        (dev.fns.cmd_resolve_image.unwrap())(cb, i.src_image, i.src_image_layout, i.dst_image, i.dst_image_layout, r.len() as u32, r.as_ptr());
    }
}

// ---- the slots ---------------------------------------------------------------------------------

macro_rules! slot_table {
    ($($n:literal),*) => {
        static SLOT_FNS: [vk::PFN_vkGetInstanceProcAddr; SLOTS] = [
            $( get_instance_proc_addr::<$n> as vk::PFN_vkGetInstanceProcAddr ),*
        ];
    };
}

slot_table!(0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15);

impl render::FbKey {
    pub(crate) fn uses(&self, view: u64) -> bool {
        self.views().contains(&view)
    }
}

#[allow(dead_code)]
fn _assert_sync(_: &InstanceInfo, _: *const c_void) {}
