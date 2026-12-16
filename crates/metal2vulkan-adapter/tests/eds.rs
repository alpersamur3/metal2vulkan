//! Extended dynamic state 1 and 2, emulated, against a real driver (lavapipe) under the Khronos
//! validation layer.
//!
//! The driver is made to look old: the mask lowers its version and hides `VK_EXT_extended_dynamic_state`
//! and `VK_EXT_extended_dynamic_state2` (and, in some runs, the four other extensions the adapter
//! emulates), so the validation layer reports any extended dynamic state command or pipeline state
//! the adapter lets through. One command buffer draws sixteen cells of a 16 by 16 target with
//! different cull modes, front faces, topologies, primitive restart, rasterizer discard, depth bias
//! enable, depth test and write and compare operations, stencil tests and operations, and viewport
//! and scissor counts, mixed with a pipeline that names none of them; every pixel is then compared
//! with what the draws must have made, the variants the adapter made are counted against the
//! distinct values the test gave, and the layer must have said nothing.
//!
//! Run through `tests/run.sh`.

use ash::vk;
use metal2vulkan_adapter::{install, Mask, Route};
use std::collections::HashSet;
use std::ffi::{c_void, CStr};
use std::sync::{Arc, Mutex};

const VERT: &[u8] = include_bytes!("shaders/eds.vert.spv");
const FRAG: &[u8] = include_bytes!("shaders/eds.frag.spv");
const SIZE: u32 = 16;
const FORMAT: vk::Format = vk::Format::R8G8B8A8_UNORM;

const EDS1: &str = "VK_EXT_extended_dynamic_state";
const EDS2: &str = "VK_EXT_extended_dynamic_state2";
const OTHERS: [&str; 4] = [
    "VK_KHR_synchronization2",
    "VK_KHR_dynamic_rendering",
    "VK_KHR_maintenance4",
    "VK_KHR_copy_commands2",
];

fn words(bytes: &[u8]) -> Vec<u32> {
    bytes.chunks(4).map(|c| u32::from_le_bytes([c[0], c[1], c[2], c[3]])).collect()
}

type Messages = Arc<Mutex<Vec<String>>>;

unsafe extern "system" fn on_message(
    severity: vk::DebugUtilsMessageSeverityFlagsEXT,
    _: vk::DebugUtilsMessageTypeFlagsEXT,
    data: *const vk::DebugUtilsMessengerCallbackDataEXT<'_>,
    user: *mut c_void,
) -> vk::Bool32 {
    // SAFETY: the layer passes valid data; `user` is the `Messages` the messenger was made with.
    unsafe {
        let messages = &*(user as *const Mutex<Vec<String>>);
        let text = CStr::from_ptr((*data).p_message).to_string_lossy().into_owned();
        if severity.intersects(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING) {
            messages.lock().unwrap().push(text);
        }
    }
    vk::FALSE
}

fn find_type(props: &vk::PhysicalDeviceMemoryProperties, bits: u32, flags: vk::MemoryPropertyFlags) -> u32 {
    (0..props.memory_type_count)
        .find(|&i| bits & (1 << i) != 0 && props.memory_types[i as usize].property_flags.contains(flags))
        .expect("a memory type")
}

/// What a run expects of the plan: which groups of states the adapter emulates.
#[derive(Clone, Copy)]
struct Cfg {
    emu1: bool,
    emu2: bool,
}

/// The values the test last gave a command buffer: what a pipeline's variant is made for.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
struct Cur {
    cull: u32,
    front: i32,
    topology: i32,
    restart: bool,
    discard: bool,
    bias: bool,
    depth_test: bool,
    depth_write: bool,
    depth_compare: i32,
    stencil_test: bool,
    stencil: [i32; 4],
    viewports: u32,
    stencil_reference: u32,
}

impl Cur {
    /// The part of the values the adapter holds, by the groups it emulates.
    fn emulated(mut self, cfg: Cfg) -> Cur {
        if !cfg.emu1 {
            self.cull = 0;
            self.front = 0;
            // Restart is the adapter's and the topology the driver's: the variant names the
            // topology a restarting draw has.
            if !(cfg.emu2 && self.restart) {
                self.topology = 0;
            }
            self.depth_test = false;
            self.depth_write = false;
            self.depth_compare = 0;
            self.stencil_test = false;
            self.stencil = [0; 4];
            self.viewports = 0;
        }
        if !cfg.emu2 {
            self.restart = false;
            self.bias = false;
        }
        // The pipelines here have their scissors with count dynamic, so a discarding draw uses
        // the variant of a draw that does not.
        self.discard = false;
        // Not a state the adapter holds at all.
        self.stencil_reference = 0;
        self
    }
}

type Color = [u8; 4];
const BG: Color = [0, 0, 0, 0];
const A: Color = [255, 0, 0, 255];
const B: Color = [0, 255, 0, 255];
const C: Color = [0, 0, 255, 255];
const D: Color = [255, 255, 0, 255];
const Z: Color = [255, 0, 255, 255];

fn push(color: Color, point: [f32; 2], z: f32, mode: i32) -> [u8; 32] {
    let mut out = [0u8; 32];
    for (k, c) in color.iter().enumerate() {
        out[k * 4..k * 4 + 4].copy_from_slice(&(f32::from(*c) / 255.0).to_le_bytes());
    }
    out[16..20].copy_from_slice(&point[0].to_le_bytes());
    out[20..24].copy_from_slice(&point[1].to_le_bytes());
    out[24..28].copy_from_slice(&z.to_le_bytes());
    out[28..32].copy_from_slice(&mode.to_le_bytes());
    out
}

type Rect = (i32, i32, u32, u32);

fn cell(x: i32, y: i32) -> Rect {
    (x * 4, y * 4, 4, 4)
}

/// A command buffer being recorded, and what the test knows of its state.
struct Rec<'a> {
    device: &'a ash::Device,
    cb: vk::CommandBuffer,
    layout: vk::PipelineLayout,
    pipelines: [vk::Pipeline; 3],
    cfg: Cfg,
    cur: Cur,
    rect: Rect,
    /// The deferred pipelines' (the first two) distinct values.
    seen: [HashSet<Cur>; 2],
    deferred_draws: u64,
    bound: usize,
    expect: Vec<Color>,
    multi_viewport: bool,
}

impl Rec<'_> {
    /// Give the command buffer every state again from what the test holds (what a consumer does
    /// after a pipeline with static state was bound).
    fn reapply(&mut self) {
        let (d, cb, c) = (self.device, self.cb, self.cur);
        // SAFETY: recording into a live command buffer, with valid arguments.
        unsafe {
            d.cmd_set_cull_mode(cb, vk::CullModeFlags::from_raw(c.cull));
            d.cmd_set_front_face(cb, vk::FrontFace::from_raw(c.front));
            d.cmd_set_primitive_topology(cb, vk::PrimitiveTopology::from_raw(c.topology));
            d.cmd_set_primitive_restart_enable(cb, c.restart);
            d.cmd_set_rasterizer_discard_enable(cb, c.discard);
            d.cmd_set_depth_bias_enable(cb, c.bias);
            d.cmd_set_depth_test_enable(cb, c.depth_test);
            d.cmd_set_depth_write_enable(cb, c.depth_write);
            d.cmd_set_depth_compare_op(cb, vk::CompareOp::from_raw(c.depth_compare));
            d.cmd_set_stencil_test_enable(cb, c.stencil_test);
            d.cmd_set_stencil_op(
                cb,
                vk::StencilFaceFlags::FRONT_AND_BACK,
                vk::StencilOp::from_raw(c.stencil[0]),
                vk::StencilOp::from_raw(c.stencil[1]),
                vk::StencilOp::from_raw(c.stencil[2]),
                vk::CompareOp::from_raw(c.stencil[3]),
            );
            d.cmd_set_stencil_compare_mask(cb, vk::StencilFaceFlags::FRONT_AND_BACK, 0xff);
            d.cmd_set_stencil_write_mask(cb, vk::StencilFaceFlags::FRONT_AND_BACK, 0xff);
            d.cmd_set_stencil_reference(cb, vk::StencilFaceFlags::FRONT_AND_BACK, c.stencil_reference);
            d.cmd_set_depth_bias(cb, 0.0, 0.0, 0.0);
            d.cmd_set_blend_constants(cb, &[0.0; 4]);
        }
        self.viewports_and_scissors();
    }

    fn viewports_and_scissors(&mut self) {
        let n = self.cur.viewports as usize;
        let viewport = vk::Viewport { x: 0.0, y: 0.0, width: SIZE as f32, height: SIZE as f32, min_depth: 0.0, max_depth: 1.0 };
        let r = self.rect;
        let first = vk::Rect2D {
            offset: vk::Offset2D { x: r.0, y: r.1 },
            extent: vk::Extent2D { width: r.2, height: r.3 },
        };
        let spare = vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: 1, height: 1 } };
        let mut scissors = vec![spare; n];
        scissors[0] = first;
        // SAFETY: recording into a live command buffer, with valid arguments.
        unsafe {
            self.device.cmd_set_viewport_with_count(self.cb, &vec![viewport; n]);
            self.device.cmd_set_scissor_with_count(self.cb, &scissors);
        }
    }

    fn scissor(&mut self, r: Rect) {
        self.rect = r;
        self.viewports_and_scissors();
    }

    fn viewports(&mut self, n: u32) {
        assert!(n == 1 || self.multi_viewport);
        self.cur.viewports = n;
        self.viewports_and_scissors();
    }

    /// Bind one of the three pipelines: the deferred triangle one (0), the deferred point one (1),
    /// or the one that names none of the states (2, which sets its own viewport and scissor).
    fn bind(&mut self, which: usize) {
        self.bound = which;
        // SAFETY: recording into a live command buffer, with valid arguments.
        unsafe { self.device.cmd_bind_pipeline(self.cb, vk::PipelineBindPoint::GRAPHICS, self.pipelines[which]) };
        match which {
            0 | 1 => {
                // A point list pipeline takes point lists, a triangle one triangles.
                self.cur.topology = if which == 1 {
                    vk::PrimitiveTopology::POINT_LIST.as_raw()
                } else {
                    vk::PrimitiveTopology::TRIANGLE_LIST.as_raw()
                };
                self.reapply();
            }
            _ => {}
        }
    }

    fn cull(&mut self, mode: vk::CullModeFlags, front: vk::FrontFace) {
        self.cur.cull = mode.as_raw();
        self.cur.front = front.as_raw();
        // SAFETY: recording into a live command buffer.
        unsafe {
            self.device.cmd_set_cull_mode(self.cb, mode);
            self.device.cmd_set_front_face(self.cb, front);
        }
    }

    fn topology(&mut self, t: vk::PrimitiveTopology) {
        self.cur.topology = t.as_raw();
        // SAFETY: recording into a live command buffer.
        unsafe { self.device.cmd_set_primitive_topology(self.cb, t) };
    }

    fn restart(&mut self, on: bool) {
        self.cur.restart = on;
        // SAFETY: recording into a live command buffer.
        unsafe { self.device.cmd_set_primitive_restart_enable(self.cb, on) };
    }

    fn discard(&mut self, on: bool) {
        self.cur.discard = on;
        // SAFETY: recording into a live command buffer.
        unsafe { self.device.cmd_set_rasterizer_discard_enable(self.cb, on) };
    }

    fn bias(&mut self, on: bool) {
        self.cur.bias = on;
        // SAFETY: recording into a live command buffer.
        unsafe { self.device.cmd_set_depth_bias_enable(self.cb, on) };
    }

    fn depth(&mut self, test: bool, write: bool, op: vk::CompareOp) {
        self.cur.depth_test = test;
        self.cur.depth_write = write;
        self.cur.depth_compare = op.as_raw();
        // SAFETY: recording into a live command buffer.
        unsafe {
            self.device.cmd_set_depth_test_enable(self.cb, test);
            self.device.cmd_set_depth_write_enable(self.cb, write);
            self.device.cmd_set_depth_compare_op(self.cb, op);
        }
    }

    fn stencil(&mut self, test: bool, ops: [vk::StencilOp; 3], compare: vk::CompareOp, reference: u32) {
        self.cur.stencil_test = test;
        self.cur.stencil = [ops[0].as_raw(), ops[1].as_raw(), ops[2].as_raw(), compare.as_raw()];
        self.cur.stencil_reference = reference;
        // SAFETY: recording into a live command buffer.
        unsafe {
            self.device.cmd_set_stencil_test_enable(self.cb, test);
            self.device.cmd_set_stencil_op(self.cb, vk::StencilFaceFlags::FRONT_AND_BACK, ops[0], ops[1], ops[2], compare);
            self.device.cmd_set_stencil_reference(self.cb, vk::StencilFaceFlags::FRONT_AND_BACK, reference);
        }
    }

    fn note(&mut self) {
        if self.bound < 2 {
            self.seen[self.bound].insert(self.cur.emulated(self.cfg));
            self.deferred_draws += 1;
        }
    }

    fn constants(&self, color: Color, point: [f32; 2], z: f32, mode: i32) {
        // SAFETY: recording into a live command buffer.
        unsafe {
            self.device.cmd_push_constants(
                self.cb,
                self.layout,
                vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
                0,
                &push(color, point, z, mode),
            )
        };
    }

    /// A draw of `count` vertices of the kind `mode` names.
    fn fill(&mut self, color: Color, z: f32, mode: i32, count: u32) {
        self.constants(color, [0.0, 0.0], z, mode);
        self.note();
        // SAFETY: recording into a live command buffer.
        unsafe { self.device.cmd_draw(self.cb, count, 1, 0, 0) };
    }

    fn fill_indexed(&mut self, color: Color, z: f32, count: u32) {
        self.constants(color, [0.0, 0.0], z, 2);
        self.note();
        // SAFETY: recording into a live command buffer.
        unsafe { self.device.cmd_draw_indexed(self.cb, count, 1, 0, 0, 0) };
    }

    fn paint(&mut self, r: Rect, color: Color) {
        for y in r.1..r.1 + r.3 as i32 {
            for x in r.0..r.0 + r.2 as i32 {
                self.expect[(y as u32 * SIZE + x as u32) as usize] = color;
            }
        }
    }
}

/// An unknown structure in a pipeline that names an emulated state fails the creation, and the
/// pipeline is not made.
unsafe fn unknown_structure_is_refused(device: &ash::Device, layout: vk::PipelineLayout, module: vk::ShaderModule) {
    let stages = [vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(module).name(c"main")];
    let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
    let assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
    let mut stranger = vk::PipelineViewportSwizzleStateCreateInfoNV::default();
    let viewport = vk::PipelineViewportStateCreateInfo::default().push_next(&mut stranger);
    let raster = vk::PipelineRasterizationStateCreateInfo::default().line_width(1.0);
    let multisample = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
    let dynamic = [vk::DynamicState::VIEWPORT_WITH_COUNT, vk::DynamicState::SCISSOR_WITH_COUNT, vk::DynamicState::CULL_MODE, vk::DynamicState::RASTERIZER_DISCARD_ENABLE];
    let dynamic = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic);
    let mut rendering = vk::PipelineRenderingCreateInfo::default();
    let info = vk::GraphicsPipelineCreateInfo::default()
        .stages(&stages)
        .vertex_input_state(&vertex_input)
        .input_assembly_state(&assembly)
        .viewport_state(&viewport)
        .rasterization_state(&raster)
        .multisample_state(&multisample)
        .dynamic_state(&dynamic)
        .layout(layout)
        .push_next(&mut rendering);
    // SAFETY: valid arguments.
    let r = unsafe { device.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None) };
    let (made, error) = r.expect_err("a refusal");
    assert_eq!(error, vk::Result::ERROR_FEATURE_NOT_PRESENT);
    assert_eq!(made, vec![vk::Pipeline::null()]);
}

fn run(hidden: &[&str], version: u32, cfg: Cfg) {
    let unvalidated = std::env::var_os("ADAPTER_TEST_UNVALIDATED").is_some();
    // SAFETY: loads the system loader.
    let loader = unsafe { ash::Entry::load() }.expect("a Vulkan loader");
    let mask = Mask {
        max_version: version,
        hidden_extensions: hidden.iter().map(|s| s.to_string()).collect(),
        ..Mask::default()
    };
    let adapter = install(loader.static_fn().get_instance_proc_addr, mask).expect("an adapter slot");
    // SAFETY: the adapter's entry point is a driver's.
    let entry = unsafe {
        ash::Entry::from_static_fn(ash::StaticFn {
            get_instance_proc_addr: adapter.get_instance_proc_addr(),
        })
    };
    let layer = c"VK_LAYER_KHRONOS_validation";
    // SAFETY: a global command.
    let has_layer = unsafe { entry.enumerate_instance_layer_properties() }
        .unwrap()
        .iter()
        .any(|l| l.layer_name_as_c_str() == Ok(layer));
    assert!(has_layer || unvalidated, "no validation layer: run tests/run.sh (or ADAPTER_TEST_UNVALIDATED=1)");
    let layers: Vec<*const i8> = if has_layer { vec![layer.as_ptr()] } else { vec![] };
    let extensions = [ash::ext::debug_utils::NAME.as_ptr()];
    let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
    let info = vk::InstanceCreateInfo::default()
        .application_info(&app)
        .enabled_layer_names(&layers)
        .enabled_extension_names(&extensions);
    // SAFETY: valid arguments.
    let instance = unsafe { entry.create_instance(&info, None) }.expect("an instance");
    let messages: Messages = Arc::default();
    let debug = ash::ext::debug_utils::Instance::new(&entry, &instance);
    let messenger_info = vk::DebugUtilsMessengerCreateInfoEXT::default()
        .message_severity(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING)
        .message_type(
            vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
        )
        .pfn_user_callback(Some(on_message))
        .user_data(Arc::as_ptr(&messages) as *mut c_void);
    // SAFETY: valid arguments; the messages outlive the messenger.
    let messenger = unsafe { debug.create_debug_utils_messenger(&messenger_info, None) }.unwrap();

    // SAFETY: the instance is live.
    let physical = unsafe { instance.enumerate_physical_devices() }.unwrap();
    let physical = *physical
        .iter()
        .find(|&&p| unsafe { instance.get_physical_device_properties(p) }.device_type == vk::PhysicalDeviceType::CPU)
        .unwrap_or(&physical[0]);

    // The adapter's decision.
    let plan = adapter.plan(physical).expect("a plan");
    assert!(plan.viable, "not viable: {:?}", plan.refusal());
    let expected = |emulated: bool| if emulated { Route::Emulated } else { Route::Extension };
    assert_eq!(plan.extended_dynamic_state, expected(cfg.emu1));
    assert_eq!(plan.extended_dynamic_state2, expected(cfg.emu2));

    // A depth and stencil format the device renders to.
    let depth_stencil = [vk::Format::D32_SFLOAT_S8_UINT, vk::Format::D24_UNORM_S8_UINT]
        .into_iter()
        .find(|&f| {
            // SAFETY: the instance is live.
            unsafe { instance.get_physical_device_format_properties(physical, f) }
                .optimal_tiling_features
                .contains(vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT)
        })
        .expect("a depth and stencil format");
    // SAFETY: the instance is live.
    let multi_viewport = unsafe { instance.get_physical_device_features(physical) }.multi_viewport != 0;

    // SAFETY: the instance is live.
    let family = unsafe { instance.get_physical_device_queue_family_properties(physical) }
        .iter()
        .position(|q| q.queue_flags.contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::TRANSFER))
        .unwrap() as u32;
    let priority = [1.0f32];
    let queues = [vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&priority)];
    let mut want13 = vk::PhysicalDeviceVulkan13Features::default()
        .dynamic_rendering(true)
        .synchronization2(true)
        .maintenance4(true);
    let mut want12 = vk::PhysicalDeviceVulkan12Features::default().timeline_semaphore(true).host_query_reset(true);
    // The consumer may chain the extension's own feature structures: the adapter reports them
    // enabled where it emulates, and keeps them from the driver that has no such extension.
    let mut eds1 = vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT::default();
    let mut eds2 = vk::PhysicalDeviceExtendedDynamicState2FeaturesEXT::default();
    {
        let mut ask = vk::PhysicalDeviceFeatures2::default().push_next(&mut eds1).push_next(&mut eds2);
        // SAFETY: the instance is live.
        unsafe { instance.get_physical_device_features2(physical, &mut ask) };
    }
    assert!(eds1.extended_dynamic_state != 0 && eds2.extended_dynamic_state2 != 0);
    // Fresh structures for the device: the ones above are linked in the query's chain.
    let mut eds1 = vk::PhysicalDeviceExtendedDynamicStateFeaturesEXT::default().extended_dynamic_state(true);
    let mut eds2 = vk::PhysicalDeviceExtendedDynamicState2FeaturesEXT::default().extended_dynamic_state2(true);
    let mut features = vk::PhysicalDeviceFeatures2::default();
    features.features.multi_viewport = vk::Bool32::from(multi_viewport);
    let mut dev_info = vk::DeviceCreateInfo::default()
        .queue_create_infos(&queues)
        .push_next(&mut features)
        .push_next(&mut want12)
        .push_next(&mut want13)
        .push_next(&mut eds1)
        .push_next(&mut eds2);
    // The consumer asks for no extension by name: Vulkan 1.3 has the commands.
    dev_info = dev_info.enabled_extension_names(&[]);
    // SAFETY: valid arguments.
    let device = unsafe { instance.create_device(physical, &dev_info, None) }.expect("a device");

    // SAFETY: the device is live.
    let queue = unsafe { device.get_device_queue(family, 0) };
    // SAFETY: the instance is live.
    let memory = unsafe { instance.get_physical_device_memory_properties(physical) };

    // SAFETY: valid arguments throughout, on the live device.
    unsafe {
        // The target, its depth and stencil, a buffer to read it back and one of indices.
        let image = |format: vk::Format, usage: vk::ImageUsageFlags| {
            let info = vk::ImageCreateInfo::default()
                .image_type(vk::ImageType::TYPE_2D)
                .format(format)
                .extent(vk::Extent3D { width: SIZE, height: SIZE, depth: 1 })
                .mip_levels(1)
                .array_layers(1)
                .samples(vk::SampleCountFlags::TYPE_1)
                .usage(usage)
                .initial_layout(vk::ImageLayout::UNDEFINED);
            let image = device.create_image(&info, None).unwrap();
            let r = device.get_image_memory_requirements(image);
            let mem = device
                .allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(r.size)
                        .memory_type_index(find_type(&memory, r.memory_type_bits, vk::MemoryPropertyFlags::empty())),
                    None,
                )
                .unwrap();
            device.bind_image_memory(image, mem, 0).unwrap();
            (image, mem)
        };
        let view = |image: vk::Image, format: vk::Format, aspect: vk::ImageAspectFlags| {
            device
                .create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(image)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(format)
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: aspect,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        }),
                    None,
                )
                .unwrap()
        };
        let buffer = |size: u64, usage: vk::BufferUsageFlags| {
            let b = device.create_buffer(&vk::BufferCreateInfo::default().size(size).usage(usage), None).unwrap();
            let r = device.get_buffer_memory_requirements(b);
            let m = device
                .allocate_memory(
                    &vk::MemoryAllocateInfo::default().allocation_size(r.size).memory_type_index(find_type(
                        &memory,
                        r.memory_type_bits,
                        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                    )),
                    None,
                )
                .unwrap();
            device.bind_buffer_memory(b, m, 0).unwrap();
            (b, m)
        };
        let (color, color_memory) = image(FORMAT, vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC);
        let (depth, depth_memory) = image(depth_stencil, vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT);
        let color_view = view(color, FORMAT, vk::ImageAspectFlags::COLOR);
        let depth_view = view(depth, depth_stencil, vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL);
        let (readback, readback_memory) = buffer(u64::from(SIZE * SIZE * 4), vk::BufferUsageFlags::TRANSFER_DST);
        let (indices, indices_memory) = buffer(64, vk::BufferUsageFlags::INDEX_BUFFER);
        let p = device.map_memory(indices_memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).unwrap().cast::<u16>();
        // A strip of one triangle, a restart, and a second strip of one corner and the next.
        for (k, v) in [0u16, 1, 2, 0xFFFF, 2, 3].into_iter().enumerate() {
            p.add(k).write(v);
        }
        device.unmap_memory(indices_memory);

        // The pipelines. The shader modules go as soon as the pipelines are made, as a runtime
        // that keeps no modules does.
        let vert = device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words(VERT)), None).unwrap();
        let frag = device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&words(FRAG)), None).unwrap();
        let ranges = [vk::PushConstantRange {
            stage_flags: vk::ShaderStageFlags::VERTEX | vk::ShaderStageFlags::FRAGMENT,
            offset: 0,
            size: 32,
        }];
        let layout = device
            .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().push_constant_ranges(&ranges), None)
            .unwrap();
        let make = |topology: vk::PrimitiveTopology, dynamic: &[vk::DynamicState]| {
            let stages = [
                vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vert).name(c"main"),
                vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(frag).name(c"main"),
            ];
            let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
            let assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(topology);
            let none = dynamic.contains(&vk::DynamicState::VIEWPORT);
            let viewports = [vk::Viewport { x: 0.0, y: 0.0, width: SIZE as f32, height: SIZE as f32, min_depth: 0.0, max_depth: 1.0 }];
            let scissors = [vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: SIZE, height: SIZE } }];
            let mut viewport = vk::PipelineViewportStateCreateInfo::default();
            if none {
                viewport = viewport.viewports(&viewports).scissors(&scissors);
            }
            let raster = vk::PipelineRasterizationStateCreateInfo::default()
                .line_width(1.0)
                .front_face(vk::FrontFace::CLOCKWISE);
            let multisample = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
            let depth_state = vk::PipelineDepthStencilStateCreateInfo::default();
            let attachments = [vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::RGBA)];
            let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&attachments);
            let dynamic_info = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(dynamic);
            let formats = [FORMAT];
            let mut rendering = vk::PipelineRenderingCreateInfo::default()
                .color_attachment_formats(&formats)
                .depth_attachment_format(depth_stencil)
                .stencil_attachment_format(depth_stencil);
            let info = vk::GraphicsPipelineCreateInfo::default()
                .stages(&stages)
                .vertex_input_state(&vertex_input)
                .input_assembly_state(&assembly)
                .viewport_state(&viewport)
                .rasterization_state(&raster)
                .multisample_state(&multisample)
                .depth_stencil_state(&depth_state)
                .color_blend_state(&blend)
                .dynamic_state(&dynamic_info)
                .layout(layout)
                .push_next(&mut rendering);
            device.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None).unwrap()[0]
        };
        use vk::DynamicState as D;
        let all = [
            D::VIEWPORT_WITH_COUNT,
            D::SCISSOR_WITH_COUNT,
            D::CULL_MODE,
            D::FRONT_FACE,
            D::PRIMITIVE_TOPOLOGY,
            D::PRIMITIVE_RESTART_ENABLE,
            D::RASTERIZER_DISCARD_ENABLE,
            D::DEPTH_BIAS_ENABLE,
            D::DEPTH_TEST_ENABLE,
            D::DEPTH_WRITE_ENABLE,
            D::DEPTH_COMPARE_OP,
            D::STENCIL_TEST_ENABLE,
            D::STENCIL_OP,
            D::STENCIL_COMPARE_MASK,
            D::STENCIL_WRITE_MASK,
            D::STENCIL_REFERENCE,
            D::DEPTH_BIAS,
            D::BLEND_CONSTANTS,
        ];
        let triangles = make(vk::PrimitiveTopology::TRIANGLE_LIST, &all);
        let points = make(vk::PrimitiveTopology::POINT_LIST, &all);
        let plain = make(vk::PrimitiveTopology::TRIANGLE_LIST, &[D::VIEWPORT, D::SCISSOR]);
        if cfg.emu1 || cfg.emu2 {
            unknown_structure_is_refused(&device, layout, vert);
        }
        device.destroy_shader_module(vert, None);
        device.destroy_shader_module(frag, None);
        if cfg.emu1 && cfg.emu2 {
            // Both of the pipelines that name emulated states are the adapter's, not the driver's.
            let stats = adapter.eds_stats(device.handle()).expect("the emulation's counters");
            assert_eq!(stats.deferred, 2);
            assert_eq!(stats.variants, 0, "no pipeline is made before a draw");
        }

        let pool = device
            .create_command_pool(
            &vk::CommandPoolCreateInfo::default()
                .queue_family_index(family)
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER),
            None,
        )
            .unwrap();
        let cb = device
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default().command_pool(pool).command_buffer_count(1),
            )
            .unwrap()[0];
        device
            .begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))
            .unwrap();
        let barrier = |image: vk::Image, aspect: vk::ImageAspectFlags, new: vk::ImageLayout, dst: vk::PipelineStageFlags2, access: vk::AccessFlags2| {
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::TOP_OF_PIPE)
                .dst_stage_mask(dst)
                .dst_access_mask(access)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(new)
                .image(image)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask: aspect,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: 1,
                })
        };
        let barriers = [
            barrier(
                color,
                vk::ImageAspectFlags::COLOR,
                vk::ImageLayout::ATTACHMENT_OPTIMAL,
                vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags2::COLOR_ATTACHMENT_WRITE,
            ),
            barrier(
                depth,
                vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL,
                vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
                vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_READ | vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
            ),
        ];
        device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&barriers));
        let color_attachment = [vk::RenderingAttachmentInfo::default()
            .image_view(color_view)
            .image_layout(vk::ImageLayout::ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(vk::ClearValue { color: vk::ClearColorValue { float32: [0.0; 4] } })];
        let depth_stencil_clear = vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 } };
        let depth_attachment = vk::RenderingAttachmentInfo::default()
            .image_view(depth_view)
            .image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::DONT_CARE)
            .clear_value(depth_stencil_clear);
        let rendering = vk::RenderingInfo::default()
            .render_area(vk::Rect2D { offset: vk::Offset2D { x: 0, y: 0 }, extent: vk::Extent2D { width: SIZE, height: SIZE } })
            .layer_count(1)
            .color_attachments(&color_attachment)
            .depth_attachment(&depth_attachment)
            .stencil_attachment(&depth_attachment);
        device.cmd_begin_rendering(cb, &rendering);
        device.cmd_bind_index_buffer(cb, indices, 0, vk::IndexType::UINT16);

        let mut rec = Rec {
            device: &device,
            cb,
            layout,
            pipelines: [triangles, points, plain],
            cfg,
            cur: Cur {
                cull: vk::CullModeFlags::NONE.as_raw(),
                front: vk::FrontFace::CLOCKWISE.as_raw(),
                topology: vk::PrimitiveTopology::TRIANGLE_LIST.as_raw(),
                restart: false,
                discard: false,
                bias: false,
                depth_test: false,
                depth_write: false,
                depth_compare: vk::CompareOp::ALWAYS.as_raw(),
                stencil_test: false,
                stencil: [
                    vk::StencilOp::KEEP.as_raw(),
                    vk::StencilOp::KEEP.as_raw(),
                    vk::StencilOp::KEEP.as_raw(),
                    vk::CompareOp::ALWAYS.as_raw(),
                ],
                viewports: 1,
                stencil_reference: 0,
            },
            rect: (0, 0, SIZE, SIZE),
            seen: [HashSet::new(), HashSet::new()],
            deferred_draws: 0,
            bound: 0,
            expect: vec![BG; (SIZE * SIZE) as usize],
            multi_viewport,
        };
        use vk::CompareOp as Cmp;
        use vk::CullModeFlags as Cull;
        use vk::FrontFace as Front;
        use vk::PrimitiveTopology as Topo;
        use vk::StencilOp as Sop;
        rec.bind(0);

        // Row 0 and (0, 1): cull modes and front faces. The triangle is clockwise on the screen.
        rec.scissor(cell(0, 0));
        rec.fill(A, 0.0, 0, 3);
        rec.paint(cell(0, 0), A);
        rec.cull(Cull::BACK, Front::CLOCKWISE);
        rec.scissor(cell(1, 0));
        rec.fill(A, 0.0, 0, 3);
        rec.paint(cell(1, 0), A);
        rec.cull(Cull::BACK, Front::COUNTER_CLOCKWISE);
        rec.scissor(cell(2, 0));
        rec.fill(A, 0.0, 0, 3);
        rec.cull(Cull::FRONT, Front::CLOCKWISE);
        rec.scissor(cell(3, 0));
        rec.fill(A, 0.0, 0, 3);
        rec.cull(Cull::FRONT, Front::COUNTER_CLOCKWISE);
        rec.scissor(cell(0, 1));
        rec.fill(A, 0.0, 0, 3);
        rec.paint(cell(0, 1), A);
        rec.cull(Cull::NONE, Front::CLOCKWISE);

        // (1, 1): rasterizer discard, then a pipeline that names none of the states, which the
        // adapter leaves to the driver, and back.
        rec.discard(true);
        rec.scissor(cell(1, 1));
        rec.fill(A, 0.0, 0, 3);
        rec.discard(false);
        rec.bind(2);
        let viewport = vk::Viewport { x: 0.0, y: 0.0, width: SIZE as f32, height: SIZE as f32, min_depth: 0.0, max_depth: 1.0 };
        device.cmd_set_viewport(cb, 0, &[viewport]);
        device.cmd_set_scissor(
            cb,
            0,
            &[vk::Rect2D { offset: vk::Offset2D { x: 5, y: 5 }, extent: vk::Extent2D { width: 2, height: 2 } }],
        );
        rec.fill(Z, 0.0, 0, 3);
        rec.paint((5, 5, 2, 2), Z);
        rec.bind(0);

        // (2, 1): a point, through the pipeline whose topology is a point list.
        rec.bind(1);
        rec.scissor(cell(2, 1));
        let ndc = |p: i32| (p as f32 + 0.5) / (SIZE as f32 / 2.0) - 1.0;
        rec.constants(A, [ndc(10), ndc(6)], 0.0, 1);
        rec.note();
        device.cmd_draw(cb, 1, 1, 0, 0);
        rec.paint((10, 6, 1, 1), A);
        rec.bind(0);

        // (3, 1): depth bias enabled, and two viewports and two scissors.
        rec.bias(true);
        if multi_viewport {
            rec.viewports(2);
        }
        rec.scissor(cell(3, 1));
        rec.fill(A, 0.0, 0, 3);
        rec.paint(cell(3, 1), A);
        rec.bias(false);
        rec.viewports(1);
        rec.scissor(cell(3, 1));

        // (0, 2): a draw that writes depth, and one the depth test fails.
        rec.scissor(cell(0, 2));
        rec.depth(true, true, Cmp::ALWAYS);
        rec.fill(A, 0.5, 0, 3);
        rec.depth(true, true, Cmp::LESS);
        rec.fill(B, 0.7, 0, 3);
        rec.paint(cell(0, 2), A);
        // (1, 2): a draw that passes but writes no depth, so the next that is nearer than the first
        // passes too.
        rec.scissor(cell(1, 2));
        rec.depth(true, true, Cmp::ALWAYS);
        rec.fill(A, 0.5, 0, 3);
        rec.depth(true, false, Cmp::LESS);
        rec.fill(C, 0.3, 0, 3);
        rec.depth(true, true, Cmp::LESS);
        rec.fill(D, 0.4, 0, 3);
        rec.paint(cell(1, 2), D);
        // (0, 3): equal fails less, and passes less or equal.
        rec.scissor(cell(0, 3));
        rec.depth(true, true, Cmp::LESS);
        rec.fill(A, 0.5, 0, 3);
        rec.fill(B, 0.5, 0, 3);
        rec.depth(true, true, Cmp::LESS_OR_EQUAL);
        rec.fill(C, 0.5, 0, 3);
        rec.paint(cell(0, 3), C);
        rec.depth(false, false, Cmp::ALWAYS);

        // (2, 2) and (3, 2): a quad of four vertices as a list (one triangle, which misses the
        // cells) and as a strip (two, which cover them).
        rec.scissor(cell(2, 2));
        rec.topology(Topo::TRIANGLE_LIST);
        rec.fill(A, 0.0, 2, 4);
        rec.scissor(cell(3, 2));
        rec.fill(B, 0.0, 2, 4);
        rec.topology(Topo::TRIANGLE_STRIP);
        rec.scissor(cell(3, 2));
        rec.fill(A, 0.0, 2, 4);
        rec.paint(cell(3, 2), A);
        // (1, 3) and (2, 3): the strip with a restart index and without.
        rec.scissor(cell(1, 3));
        rec.restart(false);
        rec.fill_indexed(A, 0.0, 6);
        rec.paint(cell(1, 3), A);
        rec.scissor(cell(2, 3));
        rec.restart(true);
        rec.fill_indexed(A, 0.0, 6);
        rec.restart(false);
        rec.topology(Topo::TRIANGLE_LIST);

        // (3, 3): the stencil test, operations and reference.
        rec.scissor(cell(3, 3));
        rec.stencil(true, [Sop::KEEP, Sop::REPLACE, Sop::KEEP], Cmp::ALWAYS, 7);
        rec.fill(A, 0.0, 0, 3);
        rec.stencil(true, [Sop::KEEP, Sop::KEEP, Sop::KEEP], Cmp::EQUAL, 7);
        rec.fill(B, 0.0, 0, 3);
        rec.stencil(true, [Sop::KEEP, Sop::KEEP, Sop::KEEP], Cmp::EQUAL, 3);
        rec.fill(C, 0.0, 0, 3);
        rec.paint(cell(3, 3), B);
        rec.stencil(false, [Sop::KEEP, Sop::KEEP, Sop::KEEP], Cmp::ALWAYS, 0);

        // (0, 0) again: a depth test that fails against the cleared depth leaves the cell as it was.
        rec.scissor(cell(0, 0));
        rec.depth(true, false, Cmp::GREATER);
        rec.fill(B, 0.5, 0, 3);
        rec.depth(false, false, Cmp::ALWAYS);

        device.cmd_end_rendering(cb);
        let to_source = vk::ImageMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
            .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COPY)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
            .old_layout(vk::ImageLayout::ATTACHMENT_OPTIMAL)
            .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
            .image(color)
            .subresource_range(vk::ImageSubresourceRange {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            });
        device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&[to_source]));
        let region = [vk::BufferImageCopy::default()
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D { width: SIZE, height: SIZE, depth: 1 })];
        device.cmd_copy_image_to_buffer(cb, color, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, readback, &region);
        let to_host = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ)];
        device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&to_host));
        device.end_command_buffer(cb).expect("a command buffer the adapter did not poison");

        let fence = device.create_fence(&vk::FenceCreateInfo::default(), None).unwrap();
        let cbs = [cb];
        device.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&cbs)], fence).unwrap();
        device.wait_for_fences(&[fence], true, u64::MAX).unwrap();

        // Every pixel.
        let px = device.map_memory(readback_memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).unwrap() as *const u8;
        let pixels = std::slice::from_raw_parts(px, (SIZE * SIZE * 4) as usize);
        let mut wrong = Vec::new();
        for (i, got) in pixels.chunks(4).enumerate() {
            if got != rec.expect[i] {
                wrong.push(format!("pixel ({}, {}): {:?}, expected {:?}", i as u32 % SIZE, i as u32 / SIZE, got, rec.expect[i]));
            }
        }
        device.unmap_memory(readback_memory);
        assert!(wrong.is_empty(), "{} pixels differ:\n{}", wrong.len(), wrong.join("\n"));

        // The variants: one for each distinct value set of each pipeline, and every other draw
        // found its variant made.
        let (made, reused) = (rec.seen[0].len() as u64 + rec.seen[1].len() as u64, rec.deferred_draws);
        if let Some(stats) = adapter.eds_stats(device.handle()) {
            assert_eq!(stats.deferred, 2);
            assert_eq!(stats.variants, made, "variants made, for {} draws", reused);
            assert_eq!(stats.reused, reused - made);
            assert!(made < reused, "some draws must share a variant");
            eprintln!("emulation: {stats:?} for {reused} draws");
        }

        // Re-recording the buffer starts from no state: a reset and a second recording work, and
        // reuse the variants the first made.
        device.reset_command_buffer(cb, vk::CommandBufferResetFlags::empty()).unwrap();
        device
            .begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT))
            .unwrap();
        let before = adapter.eds_stats(device.handle());
        device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&barriers));
        device.cmd_begin_rendering(cb, &rendering);
        let mut again = Rec {
            device: &device,
            cb,
            layout,
            pipelines: [triangles, points, plain],
            cfg,
            cur: rec.cur,
            rect: (0, 0, SIZE, SIZE),
            seen: [HashSet::new(), HashSet::new()],
            deferred_draws: 0,
            bound: 0,
            expect: Vec::new(),
            multi_viewport,
        };
        again.cur.viewports = 1;
        again.bind(0);
        again.scissor(cell(0, 0));
        again.fill(A, 0.0, 0, 3);
        device.cmd_end_rendering(cb);
        device.end_command_buffer(cb).unwrap();
        if let (Some(before), Some(after)) = (before, adapter.eds_stats(device.handle())) {
            assert_eq!(after.variants, before.variants, "a draw with values seen before makes no pipeline");
            assert_eq!(after.reused, before.reused + 1);
        }

        device.device_wait_idle().unwrap();
        device.destroy_fence(fence, None);
        device.destroy_command_pool(pool, None);
        for p in [triangles, points, plain] {
            device.destroy_pipeline(p, None);
        }
        device.destroy_pipeline_layout(layout, None);
        for (b, m) in [(readback, readback_memory), (indices, indices_memory)] {
            device.destroy_buffer(b, None);
            device.free_memory(m, None);
        }
        for (v, i, m) in [(color_view, color, color_memory), (depth_view, depth, depth_memory)] {
            device.destroy_image_view(v, None);
            device.destroy_image(i, None);
            device.free_memory(m, None);
        }
        device.destroy_device(None);
        debug.destroy_debug_utils_messenger(messenger, None);
        instance.destroy_instance(None);
    }
    let found = messages.lock().unwrap();
    assert!(found.is_empty(), "validation messages:\n{}", found.join("\n---\n"));
}

fn hidden(list: &[&'static str], also_others: bool) -> Vec<&'static str> {
    let mut v = list.to_vec();
    if also_others {
        v.extend(OTHERS);
    }
    v
}

/// Both groups emulated, on top of the extensions for the rest of Vulkan 1.3.
#[test]
fn both_groups_emulated() {
    run(&hidden(&[EDS1, EDS2], false), vk::API_VERSION_1_2, Cfg { emu1: true, emu2: true });
}

/// Both groups emulated, on top of the synchronization 2, dynamic rendering, maintenance 4 and
/// copy commands 2 emulations: variants go through the render pass conversion.
#[test]
fn both_groups_emulated_over_the_other_emulations() {
    run(&hidden(&[EDS1, EDS2], true), vk::API_VERSION_1_2, Cfg { emu1: true, emu2: true });
}

/// The same on a Vulkan 1.1 driver.
#[test]
fn both_groups_emulated_on_a_1_1_driver() {
    run(&hidden(&[EDS1, EDS2], true), vk::API_VERSION_1_1, Cfg { emu1: true, emu2: true });
}

/// Only the first group is missing: the second is the driver's, and its commands go straight on.
#[test]
fn only_the_first_group_emulated() {
    run(&hidden(&[EDS1], false), vk::API_VERSION_1_2, Cfg { emu1: true, emu2: false });
}

/// Only the second group is missing.
#[test]
fn only_the_second_group_emulated() {
    run(&hidden(&[EDS2], true), vk::API_VERSION_1_2, Cfg { emu1: false, emu2: true });
}
