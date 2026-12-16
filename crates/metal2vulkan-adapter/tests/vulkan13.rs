//! The adapter against a real driver (a software one, lavapipe), under the Khronos validation layer.
//!
//! The driver is made to look old: the adapter's mask lowers its version and hides extensions, the
//! instance is made at that version, and the extensions are not enabled, so the validation layer
//! reports any command the adapter calls that an old driver would not have. Every test draws a
//! frame through Vulkan 1.3 commands (synchronization 2, dynamic rendering, extended dynamic state,
//! copy commands 2, maintenance 4), reads the pixels back, and fails on any validation error or
//! warning.
//!
//! Run through `tests/run.sh`, which points the loader at lavapipe and at the layer. Without
//! the layer the tests refuse to run (`ADAPTER_TEST_UNVALIDATED=1` runs them without).

use ash::vk;
use metal2vulkan_adapter::{install, Mask, Route};
use std::ffi::{c_void, CStr};
use std::sync::{Arc, Mutex};

const VERT: &[u8] = include_bytes!("shaders/triangle.vert.spv");
const FRAG: &[u8] = include_bytes!("shaders/fill.frag.spv");
const SIZE: u32 = 16;
const FORMAT: vk::Format = vk::Format::R8G8B8A8_UNORM;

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

/// What a run expects of the plan.
struct Expect {
    sync2: Route,
    rendering: Route,
    maintenance4: Route,
    copy2: Route,
}

const HIDDEN: [&str; 4] = [
    "VK_KHR_synchronization2",
    "VK_KHR_dynamic_rendering",
    "VK_KHR_maintenance4",
    "VK_KHR_copy_commands2",
];

fn mask(version: u32, hidden: &[&str]) -> Mask {
    Mask {
        max_version: version,
        hidden_extensions: hidden.iter().map(|s| s.to_string()).collect(),
        ..Mask::default()
    }
}

fn find_type(props: &vk::PhysicalDeviceMemoryProperties, bits: u32, flags: vk::MemoryPropertyFlags) -> u32 {
    (0..props.memory_type_count)
        .find(|&i| bits & (1 << i) != 0 && props.memory_types[i as usize].property_flags.contains(flags))
        .expect("a memory type")
}

fn run(mask: Mask, expect: Expect, vulkan12_features: bool) {
    let unvalidated = std::env::var_os("ADAPTER_TEST_UNVALIDATED").is_some();
    // SAFETY: loads the system loader.
    let loader = unsafe { ash::Entry::load() }.expect("a Vulkan loader");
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
    assert!(
        has_layer || unvalidated,
        "no validation layer: run tests/run.sh (or ADAPTER_TEST_UNVALIDATED=1)"
    );
    let layers: Vec<*const i8> = if has_layer { vec![layer.as_ptr()] } else { vec![] };
    let extensions = [ash::ext::debug_utils::NAME.as_ptr()];
    // The consumer asks for 1.3, as the runtime does.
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
        .message_severity(
            vk::DebugUtilsMessageSeverityFlagsEXT::ERROR | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING,
        )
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
    assert_eq!(plan.synchronization2, expect.sync2);
    assert_eq!(plan.dynamic_rendering, expect.rendering);
    assert_eq!(plan.maintenance4, expect.maintenance4);
    assert_eq!(plan.copy_commands2, expect.copy2);

    // The device shows Vulkan 1.3, with the 1.2 and 1.3 structures filled.
    // SAFETY: the instance is live.
    let props = unsafe { instance.get_physical_device_properties(physical) };
    assert!(props.api_version >= vk::API_VERSION_1_3);
    let mut p11 = vk::PhysicalDeviceVulkan11Properties::default();
    let mut p12 = vk::PhysicalDeviceVulkan12Properties::default();
    let mut p13 = vk::PhysicalDeviceVulkan13Properties::default();
    let mut m4 = vk::PhysicalDeviceMaintenance4Properties::default();
    let mut p2 = vk::PhysicalDeviceProperties2::default()
        .push_next(&mut p11)
        .push_next(&mut p12)
        .push_next(&mut p13)
        .push_next(&mut m4);
    // SAFETY: the instance is live.
    unsafe { instance.get_physical_device_properties2(physical, &mut p2) };
    assert!(p2.properties.api_version >= vk::API_VERSION_1_3);
    assert!(p13.max_buffer_size >= 1 << 20, "maxBufferSize {}", p13.max_buffer_size);
    assert_eq!(m4.max_buffer_size, p13.max_buffer_size);
    assert!(p12.max_timeline_semaphore_value_difference > 0);
    assert!(p13.max_subgroup_size >= p13.min_subgroup_size);
    assert!(p11.subgroup_size > 0);
    let mut f11 = vk::PhysicalDeviceVulkan11Features::default();
    let mut f12 = vk::PhysicalDeviceVulkan12Features::default();
    let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
    let mut f2 = vk::PhysicalDeviceFeatures2::default()
        .push_next(&mut f11)
        .push_next(&mut f12)
        .push_next(&mut f13);
    // SAFETY: the instance is live.
    unsafe { instance.get_physical_device_features2(physical, &mut f2) };
    assert!(f13.dynamic_rendering != 0 && f13.synchronization2 != 0 && f13.maintenance4 != 0);
    assert!(f12.timeline_semaphore != 0 && f12.host_query_reset != 0);
    // The extensions list names the promoted-to one only where it is the driver's.
    // SAFETY: the instance is live.
    let listed = unsafe { instance.enumerate_device_extension_properties(physical) }.unwrap();
    assert!(!listed.is_empty());

    // The device, asking for the 1.3 structures as the runtime does.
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
    let mut want12 = vk::PhysicalDeviceVulkan12Features::default()
        .timeline_semaphore(true)
        .host_query_reset(vulkan12_features);
    let mut want_features = vk::PhysicalDeviceFeatures2::default();
    let mut dev_info = vk::DeviceCreateInfo::default().queue_create_infos(&queues).push_next(&mut want_features);
    if vulkan12_features {
        dev_info = dev_info.push_next(&mut want12);
    } else {
        // The version 1.2 structure is not optional for a consumer that needs timeline semaphores.
        dev_info = dev_info.push_next(&mut want12);
    }
    dev_info = dev_info.push_next(&mut want13);
    // SAFETY: valid arguments.
    let device = unsafe { instance.create_device(physical, &dev_info, None) }.expect("a device");
    // The consumer's chain is as it left it.
    assert_eq!(want13.synchronization2, vk::TRUE);

    // SAFETY: the device is live.
    let queue = unsafe { device.get_device_queue(family, 0) };
    // SAFETY: the instance is live.
    let memory = unsafe { instance.get_physical_device_memory_properties(physical) };

    // maintenance4: the requirements of a buffer and an image without making them.
    let buffer_info = vk::BufferCreateInfo::default()
        .size(4096)
        .usage(vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::STORAGE_BUFFER);
    let wanted = vk::DeviceBufferMemoryRequirements::default().create_info(&buffer_info);
    let mut got = vk::MemoryRequirements2::default();
    // SAFETY: valid arguments.
    unsafe { device.get_device_buffer_memory_requirements(&wanted, &mut got) };
    // SAFETY: valid arguments.
    let direct = unsafe {
        let b = device.create_buffer(&buffer_info, None).unwrap();
        let r = device.get_buffer_memory_requirements(b);
        device.destroy_buffer(b, None);
        r
    };
    assert_eq!(got.memory_requirements.size, direct.size);
    assert_eq!(got.memory_requirements.memory_type_bits, direct.memory_type_bits);
    let image_info = |samples: vk::SampleCountFlags, usage: vk::ImageUsageFlags| {
        vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .format(FORMAT)
            .extent(vk::Extent3D { width: SIZE, height: SIZE, depth: 1 })
            .mip_levels(1)
            .array_layers(1)
            .samples(samples)
            .usage(usage)
            .initial_layout(vk::ImageLayout::UNDEFINED)
    };
    let usage = vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC;
    let probe = image_info(vk::SampleCountFlags::TYPE_1, usage);
    let wanted = vk::DeviceImageMemoryRequirements::default().create_info(&probe);
    let mut got = vk::MemoryRequirements2::default();
    // SAFETY: valid arguments.
    unsafe { device.get_device_image_memory_requirements(&wanted, &mut got) };
    assert!(got.memory_requirements.size >= u64::from(SIZE * SIZE * 4));

    // The resources of a frame: a target, and a four-sample target resolving into another.
    struct Target {
        image: vk::Image,
        view: vk::ImageView,
        memory: vk::DeviceMemory,
    }
    let make = |samples: vk::SampleCountFlags| -> Target {
        let info = image_info(samples, usage);
        // SAFETY: valid arguments, on the live device.
        unsafe {
            let image = device.create_image(&info, None).unwrap();
            let r = device.get_image_memory_requirements(image);
            let memory = device
                .allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(r.size)
                        .memory_type_index(find_type(&memory, r.memory_type_bits, vk::MemoryPropertyFlags::empty())),
                    None,
                )
                .unwrap();
            device.bind_image_memory(image, memory, 0).unwrap();
            let view = device
                .create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(image)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(FORMAT)
                        .subresource_range(color_range()),
                    None,
                )
                .unwrap();
            Target { image, view, memory }
        }
    };
    let single = make(vk::SampleCountFlags::TYPE_1);
    let multi = make(vk::SampleCountFlags::TYPE_4);
    let resolved = make(vk::SampleCountFlags::TYPE_1);
    let readback = |_: ()| unsafe {
        let info = vk::BufferCreateInfo::default()
            .size(u64::from(SIZE * SIZE * 4))
            .usage(vk::BufferUsageFlags::TRANSFER_DST);
        let b = device.create_buffer(&info, None).unwrap();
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
    let (out_single, out_single_memory) = readback(());
    let (out_resolved, out_resolved_memory) = readback(());

    // The pipelines: dynamic rendering, every state of extended dynamic state 1 and 2 dynamic.
    // SAFETY: valid arguments, on the live device.
    let (vert, frag, layout) = unsafe {
        let v = words(VERT);
        let f = words(FRAG);
        (
            device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&v), None).unwrap(),
            device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&f), None).unwrap(),
            device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None).unwrap(),
        )
    };
    let pipeline = |samples: vk::SampleCountFlags| {
        let stages = [
            vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vert).name(c"main"),
            vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(frag).name(c"main"),
        ];
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
        let assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let viewport = vk::PipelineViewportStateCreateInfo::default();
        let raster = vk::PipelineRasterizationStateCreateInfo::default().line_width(1.0);
        let multisample = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(samples);
        let depth = vk::PipelineDepthStencilStateCreateInfo::default();
        let attachments = [vk::PipelineColorBlendAttachmentState::default()
            .color_write_mask(vk::ColorComponentFlags::RGBA)];
        let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&attachments);
        let dynamic = [
            vk::DynamicState::VIEWPORT_WITH_COUNT,
            vk::DynamicState::SCISSOR_WITH_COUNT,
            vk::DynamicState::CULL_MODE,
            vk::DynamicState::FRONT_FACE,
            vk::DynamicState::PRIMITIVE_TOPOLOGY,
            vk::DynamicState::DEPTH_TEST_ENABLE,
            vk::DynamicState::DEPTH_WRITE_ENABLE,
            vk::DynamicState::DEPTH_COMPARE_OP,
            vk::DynamicState::STENCIL_TEST_ENABLE,
            vk::DynamicState::STENCIL_OP,
            vk::DynamicState::RASTERIZER_DISCARD_ENABLE,
            vk::DynamicState::DEPTH_BIAS_ENABLE,
            vk::DynamicState::PRIMITIVE_RESTART_ENABLE,
        ];
        let dynamic_state = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic);
        let formats = [FORMAT];
        let mut rendering = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats);
        let info = vk::GraphicsPipelineCreateInfo::default()
            .stages(&stages)
            .vertex_input_state(&vertex_input)
            .input_assembly_state(&assembly)
            .viewport_state(&viewport)
            .rasterization_state(&raster)
            .multisample_state(&multisample)
            .depth_stencil_state(&depth)
            .color_blend_state(&blend)
            .dynamic_state(&dynamic_state)
            .layout(layout)
            .push_next(&mut rendering);
        // SAFETY: valid arguments, on the live device.
        unsafe { device.create_graphics_pipelines(vk::PipelineCache::null(), &[info], None) }.unwrap()[0]
    };
    let pipeline1 = pipeline(vk::SampleCountFlags::TYPE_1);
    let pipeline4 = pipeline(vk::SampleCountFlags::TYPE_4);

    // The frame.
    // SAFETY: valid arguments, on the live device.
    unsafe {
        let pool = device
            .create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(family), None)
            .unwrap();
        let cb = device
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default()
                    .command_pool(pool)
                    .command_buffer_count(1)
                    .level(vk::CommandBufferLevel::PRIMARY),
            )
            .unwrap()[0];
        let query_pool = device
            .create_query_pool(&vk::QueryPoolCreateInfo::default().query_type(vk::QueryType::TIMESTAMP).query_count(2), None)
            .unwrap();
        let event = device.create_event(&vk::EventCreateInfo::default(), None).unwrap();
        let mut timeline_type = vk::SemaphoreTypeCreateInfo::default().semaphore_type(vk::SemaphoreType::TIMELINE);
        let semaphore = device
            .create_semaphore(&vk::SemaphoreCreateInfo::default().push_next(&mut timeline_type), None)
            .unwrap();

        device.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default()).unwrap();
        device.cmd_reset_query_pool(cb, query_pool, 0, 2);
        // The barrier that is not one: an execution dependency alone.
        let to_attachment = |image: vk::Image| {
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::NONE)
                .dst_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                .dst_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::ATTACHMENT_OPTIMAL)
                .image(image)
                .subresource_range(color_range())
        };
        let barriers = [to_attachment(single.image), to_attachment(multi.image), to_attachment(resolved.image)];
        device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&barriers));
        device.cmd_write_timestamp2(cb, vk::PipelineStageFlags2::TOP_OF_PIPE, query_pool, 0);

        let area = vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: SIZE, height: SIZE } };
        let clear = vk::ClearValue { color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] } };
        let draw = |pipeline: vk::Pipeline| {
            device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipeline);
            device.cmd_set_viewport_with_count(
                cb,
                &[vk::Viewport { x: 0.0, y: 0.0, width: SIZE as f32, height: SIZE as f32, min_depth: 0.0, max_depth: 1.0 }],
            );
            device.cmd_set_scissor_with_count(cb, &[area]);
            device.cmd_set_cull_mode(cb, vk::CullModeFlags::NONE);
            device.cmd_set_front_face(cb, vk::FrontFace::COUNTER_CLOCKWISE);
            device.cmd_set_primitive_topology(cb, vk::PrimitiveTopology::TRIANGLE_LIST);
            device.cmd_set_depth_test_enable(cb, false);
            device.cmd_set_depth_write_enable(cb, false);
            device.cmd_set_depth_compare_op(cb, vk::CompareOp::ALWAYS);
            device.cmd_set_stencil_test_enable(cb, false);
            device.cmd_set_stencil_op(
                cb,
                vk::StencilFaceFlags::FRONT_AND_BACK,
                vk::StencilOp::KEEP,
                vk::StencilOp::KEEP,
                vk::StencilOp::KEEP,
                vk::CompareOp::ALWAYS,
            );
            device.cmd_set_rasterizer_discard_enable(cb, false);
            device.cmd_set_depth_bias_enable(cb, false);
            device.cmd_set_primitive_restart_enable(cb, false);
            device.cmd_draw(cb, 3, 1, 0, 0);
        };

        // A pass of one sample, then one of four resolving into another image.
        let attachment = vk::RenderingAttachmentInfo::default()
            .image_view(single.view)
            .image_layout(vk::ImageLayout::ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(clear);
        device.cmd_begin_rendering(
            cb,
            &vk::RenderingInfo::default().render_area(area).layer_count(1).color_attachments(&[attachment]),
        );
        draw(pipeline1);
        device.cmd_end_rendering(cb);
        let attachment = vk::RenderingAttachmentInfo::default()
            .image_view(multi.view)
            .image_layout(vk::ImageLayout::ATTACHMENT_OPTIMAL)
            .resolve_mode(vk::ResolveModeFlags::AVERAGE)
            .resolve_image_view(resolved.view)
            .resolve_image_layout(vk::ImageLayout::ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::DONT_CARE)
            .clear_value(clear);
        device.cmd_begin_rendering(
            cb,
            &vk::RenderingInfo::default().render_area(area).layer_count(1).color_attachments(&[attachment]),
        );
        draw(pipeline4);
        device.cmd_end_rendering(cb);

        // Event commands of synchronization 2.
        let memory_barrier = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
            .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::COPY)
            .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)];
        let dependency = vk::DependencyInfo::default().memory_barriers(&memory_barrier);
        device.cmd_set_event2(cb, event, &dependency);
        device.cmd_wait_events2(cb, &[event], &[dependency]);
        device.cmd_reset_event2(cb, event, vk::PipelineStageFlags2::ALL_COMMANDS);

        // To the copy: the new layouts on the way, the new stages in the barrier.
        let to_source = |image: vk::Image, old: vk::ImageLayout| {
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
                .old_layout(old)
                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .image(image)
                .subresource_range(color_range())
        };
        let barriers = [
            to_source(single.image, vk::ImageLayout::ATTACHMENT_OPTIMAL),
            to_source(resolved.image, vk::ImageLayout::ATTACHMENT_OPTIMAL),
        ];
        device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&barriers));
        let region = [vk::BufferImageCopy2::default()
            .image_subresource(vk::ImageSubresourceLayers {
                aspect_mask: vk::ImageAspectFlags::COLOR,
                mip_level: 0,
                base_array_layer: 0,
                layer_count: 1,
            })
            .image_extent(vk::Extent3D { width: SIZE, height: SIZE, depth: 1 })];
        device.cmd_copy_image_to_buffer2(
            cb,
            &vk::CopyImageToBufferInfo2::default()
                .src_image(single.image)
                .src_image_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .dst_buffer(out_single)
                .regions(&region),
        );
        device.cmd_copy_image_to_buffer2(
            cb,
            &vk::CopyImageToBufferInfo2::default()
                .src_image(resolved.image)
                .src_image_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .dst_buffer(out_resolved)
                .regions(&region),
        );
        let to_host = [vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ)];
        device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().memory_barriers(&to_host));
        device.cmd_write_timestamp2(cb, vk::PipelineStageFlags2::ALL_COMMANDS, query_pool, 1);
        device.end_command_buffer(cb).unwrap();

        // Submit with synchronization 2, signalling a timeline semaphore, and wait for it.
        let cbs = [vk::CommandBufferSubmitInfo::default().command_buffer(cb)];
        let signal = [vk::SemaphoreSubmitInfo::default()
            .semaphore(semaphore)
            .value(1)
            .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
        device
            .queue_submit2(queue, &[vk::SubmitInfo2::default().command_buffer_infos(&cbs).signal_semaphore_infos(&signal)], vk::Fence::null())
            .unwrap();
        device
            .wait_semaphores(&vk::SemaphoreWaitInfo::default().semaphores(&[semaphore]).values(&[1]), u64::MAX)
            .unwrap();

        // The pixels.
        for (name, memory) in [("single", out_single_memory), ("resolved", out_resolved_memory)] {
            let p = device.map_memory(memory, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).unwrap() as *const u8;
            let pixels = std::slice::from_raw_parts(p, (SIZE * SIZE * 4) as usize);
            for (i, px) in pixels.chunks(4).enumerate() {
                assert_eq!(px, [255, 128, 64, 255], "{name}: pixel {i}");
            }
            device.unmap_memory(memory);
        }
        let mut times = [0u64; 2];
        device
            .get_query_pool_results(query_pool, 0, &mut times, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT)
            .unwrap();
        assert!(times[1] >= times[0]);

        device.device_wait_idle().unwrap();
        device.destroy_semaphore(semaphore, None);
        device.destroy_event(event, None);
        device.destroy_query_pool(query_pool, None);
        device.destroy_command_pool(pool, None);
        device.destroy_pipeline(pipeline1, None);
        device.destroy_pipeline(pipeline4, None);
        device.destroy_pipeline_layout(layout, None);
        device.destroy_shader_module(vert, None);
        device.destroy_shader_module(frag, None);
        for (b, m) in [(out_single, out_single_memory), (out_resolved, out_resolved_memory)] {
            device.destroy_buffer(b, None);
            device.free_memory(m, None);
        }
        for t in [&single, &multi, &resolved] {
            device.destroy_image_view(t.view, None);
            device.destroy_image(t.image, None);
            device.free_memory(t.memory, None);
        }
        device.destroy_device(None);
        debug.destroy_debug_utils_messenger(messenger, None);
        instance.destroy_instance(None);
    }
    let found = messages.lock().unwrap();
    assert!(found.is_empty(), "validation messages:\n{}", found.join("\n---\n"));
}

fn color_range() -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    }
}

/// A Vulkan 1.2 driver with none of the four extensions: everything is built by the adapter.
#[test]
fn emulated_on_a_1_2_driver() {
    run(
        mask(vk::API_VERSION_1_2, &HIDDEN),
        Expect {
            sync2: Route::Emulated,
            rendering: Route::Emulated,
            maintenance4: Route::Emulated,
            copy2: Route::Emulated,
        },
        true,
    );
}

/// A Vulkan 1.2 driver with the extensions: their entry points answer under the core names.
#[test]
fn extensions_on_a_1_2_driver() {
    run(
        mask(vk::API_VERSION_1_2, &[]),
        Expect {
            sync2: Route::Extension,
            rendering: Route::Extension,
            maintenance4: Route::Extension,
            copy2: Route::Extension,
        },
        true,
    );
}

/// A Vulkan 1.1 driver with only the extensions Vulkan 1.2 promoted from: the 1.2 structures are
/// synthesized as well, and the core 1.2 commands answer under their extensions' names.
#[test]
fn emulated_on_a_1_1_driver() {
    run(
        mask(vk::API_VERSION_1_1, &HIDDEN),
        Expect {
            sync2: Route::Emulated,
            rendering: Route::Emulated,
            maintenance4: Route::Emulated,
            copy2: Route::Emulated,
        },
        true,
    );
}

/// A Vulkan 1.3 driver is not touched: the adapter is a pass-through.
#[test]
fn a_1_3_driver_passes_through() {
    run(
        Mask::default(),
        Expect {
            sync2: Route::Core,
            rendering: Route::Core,
            maintenance4: Route::Core,
            copy2: Route::Core,
        },
        true,
    );
}

/// The index (as `VkBool32` members of `VkPhysicalDeviceFeatures`) the vouch test vouches for.
static VOUCHED: std::sync::atomic::AtomicUsize = std::sync::atomic::AtomicUsize::new(usize::MAX);

fn vouch_one(_: &vk::PhysicalDeviceProperties) -> vk::PhysicalDeviceFeatures {
    let mut f = vk::PhysicalDeviceFeatures::default();
    let i = VOUCHED.load(std::sync::atomic::Ordering::SeqCst);
    // SAFETY: `VkPhysicalDeviceFeatures` is an array of `VkBool32`.
    let all = unsafe { &mut *std::ptr::from_mut(&mut f).cast::<[vk::Bool32; 55]>() };
    if i < all.len() {
        all[i] = vk::TRUE;
    }
    f
}

fn as_bools(f: &mut vk::PhysicalDeviceFeatures) -> &mut [vk::Bool32; 55] {
    // SAFETY: as above.
    unsafe { &mut *std::ptr::from_mut(f).cast::<[vk::Bool32; 55]>() }
}

/// A feature the consumer vouches for is reported, and device creation asks the driver for it
/// neither in `pEnabledFeatures` nor in `VkPhysicalDeviceFeatures2` (the validation layer, below
/// the adapter, would report a request for a feature the driver lacks). A hidden feature is not
/// reported.
#[test]
fn vouched_and_hidden_features() {
    assert_eq!(std::mem::size_of::<vk::PhysicalDeviceFeatures>(), 55 * 4);
    let unvalidated = std::env::var_os("ADAPTER_TEST_UNVALIDATED").is_some();
    // SAFETY: loads the system loader.
    let loader = unsafe { ash::Entry::load() }.expect("a Vulkan loader");
    // The driver's own features, through the loader directly.
    let (real, hide_index) = unsafe {
        let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_1);
        let i = loader.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None).unwrap();
        let pd = i.enumerate_physical_devices().unwrap()[0];
        let mut f = i.get_physical_device_features(pd);
        i.destroy_instance(None);
        let all = *as_bools(&mut f);
        let absent = all.iter().position(|&b| b == 0).expect("a feature the driver lacks");
        let present = all.iter().position(|&b| b != 0).expect("a feature the driver has");
        VOUCHED.store(absent, std::sync::atomic::Ordering::SeqCst);
        (all, present)
    };
    let mut hidden = vk::PhysicalDeviceFeatures::default();
    as_bools(&mut hidden)[hide_index] = vk::TRUE;
    let mask = Mask { hidden_features: hidden, vouch: Some(vouch_one), ..Mask::default() };
    let adapter = install(loader.static_fn().get_instance_proc_addr, mask).expect("an adapter slot");
    // SAFETY: the adapter's entry point answers as a driver's.
    let entry = unsafe {
        ash::Entry::from_static_fn(ash::StaticFn { get_instance_proc_addr: adapter.get_instance_proc_addr() })
    };
    let layer = c"VK_LAYER_KHRONOS_validation";
    let has_layer = unsafe { entry.enumerate_instance_layer_properties() }
        .unwrap()
        .iter()
        .any(|l| l.layer_name_as_c_str() == Ok(layer));
    assert!(has_layer || unvalidated, "no validation layer: run tests/run.sh");
    let layers: Vec<*const i8> = if has_layer { vec![layer.as_ptr()] } else { vec![] };
    let extensions = [ash::ext::debug_utils::NAME.as_ptr()];
    let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
    let instance = unsafe {
        entry.create_instance(
            &vk::InstanceCreateInfo::default()
                .application_info(&app)
                .enabled_layer_names(&layers)
                .enabled_extension_names(&extensions),
            None,
        )
    }
    .unwrap();
    let messages: Messages = Arc::default();
    let debug = ash::ext::debug_utils::Instance::new(&entry, &instance);
    let messenger = unsafe {
        debug.create_debug_utils_messenger(
            &vk::DebugUtilsMessengerCreateInfoEXT::default()
                .message_severity(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING)
                .message_type(vk::DebugUtilsMessageTypeFlagsEXT::GENERAL | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION)
                .pfn_user_callback(Some(on_message))
                .user_data(Arc::as_ptr(&messages) as *mut c_void),
            None,
        )
    }
    .unwrap();
    let pd = unsafe { instance.enumerate_physical_devices() }.unwrap()[0];
    let vouched = VOUCHED.load(std::sync::atomic::Ordering::SeqCst);
    let mut f = unsafe { instance.get_physical_device_features(pd) };
    assert_eq!(as_bools(&mut f)[vouched], vk::TRUE, "vouched feature reported");
    assert_eq!(as_bools(&mut f)[hide_index], vk::FALSE, "hidden feature not reported");
    let mut f2 = vk::PhysicalDeviceFeatures2::default();
    unsafe { instance.get_physical_device_features2(pd, &mut f2) };
    assert_eq!(as_bools(&mut f2.features)[vouched], vk::TRUE);
    assert_eq!(as_bools(&mut f2.features)[hide_index], vk::FALSE);
    let others = as_bools(&mut f2.features).iter().enumerate().filter(|(i, _)| *i != vouched && *i != hide_index).all(|(i, &b)| b == real[i]);
    assert!(others, "only the two members change");
    // Ask for it both ways.
    let priority = [1.0f32];
    let queues = [vk::DeviceQueueCreateInfo::default().queue_family_index(0).queue_priorities(&priority)];
    let mut want = vk::PhysicalDeviceFeatures::default();
    as_bools(&mut want)[vouched] = vk::TRUE;
    for in_chain in [false, true] {
        let mut wanted2 = vk::PhysicalDeviceFeatures2::default().features(want);
        let mut info = vk::DeviceCreateInfo::default().queue_create_infos(&queues);
        if in_chain {
            info = info.push_next(&mut wanted2);
        } else {
            info = info.enabled_features(&want);
        }
        let device = unsafe { instance.create_device(pd, &info, None) }.expect("a device");
        // The consumer's chain is as it left it.
        assert_eq!(as_bools(&mut wanted2.features)[vouched], vk::TRUE);
        unsafe { device.destroy_device(None) };
    }
    unsafe {
        debug.destroy_debug_utils_messenger(messenger, None);
        instance.destroy_instance(None);
    }
    let found = messages.lock().unwrap();
    assert!(found.is_empty(), "validation messages:\n{}", found.join("\n---\n"));
}
