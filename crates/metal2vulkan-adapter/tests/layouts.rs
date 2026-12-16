//! The adapter's translation of the two layouts Vulkan 1.3 added (`ATTACHMENT_OPTIMAL`,
//! `READ_ONLY_OPTIMAL`) and its answers for texel buffer alignment, against lavapipe under the
//! Khronos validation layer. As in `vulkan13.rs`, the driver is made to look old by the mask, so the
//! layer reports a layout or a command the adapter hands the driver that an old driver does not
//! know.
//!
//! Run through `tests/run.sh`.

use ash::vk;
use metal2vulkan_adapter::{install, Adapter, Mask, Route};
use std::ffi::{c_void, CStr};
use std::sync::{Arc, Mutex};

const VERT: &[u8] = include_bytes!("shaders/triangle.vert.spv");
const FRAG: &[u8] = include_bytes!("shaders/fill.frag.spv");
const SIZE: u32 = 16;
const FORMAT: vk::Format = vk::Format::R8G8B8A8_UNORM;
const DEPTH: vk::Format = vk::Format::D32_SFLOAT;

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

/// An instance made through the adapter, with the validation layer and a message collector.
struct Rig {
    /// Keeps the loader's library mapped.
    _loader: ash::Entry,
    adapter: Adapter,
    instance: ash::Instance,
    debug: ash::ext::debug_utils::Instance,
    messenger: vk::DebugUtilsMessengerEXT,
    messages: Messages,
    physical: vk::PhysicalDevice,
}

fn rig(mask: Mask) -> Rig {
    let unvalidated = std::env::var_os("ADAPTER_TEST_UNVALIDATED").is_some();
    // SAFETY: loads the system loader.
    let loader = unsafe { ash::Entry::load() }.expect("a Vulkan loader");
    let adapter = install(loader.static_fn().get_instance_proc_addr, mask).expect("an adapter slot");
    // SAFETY: the adapter's entry point is a driver's.
    let entry = unsafe {
        ash::Entry::from_static_fn(ash::StaticFn { get_instance_proc_addr: adapter.get_instance_proc_addr() })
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
    let all = unsafe { instance.enumerate_physical_devices() }.unwrap();
    let physical = *all
        .iter()
        .find(|&&p| unsafe { instance.get_physical_device_properties(p) }.device_type == vk::PhysicalDeviceType::CPU)
        .unwrap_or(&all[0]);
    Rig { _loader: loader, adapter, instance, debug, messenger, messages, physical }
}

impl Rig {
    fn finish(self) {
        // SAFETY: nothing of the instance is used after this.
        unsafe {
            self.debug.destroy_debug_utils_messenger(self.messenger, None);
            self.instance.destroy_instance(None);
        }
        let found = self.messages.lock().unwrap();
        assert!(found.is_empty(), "validation messages:\n{}", found.join("\n---\n"));
    }
}

fn find_type(props: &vk::PhysicalDeviceMemoryProperties, bits: u32, flags: vk::MemoryPropertyFlags) -> u32 {
    (0..props.memory_type_count)
        .find(|&i| bits & (1 << i) != 0 && props.memory_types[i as usize].property_flags.contains(flags))
        .expect("a memory type")
}

fn range(aspect: vk::ImageAspectFlags) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange { aspect_mask: aspect, base_mip_level: 0, level_count: 1, base_array_layer: 0, layer_count: 1 }
}

struct Img {
    image: vk::Image,
    view: vk::ImageView,
    memory: vk::DeviceMemory,
}

/// A Vulkan 1.2 driver without synchronization 2, with dynamic rendering through its extension.
fn without_sync2() -> Mask {
    Mask {
        max_version: vk::API_VERSION_1_2,
        hidden_extensions: vec!["VK_KHR_synchronization2".to_string()],
        ..Mask::default()
    }
}

#[test]
fn layouts_are_translated_when_sync2_is_emulated() {
    let rig = rig(without_sync2());
    let (instance, physical) = (&rig.instance, rig.physical);
    let plan = rig.adapter.plan(physical).expect("a plan");
    assert!(plan.viable, "not viable: {:?}", plan.refusal());
    assert_eq!(plan.synchronization2, Route::Emulated);
    assert_eq!(plan.dynamic_rendering, Route::Extension);

    // SAFETY: the instance is live.
    let family = unsafe { instance.get_physical_device_queue_family_properties(physical) }
        .iter()
        .position(|q| q.queue_flags.contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::TRANSFER))
        .unwrap() as u32;
    let priority = [1.0f32];
    let queues = [vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&priority)];
    let mut want13 = vk::PhysicalDeviceVulkan13Features::default().dynamic_rendering(true).synchronization2(true);
    let mut want12 = vk::PhysicalDeviceVulkan12Features::default().timeline_semaphore(true);
    let mut features = vk::PhysicalDeviceFeatures2::default();
    let info = vk::DeviceCreateInfo::default()
        .queue_create_infos(&queues)
        .push_next(&mut features)
        .push_next(&mut want12)
        .push_next(&mut want13);
    // SAFETY: valid arguments.
    let device = unsafe { instance.create_device(physical, &info, None) }.expect("a device");
    // SAFETY: the device is live.
    let queue = unsafe { device.get_device_queue(family, 0) };
    // SAFETY: the instance is live.
    let memory = unsafe { instance.get_physical_device_memory_properties(physical) };

    // SAFETY: valid arguments, on the live device, throughout.
    unsafe {
        let make = |format: vk::Format, usage: vk::ImageUsageFlags, aspect: vk::ImageAspectFlags| -> Img {
            let image = device
                .create_image(
                    &vk::ImageCreateInfo::default()
                        .image_type(vk::ImageType::TYPE_2D)
                        .format(format)
                        .extent(vk::Extent3D { width: SIZE, height: SIZE, depth: 1 })
                        .mip_levels(1)
                        .array_layers(1)
                        .samples(vk::SampleCountFlags::TYPE_1)
                        .usage(usage)
                        .initial_layout(vk::ImageLayout::UNDEFINED),
                    None,
                )
                .unwrap();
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
            let view = device
                .create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(image)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(format)
                        .subresource_range(range(aspect)),
                    None,
                )
                .unwrap();
            Img { image, view, memory: mem }
        };
        let color_usage = vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC | vk::ImageUsageFlags::INPUT_ATTACHMENT | vk::ImageUsageFlags::SAMPLED;
        let depth_usage = vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::SAMPLED;
        let (color, depth) = (vk::ImageAspectFlags::COLOR, vk::ImageAspectFlags::DEPTH);
        let pass_color = make(FORMAT, color_usage, color);
        let pass_depth = make(DEPTH, depth_usage, depth);
        let dyn_color = make(FORMAT, color_usage, color);
        let dyn_depth = make(DEPTH, depth_usage, depth);
        let readback = || {
            let b = device
                .create_buffer(
                    &vk::BufferCreateInfo::default().size(u64::from(SIZE * SIZE * 4)).usage(vk::BufferUsageFlags::TRANSFER_DST),
                    None,
                )
                .unwrap();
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
        let (out_pass, out_pass_memory) = readback();
        let (out_dyn, out_dyn_memory) = readback();

        // A render pass made by vkCreateRenderPass2 with the new layouts everywhere: two
        // subpasses, the second reading the colour as an input attachment.
        let attachments = [
            vk::AttachmentDescription2::default()
                .format(FORMAT)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .final_layout(vk::ImageLayout::ATTACHMENT_OPTIMAL),
            vk::AttachmentDescription2::default()
                .format(DEPTH)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .stencil_load_op(vk::AttachmentLoadOp::DONT_CARE)
                .stencil_store_op(vk::AttachmentStoreOp::DONT_CARE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .final_layout(vk::ImageLayout::READ_ONLY_OPTIMAL),
        ];
        let color_ref = [vk::AttachmentReference2::default()
            .attachment(0)
            .layout(vk::ImageLayout::ATTACHMENT_OPTIMAL)
            .aspect_mask(color)];
        let depth_ref = vk::AttachmentReference2::default()
            .attachment(1)
            .layout(vk::ImageLayout::ATTACHMENT_OPTIMAL)
            .aspect_mask(depth);
        let input_ref = [vk::AttachmentReference2::default()
            .attachment(0)
            .layout(vk::ImageLayout::READ_ONLY_OPTIMAL)
            .aspect_mask(color)];
        let subpasses = [
            vk::SubpassDescription2::default()
                .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
                .color_attachments(&color_ref)
                .depth_stencil_attachment(&depth_ref),
            vk::SubpassDescription2::default()
                .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
                .input_attachments(&input_ref)
                .preserve_attachments(&[1]),
        ];
        let dependencies = [vk::SubpassDependency2::default()
            .src_subpass(0)
            .dst_subpass(1)
            .src_stage_mask(vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT)
            .dst_stage_mask(vk::PipelineStageFlags::FRAGMENT_SHADER)
            .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
            .dst_access_mask(vk::AccessFlags::INPUT_ATTACHMENT_READ)
            .dependency_flags(vk::DependencyFlags::BY_REGION)];
        let render_pass = device
            .create_render_pass2(
                &vk::RenderPassCreateInfo2::default().attachments(&attachments).subpasses(&subpasses).dependencies(&dependencies),
                None,
            )
            .unwrap();
        let framebuffer = device
            .create_framebuffer(
                &vk::FramebufferCreateInfo::default()
                    .render_pass(render_pass)
                    .attachments(&[pass_color.view, pass_depth.view])
                    .width(SIZE)
                    .height(SIZE)
                    .layers(1),
                None,
            )
            .unwrap();

        // The pipelines: one for the render pass, one for dynamic rendering.
        let (v, f) = (words(VERT), words(FRAG));
        let vert = device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&v), None).unwrap();
        let frag = device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&f), None).unwrap();
        let layout = device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None).unwrap();
        let stages = [
            vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vert).name(c"main"),
            vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(frag).name(c"main"),
        ];
        let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
        let assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
        let viewport = vk::PipelineViewportStateCreateInfo::default().viewport_count(1).scissor_count(1);
        let raster = vk::PipelineRasterizationStateCreateInfo::default().line_width(1.0).cull_mode(vk::CullModeFlags::NONE);
        let multisample = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
        let depth_state = vk::PipelineDepthStencilStateCreateInfo::default();
        let blend_attachments = [vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::RGBA)];
        let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blend_attachments);
        let dynamic = [vk::DynamicState::VIEWPORT, vk::DynamicState::SCISSOR];
        let dynamic_state = vk::PipelineDynamicStateCreateInfo::default().dynamic_states(&dynamic);
        let base = || {
            vk::GraphicsPipelineCreateInfo::default()
                .stages(&stages)
                .vertex_input_state(&vertex_input)
                .input_assembly_state(&assembly)
                .viewport_state(&viewport)
                .rasterization_state(&raster)
                .multisample_state(&multisample)
                .depth_stencil_state(&depth_state)
                .color_blend_state(&blend)
                .dynamic_state(&dynamic_state)
                .layout(layout)
        };
        let pipeline_pass = device
            .create_graphics_pipelines(vk::PipelineCache::null(), &[base().render_pass(render_pass).subpass(0)], None)
            .unwrap()[0];
        let formats = [FORMAT];
        let mut rendering = vk::PipelineRenderingCreateInfo::default().color_attachment_formats(&formats).depth_attachment_format(DEPTH);
        let pipeline_dyn = device
            .create_graphics_pipelines(vk::PipelineCache::null(), &[base().push_next(&mut rendering)], None)
            .unwrap()[0];

        // Descriptors with the new layouts: a write, and a template, for a colour and a depth view.
        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::SAMPLED_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        ];
        let set_layout = device.create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None).unwrap();
        let sizes = [vk::DescriptorPoolSize { ty: vk::DescriptorType::SAMPLED_IMAGE, descriptor_count: 4 }];
        let pool = device.create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(2).pool_sizes(&sizes), None).unwrap();
        let sets = device
            .allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&[set_layout, set_layout]))
            .unwrap();
        let read_only = |view: vk::ImageView| vk::DescriptorImageInfo {
            sampler: vk::Sampler::null(),
            image_view: view,
            image_layout: vk::ImageLayout::READ_ONLY_OPTIMAL,
        };
        let color_info = [read_only(dyn_color.view)];
        let depth_info = [read_only(dyn_depth.view)];
        device.update_descriptor_sets(
            &[
                vk::WriteDescriptorSet::default().dst_set(sets[0]).dst_binding(0).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&color_info),
                vk::WriteDescriptorSet::default().dst_set(sets[0]).dst_binding(1).descriptor_type(vk::DescriptorType::SAMPLED_IMAGE).image_info(&depth_info),
            ],
            &[],
        );
        let entries = [
            vk::DescriptorUpdateTemplateEntry {
                dst_binding: 0,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: vk::DescriptorType::SAMPLED_IMAGE,
                offset: 0,
                stride: std::mem::size_of::<vk::DescriptorImageInfo>(),
            },
            vk::DescriptorUpdateTemplateEntry {
                dst_binding: 1,
                dst_array_element: 0,
                descriptor_count: 1,
                descriptor_type: vk::DescriptorType::SAMPLED_IMAGE,
                offset: std::mem::size_of::<vk::DescriptorImageInfo>(),
                stride: std::mem::size_of::<vk::DescriptorImageInfo>(),
            },
        ];
        let template = device
            .create_descriptor_update_template(
                &vk::DescriptorUpdateTemplateCreateInfo::default()
                    .descriptor_update_entries(&entries)
                    .template_type(vk::DescriptorUpdateTemplateType::DESCRIPTOR_SET)
                    .descriptor_set_layout(set_layout),
                None,
            )
            .unwrap();
        let data = [read_only(pass_color.view), read_only(pass_depth.view)];
        device.update_descriptor_set_with_template(sets[1], template, data.as_ptr().cast());
        // The consumer's data is as it left it.
        assert_eq!(data[0].image_layout, vk::ImageLayout::READ_ONLY_OPTIMAL);
        assert_eq!(color_info[0].image_layout, vk::ImageLayout::READ_ONLY_OPTIMAL);

        // The frame.
        let pool_cb = device.create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(family), None).unwrap();
        let cb = device
            .allocate_command_buffers(
                &vk::CommandBufferAllocateInfo::default().command_pool(pool_cb).command_buffer_count(1).level(vk::CommandBufferLevel::PRIMARY),
            )
            .unwrap()[0];
        device.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default()).unwrap();
        let area = vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: SIZE, height: SIZE } };
        let draw = |pipeline: vk::Pipeline| {
            device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipeline);
            device.cmd_set_viewport(cb, 0, &[vk::Viewport { x: 0.0, y: 0.0, width: SIZE as f32, height: SIZE as f32, min_depth: 0.0, max_depth: 1.0 }]);
            device.cmd_set_scissor(cb, 0, &[area]);
            device.cmd_draw(cb, 3, 1, 0, 0);
        };
        let clears = [
            vk::ClearValue { color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] } },
            vk::ClearValue { depth_stencil: vk::ClearDepthStencilValue { depth: 1.0, stencil: 0 } },
        ];
        // The render pass.
        device.cmd_begin_render_pass2(
            cb,
            &vk::RenderPassBeginInfo::default().render_pass(render_pass).framebuffer(framebuffer).render_area(area).clear_values(&clears),
            &vk::SubpassBeginInfo::default().contents(vk::SubpassContents::INLINE),
        );
        draw(pipeline_pass);
        device.cmd_next_subpass2(
            cb,
            &vk::SubpassBeginInfo::default().contents(vk::SubpassContents::INLINE),
            &vk::SubpassEndInfo::default(),
        );
        device.cmd_end_render_pass2(cb, &vk::SubpassEndInfo::default());

        // Dynamic rendering through its extension, with the new layouts in the attachment infos.
        let to_attachment = |image: vk::Image, aspect: vk::ImageAspectFlags, access: vk::AccessFlags2, stage: vk::PipelineStageFlags2| {
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::NONE)
                .dst_stage_mask(stage)
                .dst_access_mask(access)
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(vk::ImageLayout::ATTACHMENT_OPTIMAL)
                .image(image)
                .subresource_range(range(aspect))
        };
        let barriers = [
            to_attachment(dyn_color.image, color, vk::AccessFlags2::COLOR_ATTACHMENT_WRITE, vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT),
            to_attachment(
                dyn_depth.image,
                depth,
                vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE,
                vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
            ),
        ];
        device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&barriers));
        let color_attachment = [vk::RenderingAttachmentInfo::default()
            .image_view(dyn_color.view)
            .image_layout(vk::ImageLayout::ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(clears[0])];
        let depth_attachment = vk::RenderingAttachmentInfo::default()
            .image_view(dyn_depth.view)
            .image_layout(vk::ImageLayout::ATTACHMENT_OPTIMAL)
            .load_op(vk::AttachmentLoadOp::CLEAR)
            .store_op(vk::AttachmentStoreOp::STORE)
            .clear_value(clears[1]);
        let rendering_info = vk::RenderingInfo::default()
            .render_area(area)
            .layer_count(1)
            .color_attachments(&color_attachment)
            .depth_attachment(&depth_attachment);
        device.cmd_begin_rendering(cb, &rendering_info);
        draw(pipeline_dyn);
        device.cmd_end_rendering(cb);
        // The consumer's attachment infos are as it left them.
        assert_eq!(color_attachment[0].image_layout, vk::ImageLayout::ATTACHMENT_OPTIMAL);
        assert_eq!(depth_attachment.image_layout, vk::ImageLayout::ATTACHMENT_OPTIMAL);

        // Both colour images to the copy; the depth ones to a read-only layout.
        let to_source = |image: vk::Image| {
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT)
                .src_access_mask(vk::AccessFlags2::COLOR_ATTACHMENT_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::COPY)
                .dst_access_mask(vk::AccessFlags2::TRANSFER_READ)
                .old_layout(vk::ImageLayout::ATTACHMENT_OPTIMAL)
                .new_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)
                .image(image)
                .subresource_range(range(color))
        };
        let to_read = |image: vk::Image, old: vk::ImageLayout| {
            vk::ImageMemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS)
                .src_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
                .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
                .dst_access_mask(vk::AccessFlags2::SHADER_SAMPLED_READ)
                .old_layout(old)
                .new_layout(vk::ImageLayout::READ_ONLY_OPTIMAL)
                .image(image)
                .subresource_range(range(depth))
        };
        let barriers = [
            to_source(pass_color.image),
            to_source(dyn_color.image),
            // The pass left the depth image read only; the dynamic one is still an attachment.
            to_read(pass_depth.image, vk::ImageLayout::READ_ONLY_OPTIMAL),
            to_read(dyn_depth.image, vk::ImageLayout::ATTACHMENT_OPTIMAL),
        ];
        device.cmd_pipeline_barrier2(cb, &vk::DependencyInfo::default().image_memory_barriers(&barriers));
        let region = [vk::BufferImageCopy {
            image_subresource: vk::ImageSubresourceLayers { aspect_mask: color, mip_level: 0, base_array_layer: 0, layer_count: 1 },
            image_extent: vk::Extent3D { width: SIZE, height: SIZE, depth: 1 },
            ..Default::default()
        }];
        device.cmd_copy_image_to_buffer(cb, pass_color.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, out_pass, &region);
        device.cmd_copy_image_to_buffer(cb, dyn_color.image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, out_dyn, &region);
        device.end_command_buffer(cb).unwrap();
        device.queue_submit(queue, &[vk::SubmitInfo::default().command_buffers(&[cb])], vk::Fence::null()).unwrap();
        device.queue_wait_idle(queue).unwrap();

        for (name, mem) in [("render pass", out_pass_memory), ("dynamic rendering", out_dyn_memory)] {
            let p = device.map_memory(mem, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).unwrap() as *const u8;
            let pixels = std::slice::from_raw_parts(p, (SIZE * SIZE * 4) as usize);
            for (i, px) in pixels.chunks(4).enumerate() {
                assert_eq!(px, [255, 128, 64, 255], "{name}: pixel {i}");
            }
            device.unmap_memory(mem);
        }

        device.device_wait_idle().unwrap();
        device.destroy_command_pool(pool_cb, None);
        device.destroy_descriptor_update_template(template, None);
        device.destroy_descriptor_pool(pool, None);
        device.destroy_descriptor_set_layout(set_layout, None);
        device.destroy_pipeline(pipeline_pass, None);
        device.destroy_pipeline(pipeline_dyn, None);
        device.destroy_pipeline_layout(layout, None);
        device.destroy_shader_module(vert, None);
        device.destroy_shader_module(frag, None);
        device.destroy_framebuffer(framebuffer, None);
        device.destroy_render_pass(render_pass, None);
        for (b, m) in [(out_pass, out_pass_memory), (out_dyn, out_dyn_memory)] {
            device.destroy_buffer(b, None);
            device.free_memory(m, None);
        }
        for t in [&pass_color, &pass_depth, &dyn_color, &dyn_depth] {
            device.destroy_image_view(t.view, None);
            device.destroy_image(t.image, None);
            device.free_memory(t.memory, None);
        }
        device.destroy_device(None);
    }
    rig.finish();
}

/// The texel buffer alignment members of `VkPhysicalDeviceVulkan13Properties` and the limit they
/// stand in for.
fn alignment(rig: &Rig) -> (vk::PhysicalDeviceVulkan13Properties<'static>, vk::DeviceSize) {
    let mut p13 = vk::PhysicalDeviceVulkan13Properties::default();
    let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut p13);
    // SAFETY: the instance is live.
    unsafe { rig.instance.get_physical_device_properties2(rig.physical, &mut p2) };
    let limit = p2.properties.limits.min_texel_buffer_offset_alignment;
    // SAFETY: the chain is dropped with `p2`; only plain members are kept.
    (unsafe { std::mem::transmute::<vk::PhysicalDeviceVulkan13Properties<'_>, vk::PhysicalDeviceVulkan13Properties<'static>>(p13) }, limit)
}

fn plain_device(rig: &Rig) -> ash::Device {
    let priority = [1.0f32];
    let queues = [vk::DeviceQueueCreateInfo::default().queue_family_index(0).queue_priorities(&priority)];
    let mut want13 = vk::PhysicalDeviceVulkan13Features::default().dynamic_rendering(true).synchronization2(true).maintenance4(true);
    let mut want12 = vk::PhysicalDeviceVulkan12Features::default().timeline_semaphore(true);
    let info = vk::DeviceCreateInfo::default().queue_create_infos(&queues).push_next(&mut want12).push_next(&mut want13);
    // SAFETY: valid arguments.
    unsafe { rig.instance.create_device(rig.physical, &info, None) }.expect("a device")
}

/// Without `VK_EXT_texel_buffer_alignment` the properties are the limit and no single-texel
/// relaxation; the feature is never asked of the driver.
#[test]
fn texel_alignment_without_the_extension() {
    let rig = rig(Mask {
        max_version: vk::API_VERSION_1_2,
        hidden_extensions: vec!["VK_EXT_texel_buffer_alignment".to_string()],
        ..Mask::default()
    });
    let (p13, limit) = alignment(&rig);
    assert!(limit > 0);
    assert_eq!(p13.uniform_texel_buffer_offset_alignment_bytes, limit);
    assert_eq!(p13.storage_texel_buffer_offset_alignment_bytes, limit);
    assert_eq!(p13.uniform_texel_buffer_offset_single_texel_alignment, vk::FALSE);
    assert_eq!(p13.storage_texel_buffer_offset_single_texel_alignment, vk::FALSE);
    // A device made on it asks for neither the extension nor its feature (the layer, which hides
    // the extension below the adapter, would report it).
    let device = plain_device(&rig);
    // SAFETY: the device is live.
    unsafe { device.destroy_device(None) };
    rig.finish();
}

/// With it, the properties are the driver's own, and the adapter enables the extension and its
/// feature on the consumer's behalf (the relaxed rules are Vulkan 1.3's): a view at an offset the
/// relaxed rules allow is valid.
#[test]
fn texel_alignment_with_the_extension() {
    let rig = rig(Mask { max_version: vk::API_VERSION_1_2, ..Mask::default() });
    let (p13, limit) = alignment(&rig);
    let mut own = vk::PhysicalDeviceTexelBufferAlignmentProperties::default();
    let mut p2 = vk::PhysicalDeviceProperties2::default().push_next(&mut own);
    // SAFETY: the instance is live.
    unsafe { rig.instance.get_physical_device_properties2(rig.physical, &mut p2) };
    assert_eq!(p13.uniform_texel_buffer_offset_alignment_bytes, own.uniform_texel_buffer_offset_alignment_bytes);
    assert_eq!(p13.storage_texel_buffer_offset_alignment_bytes, own.storage_texel_buffer_offset_alignment_bytes);
    assert_eq!(
        p13.uniform_texel_buffer_offset_single_texel_alignment,
        own.uniform_texel_buffer_offset_single_texel_alignment
    );
    assert!(own.uniform_texel_buffer_offset_alignment_bytes > 0, "the driver reports its alignment");
    eprintln!("texel alignment: {own:?}, limit {limit}");
    let device = plain_device(&rig);
    // SAFETY: the instance is live.
    let instance_memory = unsafe { rig.instance.get_physical_device_memory_properties(rig.physical) };
    // A uniform texel buffer view of 4-byte texels at the smallest offset the relaxed rules allow.
    let bytes = own.uniform_texel_buffer_offset_alignment_bytes;
    let offset = if own.uniform_texel_buffer_offset_single_texel_alignment == vk::TRUE { bytes.min(4) } else { bytes };
    // SAFETY: valid arguments, on the live device.
    unsafe {
        let buffer = device
            .create_buffer(
                &vk::BufferCreateInfo::default().size(4096).usage(vk::BufferUsageFlags::UNIFORM_TEXEL_BUFFER),
                None,
            )
            .unwrap();
        let r = device.get_buffer_memory_requirements(buffer);
        let mem = device
            .allocate_memory(
                &vk::MemoryAllocateInfo::default().allocation_size(r.size).memory_type_index(find_type(
                    &instance_memory,
                    r.memory_type_bits,
                    vk::MemoryPropertyFlags::empty(),
                )),
                None,
            )
            .unwrap();
        device.bind_buffer_memory(buffer, mem, 0).unwrap();
        let view = device
            .create_buffer_view(
                &vk::BufferViewCreateInfo::default().buffer(buffer).format(vk::Format::R32_SFLOAT).offset(offset).range(256),
                None,
            )
            .unwrap();
        device.destroy_buffer_view(view, None);
        device.destroy_buffer(buffer, None);
        device.free_memory(mem, None);
        device.destroy_device(None);
    }
    rig.finish();
}
