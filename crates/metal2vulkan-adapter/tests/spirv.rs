//! The SPIR-V rewrite against a real driver (a software one, lavapipe), under the Khronos
//! validation layer.
//!
//! The driver is made to look old: the adapter's mask lowers its version and hides the shader
//! extensions, the instance is made at that version, and the extensions are not enabled. The
//! shaders are SPIR-V 1.5 (as the translator writes them): a compute shader whose shared memory is
//! zero-initialized (`GL_EXT_null_initializer`) and a fragment shader that ends an invocation with
//! `OpTerminateInvocation`. The validation layer checks every module the driver gets against the
//! device's SPIR-V version and features; the pixels and words the shaders write are checked here.
//!
//! Run through `tests/run.sh`, which points the loader at lavapipe and at the layer.

use ash::vk;
use metal2vulkan_adapter::{install, Mask, Route};
use std::ffi::{c_void, CStr};
use std::sync::{Arc, Mutex};

const VERT: &[u8] = include_bytes!("shaders/triangle.vert.spv");
const DISCARD: &[u8] = include_bytes!("shaders/discard.frag.spv");
const ZERO: &[u8] = include_bytes!("shaders/zero_shared.comp.spv");
const NO_INDEX: &[u8] = include_bytes!("shaders/zero_shared_noindex.comp.spv");
const SIZE: u32 = 16;
const GROUPS: u32 = 64;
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

fn mask(version: u32, hidden: &[&str]) -> Mask {
    Mask {
        max_version: version,
        hidden_extensions: hidden.iter().map(|s| s.to_string()).collect(),
        ..Mask::default()
    }
}

const NO_SHADER_EXTENSIONS: [&str; 2] = [
    "VK_KHR_shader_terminate_invocation",
    "VK_KHR_zero_initialize_workgroup_memory",
];

/// What a run expects of the plan.
struct Expect {
    spirv: Route,
    terminate: Route,
    zero_init: Route,
}

struct Ctx {
    /// The system loader, which the adapter's driver entry point lives in: open as long as the device.
    _loader: ash::Entry,
    instance: ash::Instance,
    device: ash::Device,
    family: u32,
    queue: vk::Queue,
    memory: vk::PhysicalDeviceMemoryProperties,
    messages: Messages,
    debug: ash::ext::debug_utils::Instance,
    messenger: vk::DebugUtilsMessengerEXT,
}

fn find_type(props: &vk::PhysicalDeviceMemoryProperties, bits: u32, flags: vk::MemoryPropertyFlags) -> u32 {
    (0..props.memory_type_count)
        .find(|&i| bits & (1 << i) != 0 && props.memory_types[i as usize].property_flags.contains(flags))
        .expect("a memory type")
}

/// A device behind the adapter, made as the runtime makes one: it asks for the two shader features
/// through `VkPhysicalDeviceVulkan13Features`.
fn context(mask: Mask, expect: &Expect) -> Ctx {
    let unvalidated = std::env::var_os("ADAPTER_TEST_UNVALIDATED").is_some();
    // SAFETY: loads the system loader.
    let loader = unsafe { ash::Entry::load() }.expect("a Vulkan loader");
    let adapter = install(loader.static_fn().get_instance_proc_addr, mask).expect("an adapter slot");
    // SAFETY: the adapter's entry point answers as a driver's.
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
    // SAFETY: valid arguments.
    let instance = unsafe {
        entry.create_instance(
            &vk::InstanceCreateInfo::default()
                .application_info(&app)
                .enabled_layer_names(&layers)
                .enabled_extension_names(&extensions),
            None,
        )
    }
    .expect("an instance");
    let messages: Messages = Arc::default();
    let debug = ash::ext::debug_utils::Instance::new(&entry, &instance);
    // SAFETY: valid arguments; the messages outlive the messenger.
    let messenger = unsafe {
        debug.create_debug_utils_messenger(
            &vk::DebugUtilsMessengerCreateInfoEXT::default()
                .message_severity(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING)
                .message_type(
                    vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                        | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION
                        | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE,
                )
                .pfn_user_callback(Some(on_message))
                .user_data(Arc::as_ptr(&messages) as *mut c_void),
            None,
        )
    }
    .unwrap();

    // SAFETY: the instance is live.
    let physical = unsafe { instance.enumerate_physical_devices() }.unwrap();
    let physical = *physical
        .iter()
        .find(|&&p| unsafe { instance.get_physical_device_properties(p) }.device_type == vk::PhysicalDeviceType::CPU)
        .unwrap_or(&physical[0]);
    let plan = adapter.plan(physical).expect("a plan");
    assert!(plan.viable, "not viable: {:?}", plan.refusal());
    assert_eq!(plan.spirv, expect.spirv);
    assert_eq!(plan.shader_terminate_invocation, expect.terminate);
    assert_eq!(plan.zero_initialize_workgroup_memory, expect.zero_init);

    // The two features are reported, through the core structure and through their own.
    let mut f13 = vk::PhysicalDeviceVulkan13Features::default();
    let mut terminate = vk::PhysicalDeviceShaderTerminateInvocationFeatures::default();
    let mut zero = vk::PhysicalDeviceZeroInitializeWorkgroupMemoryFeatures::default();
    let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut f13);
    // SAFETY: the instance is live.
    unsafe { instance.get_physical_device_features2(physical, &mut f2) };
    assert_eq!(f13.shader_terminate_invocation, vk::TRUE);
    assert_eq!(f13.shader_zero_initialize_workgroup_memory, vk::TRUE);
    let mut f2 = vk::PhysicalDeviceFeatures2::default().push_next(&mut terminate).push_next(&mut zero);
    // SAFETY: the instance is live.
    unsafe { instance.get_physical_device_features2(physical, &mut f2) };
    assert_eq!(terminate.shader_terminate_invocation, vk::TRUE);
    assert_eq!(zero.shader_zero_initialize_workgroup_memory, vk::TRUE);

    // SAFETY: the instance is live.
    let family = unsafe { instance.get_physical_device_queue_family_properties(physical) }
        .iter()
        .position(|q| q.queue_flags.contains(vk::QueueFlags::GRAPHICS | vk::QueueFlags::COMPUTE))
        .unwrap() as u32;
    let priority = [1.0f32];
    let queues = [vk::DeviceQueueCreateInfo::default().queue_family_index(family).queue_priorities(&priority)];
    let mut want12 = vk::PhysicalDeviceVulkan12Features::default();
    let mut want13 = vk::PhysicalDeviceVulkan13Features::default()
        .shader_terminate_invocation(true)
        .shader_zero_initialize_workgroup_memory(true);
    let mut want_features = vk::PhysicalDeviceFeatures2::default();
    let info = vk::DeviceCreateInfo::default()
        .queue_create_infos(&queues)
        .push_next(&mut want_features)
        .push_next(&mut want12)
        .push_next(&mut want13);
    // SAFETY: valid arguments.
    let device = unsafe { instance.create_device(physical, &info, None) }.expect("a device");
    // The consumer's chain is as it left it.
    assert_eq!(want13.shader_terminate_invocation, vk::TRUE);
    // SAFETY: the device is live.
    let queue = unsafe { device.get_device_queue(family, 0) };
    // SAFETY: the instance is live.
    let memory = unsafe { instance.get_physical_device_memory_properties(physical) };
    Ctx { _loader: loader, instance, device, family, queue, memory, messages, debug, messenger }
}

impl Ctx {
    /// A host-visible buffer, filled with `fill`.
    fn buffer(&self, size: u64, usage: vk::BufferUsageFlags, fill: u32) -> (vk::Buffer, vk::DeviceMemory, *mut u32) {
        // SAFETY: valid arguments, on the live device.
        unsafe {
            let b = self
                .device
                .create_buffer(&vk::BufferCreateInfo::default().size(size).usage(usage), None)
                .unwrap();
            let r = self.device.get_buffer_memory_requirements(b);
            let m = self
                .device
                .allocate_memory(
                    &vk::MemoryAllocateInfo::default().allocation_size(r.size).memory_type_index(find_type(
                        &self.memory,
                        r.memory_type_bits,
                        vk::MemoryPropertyFlags::HOST_VISIBLE | vk::MemoryPropertyFlags::HOST_COHERENT,
                    )),
                    None,
                )
                .unwrap();
            self.device.bind_buffer_memory(b, m, 0).unwrap();
            let p = self.device.map_memory(m, 0, vk::WHOLE_SIZE, vk::MemoryMapFlags::empty()).unwrap().cast::<u32>();
            for i in 0..(size / 4) as usize {
                *p.add(i) = fill;
            }
            (b, m, p)
        }
    }

    /// Record, submit and wait for one command buffer.
    fn submit(&self, record: impl FnOnce(vk::CommandBuffer)) {
        // SAFETY: valid arguments, on the live device.
        unsafe {
            let pool = self
                .device
                .create_command_pool(&vk::CommandPoolCreateInfo::default().queue_family_index(self.family), None)
                .unwrap();
            let cb = self
                .device
                .allocate_command_buffers(
                    &vk::CommandBufferAllocateInfo::default()
                        .command_pool(pool)
                        .command_buffer_count(1)
                        .level(vk::CommandBufferLevel::PRIMARY),
                )
                .unwrap()[0];
            self.device.begin_command_buffer(cb, &vk::CommandBufferBeginInfo::default()).unwrap();
            record(cb);
            self.device.end_command_buffer(cb).unwrap();
            let fence = self.device.create_fence(&vk::FenceCreateInfo::default(), None).unwrap();
            let cbs = [cb];
            self.device
                .queue_submit(self.queue, &[vk::SubmitInfo::default().command_buffers(&cbs)], fence)
                .unwrap();
            self.device.wait_for_fences(&[fence], true, u64::MAX).unwrap();
            self.device.destroy_fence(fence, None);
            self.device.destroy_command_pool(pool, None);
        }
    }

    fn finish(self) {
        // SAFETY: the objects of the test are destroyed; the device is idle.
        unsafe {
            self.device.device_wait_idle().unwrap();
            self.device.destroy_device(None);
            self.debug.destroy_debug_utils_messenger(self.messenger, None);
            self.instance.destroy_instance(None);
        }
        let found = self.messages.lock().unwrap();
        assert!(found.is_empty(), "validation messages:\n{}", found.join("\n---\n"));
    }

    /// The compute shader: every workgroup reads a neighbour's shared word (which starts at zero),
    /// leaves garbage in shared memory behind, and (`counts`) counts its invocations in a
    /// zero-started word.
    fn compute(&self, code: &[u8], counts: bool) {
        let code = words(code);
        let count = (GROUPS * 64 + GROUPS) as usize;
        let (buffer, memory, out) = self.buffer(count as u64 * 4, vk::BufferUsageFlags::STORAGE_BUFFER, 0xAAAA_AAAA);
        // SAFETY: valid arguments, on the live device.
        unsafe {
            let module = self.device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&code), None).unwrap();
            let bindings = [vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)];
            let set_layout = self
                .device
                .create_descriptor_set_layout(&vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings), None)
                .unwrap();
            let layouts = [set_layout];
            let layout = self
                .device
                .create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default().set_layouts(&layouts), None)
                .unwrap();
            let pipeline = self
                .device
                .create_compute_pipelines(
                    vk::PipelineCache::null(),
                    &[vk::ComputePipelineCreateInfo::default().layout(layout).stage(
                        vk::PipelineShaderStageCreateInfo::default()
                            .stage(vk::ShaderStageFlags::COMPUTE)
                            .module(module)
                            .name(c"main"),
                    )],
                    None,
                )
                .unwrap()[0];
            let sizes = [vk::DescriptorPoolSize::default().ty(vk::DescriptorType::STORAGE_BUFFER).descriptor_count(1)];
            let pool = self
                .device
                .create_descriptor_pool(&vk::DescriptorPoolCreateInfo::default().max_sets(1).pool_sizes(&sizes), None)
                .unwrap();
            let set = self
                .device
                .allocate_descriptor_sets(&vk::DescriptorSetAllocateInfo::default().descriptor_pool(pool).set_layouts(&layouts))
                .unwrap()[0];
            let infos = [vk::DescriptorBufferInfo::default().buffer(buffer).range(vk::WHOLE_SIZE)];
            self.device.update_descriptor_sets(
                &[vk::WriteDescriptorSet::default()
                    .dst_set(set)
                    .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                    .buffer_info(&infos)],
                &[],
            );
            self.submit(|cb| {
                self.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::COMPUTE, pipeline);
                self.device.cmd_bind_descriptor_sets(cb, vk::PipelineBindPoint::COMPUTE, layout, 0, &[set], &[]);
                self.device.cmd_dispatch(cb, GROUPS, 1, 1);
                let barrier = [vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::HOST_READ)];
                self.device.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &barrier,
                    &[],
                    &[],
                );
            });
            let seen = std::slice::from_raw_parts(out, count);
            for g in 0..GROUPS as usize {
                for i in 0..64 {
                    assert_eq!(seen[g * 64 + i], 0, "group {g} invocation {i} read shared memory that was not zero");
                }
            }
            if counts {
                for g in 0..GROUPS as usize {
                    assert_eq!(seen[(GROUPS * 64) as usize + g], 64, "group {g} count");
                }
            }
            self.device.destroy_descriptor_pool(pool, None);
            self.device.destroy_pipeline(pipeline, None);
            self.device.destroy_pipeline_layout(layout, None);
            self.device.destroy_descriptor_set_layout(set_layout, None);
            self.device.destroy_shader_module(module, None);
            self.device.unmap_memory(memory);
            self.device.destroy_buffer(buffer, None);
            self.device.free_memory(memory, None);
        }
    }

    /// The fragment shader ends the invocations of the left half; the right half is written.
    fn fragment(&self) {
        let (vert, frag) = (words(VERT), words(DISCARD));
        let (readback, readback_memory, pixels) =
            self.buffer(u64::from(SIZE * SIZE * 4), vk::BufferUsageFlags::TRANSFER_DST, 0);
        // SAFETY: valid arguments, on the live device.
        unsafe {
            let image = self
                .device
                .create_image(
                    &vk::ImageCreateInfo::default()
                        .image_type(vk::ImageType::TYPE_2D)
                        .format(FORMAT)
                        .extent(vk::Extent3D { width: SIZE, height: SIZE, depth: 1 })
                        .mip_levels(1)
                        .array_layers(1)
                        .samples(vk::SampleCountFlags::TYPE_1)
                        .usage(vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC)
                        .initial_layout(vk::ImageLayout::UNDEFINED),
                    None,
                )
                .unwrap();
            let r = self.device.get_image_memory_requirements(image);
            let image_memory = self
                .device
                .allocate_memory(
                    &vk::MemoryAllocateInfo::default()
                        .allocation_size(r.size)
                        .memory_type_index(find_type(&self.memory, r.memory_type_bits, vk::MemoryPropertyFlags::empty())),
                    None,
                )
                .unwrap();
            self.device.bind_image_memory(image, image_memory, 0).unwrap();
            let view = self
                .device
                .create_image_view(
                    &vk::ImageViewCreateInfo::default()
                        .image(image)
                        .view_type(vk::ImageViewType::TYPE_2D)
                        .format(FORMAT)
                        .subresource_range(vk::ImageSubresourceRange {
                            aspect_mask: vk::ImageAspectFlags::COLOR,
                            base_mip_level: 0,
                            level_count: 1,
                            base_array_layer: 0,
                            layer_count: 1,
                        }),
                    None,
                )
                .unwrap();
            let attachments = [vk::AttachmentDescription::default()
                .format(FORMAT)
                .samples(vk::SampleCountFlags::TYPE_1)
                .load_op(vk::AttachmentLoadOp::CLEAR)
                .store_op(vk::AttachmentStoreOp::STORE)
                .initial_layout(vk::ImageLayout::UNDEFINED)
                .final_layout(vk::ImageLayout::TRANSFER_SRC_OPTIMAL)];
            let refs = [vk::AttachmentReference::default().attachment(0).layout(vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)];
            let subpasses = [vk::SubpassDescription::default()
                .pipeline_bind_point(vk::PipelineBindPoint::GRAPHICS)
                .color_attachments(&refs)];
            let pass = self
                .device
                .create_render_pass(&vk::RenderPassCreateInfo::default().attachments(&attachments).subpasses(&subpasses), None)
                .unwrap();
            let views = [view];
            let framebuffer = self
                .device
                .create_framebuffer(
                    &vk::FramebufferCreateInfo::default().render_pass(pass).attachments(&views).width(SIZE).height(SIZE).layers(1),
                    None,
                )
                .unwrap();
            let vs = self.device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&vert), None).unwrap();
            let fs = self.device.create_shader_module(&vk::ShaderModuleCreateInfo::default().code(&frag), None).unwrap();
            let layout = self.device.create_pipeline_layout(&vk::PipelineLayoutCreateInfo::default(), None).unwrap();
            let stages = [
                vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::VERTEX).module(vs).name(c"main"),
                vk::PipelineShaderStageCreateInfo::default().stage(vk::ShaderStageFlags::FRAGMENT).module(fs).name(c"main"),
            ];
            let vertex_input = vk::PipelineVertexInputStateCreateInfo::default();
            let assembly = vk::PipelineInputAssemblyStateCreateInfo::default().topology(vk::PrimitiveTopology::TRIANGLE_LIST);
            let viewports = [vk::Viewport { x: 0.0, y: 0.0, width: SIZE as f32, height: SIZE as f32, min_depth: 0.0, max_depth: 1.0 }];
            let area = vk::Rect2D { offset: vk::Offset2D::default(), extent: vk::Extent2D { width: SIZE, height: SIZE } };
            let scissors = [area];
            let viewport = vk::PipelineViewportStateCreateInfo::default().viewports(&viewports).scissors(&scissors);
            let raster = vk::PipelineRasterizationStateCreateInfo::default()
                .cull_mode(vk::CullModeFlags::NONE)
                .front_face(vk::FrontFace::COUNTER_CLOCKWISE)
                .line_width(1.0);
            let multisample = vk::PipelineMultisampleStateCreateInfo::default().rasterization_samples(vk::SampleCountFlags::TYPE_1);
            let blends = [vk::PipelineColorBlendAttachmentState::default().color_write_mask(vk::ColorComponentFlags::RGBA)];
            let blend = vk::PipelineColorBlendStateCreateInfo::default().attachments(&blends);
            let pipeline = self
                .device
                .create_graphics_pipelines(
                    vk::PipelineCache::null(),
                    &[vk::GraphicsPipelineCreateInfo::default()
                        .stages(&stages)
                        .vertex_input_state(&vertex_input)
                        .input_assembly_state(&assembly)
                        .viewport_state(&viewport)
                        .rasterization_state(&raster)
                        .multisample_state(&multisample)
                        .color_blend_state(&blend)
                        .layout(layout)
                        .render_pass(pass)],
                    None,
                )
                .unwrap()[0];
            self.submit(|cb| {
                let clear = [vk::ClearValue { color: vk::ClearColorValue { float32: [0.0, 0.0, 0.0, 1.0] } }];
                self.device.cmd_begin_render_pass(
                    cb,
                    &vk::RenderPassBeginInfo::default().render_pass(pass).framebuffer(framebuffer).render_area(area).clear_values(&clear),
                    vk::SubpassContents::INLINE,
                );
                self.device.cmd_bind_pipeline(cb, vk::PipelineBindPoint::GRAPHICS, pipeline);
                self.device.cmd_draw(cb, 3, 1, 0, 0);
                self.device.cmd_end_render_pass(cb);
                let region = [vk::BufferImageCopy::default()
                    .image_subresource(vk::ImageSubresourceLayers {
                        aspect_mask: vk::ImageAspectFlags::COLOR,
                        mip_level: 0,
                        base_array_layer: 0,
                        layer_count: 1,
                    })
                    .image_extent(vk::Extent3D { width: SIZE, height: SIZE, depth: 1 })];
                let to_transfer = [vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::COLOR_ATTACHMENT_WRITE)
                    .dst_access_mask(vk::AccessFlags::TRANSFER_READ)];
                self.device.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &to_transfer,
                    &[],
                    &[],
                );
                self.device.cmd_copy_image_to_buffer(cb, image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, readback, &region);
                let to_host = [vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::HOST_READ)];
                self.device.cmd_pipeline_barrier(
                    cb,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &to_host,
                    &[],
                    &[],
                );
            });
            let bytes = std::slice::from_raw_parts(pixels.cast::<u8>(), (SIZE * SIZE * 4) as usize);
            for (i, px) in bytes.chunks(4).enumerate() {
                let x = i as u32 % SIZE;
                let expected: [u8; 4] = if x < 8 { [0, 0, 0, 255] } else { [255, 128, 64, 255] };
                assert_eq!(px, expected, "pixel {i} (x {x})");
            }
            self.device.destroy_pipeline(pipeline, None);
            self.device.destroy_pipeline_layout(layout, None);
            self.device.destroy_shader_module(vs, None);
            self.device.destroy_shader_module(fs, None);
            self.device.destroy_framebuffer(framebuffer, None);
            self.device.destroy_render_pass(pass, None);
            self.device.destroy_image_view(view, None);
            self.device.destroy_image(image, None);
            self.device.free_memory(image_memory, None);
            self.device.unmap_memory(readback_memory);
            self.device.destroy_buffer(readback, None);
            self.device.free_memory(readback_memory, None);
        }
    }
}

fn run(mask: Mask, expect: Expect) {
    let ctx = context(mask, &expect);
    ctx.compute(ZERO, true);
    ctx.compute(NO_INDEX, false);
    ctx.fragment();
    ctx.finish();
}

/// A Vulkan 1.1 driver with SPIR-V 1.4 and neither shader extension: the modules are lowered from
/// 1.5 to 1.4, the terminate becomes a kill, and the shared memory is zeroed by the shader.
#[test]
fn rewritten_on_a_1_1_driver_without_the_shader_extensions() {
    run(
        mask(vk::API_VERSION_1_1, &NO_SHADER_EXTENSIONS),
        Expect { spirv: Route::Extension, terminate: Route::Emulated, zero_init: Route::Emulated },
    );
}

/// A Vulkan 1.2 driver takes SPIR-V 1.5: only the two features are rewritten.
#[test]
fn rewritten_on_a_1_2_driver_without_the_shader_extensions() {
    run(
        mask(vk::API_VERSION_1_2, &NO_SHADER_EXTENSIONS),
        Expect { spirv: Route::Core, terminate: Route::Emulated, zero_init: Route::Emulated },
    );
}

/// A Vulkan 1.1 driver with the extensions: the driver is asked for the features, and only the
/// version of the modules comes down.
#[test]
fn only_lowered_on_a_1_1_driver_with_the_shader_extensions() {
    run(
        mask(vk::API_VERSION_1_1, &[]),
        Expect { spirv: Route::Extension, terminate: Route::Extension, zero_init: Route::Extension },
    );
}

/// One extension and not the other.
#[test]
fn mixed_on_a_1_2_driver() {
    for hidden in [["VK_KHR_shader_terminate_invocation"], ["VK_KHR_zero_initialize_workgroup_memory"]] {
        let terminate = hidden[0] != "VK_KHR_shader_terminate_invocation";
        let route = |present: bool| if present { Route::Extension } else { Route::Emulated };
        run(
            mask(vk::API_VERSION_1_2, &hidden),
            Expect { spirv: Route::Core, terminate: route(terminate), zero_init: route(!terminate) },
        );
    }
}

/// A Vulkan 1.1 driver without SPIR-V 1.4 cannot take the translator's modules: the adapter does
/// not present Vulkan 1.3, and says why.
#[test]
fn a_1_1_driver_without_spirv_1_4_is_refused() {
    // SAFETY: loads the system loader.
    let loader = unsafe { ash::Entry::load() }.expect("a Vulkan loader");
    let hidden = ["VK_KHR_spirv_1_4"];
    let adapter = install(loader.static_fn().get_instance_proc_addr, mask(vk::API_VERSION_1_1, &hidden)).unwrap();
    // SAFETY: the adapter's entry point answers as a driver's.
    let entry = unsafe {
        ash::Entry::from_static_fn(ash::StaticFn { get_instance_proc_addr: adapter.get_instance_proc_addr() })
    };
    let app = vk::ApplicationInfo::default().api_version(vk::API_VERSION_1_3);
    // SAFETY: valid arguments.
    let instance = unsafe { entry.create_instance(&vk::InstanceCreateInfo::default().application_info(&app), None) }.unwrap();
    // SAFETY: the instance is live.
    let physical = unsafe { instance.enumerate_physical_devices() }.unwrap()[0];
    let plan = adapter.plan(physical).unwrap();
    assert!(!plan.viable);
    assert!(plan.refusal().unwrap().contains("SPIR-V 1.4"), "{:?}", plan.refusal());
    // SAFETY: the instance is live.
    unsafe { instance.destroy_instance(None) };
}
