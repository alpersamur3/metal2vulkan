//! The Vulkan 1.2 and 1.3 feature and property structures of a driver that has only the extension
//! structures they were made from. A feature of the core structure is the same member, under the
//! same name, of the structure of the extension it was promoted from (the specification lists the
//! promotion), so reading and writing them is a copy of member to member.

use crate::chain::Node;
use ash::vk;
use std::collections::BTreeSet;

/// A set of extension feature structures, and the members each holds of a core structure `$v`.
macro_rules! feature_set {
    ($set:ident for $v:ty { $( $f:ident : $t:ty = $ext:literal => [$($m:ident),+] ),+ $(,)? }) => {
        /// The extension structures, kept at fixed addresses (`Box`) while they are chained.
        pub struct $set {
            $( pub $f: $t, )+
        }

        impl $set {
            /// Zeroed structures.
            pub fn new() -> Box<$set> {
                Box::new($set { $( $f: <$t>::default(), )+ })
            }

            /// Chain the structures whose extension `want` accepts; the first link.
            pub fn link(&mut self, want: &dyn Fn(&str) -> bool) -> *mut Node {
                let mut head: *mut Node = std::ptr::null_mut();
                $(
                    if want($ext) {
                        self.$f.p_next = head.cast();
                        head = std::ptr::from_mut(&mut self.$f).cast();
                    }
                )+
                head
            }

            /// The names of the extensions listed here.
            pub fn names() -> &'static [&'static str] {
                &[ $( $ext, )+ ]
            }

            /// Copy what the structures read into the core structure.
            pub fn read_into(&self, v: &mut $v) {
                $( $( v.$m = self.$f.$m; )+ )+
            }

            /// Set the structures from what the core structure asks for; the extensions of the
            /// structures that ask for something.
            pub fn set_from(&mut self, v: &$v) -> Vec<&'static str> {
                let mut asked = Vec::new();
                $(
                    $( self.$f.$m = v.$m; )+
                    if false $( || v.$m != 0 )+ {
                        asked.push($ext);
                    }
                )+
                asked
            }

            /// The members of the core structure that are set and that no structure here carries.
            pub fn uncovered(v: &$v, want: &dyn Fn(&str) -> bool) -> Vec<&'static str> {
                let mut out = Vec::new();
                $(
                    if !want($ext) {
                        $( if v.$m != 0 { out.push(stringify!($m)); } )+
                    }
                )+
                out
            }
        }
    };
}

feature_set! { Ext13 for vk::PhysicalDeviceVulkan13Features<'static> {
    dynamic_rendering: vk::PhysicalDeviceDynamicRenderingFeatures<'static> = "VK_KHR_dynamic_rendering" => [dynamic_rendering],
    synchronization2: vk::PhysicalDeviceSynchronization2Features<'static> = "VK_KHR_synchronization2" => [synchronization2],
    maintenance4: vk::PhysicalDeviceMaintenance4Features<'static> = "VK_KHR_maintenance4" => [maintenance4],
    subgroup_size_control: vk::PhysicalDeviceSubgroupSizeControlFeatures<'static> = "VK_EXT_subgroup_size_control" => [subgroup_size_control, compute_full_subgroups],
    image_robustness: vk::PhysicalDeviceImageRobustnessFeatures<'static> = "VK_EXT_image_robustness" => [robust_image_access],
    demote: vk::PhysicalDeviceShaderDemoteToHelperInvocationFeatures<'static> = "VK_EXT_shader_demote_to_helper_invocation" => [shader_demote_to_helper_invocation],
    terminate: vk::PhysicalDeviceShaderTerminateInvocationFeatures<'static> = "VK_KHR_shader_terminate_invocation" => [shader_terminate_invocation],
    zero_init: vk::PhysicalDeviceZeroInitializeWorkgroupMemoryFeatures<'static> = "VK_KHR_zero_initialize_workgroup_memory" => [shader_zero_initialize_workgroup_memory],
    cache_control: vk::PhysicalDevicePipelineCreationCacheControlFeatures<'static> = "VK_EXT_pipeline_creation_cache_control" => [pipeline_creation_cache_control],
    private_data: vk::PhysicalDevicePrivateDataFeatures<'static> = "VK_EXT_private_data" => [private_data],
    inline_uniform: vk::PhysicalDeviceInlineUniformBlockFeatures<'static> = "VK_EXT_inline_uniform_block" => [inline_uniform_block, descriptor_binding_inline_uniform_block_update_after_bind],
    dot_product: vk::PhysicalDeviceShaderIntegerDotProductFeatures<'static> = "VK_KHR_shader_integer_dot_product" => [shader_integer_dot_product],
    astc_hdr: vk::PhysicalDeviceTextureCompressionASTCHDRFeatures<'static> = "VK_EXT_texture_compression_astc_hdr" => [texture_compression_astc_hdr],
} }

feature_set! { Ext12 for vk::PhysicalDeviceVulkan12Features<'static> {
    storage8: vk::PhysicalDevice8BitStorageFeatures<'static> = "VK_KHR_8bit_storage" => [storage_buffer8_bit_access, uniform_and_storage_buffer8_bit_access, storage_push_constant8],
    atomic64: vk::PhysicalDeviceShaderAtomicInt64Features<'static> = "VK_KHR_shader_atomic_int64" => [shader_buffer_int64_atomics, shader_shared_int64_atomics],
    float16_int8: vk::PhysicalDeviceShaderFloat16Int8Features<'static> = "VK_KHR_shader_float16_int8" => [shader_float16, shader_int8],
    indexing: vk::PhysicalDeviceDescriptorIndexingFeatures<'static> = "VK_EXT_descriptor_indexing" => [
        shader_input_attachment_array_dynamic_indexing,
        shader_uniform_texel_buffer_array_dynamic_indexing,
        shader_storage_texel_buffer_array_dynamic_indexing,
        shader_uniform_buffer_array_non_uniform_indexing,
        shader_sampled_image_array_non_uniform_indexing,
        shader_storage_buffer_array_non_uniform_indexing,
        shader_storage_image_array_non_uniform_indexing,
        shader_input_attachment_array_non_uniform_indexing,
        shader_uniform_texel_buffer_array_non_uniform_indexing,
        shader_storage_texel_buffer_array_non_uniform_indexing,
        descriptor_binding_uniform_buffer_update_after_bind,
        descriptor_binding_sampled_image_update_after_bind,
        descriptor_binding_storage_image_update_after_bind,
        descriptor_binding_storage_buffer_update_after_bind,
        descriptor_binding_uniform_texel_buffer_update_after_bind,
        descriptor_binding_storage_texel_buffer_update_after_bind,
        descriptor_binding_update_unused_while_pending,
        descriptor_binding_partially_bound,
        descriptor_binding_variable_descriptor_count,
        runtime_descriptor_array
    ],
    scalar_layout: vk::PhysicalDeviceScalarBlockLayoutFeatures<'static> = "VK_EXT_scalar_block_layout" => [scalar_block_layout],
    imageless: vk::PhysicalDeviceImagelessFramebufferFeatures<'static> = "VK_KHR_imageless_framebuffer" => [imageless_framebuffer],
    ubo_layout: vk::PhysicalDeviceUniformBufferStandardLayoutFeatures<'static> = "VK_KHR_uniform_buffer_standard_layout" => [uniform_buffer_standard_layout],
    subgroup_types: vk::PhysicalDeviceShaderSubgroupExtendedTypesFeatures<'static> = "VK_KHR_shader_subgroup_extended_types" => [shader_subgroup_extended_types],
    depth_stencil_layouts: vk::PhysicalDeviceSeparateDepthStencilLayoutsFeatures<'static> = "VK_KHR_separate_depth_stencil_layouts" => [separate_depth_stencil_layouts],
    host_reset: vk::PhysicalDeviceHostQueryResetFeatures<'static> = "VK_EXT_host_query_reset" => [host_query_reset],
    timeline: vk::PhysicalDeviceTimelineSemaphoreFeatures<'static> = "VK_KHR_timeline_semaphore" => [timeline_semaphore],
    address: vk::PhysicalDeviceBufferDeviceAddressFeatures<'static> = "VK_KHR_buffer_device_address" => [buffer_device_address, buffer_device_address_capture_replay, buffer_device_address_multi_device],
    memory_model: vk::PhysicalDeviceVulkanMemoryModelFeatures<'static> = "VK_KHR_vulkan_memory_model" => [vulkan_memory_model, vulkan_memory_model_device_scope, vulkan_memory_model_availability_visibility_chains],
} }

/// The members of `VkPhysicalDeviceVulkan12Features` that have no structure of their own: an
/// extension with no feature structure, whose listing is the feature.
pub const EXTENSION_ONLY_12: &[(&str, &str)] = &[
    ("sampler_mirror_clamp_to_edge", "VK_KHR_sampler_mirror_clamp_to_edge"),
    ("draw_indirect_count", "VK_KHR_draw_indirect_count"),
    ("sampler_filter_minmax", "VK_EXT_sampler_filter_minmax"),
    ("shader_output_viewport_index", "VK_EXT_shader_viewport_index_layer"),
    ("shader_output_layer", "VK_EXT_shader_viewport_index_layer"),
    // `descriptorIndexing` is the promise of the whole descriptor indexing feature set.
    ("descriptor_indexing", "VK_EXT_descriptor_indexing"),
];

/// Read `v12`'s extension-only members from the listed extensions.
pub fn read_extension_only_12(listed: &BTreeSet<String>, v: &mut vk::PhysicalDeviceVulkan12Features<'_>) {
    let has = |n: &str| listed.contains(n);
    v.sampler_mirror_clamp_to_edge = has("VK_KHR_sampler_mirror_clamp_to_edge").into();
    v.draw_indirect_count = has("VK_KHR_draw_indirect_count").into();
    v.sampler_filter_minmax = has("VK_EXT_sampler_filter_minmax").into();
    let layer = has("VK_EXT_shader_viewport_index_layer");
    v.shader_output_viewport_index = layer.into();
    v.shader_output_layer = layer.into();
    // The set is complete only where every member the extension adds is there.
    v.descriptor_indexing = (has("VK_EXT_descriptor_indexing")
        && v.shader_sampled_image_array_non_uniform_indexing != 0
        && v.descriptor_binding_partially_bound != 0
        && v.runtime_descriptor_array != 0)
        .into();
    v.subgroup_broadcast_dynamic_id = vk::FALSE;
}

/// The extensions an extension-only member that is set names, and the members of it that `listed`
/// does not have.
pub fn extension_only_12(
    v: &vk::PhysicalDeviceVulkan12Features<'_>,
    listed: &BTreeSet<String>,
) -> (Vec<&'static str>, Vec<&'static str>) {
    let set = |name: &str| -> bool {
        match name {
            "sampler_mirror_clamp_to_edge" => v.sampler_mirror_clamp_to_edge != 0,
            "draw_indirect_count" => v.draw_indirect_count != 0,
            "sampler_filter_minmax" => v.sampler_filter_minmax != 0,
            "shader_output_viewport_index" => v.shader_output_viewport_index != 0,
            "shader_output_layer" => v.shader_output_layer != 0,
            "descriptor_indexing" => v.descriptor_indexing != 0,
            _ => false,
        }
    };
    let (mut names, mut missing) = (Vec::new(), Vec::new());
    for (member, ext) in EXTENSION_ONLY_12 {
        if set(member) {
            if listed.contains(*ext) {
                names.push(*ext);
            } else {
                missing.push(*member);
            }
        }
    }
    (names, missing)
}

macro_rules! copy {
    ($dst:expr, $src:expr; $($m:ident),+ $(,)?) => { $( $dst.$m = $src.$m; )+ };
}


/// The core 1.1 feature structures a `VkPhysicalDeviceVulkan11Features` is made of. A Vulkan 1.1
/// driver has all of them (they are core there), but not the combined structure, which is 1.2's.
pub struct Ext11 {
    pub storage16: vk::PhysicalDevice16BitStorageFeatures<'static>,
    pub multiview: vk::PhysicalDeviceMultiviewFeatures<'static>,
    pub pointers: vk::PhysicalDeviceVariablePointersFeatures<'static>,
    pub protected: vk::PhysicalDeviceProtectedMemoryFeatures<'static>,
    pub ycbcr: vk::PhysicalDeviceSamplerYcbcrConversionFeatures<'static>,
    pub draw: vk::PhysicalDeviceShaderDrawParametersFeatures<'static>,
}

impl Ext11 {
    pub fn new() -> Box<Ext11> {
        Box::new(Ext11 {
            storage16: Default::default(),
            multiview: Default::default(),
            pointers: Default::default(),
            protected: Default::default(),
            ycbcr: Default::default(),
            draw: Default::default(),
        })
    }

    pub fn link(&mut self) -> *mut Node {
        let mut head: *mut Node = std::ptr::null_mut();
        macro_rules! add {
            ($f:ident) => {
                self.$f.p_next = head.cast();
                head = std::ptr::from_mut(&mut self.$f).cast();
            };
        }
        add!(storage16);
        add!(multiview);
        add!(pointers);
        add!(protected);
        add!(ycbcr);
        add!(draw);
        head
    }

    pub fn read_into(&self, v: &mut vk::PhysicalDeviceVulkan11Features<'_>) {
        v.storage_buffer16_bit_access = self.storage16.storage_buffer16_bit_access;
        v.uniform_and_storage_buffer16_bit_access = self.storage16.uniform_and_storage_buffer16_bit_access;
        v.storage_push_constant16 = self.storage16.storage_push_constant16;
        v.storage_input_output16 = self.storage16.storage_input_output16;
        v.multiview = self.multiview.multiview;
        v.multiview_geometry_shader = self.multiview.multiview_geometry_shader;
        v.multiview_tessellation_shader = self.multiview.multiview_tessellation_shader;
        v.variable_pointers_storage_buffer = self.pointers.variable_pointers_storage_buffer;
        v.variable_pointers = self.pointers.variable_pointers;
        v.protected_memory = self.protected.protected_memory;
        v.sampler_ycbcr_conversion = self.ycbcr.sampler_ycbcr_conversion;
        v.shader_draw_parameters = self.draw.shader_draw_parameters;
    }

    pub fn set_from(&mut self, v: &vk::PhysicalDeviceVulkan11Features<'_>) {
        self.storage16.storage_buffer16_bit_access = v.storage_buffer16_bit_access;
        self.storage16.uniform_and_storage_buffer16_bit_access = v.uniform_and_storage_buffer16_bit_access;
        self.storage16.storage_push_constant16 = v.storage_push_constant16;
        self.storage16.storage_input_output16 = v.storage_input_output16;
        self.multiview.multiview = v.multiview;
        self.multiview.multiview_geometry_shader = v.multiview_geometry_shader;
        self.multiview.multiview_tessellation_shader = v.multiview_tessellation_shader;
        self.pointers.variable_pointers_storage_buffer = v.variable_pointers_storage_buffer;
        self.pointers.variable_pointers = v.variable_pointers;
        self.protected.protected_memory = v.protected_memory;
        self.ycbcr.sampler_ycbcr_conversion = v.sampler_ycbcr_conversion;
        self.draw.shader_draw_parameters = v.shader_draw_parameters;
    }
}

/// The core 1.1 property structures a `VkPhysicalDeviceVulkan11Properties` is made of.
pub struct Props11 {
    pub id: vk::PhysicalDeviceIDProperties<'static>,
    pub subgroup: vk::PhysicalDeviceSubgroupProperties<'static>,
    pub clipping: vk::PhysicalDevicePointClippingProperties<'static>,
    pub multiview: vk::PhysicalDeviceMultiviewProperties<'static>,
    pub protected: vk::PhysicalDeviceProtectedMemoryProperties<'static>,
    pub maintenance3: vk::PhysicalDeviceMaintenance3Properties<'static>,
}

impl Props11 {
    pub fn new() -> Box<Props11> {
        Box::new(Props11 {
            id: Default::default(),
            subgroup: Default::default(),
            clipping: Default::default(),
            multiview: Default::default(),
            protected: Default::default(),
            maintenance3: Default::default(),
        })
    }

    pub fn link(&mut self) -> *mut Node {
        let mut head: *mut Node = std::ptr::null_mut();
        macro_rules! add {
            ($f:ident) => {
                self.$f.p_next = head.cast();
                head = std::ptr::from_mut(&mut self.$f).cast();
            };
        }
        add!(id);
        add!(subgroup);
        add!(clipping);
        add!(multiview);
        add!(protected);
        add!(maintenance3);
        head
    }

    pub fn write(&self, v: &mut vk::PhysicalDeviceVulkan11Properties<'_>) {
        v.device_uuid = self.id.device_uuid;
        v.driver_uuid = self.id.driver_uuid;
        v.device_luid = self.id.device_luid;
        v.device_node_mask = self.id.device_node_mask;
        v.device_luid_valid = self.id.device_luid_valid;
        v.subgroup_size = self.subgroup.subgroup_size;
        v.subgroup_supported_stages = self.subgroup.supported_stages;
        v.subgroup_supported_operations = self.subgroup.supported_operations;
        v.subgroup_quad_operations_in_all_stages = self.subgroup.quad_operations_in_all_stages;
        v.point_clipping_behavior = self.clipping.point_clipping_behavior;
        v.max_multiview_view_count = self.multiview.max_multiview_view_count;
        v.max_multiview_instance_index = self.multiview.max_multiview_instance_index;
        v.protected_no_fault = self.protected.protected_no_fault;
        v.max_per_set_descriptors = self.maintenance3.max_per_set_descriptors;
        v.max_memory_allocation_size = self.maintenance3.max_memory_allocation_size;
    }
}

/// The extension property structures a core 1.2 property structure is made of.
pub struct Props12 {
    pub driver: vk::PhysicalDeviceDriverProperties<'static>,
    pub float_controls: vk::PhysicalDeviceFloatControlsProperties<'static>,
    pub indexing: vk::PhysicalDeviceDescriptorIndexingProperties<'static>,
    pub resolve: vk::PhysicalDeviceDepthStencilResolveProperties<'static>,
    pub timeline: vk::PhysicalDeviceTimelineSemaphoreProperties<'static>,
    pub minmax: vk::PhysicalDeviceSamplerFilterMinmaxProperties<'static>,
}

impl Props12 {
    /// Zeroed structures.
    pub fn new() -> Box<Props12> {
        Box::new(Props12 {
            driver: Default::default(),
            float_controls: Default::default(),
            indexing: Default::default(),
            resolve: Default::default(),
            timeline: Default::default(),
            minmax: Default::default(),
        })
    }

    /// Chain the structures whose extension `want` accepts.
    pub fn link(&mut self, want: &dyn Fn(&str) -> bool) -> *mut Node {
        let mut head: *mut Node = std::ptr::null_mut();
        macro_rules! add {
            ($f:ident, $ext:literal) => {
                if want($ext) {
                    self.$f.p_next = head.cast();
                    head = std::ptr::from_mut(&mut self.$f).cast();
                }
            };
        }
        add!(driver, "VK_KHR_driver_properties");
        add!(float_controls, "VK_KHR_shader_float_controls");
        add!(indexing, "VK_EXT_descriptor_indexing");
        add!(resolve, "VK_KHR_depth_stencil_resolve");
        add!(timeline, "VK_KHR_timeline_semaphore");
        add!(minmax, "VK_EXT_sampler_filter_minmax");
        head
    }

    /// Fill the core structure's members (not its header).
    pub fn write(&self, v: &mut vk::PhysicalDeviceVulkan12Properties<'_>) {
        v.driver_id = self.driver.driver_id;
        v.driver_name = self.driver.driver_name;
        v.driver_info = self.driver.driver_info;
        v.conformance_version = self.driver.conformance_version;
        let f = &self.float_controls;
        copy!(v, f; denorm_behavior_independence, rounding_mode_independence,
            shader_signed_zero_inf_nan_preserve_float16, shader_signed_zero_inf_nan_preserve_float32,
            shader_signed_zero_inf_nan_preserve_float64, shader_denorm_preserve_float16,
            shader_denorm_preserve_float32, shader_denorm_preserve_float64,
            shader_denorm_flush_to_zero_float16, shader_denorm_flush_to_zero_float32,
            shader_denorm_flush_to_zero_float64, shader_rounding_mode_rte_float16,
            shader_rounding_mode_rte_float32, shader_rounding_mode_rte_float64,
            shader_rounding_mode_rtz_float16, shader_rounding_mode_rtz_float32,
            shader_rounding_mode_rtz_float64);
        let d = &self.indexing;
        copy!(v, d; max_update_after_bind_descriptors_in_all_pools,
            shader_uniform_buffer_array_non_uniform_indexing_native,
            shader_sampled_image_array_non_uniform_indexing_native,
            shader_storage_buffer_array_non_uniform_indexing_native,
            shader_storage_image_array_non_uniform_indexing_native,
            shader_input_attachment_array_non_uniform_indexing_native,
            robust_buffer_access_update_after_bind, quad_divergent_implicit_lod,
            max_per_stage_descriptor_update_after_bind_samplers,
            max_per_stage_descriptor_update_after_bind_uniform_buffers,
            max_per_stage_descriptor_update_after_bind_storage_buffers,
            max_per_stage_descriptor_update_after_bind_sampled_images,
            max_per_stage_descriptor_update_after_bind_storage_images,
            max_per_stage_descriptor_update_after_bind_input_attachments,
            max_per_stage_update_after_bind_resources,
            max_descriptor_set_update_after_bind_samplers,
            max_descriptor_set_update_after_bind_uniform_buffers,
            max_descriptor_set_update_after_bind_uniform_buffers_dynamic,
            max_descriptor_set_update_after_bind_storage_buffers,
            max_descriptor_set_update_after_bind_storage_buffers_dynamic,
            max_descriptor_set_update_after_bind_sampled_images,
            max_descriptor_set_update_after_bind_storage_images,
            max_descriptor_set_update_after_bind_input_attachments);
        let r = &self.resolve;
        copy!(v, r; supported_depth_resolve_modes, supported_stencil_resolve_modes,
            independent_resolve_none, independent_resolve);
        v.max_timeline_semaphore_value_difference = self.timeline.max_timeline_semaphore_value_difference;
        copy!(v, self.minmax; filter_minmax_single_component_formats, filter_minmax_image_component_mapping);
        // No extension carries this member; one sample is all the specification promises.
        v.framebuffer_integer_color_sample_counts = vk::SampleCountFlags::TYPE_1;
    }
}

/// The extension property structures a core 1.3 property structure is made of.
pub struct Props13 {
    pub subgroup_size: vk::PhysicalDeviceSubgroupSizeControlProperties<'static>,
    pub inline_uniform: vk::PhysicalDeviceInlineUniformBlockProperties<'static>,
    pub texel_alignment: vk::PhysicalDeviceTexelBufferAlignmentProperties<'static>,
    pub dot_product: vk::PhysicalDeviceShaderIntegerDotProductProperties<'static>,
    pub maintenance3: vk::PhysicalDeviceMaintenance3Properties<'static>,
    pub maintenance4: vk::PhysicalDeviceMaintenance4Properties<'static>,
}

impl Props13 {
    /// Zeroed structures.
    pub fn new() -> Box<Props13> {
        Box::new(Props13 {
            subgroup_size: Default::default(),
            inline_uniform: Default::default(),
            texel_alignment: Default::default(),
            dot_product: Default::default(),
            maintenance3: Default::default(),
            maintenance4: Default::default(),
        })
    }

    /// Chain the structures whose extension `want` accepts (`maintenance3` is core 1.1).
    pub fn link(&mut self, want: &dyn Fn(&str) -> bool) -> *mut Node {
        let mut head: *mut Node = std::ptr::null_mut();
        macro_rules! add {
            ($f:ident, $ext:literal) => {
                if want($ext) {
                    self.$f.p_next = head.cast();
                    head = std::ptr::from_mut(&mut self.$f).cast();
                }
            };
        }
        add!(subgroup_size, "VK_EXT_subgroup_size_control");
        add!(inline_uniform, "VK_EXT_inline_uniform_block");
        add!(texel_alignment, "VK_EXT_texel_buffer_alignment");
        add!(dot_product, "VK_KHR_shader_integer_dot_product");
        add!(maintenance4, "VK_KHR_maintenance4");
        self.maintenance3.p_next = head.cast();
        head = std::ptr::from_mut(&mut self.maintenance3).cast();
        head
    }

    /// The rules of a driver without `VK_EXT_texel_buffer_alignment` (or whose feature of it is
    /// not reported, so that it cannot be enabled): an offset is a multiple of
    /// `minTexelBufferOffsetAlignment` of the limits, never relaxed to the size of one texel.
    pub fn use_limits(&mut self, min_texel_buffer_offset_alignment: vk::DeviceSize) {
        let t = &mut self.texel_alignment;
        t.storage_texel_buffer_offset_alignment_bytes = min_texel_buffer_offset_alignment;
        t.uniform_texel_buffer_offset_alignment_bytes = min_texel_buffer_offset_alignment;
        t.storage_texel_buffer_offset_single_texel_alignment = vk::FALSE;
        t.uniform_texel_buffer_offset_single_texel_alignment = vk::FALSE;
    }

    /// The buffer size the device makes: the largest allocation, which is all a buffer can bind.
    pub fn max_buffer_size(&self) -> vk::DeviceSize {
        // The driver's own answer where it has the extension.
        if self.maintenance4.max_buffer_size != 0 {
            self.maintenance4.max_buffer_size
        } else {
            self.maintenance3.max_memory_allocation_size
        }
    }

    /// Fill the core structure's members (not its header).
    pub fn write(&self, v: &mut vk::PhysicalDeviceVulkan13Properties<'_>) {
        let s = &self.subgroup_size;
        copy!(v, s; min_subgroup_size, max_subgroup_size, max_compute_workgroup_subgroups, required_subgroup_size_stages);
        let i = &self.inline_uniform;
        copy!(v, i; max_inline_uniform_block_size, max_per_stage_descriptor_inline_uniform_blocks,
            max_per_stage_descriptor_update_after_bind_inline_uniform_blocks,
            max_descriptor_set_inline_uniform_blocks,
            max_descriptor_set_update_after_bind_inline_uniform_blocks);
        let t = &self.texel_alignment;
        v.storage_texel_buffer_offset_alignment_bytes = t.storage_texel_buffer_offset_alignment_bytes;
        v.storage_texel_buffer_offset_single_texel_alignment = t.storage_texel_buffer_offset_single_texel_alignment;
        v.uniform_texel_buffer_offset_alignment_bytes = t.uniform_texel_buffer_offset_alignment_bytes;
        v.uniform_texel_buffer_offset_single_texel_alignment = t.uniform_texel_buffer_offset_single_texel_alignment;
        let d = &self.dot_product;
        copy!(v, d;
            integer_dot_product8_bit_unsigned_accelerated, integer_dot_product8_bit_signed_accelerated,
            integer_dot_product8_bit_mixed_signedness_accelerated,
            integer_dot_product4x8_bit_packed_unsigned_accelerated,
            integer_dot_product4x8_bit_packed_signed_accelerated,
            integer_dot_product4x8_bit_packed_mixed_signedness_accelerated,
            integer_dot_product16_bit_unsigned_accelerated, integer_dot_product16_bit_signed_accelerated,
            integer_dot_product16_bit_mixed_signedness_accelerated,
            integer_dot_product32_bit_unsigned_accelerated, integer_dot_product32_bit_signed_accelerated,
            integer_dot_product32_bit_mixed_signedness_accelerated,
            integer_dot_product64_bit_unsigned_accelerated, integer_dot_product64_bit_signed_accelerated,
            integer_dot_product64_bit_mixed_signedness_accelerated,
            integer_dot_product_accumulating_saturating8_bit_unsigned_accelerated,
            integer_dot_product_accumulating_saturating8_bit_signed_accelerated,
            integer_dot_product_accumulating_saturating8_bit_mixed_signedness_accelerated,
            integer_dot_product_accumulating_saturating4x8_bit_packed_unsigned_accelerated,
            integer_dot_product_accumulating_saturating4x8_bit_packed_signed_accelerated,
            integer_dot_product_accumulating_saturating4x8_bit_packed_mixed_signedness_accelerated,
            integer_dot_product_accumulating_saturating16_bit_unsigned_accelerated,
            integer_dot_product_accumulating_saturating16_bit_signed_accelerated,
            integer_dot_product_accumulating_saturating16_bit_mixed_signedness_accelerated,
            integer_dot_product_accumulating_saturating32_bit_unsigned_accelerated,
            integer_dot_product_accumulating_saturating32_bit_signed_accelerated,
            integer_dot_product_accumulating_saturating32_bit_mixed_signedness_accelerated,
            integer_dot_product_accumulating_saturating64_bit_unsigned_accelerated,
            integer_dot_product_accumulating_saturating64_bit_signed_accelerated,
            integer_dot_product_accumulating_saturating64_bit_mixed_signedness_accelerated);
        v.max_buffer_size = self.max_buffer_size();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_core_structure_is_read_from_the_extension_structures() {
        let mut set = Ext13::new();
        set.dynamic_rendering.dynamic_rendering = vk::TRUE;
        set.subgroup_size_control.compute_full_subgroups = vk::TRUE;
        let mut v = vk::PhysicalDeviceVulkan13Features::default();
        set.read_into(&mut v);
        assert_eq!(v.dynamic_rendering, vk::TRUE);
        assert_eq!(v.compute_full_subgroups, vk::TRUE);
        assert_eq!(v.subgroup_size_control, vk::FALSE);
        assert_eq!(v.maintenance4, vk::FALSE);
    }

    #[test]
    fn a_requested_feature_names_its_extension() {
        let v = vk::PhysicalDeviceVulkan13Features::default()
            .synchronization2(true)
            .shader_demote_to_helper_invocation(true);
        let mut set = Ext13::new();
        let mut names = set.set_from(&v);
        names.sort();
        assert_eq!(
            names,
            vec!["VK_EXT_shader_demote_to_helper_invocation", "VK_KHR_synchronization2"]
        );
        assert_eq!(set.synchronization2.synchronization2, vk::TRUE);
    }

    #[test]
    fn a_feature_without_a_listed_extension_is_reported_uncovered() {
        let v = vk::PhysicalDeviceVulkan13Features::default().maintenance4(true).dynamic_rendering(true);
        let listed = |n: &str| n == "VK_KHR_maintenance4";
        assert_eq!(Ext13::uncovered(&v, &listed), vec!["dynamic_rendering"]);
    }

    #[test]
    fn linking_chains_exactly_the_wanted_structures() {
        let mut set = Ext12::new();
        let head = set.link(&|n| n == "VK_KHR_timeline_semaphore" || n == "VK_KHR_8bit_storage");
        let mut count = 0;
        let mut at = head;
        while !at.is_null() {
            count += 1;
            // SAFETY: the structures of `set`.
            at = unsafe { (*at).p_next };
        }
        assert_eq!(count, 2);
    }

    #[test]
    fn extension_only_members_follow_the_listing() {
        let listed: BTreeSet<String> = ["VK_KHR_draw_indirect_count"].iter().map(|s| s.to_string()).collect();
        let mut v = vk::PhysicalDeviceVulkan12Features::default();
        read_extension_only_12(&listed, &mut v);
        assert_eq!(v.draw_indirect_count, vk::TRUE);
        assert_eq!(v.sampler_mirror_clamp_to_edge, vk::FALSE);
        let ask = vk::PhysicalDeviceVulkan12Features::default()
            .draw_indirect_count(true)
            .sampler_mirror_clamp_to_edge(true);
        let (names, missing) = extension_only_12(&ask, &listed);
        assert_eq!(names, vec!["VK_KHR_draw_indirect_count"]);
        assert_eq!(missing, vec!["sampler_mirror_clamp_to_edge"]);
    }
}
