//! The plan: what the adapter does for one physical device, decided from what the device reports
//! and nothing else (no vendor, device or driver identifier is read anywhere in this crate).
//!
//! The decision is a pure function of a [`DeviceView`], so a test can hand it any set of answers.
//! Every facility of Vulkan 1.3 that the adapter provides takes one [`Route`]:
//!
//! * [`Route::Core`]: the driver's own Vulkan 1.3 entry point; the adapter adds nothing.
//! * [`Route::Extension`]: the extension the facility was promoted from, whose entry points the
//!   adapter returns under the core names (the specification defines both as the same command).
//! * [`Route::Emulated`]: neither exists; the adapter builds the facility from older commands, the
//!   way the specification defines it.
//! * [`Route::Unavailable`]: nothing builds it, so the adapter does not present Vulkan 1.3.

use ash::vk;
use std::collections::BTreeSet;

/// How one facility of Vulkan 1.3 reaches the consumer.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Route {
    /// The driver's own core entry points.
    Core,
    /// The promoted-from extension's entry points, under the core names.
    Extension,
    /// Built by the adapter from older commands.
    Emulated,
    /// Not provided; the reason names what is missing.
    Unavailable(&'static str),
}

impl Route {
    /// Whether the facility can be offered.
    pub fn available(self) -> bool {
        !matches!(self, Route::Unavailable(_))
    }
}

/// What the adapter reads of one physical device. `api` is `min(instance, device)` and any mask.
#[derive(Clone, Debug, Default)]
pub struct DeviceView {
    /// The effective Vulkan version of the driver, packed.
    pub api: u32,
    /// Every device extension the driver lists.
    pub extensions: BTreeSet<String>,
    /// `VkPhysicalDeviceDynamicRenderingFeaturesKHR::dynamicRendering`.
    pub ext_dynamic_rendering: bool,
    /// `VkPhysicalDeviceSynchronization2FeaturesKHR::synchronization2`.
    pub ext_synchronization2: bool,
    /// `VkPhysicalDeviceMaintenance4FeaturesKHR::maintenance4`.
    pub ext_maintenance4: bool,
    /// `VkPhysicalDeviceExtendedDynamicStateFeaturesEXT::extendedDynamicState`.
    pub ext_extended_dynamic_state: bool,
    /// `VkPhysicalDeviceExtendedDynamicState2FeaturesEXT::extendedDynamicState2`.
    pub ext_extended_dynamic_state2: bool,
    /// `VkPhysicalDeviceTimelineSemaphoreFeatures::timelineSemaphore`.
    pub timeline_semaphore: bool,
    /// `VK_EXT_texel_buffer_alignment` is listed and its `texelBufferAlignment` feature is reported.
    pub texel_buffer_alignment: bool,
    /// `VkPhysicalDeviceShaderTerminateInvocationFeatures::shaderTerminateInvocation`.
    pub ext_shader_terminate_invocation: bool,
    /// `VkPhysicalDeviceZeroInitializeWorkgroupMemoryFeatures::shaderZeroInitializeWorkgroupMemory`.
    pub ext_zero_initialize_workgroup_memory: bool,
}

impl DeviceView {
    /// Whether the driver lists `name`.
    pub fn has(&self, name: &str) -> bool {
        self.extensions.contains(name)
    }

    fn core(&self, minor: u32) -> bool {
        self.api >= vk::make_api_version(0, 1, minor, 0)
    }
}

/// How the driver offers rasterization-order attachment access.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum RasterOrder {
    /// `VK_EXT_rasterization_order_attachment_access`, the driver's own.
    Native,
    /// `VK_ARM_rasterization_order_attachment_access` only: the extension the EXT one was
    /// promoted from. Structure types, feature members and flag bits are the same values, so the
    /// adapter lists the EXT name and enables the ARM one.
    Bridged,
    /// Neither.
    Absent,
}

/// The decision for one physical device.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Plan {
    /// The driver's effective version.
    pub real_api: u32,
    /// Whether the adapter presents Vulkan 1.3 (every facility available).
    pub viable: bool,
    /// `VK_KHR_synchronization2` / core 1.3.
    pub synchronization2: Route,
    /// `VK_KHR_dynamic_rendering` / core 1.3.
    pub dynamic_rendering: Route,
    /// `VK_KHR_maintenance4` / core 1.3.
    pub maintenance4: Route,
    /// `VK_KHR_copy_commands2` / core 1.3.
    pub copy_commands2: Route,
    /// `VK_EXT_extended_dynamic_state` / core 1.3.
    pub extended_dynamic_state: Route,
    /// `VK_EXT_extended_dynamic_state2` (the three core members) / core 1.3.
    pub extended_dynamic_state2: Route,
    /// Timeline semaphores, which the emulated `vkQueueSubmit2` needs.
    pub timeline_semaphore: Route,
    /// Raster-order attachment access.
    pub raster_order: RasterOrder,
    /// `vkCreateRenderPass2` is available (core 1.2 or `VK_KHR_create_renderpass2`).
    pub render_pass2: bool,
    /// Depth/stencil resolve is available (core 1.2 or `VK_KHR_depth_stencil_resolve`).
    pub depth_stencil_resolve: bool,
    /// The SPIR-V the device takes: [`Route::Core`] is Vulkan 1.2's (up to SPIR-V 1.5),
    /// [`Route::Extension`] is a Vulkan 1.1 device with `VK_KHR_spirv_1_4` (up to 1.4).
    /// The translator's modules are 1.5; `spirv` lowers them to what the device takes.
    pub spirv: Route,
    /// `shaderTerminateInvocation`: [`Route::Extension`] is `VK_KHR_shader_terminate_invocation`
    /// with its feature; [`Route::Emulated`] is `OpTerminateInvocation` rewritten to `OpKill`.
    pub shader_terminate_invocation: Route,
    /// `shaderZeroInitializeWorkgroupMemory`: [`Route::Extension`] is
    /// `VK_KHR_zero_initialize_workgroup_memory` with its feature; [`Route::Emulated`] is the
    /// initializer of a workgroup variable stored by the entry point.
    pub zero_initialize_workgroup_memory: Route,
}

impl Plan {
    /// Why the adapter does not present Vulkan 1.3, where it does not.
    pub fn refusal(&self) -> Option<&'static str> {
        [
            self.synchronization2,
            self.dynamic_rendering,
            self.maintenance4,
            self.copy_commands2,
            self.extended_dynamic_state,
            self.extended_dynamic_state2,
            self.timeline_semaphore,
            self.spirv,
        ]
        .into_iter()
        .find_map(|route| match route {
            Route::Unavailable(why) => Some(why),
            _ => None,
        })
    }

    /// Whether the driver already is a Vulkan 1.3 device: nothing is adapted.
    pub fn native(&self) -> bool {
        self.real_api >= vk::API_VERSION_1_3
    }

    /// Whether any facility is built by the adapter (and so passes through its shims).
    pub fn emulates(&self) -> bool {
        [
            self.synchronization2,
            self.dynamic_rendering,
            self.maintenance4,
            self.copy_commands2,
            self.extended_dynamic_state,
            self.extended_dynamic_state2,
        ]
        .contains(&Route::Emulated)
    }
}

/// Decide the plan of a device (the module docs).
pub fn decide(v: &DeviceView) -> Plan {
    let pick = |core: bool, ext: &str, ext_feature: bool, emulate: bool, why: &'static str| {
        if core {
            Route::Core
        } else if v.has(ext) && ext_feature {
            Route::Extension
        } else if emulate {
            Route::Emulated
        } else {
            Route::Unavailable(why)
        }
    };
    let c13 = v.core(3);
    let render_pass2 = v.core(2) || v.has("VK_KHR_create_renderpass2");
    let depth_stencil_resolve = v.core(2) || v.has("VK_KHR_depth_stencil_resolve");
    // Vulkan 1.3 requires timeline semaphores; 1.2 makes them optional.
    let timeline_semaphore = if c13 || (v.core(2) && v.timeline_semaphore) {
        Route::Core
    } else if v.has("VK_KHR_timeline_semaphore") && v.timeline_semaphore {
        Route::Extension
    } else {
        Route::Unavailable("timeline semaphores")
    };
    let usable = v.core(1);
    let synchronization2 = pick(
        c13,
        "VK_KHR_synchronization2",
        v.ext_synchronization2,
        // Emulated through the synchronization of Vulkan 1.0; its timeline semaphore values ride
        // `VkTimelineSemaphoreSubmitInfo`.
        usable && timeline_semaphore.available(),
        "synchronization2 (needs timeline semaphores to emulate)",
    );
    let dynamic_rendering = pick(
        c13,
        "VK_KHR_dynamic_rendering",
        v.ext_dynamic_rendering,
        // Emulated by render pass objects, made by `vkCreateRenderPass2`.
        usable && render_pass2,
        "dynamic rendering (needs vkCreateRenderPass2 to emulate)",
    );
    let maintenance4 = pick(c13, "VK_KHR_maintenance4", v.ext_maintenance4, usable, "maintenance4");
    // Region-list copies are the old copies with their structures unpacked.
    let copy_commands2 = pick(c13, "VK_KHR_copy_commands2", true, usable, "copy commands 2");
    // Emulated by pipelines made at the draw, for the values it has (`eds`).
    let extended_dynamic_state = pick(
        c13,
        "VK_EXT_extended_dynamic_state",
        v.ext_extended_dynamic_state,
        usable,
        "VK_EXT_extended_dynamic_state",
    );
    let extended_dynamic_state2 = pick(
        c13,
        "VK_EXT_extended_dynamic_state2",
        v.ext_extended_dynamic_state2,
        usable,
        "VK_EXT_extended_dynamic_state2",
    );
    // The translator's SPIR-V is 1.5: Vulkan 1.2 takes it, Vulkan 1.1 takes up to 1.4 with the
    // extension (which needs `VK_KHR_shader_float_controls`).
    let spirv = if v.core(2) {
        Route::Core
    } else if usable && v.has("VK_KHR_spirv_1_4") && v.has("VK_KHR_shader_float_controls") {
        Route::Extension
    } else {
        Route::Unavailable("SPIR-V 1.4 (VK_KHR_spirv_1_4 with VK_KHR_shader_float_controls)")
    };
    // Two features of Vulkan 1.3 that a shader rewrite stands for where the device lacks them.
    let shader_terminate_invocation = pick(
        c13,
        "VK_KHR_shader_terminate_invocation",
        v.ext_shader_terminate_invocation,
        true,
        "",
    );
    let zero_initialize_workgroup_memory = pick(
        c13,
        "VK_KHR_zero_initialize_workgroup_memory",
        v.ext_zero_initialize_workgroup_memory,
        true,
        "",
    );
    let raster_order = if v.has("VK_EXT_rasterization_order_attachment_access") {
        RasterOrder::Native
    } else if v.has("VK_ARM_rasterization_order_attachment_access") {
        RasterOrder::Bridged
    } else {
        RasterOrder::Absent
    };
    let mut plan = Plan {
        real_api: v.api,
        viable: false,
        synchronization2,
        dynamic_rendering,
        maintenance4,
        copy_commands2,
        extended_dynamic_state,
        extended_dynamic_state2,
        timeline_semaphore,
        raster_order,
        render_pass2,
        depth_stencil_resolve,
        spirv,
        shader_terminate_invocation,
        zero_initialize_workgroup_memory,
    };
    plan.viable = usable && plan.refusal().is_none();
    plan
}

/// The Vulkan 1.2 and 1.3 commands the adapter answers under an older name where the driver lacks
/// the core one: each entry is the core name and the names the same command has before promotion,
/// in order of preference. A promoted command has the same signature under each name (the
/// specification lists them as aliases).
pub const ALIASES_12: &[(&str, &[&str])] = &[
    // Vulkan 1.2.
    ("vkCreateRenderPass2", &["vkCreateRenderPass2KHR"]),
    ("vkCmdBeginRenderPass2", &["vkCmdBeginRenderPass2KHR"]),
    ("vkCmdNextSubpass2", &["vkCmdNextSubpass2KHR"]),
    ("vkCmdEndRenderPass2", &["vkCmdEndRenderPass2KHR"]),
    ("vkCmdDrawIndirectCount", &["vkCmdDrawIndirectCountKHR", "vkCmdDrawIndirectCountAMD"]),
    (
        "vkCmdDrawIndexedIndirectCount",
        &["vkCmdDrawIndexedIndirectCountKHR", "vkCmdDrawIndexedIndirectCountAMD"],
    ),
    ("vkGetSemaphoreCounterValue", &["vkGetSemaphoreCounterValueKHR"]),
    ("vkWaitSemaphores", &["vkWaitSemaphoresKHR"]),
    ("vkSignalSemaphore", &["vkSignalSemaphoreKHR"]),
    ("vkGetBufferDeviceAddress", &["vkGetBufferDeviceAddressKHR", "vkGetBufferDeviceAddressEXT"]),
    ("vkGetBufferOpaqueCaptureAddress", &["vkGetBufferOpaqueCaptureAddressKHR"]),
    (
        "vkGetDeviceMemoryOpaqueCaptureAddress",
        &["vkGetDeviceMemoryOpaqueCaptureAddressKHR"],
    ),
    ("vkResetQueryPool", &["vkResetQueryPoolEXT"]),
];

/// The Vulkan 1.3 commands with an older name (see [`ALIASES_12`]).
pub const ALIASES_13: &[(&str, &[&str])] = &[
    // Vulkan 1.3: synchronization2.
    ("vkCmdPipelineBarrier2", &["vkCmdPipelineBarrier2KHR"]),
    ("vkQueueSubmit2", &["vkQueueSubmit2KHR"]),
    ("vkCmdWriteTimestamp2", &["vkCmdWriteTimestamp2KHR"]),
    ("vkCmdSetEvent2", &["vkCmdSetEvent2KHR"]),
    ("vkCmdResetEvent2", &["vkCmdResetEvent2KHR"]),
    ("vkCmdWaitEvents2", &["vkCmdWaitEvents2KHR"]),
    // Dynamic rendering.
    ("vkCmdBeginRendering", &["vkCmdBeginRenderingKHR"]),
    ("vkCmdEndRendering", &["vkCmdEndRenderingKHR"]),
    // Maintenance4.
    (
        "vkGetDeviceBufferMemoryRequirements",
        &["vkGetDeviceBufferMemoryRequirementsKHR"],
    ),
    (
        "vkGetDeviceImageMemoryRequirements",
        &["vkGetDeviceImageMemoryRequirementsKHR"],
    ),
    (
        "vkGetDeviceImageSparseMemoryRequirements",
        &["vkGetDeviceImageSparseMemoryRequirementsKHR"],
    ),
    // Copy commands 2.
    ("vkCmdCopyBuffer2", &["vkCmdCopyBuffer2KHR"]),
    ("vkCmdCopyImage2", &["vkCmdCopyImage2KHR"]),
    ("vkCmdCopyBufferToImage2", &["vkCmdCopyBufferToImage2KHR"]),
    ("vkCmdCopyImageToBuffer2", &["vkCmdCopyImageToBuffer2KHR"]),
    ("vkCmdBlitImage2", &["vkCmdBlitImage2KHR"]),
    ("vkCmdResolveImage2", &["vkCmdResolveImage2KHR"]),
    // Extended dynamic state (1) and (2).
    ("vkCmdSetCullMode", &["vkCmdSetCullModeEXT"]),
    ("vkCmdSetFrontFace", &["vkCmdSetFrontFaceEXT"]),
    ("vkCmdSetPrimitiveTopology", &["vkCmdSetPrimitiveTopologyEXT"]),
    ("vkCmdSetViewportWithCount", &["vkCmdSetViewportWithCountEXT"]),
    ("vkCmdSetScissorWithCount", &["vkCmdSetScissorWithCountEXT"]),
    ("vkCmdBindVertexBuffers2", &["vkCmdBindVertexBuffers2EXT"]),
    ("vkCmdSetDepthTestEnable", &["vkCmdSetDepthTestEnableEXT"]),
    ("vkCmdSetDepthWriteEnable", &["vkCmdSetDepthWriteEnableEXT"]),
    ("vkCmdSetDepthCompareOp", &["vkCmdSetDepthCompareOpEXT"]),
    ("vkCmdSetDepthBoundsTestEnable", &["vkCmdSetDepthBoundsTestEnableEXT"]),
    ("vkCmdSetStencilTestEnable", &["vkCmdSetStencilTestEnableEXT"]),
    ("vkCmdSetStencilOp", &["vkCmdSetStencilOpEXT"]),
    ("vkCmdSetRasterizerDiscardEnable", &["vkCmdSetRasterizerDiscardEnableEXT"]),
    ("vkCmdSetDepthBiasEnable", &["vkCmdSetDepthBiasEnableEXT"]),
    ("vkCmdSetPrimitiveRestartEnable", &["vkCmdSetPrimitiveRestartEnableEXT"]),
    // Private data (answered only where the driver has the extension).
    ("vkCreatePrivateDataSlot", &["vkCreatePrivateDataSlotEXT"]),
    ("vkDestroyPrivateDataSlot", &["vkDestroyPrivateDataSlotEXT"]),
    ("vkSetPrivateData", &["vkSetPrivateDataEXT"]),
    ("vkGetPrivateData", &["vkGetPrivateDataEXT"]),
];

/// The minor version that promoted `name`, and the names it had before, where it is a command the
/// adapter answers under an older name.
pub fn alias(name: &str) -> Option<(u32, &'static [&'static str])> {
    let find = |table: &'static [(&'static str, &'static [&'static str])]| {
        table.iter().find(|(n, _)| *n == name).map(|(_, a)| *a)
    };
    find(ALIASES_12)
        .map(|a| (2, a))
        .or_else(|| find(ALIASES_13).map(|a| (3, a)))
}

/// The device extensions the adapter enables, with those each needs, when it takes a facility
/// through its extension.
pub const EXTENSION_DEPENDENCIES: &[(&str, &[&str])] = &[
    ("VK_KHR_dynamic_rendering", &["VK_KHR_depth_stencil_resolve", "VK_KHR_create_renderpass2"]),
    ("VK_KHR_depth_stencil_resolve", &["VK_KHR_create_renderpass2"]),
    ("VK_KHR_create_renderpass2", &["VK_KHR_multiview", "VK_KHR_maintenance2"]),
    ("VK_KHR_buffer_device_address", &["VK_KHR_device_group"]),
    ("VK_EXT_descriptor_indexing", &["VK_KHR_maintenance3"]),
    ("VK_KHR_spirv_1_4", &["VK_KHR_shader_float_controls"]),
];

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn promoted_names_know_their_version() {
        assert_eq!(alias("vkWaitSemaphores").unwrap().0, 2);
        assert_eq!(alias("vkCmdBeginRendering").unwrap(), (3, &["vkCmdBeginRenderingKHR"][..]));
        assert!(alias("vkCmdDraw").is_none());
    }

    fn view(api: u32, exts: &[&str]) -> DeviceView {
        DeviceView {
            api,
            extensions: exts.iter().map(|s| s.to_string()).collect(),
            ..Default::default()
        }
    }

    #[test]
    fn a_1_3_driver_is_left_alone() {
        let p = decide(&view(vk::API_VERSION_1_3, &[]));
        assert!(p.viable && p.native());
        assert_eq!(p.synchronization2, Route::Core);
        assert_eq!(p.dynamic_rendering, Route::Core);
        assert_eq!(p.extended_dynamic_state, Route::Core);
    }

    #[test]
    fn a_1_2_driver_with_the_extensions_takes_them() {
        let mut v = view(
            vk::API_VERSION_1_2,
            &[
                "VK_KHR_synchronization2",
                "VK_KHR_dynamic_rendering",
                "VK_KHR_maintenance4",
                "VK_EXT_extended_dynamic_state",
                "VK_EXT_extended_dynamic_state2",
            ],
        );
        v.ext_synchronization2 = true;
        v.ext_dynamic_rendering = true;
        v.ext_maintenance4 = true;
        v.ext_extended_dynamic_state = true;
        v.ext_extended_dynamic_state2 = true;
        v.timeline_semaphore = true;
        let p = decide(&v);
        assert!(p.viable);
        assert_eq!(p.synchronization2, Route::Extension);
        assert_eq!(p.dynamic_rendering, Route::Extension);
        assert_eq!(p.maintenance4, Route::Extension);
        assert_eq!(p.extended_dynamic_state2, Route::Extension);
        assert_eq!(p.timeline_semaphore, Route::Core);
    }

    #[test]
    fn a_1_2_driver_without_them_emulates_what_it_can() {
        let mut v = view(
            vk::API_VERSION_1_2,
            &["VK_EXT_extended_dynamic_state", "VK_EXT_extended_dynamic_state2"],
        );
        v.ext_extended_dynamic_state = true;
        v.ext_extended_dynamic_state2 = true;
        v.timeline_semaphore = true;
        let p = decide(&v);
        assert!(p.viable);
        assert_eq!(p.synchronization2, Route::Emulated);
        assert_eq!(p.dynamic_rendering, Route::Emulated);
        assert_eq!(p.maintenance4, Route::Emulated);
        assert_eq!(p.copy_commands2, Route::Emulated);
        assert!(p.emulates());
    }

    #[test]
    fn a_1_1_driver_needs_its_extensions_for_the_rest() {
        let mut v = view(
            vk::API_VERSION_1_1,
            &[
                "VK_KHR_timeline_semaphore",
                "VK_KHR_create_renderpass2",
                "VK_KHR_spirv_1_4",
                "VK_KHR_shader_float_controls",
                "VK_EXT_extended_dynamic_state",
                "VK_EXT_extended_dynamic_state2",
            ],
        );
        v.timeline_semaphore = true;
        v.ext_extended_dynamic_state = true;
        v.ext_extended_dynamic_state2 = true;
        let p = decide(&v);
        assert!(p.viable, "{:?}", p.refusal());
        assert_eq!(p.timeline_semaphore, Route::Extension);
        assert_eq!(p.synchronization2, Route::Emulated);
        assert_eq!(p.spirv, Route::Extension);
        assert!(p.render_pass2 && !p.depth_stencil_resolve);
        // No create-renderpass2: dynamic rendering has nothing to be built from.
        let mut w = v.clone();
        w.extensions.remove("VK_KHR_create_renderpass2");
        assert!(!decide(&w).viable);
    }

    #[test]
    fn a_1_1_driver_without_spirv_1_4_is_not_adapted() {
        let mut v = view(
            vk::API_VERSION_1_1,
            &[
                "VK_KHR_timeline_semaphore",
                "VK_KHR_create_renderpass2",
                "VK_EXT_extended_dynamic_state",
                "VK_EXT_extended_dynamic_state2",
            ],
        );
        v.timeline_semaphore = true;
        v.ext_extended_dynamic_state = true;
        v.ext_extended_dynamic_state2 = true;
        for listed in [&[][..], &["VK_KHR_spirv_1_4"][..], &["VK_KHR_shader_float_controls"][..]] {
            let mut w = v.clone();
            w.extensions.extend(listed.iter().map(|s| s.to_string()));
            let p = decide(&w);
            assert!(!p.viable, "{listed:?}");
            assert!(p.refusal().unwrap().contains("SPIR-V 1.4"));
        }
        v.extensions.insert("VK_KHR_spirv_1_4".into());
        v.extensions.insert("VK_KHR_shader_float_controls".into());
        assert!(decide(&v).viable);
        // Vulkan 1.2 takes SPIR-V 1.5 itself.
        v.api = vk::API_VERSION_1_2;
        v.extensions.clear();
        assert_eq!(decide(&v).spirv, Route::Core);
    }

    #[test]
    fn the_shader_features_are_rewrites_where_the_driver_lacks_them() {
        let mut v = view(vk::API_VERSION_1_2, &[]);
        v.timeline_semaphore = true;
        let p = decide(&v);
        assert_eq!(p.shader_terminate_invocation, Route::Emulated);
        assert_eq!(p.zero_initialize_workgroup_memory, Route::Emulated);
        // Listed, but the feature is not there: the same.
        v.extensions.insert("VK_KHR_shader_terminate_invocation".into());
        assert_eq!(decide(&v).shader_terminate_invocation, Route::Emulated);
        v.ext_shader_terminate_invocation = true;
        assert_eq!(decide(&v).shader_terminate_invocation, Route::Extension);
        v.api = vk::API_VERSION_1_3;
        assert_eq!(decide(&v).zero_initialize_workgroup_memory, Route::Core);
    }

    #[test]
    fn without_extended_dynamic_state_the_adapter_emulates_it() {
        let mut v = view(vk::API_VERSION_1_2, &[]);
        v.timeline_semaphore = true;
        let p = decide(&v);
        assert!(p.viable, "{:?}", p.refusal());
        assert_eq!(p.extended_dynamic_state, Route::Emulated);
        assert_eq!(p.extended_dynamic_state2, Route::Emulated);
        assert!(p.emulates());
    }

    #[test]
    fn the_two_groups_of_extended_dynamic_state_route_on_their_own() {
        // The extension listed but its feature off is no extension; the other group is the driver's.
        let mut v = view(
            vk::API_VERSION_1_2,
            &["VK_EXT_extended_dynamic_state", "VK_EXT_extended_dynamic_state2"],
        );
        v.timeline_semaphore = true;
        v.ext_extended_dynamic_state2 = true;
        let p = decide(&v);
        assert!(p.viable);
        assert_eq!(p.extended_dynamic_state, Route::Emulated);
        assert_eq!(p.extended_dynamic_state2, Route::Extension);
        // Alone, with nothing else emulated, it still counts as an adapted device.
        let mut w = view(vk::API_VERSION_1_2, &["VK_KHR_synchronization2", "VK_KHR_dynamic_rendering", "VK_KHR_maintenance4", "VK_KHR_copy_commands2"]);
        w.timeline_semaphore = true;
        w.ext_synchronization2 = true;
        w.ext_dynamic_rendering = true;
        w.ext_maintenance4 = true;
        let p = decide(&w);
        assert_eq!(p.synchronization2, Route::Extension);
        assert_eq!(p.extended_dynamic_state, Route::Emulated);
        assert!(p.emulates());
    }

    #[test]
    fn raster_order_is_bridged_from_the_arm_extension() {
        let p = decide(&view(vk::API_VERSION_1_2, &["VK_ARM_rasterization_order_attachment_access"]));
        assert_eq!(p.raster_order, RasterOrder::Bridged);
        let p = decide(&view(
            vk::API_VERSION_1_2,
            &[
                "VK_ARM_rasterization_order_attachment_access",
                "VK_EXT_rasterization_order_attachment_access",
            ],
        ));
        assert_eq!(p.raster_order, RasterOrder::Native);
        assert_eq!(decide(&view(vk::API_VERSION_1_2, &[])).raster_order, RasterOrder::Absent);
    }

    #[test]
    fn a_1_0_driver_is_not_adapted() {
        assert!(!decide(&view(vk::API_VERSION_1_0, &[])).viable);
    }
}
