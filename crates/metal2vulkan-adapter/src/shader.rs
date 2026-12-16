//! The Vulkan side of the SPIR-V rewrite (`spirv`): the two shader features of Vulkan 1.3 that the
//! adapter always reports and stands for with a rewrite where the driver lacks them, and the
//! target the rewrite takes from the device.
//!
//! * `shaderTerminateInvocation` (`VK_KHR_shader_terminate_invocation`): where the driver lists the
//!   extension and has the feature, the consumer's request enables it, and modules are left alone.
//!   Otherwise `OpTerminateInvocation` is rewritten to `OpKill` and the driver is not asked.
//! * `shaderZeroInitializeWorkgroupMemory` (`VK_KHR_zero_initialize_workgroup_memory`): the same,
//!   with the initializers of workgroup variables stored by the entry point in the rewrite.

use crate::chain::{Edit, Node};
use crate::plan::Plan;
use crate::spirv;
use ash::vk;
use std::ptr;

/// The extension of `shaderTerminateInvocation`.
pub const TERMINATE_EXTENSION: &str = "VK_KHR_shader_terminate_invocation";
/// The extension of `shaderZeroInitializeWorkgroupMemory`.
pub const ZERO_INIT_EXTENSION: &str = "VK_KHR_zero_initialize_workgroup_memory";

/// The standalone feature structures of the two features (core in 1.3, so a consumer of the
/// adapter's Vulkan 1.3 may chain them without the extension).
pub const STRUCTURE_TYPES: [vk::StructureType; 2] = [
    vk::StructureType::PHYSICAL_DEVICE_SHADER_TERMINATE_INVOCATION_FEATURES,
    vk::StructureType::PHYSICAL_DEVICE_ZERO_INITIALIZE_WORKGROUP_MEMORY_FEATURES,
];

/// What a driver reports of one of the two standalone structures asked about: always present.
/// The structure is set (its one member, after the header) and the call is done.
///
/// # Safety
/// `node` is a valid structure of the chain the consumer passed.
pub unsafe fn report(node: *mut Node) {
    // SAFETY: by the caller; the one feature is the first `VkBool32` after the header.
    unsafe {
        if STRUCTURE_TYPES.contains(&(*node).s_type) {
            *node.cast::<u8>().add(std::mem::size_of::<Node>()).cast::<vk::Bool32>() = vk::TRUE;
        }
    }
}

/// The shader features of one `vkCreateDevice`.
pub struct Features {
    terminate: Box<vk::PhysicalDeviceShaderTerminateInvocationFeatures<'static>>,
    zero_init: Box<vk::PhysicalDeviceZeroInitializeWorkgroupMemoryFeatures<'static>>,
    /// The driver is asked for `shaderTerminateInvocation`, and the device has it.
    pub terminate_enabled: bool,
    /// The driver is asked for `shaderZeroInitializeWorkgroupMemory`, and the device has it.
    pub zero_init_enabled: bool,
}

impl Features {
    /// Nothing asked: the device of a driver that is not adapted.
    pub fn none() -> Features {
        Features {
            terminate: Box::default(),
            zero_init: Box::default(),
            terminate_enabled: false,
            zero_init_enabled: false,
        }
    }

    /// Take the consumer's request for the two features out of the chain whose first link is
    /// `head` (the standalone structures; `v13` is the consumer's `VkPhysicalDeviceVulkan13Features`
    /// or null), and chain the driver's own structures where the driver can enable them
    /// (`native`: the extension is listed and the feature present). Nothing is asked of a driver
    /// that cannot. The extension names to enable are returned through `names`.
    ///
    /// # Safety
    /// `head` is the first link of the consumer's chain, valid until `edit` drops; `v13` is null
    /// or a valid `VkPhysicalDeviceVulkan13Features` of it.
    pub unsafe fn prepare(
        head: *mut *mut Node,
        edit: &mut Edit,
        v13: *mut Node,
        native: (bool, bool),
        names: &mut Vec<&'static str>,
    ) -> Features {
        let mut asked = (false, false);
        if !v13.is_null() {
            // SAFETY: by the caller.
            let v = unsafe { &*v13.cast::<vk::PhysicalDeviceVulkan13Features<'static>>() };
            asked = (v.shader_terminate_invocation != 0, v.shader_zero_initialize_workgroup_memory != 0);
        }
        // SAFETY: by the caller.
        let removed = unsafe { edit.detach(head, &STRUCTURE_TYPES) };
        for node in removed {
            // SAFETY: the node is the structure its type names, the consumer's.
            unsafe {
                let on = *node.cast::<u8>().add(std::mem::size_of::<Node>()).cast::<vk::Bool32>() != 0;
                if (*node).s_type == STRUCTURE_TYPES[0] {
                    asked.0 |= on;
                } else {
                    asked.1 |= on;
                }
            }
        }
        let mut f = Features::none();
        f.terminate_enabled = asked.0 && native.0;
        f.zero_init_enabled = asked.1 && native.1;
        // `Box`ed structures keep their address for the length of the call.
        let (t, z) = (ptr::from_mut(&mut *f.terminate).cast::<Node>(), ptr::from_mut(&mut *f.zero_init).cast::<Node>());
        if f.terminate_enabled {
            f.terminate.shader_terminate_invocation = vk::TRUE;
            names.push(TERMINATE_EXTENSION);
            // SAFETY: by the caller; the structure outlives the edit (the caller keeps `f`).
            unsafe { edit.append(head, t) };
        }
        if f.zero_init_enabled {
            f.zero_init.shader_zero_initialize_workgroup_memory = vk::TRUE;
            names.push(ZERO_INIT_EXTENSION);
            // SAFETY: as above.
            unsafe { edit.append(head, z) };
        }
        f
    }

    /// What the SPIR-V of the device made with these features takes.
    pub fn target(&self, plan: &Plan) -> spirv::Target {
        spirv::Target {
            version: if plan.real_api >= vk::API_VERSION_1_3 {
                spirv::V1_6
            } else if plan.real_api >= vk::API_VERSION_1_2 {
                spirv::V1_5
            } else {
                spirv::V1_4
            },
            terminate_invocation: self.terminate_enabled,
            zero_initialize_workgroup_memory: self.zero_init_enabled,
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::chain::find;

    fn plan_at(api: u32) -> Plan {
        crate::plan::decide(&crate::plan::DeviceView { api, ..Default::default() })
    }

    #[test]
    fn the_target_follows_the_version() {
        let f = Features::none();
        assert_eq!(f.target(&plan_at(vk::API_VERSION_1_1)).version, spirv::V1_4);
        assert_eq!(f.target(&plan_at(vk::API_VERSION_1_2)).version, spirv::V1_5);
        assert_eq!(f.target(&plan_at(vk::API_VERSION_1_3)).version, spirv::V1_6);
        assert!(!f.target(&plan_at(vk::API_VERSION_1_2)).terminate_invocation);
    }

    #[test]
    fn a_request_is_taken_from_the_chain_and_asked_of_a_driver_that_can() {
        let mut want = vk::PhysicalDeviceShaderTerminateInvocationFeatures::default().shader_terminate_invocation(true);
        let mut zero = vk::PhysicalDeviceZeroInitializeWorkgroupMemoryFeatures::default();
        let mut head: *mut Node = ptr::from_mut(&mut want).cast();
        want.p_next = ptr::from_mut(&mut zero).cast();
        let first = head;
        for native in [(true, true), (false, true)] {
            let mut names = Vec::new();
            let mut edit = Edit::new();
            // SAFETY: the chain of this test.
            let f = unsafe { Features::prepare(&mut head, &mut edit, ptr::null_mut(), native, &mut names) };
            assert_eq!(f.terminate_enabled, native.0);
            assert!(!f.zero_init_enabled, "not asked");
            assert_eq!(names, if native.0 { vec![TERMINATE_EXTENSION] } else { vec![] });
            // SAFETY: the chain of this test.
            unsafe {
                // The consumer's structures are off the chain, ours (if any) are on it.
                assert!(find(head.cast(), vk::StructureType::PHYSICAL_DEVICE_ZERO_INITIALIZE_WORKGROUP_MEMORY_FEATURES).is_null());
                let ours = find(head.cast(), vk::StructureType::PHYSICAL_DEVICE_SHADER_TERMINATE_INVOCATION_FEATURES);
                assert_eq!(ours.is_null(), !native.0);
                assert_ne!(ours, first);
            }
            drop(edit);
            // As the consumer left it.
            assert_eq!(head, first);
            assert_eq!(want.p_next.cast::<Node>(), ptr::from_mut(&mut zero).cast::<Node>());
        }
    }

    #[test]
    fn the_core_structure_asks_too() {
        let v = vk::PhysicalDeviceVulkan13Features::default().shader_zero_initialize_workgroup_memory(true);
        let mut head: *mut Node = ptr::null_mut();
        let mut names = Vec::new();
        let mut edit = Edit::new();
        let mut v = v;
        // SAFETY: the structure of this test.
        let f = unsafe { Features::prepare(&mut head, &mut edit, ptr::from_mut(&mut v).cast(), (true, true), &mut names) };
        assert!(f.zero_init_enabled && !f.terminate_enabled);
        assert_eq!(names, vec![ZERO_INIT_EXTENSION]);
    }

    #[test]
    fn a_report_sets_the_one_member() {
        let mut s = vk::PhysicalDeviceShaderTerminateInvocationFeatures::default();
        // SAFETY: the structure of this test.
        unsafe { report(ptr::from_mut(&mut s).cast()) };
        assert_eq!(s.shader_terminate_invocation, vk::TRUE);
        let mut other = vk::PhysicalDeviceShaderDemoteToHelperInvocationFeatures::default();
        // SAFETY: as above.
        unsafe { report(ptr::from_mut(&mut other).cast()) };
        assert_eq!(other.shader_demote_to_helper_invocation, vk::FALSE);
    }
}
