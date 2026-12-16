//! The instance chooser (`Instance::new_or_adapted`) and the consumer's vouch, on the machine's
//! Vulkan loader (lavapipe under `m2v_cpu_icd`, a 1.4 driver, so the normal path is the one it
//! takes; the adapter path is exercised through `Instance::from_driver`).

use crate::{Instance, InstancePath};
use ash::vk;
use std::sync::atomic::{AtomicUsize, Ordering};

static NORMAL_CALLS: AtomicUsize = AtomicUsize::new(0);
static ADAPTED_CALLS: AtomicUsize = AtomicUsize::new(0);

fn vouch_on_the_normal_path(_: &vk::PhysicalDeviceProperties) -> vk::PhysicalDeviceFeatures {
    NORMAL_CALLS.fetch_add(1, Ordering::SeqCst);
    vk::PhysicalDeviceFeatures::default()
}

fn vouch_on_the_adapter_path(_: &vk::PhysicalDeviceProperties) -> vk::PhysicalDeviceFeatures {
    ADAPTED_CALLS.fetch_add(1, Ordering::SeqCst);
    vk::PhysicalDeviceFeatures::default()
}

/// A driver at the floor is taken as it is: the adapter is not installed, so the vouch is not
/// asked, and the instance is checked under the floor the host asks for.
#[test]
fn a_driver_at_the_floor_takes_the_normal_path() {
    let (instance, path) = Instance::new_or_adapted(&[], Some(vouch_on_the_normal_path)).expect("an instance");
    assert_eq!(path, InstancePath::Normal);
    assert_eq!(instance.small_floor(), crate::floor::small());
    let devices = instance.physical_devices().expect("the devices");
    assert!(devices.iter().any(|d| d.check().is_ok()), "a device at the floor");
    assert_eq!(NORMAL_CALLS.load(Ordering::SeqCst), 0);
}

/// Behind the adapter, the consumer's vouch is asked for the driver's properties once the
/// features of a device are read, and the instance takes the floor it is made under.
#[test]
fn the_vouch_reaches_the_adapter() {
    // SAFETY: the system's loader, kept loaded for the process (forgotten below).
    let entry = unsafe { ash::Entry::load() }.expect("a Vulkan loader");
    let mask = metal2vulkan_adapter::Mask {
        max_version: vk::API_VERSION_1_2,
        vouch: Some(vouch_on_the_adapter_path),
        ..metal2vulkan_adapter::Mask::default()
    };
    let adapter = metal2vulkan_adapter::install(entry.static_fn().get_instance_proc_addr, mask).expect("an adapter slot");
    for small_floor in [false, true] {
        // SAFETY: the adapter's entry answers like a driver's; the loader stays loaded.
        let instance = unsafe { Instance::from_driver_under(adapter.get_instance_proc_addr(), &[], small_floor) }
            .expect("an instance behind the adapter");
        assert_eq!(instance.small_floor(), small_floor);
        let before = ADAPTED_CALLS.load(Ordering::SeqCst);
        for device in instance.physical_devices().expect("the devices") {
            // Whether it passes is the device's; reading its features is what asks the vouch.
            let _ = device.check_under(small_floor);
        }
        assert!(ADAPTED_CALLS.load(Ordering::SeqCst) > before, "the vouch was asked (small floor {small_floor})");
    }
    std::mem::forget(entry);
}
