//! The Vulkan instance the runtime creates, and the physical devices it lists.

use crate::device::Teardowns;
use crate::error::Error;
use crate::floor;
use ash::vk;
use std::ffi::{c_char, CStr, CString};
use std::path::Path;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::Arc;
use std::time::{Duration, Instant};

/// No Metal counterpart: Metal has no instance. The Vulkan instance the runtime creates for its
/// devices, at the floor's version ([`floor::VERSION`]) with the floor's instance extensions
/// ([`floor::INSTANCE_EXTENSIONS`]), and those of [`floor::OPTIONAL_INSTANCE_EXTENSIONS`] and the
/// consumer's that the loader offers. Where the loader offers `VK_KHR_portability_enumeration`, it
/// lists portability devices too (`VK_INSTANCE_CREATE_ENUMERATE_PORTABILITY_BIT_KHR`), each
/// checked against the floor as any other.
///
/// A cheap handle: clones share one instance, which lives until the last clone, and the last
/// [`PhysicalDevice`] and [`Device`](crate::Device) made from it, are dropped. Whatever the
/// consumer makes with [`Instance::raw`] (a window surface) it destroys before that, and it waits
/// for its devices' teardowns ([`Instance::wait_until_devices_torn_down`]) before it drops its
/// last handle.
#[derive(Clone)]
pub struct Instance {
    pub(crate) shared: Arc<Shared>,
}

pub(crate) struct Shared {
    entry: ash::Entry,
    instance: ash::Instance,
    extensions: Vec<CString>,
    /// Its devices not yet torn down, which each device's core counts itself among.
    teardowns: Arc<Teardowns>,
    /// The floor its devices are checked under: the small floor ([`floor::small`]) or the floor.
    /// Fixed when the instance is handed out (an instance of [`Instance::new_or_adapted`] is
    /// decided before it is returned).
    small_floor: AtomicBool,
}

impl Instance {
    /// Loads the Vulkan loader and creates the instance with the floor's instance extensions, the
    /// portability listing where the loader offers it, and each of `extensions` the loader
    /// offers: the window system's (such as `VK_KHR_xlib_surface` or `VK_KHR_win32_surface`) and
    /// any other the consumer uses. A name the floor already lists, or listed twice, is enabled
    /// once. [`Instance::extensions`] says which were enabled; the consumer names an extension's
    /// dependencies too. The loader loads the drivers the system installed;
    /// [`Instance::with_drivers`] gives it the consumer's own instead.
    ///
    /// The loader is the first of the platform's standard names that the system's library search
    /// finds: `vulkan-1.dll` on Windows, `libvulkan.dylib` then `libvulkan.1.dylib` on macOS,
    /// `libvulkan.so.1` then `libvulkan.so` elsewhere. The runtime searches no directory of its
    /// own and reads no variable; [`Instance::with_drivers`] takes the consumer's loader instead.
    ///
    /// Err: [`Error::Loader`] where no loader loads; [`Error::Vulkan`] where the instance is not
    /// made, the floor's extensions missing among the causes (`VK_ERROR_EXTENSION_NOT_PRESENT`).
    pub fn new(extensions: &[&CStr]) -> Result<Instance, Error> {
        // SAFETY: no loader and no driver is given.
        unsafe { Instance::with_drivers(None, extensions, &[]) }
    }

    /// No Metal counterpart (Metal is part of the system): [`Instance::new`], with the library at
    /// `loader` the Vulkan loader, alone, where the consumer gives one (such as the loader its own
    /// distribution ships), and with `drivers` the only Vulkan drivers the loader loads, where any
    /// is given. Each is a driver the consumer loaded itself, from its own distribution, given by
    /// its `vkGetInstanceProcAddr`: for a driver built for the Vulkan loader, the
    /// `vk_icdGetInstanceProcAddr` it exports. The
    /// instance then enables `VK_LUNARG_direct_driver_loading` and gives the loader the list in
    /// its exclusive mode (`VK_DIRECT_DRIVER_LOADING_MODE_EXCLUSIVE_LUNARG`): no driver the system
    /// installed, or that the loader's variables name, is loaded. An instance extension is offered
    /// where one of the drivers lists it, as the loader does not ask such drivers for theirs, or,
    /// for one the loader implements itself (`VK_KHR_portability_enumeration`: "This extension is
    /// implemented in the loader"), where the loader lists it. The loader's own list also holds
    /// the extensions of the drivers its manifests name, which the exclusive mode does not load,
    /// so no other extension counts for being on it. With no loader and no driver, it is
    /// [`Instance::new`].
    ///
    /// Err: as [`Instance::new`], [`Error::Loader`] where the library at `loader` does not load;
    /// [`Error::NoDirectDriverLoading`] where a driver is given and the loader does not offer
    /// `VK_LUNARG_direct_driver_loading`.
    ///
    /// # Safety
    ///
    /// `loader`, where given, is a Vulkan loader, whose loading runs its initialisation and
    /// nothing else. Each of `drivers` is a Vulkan driver's `vkGetInstanceProcAddr`, whose library
    /// stays loaded while the instance, or anything made from it, lives.
    pub unsafe fn with_drivers(
        loader: Option<&Path>,
        extensions: &[&CStr],
        drivers: &[vk::PFN_vkGetInstanceProcAddr],
    ) -> Result<Instance, Error> {
        let small_floor = floor::small();
        // SAFETY: the loader at the caller's path is one, by the caller.
        let entry = unsafe { load(loader) }.map_err(Error::Loader)?;
        // SAFETY: the loader is loaded.
        let loader = names(unsafe { entry.enumerate_instance_extension_properties(None) })?;
        let mut offered = Vec::new();
        for &driver in drivers {
            // SAFETY: by the caller, a driver's `vkGetInstanceProcAddr`, which answers the global
            // commands for no instance.
            let own = unsafe {
                ash::Entry::from_static_fn(ash::StaticFn {
                    get_instance_proc_addr: driver,
                })
            };
            // SAFETY: the driver is loaded, by the caller.
            offered.extend(names(unsafe {
                own.enumerate_instance_extension_properties(None)
            })?);
        }
        let names = enabled(&loader, &offered, extensions, !drivers.is_empty())?;
        let pointers: Vec<*const c_char> = names.iter().map(|name| name.as_ptr()).collect();
        let application = vk::ApplicationInfo::default().api_version(floor::VERSION);
        // Where the loader offers the listing of portability devices, they are listed too.
        let portability = ash::khr::portability_enumeration::NAME;
        let flags = match names.iter().any(|name| name.as_c_str() == portability) {
            true => vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR,
            false => vk::InstanceCreateFlags::empty(),
        };
        let infos: Vec<vk::DirectDriverLoadingInfoLUNARG> = (drivers.iter())
            .map(|&driver| {
                vk::DirectDriverLoadingInfoLUNARG::default()
                    .pfn_get_instance_proc_addr(Some(driver))
            })
            .collect();
        let mut list = vk::DirectDriverLoadingListLUNARG::default()
            .mode(vk::DirectDriverLoadingModeLUNARG::EXCLUSIVE)
            .drivers(&infos);
        let mut info = vk::InstanceCreateInfo::default()
            .flags(flags)
            .application_info(&application)
            .enabled_extension_names(&pointers);
        if !drivers.is_empty() {
            info = info.push_next(&mut list);
        }
        // SAFETY: `info` and everything it points to live through the call; each driver is
        // loaded, by the caller.
        let instance = unsafe { entry.create_instance(&info, None) }
            .map_err(Error::vulkan("vkCreateInstance"))?;
        Ok(Instance {
            shared: Arc::new(Shared {
                entry,
                instance,
                extensions: names,
                teardowns: Arc::default(),
                small_floor: AtomicBool::new(small_floor),
            }),
        })
    }

    /// No Metal counterpart: [`Instance::new`] on a system with no Vulkan loader at all (iOS),
    /// with one driver the consumer loaded itself as the instance's only entry: its
    /// `vk_icdGetInstanceProcAddr` (or a `vkGetInstanceProcAddr` it exports), which answers the
    /// global commands for no instance. No loader is loaded and no direct driver loading is asked;
    /// an instance extension is offered where the driver lists it.
    ///
    /// Err: as [`Instance::new`], without [`Error::Loader`].
    ///
    /// # Safety
    ///
    /// `driver` is a Vulkan driver's instance entry, whose library stays loaded while the
    /// instance, or anything made from it, lives.
    pub unsafe fn from_driver(
        driver: vk::PFN_vkGetInstanceProcAddr,
        extensions: &[&CStr],
    ) -> Result<Instance, Error> {
        // SAFETY: by the caller.
        unsafe { Instance::from_driver_under(driver, extensions, floor::small()) }
    }

    /// [`Instance::from_driver`] whose devices are checked under the small floor ([`floor::small`])
    /// where `small_floor` is true, the floor where false.
    ///
    /// # Safety
    ///
    /// As [`Instance::from_driver`].
    pub(crate) unsafe fn from_driver_under(
        driver: vk::PFN_vkGetInstanceProcAddr,
        extensions: &[&CStr],
        small_floor: bool,
    ) -> Result<Instance, Error> {
        // SAFETY: by the caller, a driver's instance entry.
        let entry = unsafe {
            ash::Entry::from_static_fn(ash::StaticFn {
                get_instance_proc_addr: driver,
            })
        };
        // SAFETY: the driver is loaded, by the caller.
        let offered = names(unsafe { entry.enumerate_instance_extension_properties(None) })?;
        let names = enabled(&offered, &[], extensions, false)?;
        let pointers: Vec<*const c_char> = names.iter().map(|name| name.as_ptr()).collect();
        let application = vk::ApplicationInfo::default().api_version(floor::VERSION);
        let portability = ash::khr::portability_enumeration::NAME;
        let flags = match names.iter().any(|name| name.as_c_str() == portability) {
            true => vk::InstanceCreateFlags::ENUMERATE_PORTABILITY_KHR,
            false => vk::InstanceCreateFlags::empty(),
        };
        let info = vk::InstanceCreateInfo::default()
            .flags(flags)
            .application_info(&application)
            .enabled_extension_names(&pointers);
        // SAFETY: `info` and everything it points to live through the call; the driver is
        // loaded, by the caller.
        let instance = unsafe { entry.create_instance(&info, None) }
            .map_err(Error::vulkan("vkCreateInstance"))?;
        Ok(Instance {
            shared: Arc::new(Shared {
                entry,
                instance,
                extensions: names,
                teardowns: Arc::default(),
                small_floor: AtomicBool::new(small_floor),
            }),
        })
    }

    /// No Metal counterpart: whether this instance's devices are checked under the small floor (a
    /// guest that draws with less, which the host asks for with `M2V_SMALL_FLOOR` set in its
    /// environment) and not the floor. [`Instance::new`] and [`Instance::from_driver`] take the
    /// host's request; [`Instance::new_or_adapted`] decides it by what passes, and behind the
    /// adapter takes the small floor without the host's request where the floor has no device.
    pub fn small_floor(&self) -> bool {
        self.shared.small_floor.load(Ordering::Acquire)
    }

    /// No Metal counterpart: the instance extensions enabled, the floor's first.
    pub fn extensions(&self) -> &[CString] {
        &self.shared.extensions
    }

    /// `MTLCopyAllDevices`: the physical devices in the loader's order. The floor is checked when
    /// one is opened ([`Device::new`](crate::Device::new)), not here.
    pub fn physical_devices(&self) -> Result<Vec<PhysicalDevice>, Error> {
        // SAFETY: the instance is live.
        let handles = unsafe { self.shared.instance.enumerate_physical_devices() }
            .map_err(Error::vulkan("vkEnumeratePhysicalDevices"))?;
        Ok(handles
            .into_iter()
            .map(|raw| PhysicalDevice {
                instance: self.clone(),
                raw,
            })
            .collect())
    }

    /// No Metal counterpart: the loader and the instance, for the consumer's own calls (making a
    /// window surface). The runtime keeps owning both; the consumer destroys neither.
    pub fn raw(&self) -> (&ash::Entry, &ash::Instance) {
        (&self.shared.entry, &self.shared.instance)
    }

    /// No Metal counterpart (a Metal device lives as long as the process): waits up to `timeout`
    /// for every device made from the instance to be torn down, its `VkDevice` destroyed, every
    /// object of it freed and the runtime thread that tore it down joined. True once every one
    /// is, at once where none is pending. False once `timeout` passes first, and at once on a
    /// thread of the runtime (in a handler or a listener), which the wait could need to end.
    ///
    /// A device whose last handle drops on the consumer's thread is torn down in that drop. One
    /// whose last handle drops in a handler or a listener is torn down on the runtime's reaper
    /// once the handler returns, after the drop: the consumer calls this before it drops its last
    /// handle of the instance or ends the process. A device with a handle still out, or an object
    /// made from it still held, is not torn down, and the wait answers false once `timeout`
    /// passes. After a false answer, the device's [`Counters`](crate::Counters), taken before the
    /// drops, tell which: [`Gauges::handles_out`](crate::Gauges::handles_out).
    pub fn wait_until_devices_torn_down(&self, timeout: Duration) -> bool {
        self.shared
            .teardowns
            .wait(Instant::now().checked_add(timeout))
    }

    /// The instance's function table.
    pub(crate) fn vk(&self) -> &ash::Instance {
        &self.shared.instance
    }

    /// Its devices not yet torn down.
    pub(crate) fn teardowns(&self) -> &Arc<Teardowns> {
        &self.shared.teardowns
    }
}

/// Which way [`Instance::new_or_adapted`] got its instance.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum InstancePath {
    /// The system's Vulkan loader and its drivers, as they are ([`Instance::new`], under the
    /// floor the host asks for: [`Instance::small_floor`]).
    Normal,
    /// The adapter (`metal2vulkan_adapter`) between the runtime and the loader: no device passed
    /// the floor as it is, and one does with Vulkan 1.3's facilities built over an older driver.
    /// Experimental: it has not run on an older Mali GPU.
    Adapted {
        /// The devices are checked under the small floor ([`Instance::small_floor`]): none passed
        /// the floor behind the adapter, and one passes the small floor, whether or not the host
        /// asked for it. A consumer whose guest cannot draw with that little reads it here and
        /// takes its own next path.
        small_floor: bool,
    },
}

/// The floor an instance behind the adapter is checked under, by what its devices pass: the floor
/// (`Some(false)`) where one passes it, the small floor (`Some(true)`) where none does and one
/// passes that, `None` where none passes either. `under_small` is asked only where the floor has
/// no device.
fn adapted_floor(under_floor: bool, under_small: impl FnOnce() -> bool) -> Option<bool> {
    if under_floor {
        Some(false)
    } else if under_small() {
        Some(true)
    } else {
        None
    }
}

#[test]
fn behind_the_adapter_the_small_floor_is_tried_where_the_floor_has_no_device() {
    let unasked = || -> bool { panic!("the floor has a device") };
    assert_eq!(adapted_floor(true, unasked), Some(false));
    assert_eq!(adapted_floor(false, || true), Some(true));
    assert_eq!(adapted_floor(false, || false), None);
}

impl Instance {
    /// No Metal counterpart: [`Instance::new`], and where none of its devices passes the floor,
    /// the same loader behind the adapter, which shows a Vulkan 1.1 or 1.2 driver as Vulkan 1.3
    /// (synchronization 2, dynamic rendering, maintenance 4 and copy commands 2 through the
    /// driver's extensions or built from Vulkan 1.0 commands; the adapter crate lists what it
    /// does not cover). Answers which way it went; the adapter path warns on standard error that
    /// it is experimental. Where no device passes either way the first instance comes back
    /// ([`InstancePath::Normal`]), whose devices say what they lack ([`PhysicalDevice::check`]); the
    /// consumer's next path (drawing on the CPU) is its own.
    ///
    /// The order, each step taken only where the one before has no device that passes:
    ///
    /// 1. the loader as it is, under the floor the host asks for ([`Instance::small_floor`]:
    ///    the floor, or the small floor where the host set `M2V_SMALL_FLOOR`);
    /// 2. behind the adapter, under the floor;
    /// 3. behind the adapter, under the small floor ([`InstancePath::Adapted`] with `small_floor`
    ///    true), which the host need not have asked for: the device this path exists for (ARM's
    ///    Mali-G78, a Vulkan 1.1 driver) is below the floor behind the adapter too, and what is
    ///    left to it otherwise is the consumer's CPU path. Its devices then draw as under a small
    ///    floor the host asked for.
    ///
    /// `vouch` is the consumer's word for core features a driver does not report but runs
    /// correctly (`shaderInt64` of a Mali-G78 driver, for one), passed to the adapter
    /// ([`metal2vulkan_adapter::Mask::vouch`]): called once per physical device with the driver's
    /// properties, each feature it sets is reported as present. The runtime reads no identity
    /// itself; the decision is the consumer's. It is used on the adapter path only.
    ///
    /// Err: as [`Instance::new`].
    pub fn new_or_adapted(
        extensions: &[&CStr],
        vouch: Option<metal2vulkan_adapter::Vouch>,
    ) -> Result<(Instance, InstancePath), Error> {
        let normal = Instance::new(extensions)?;
        let passes = |instance: &Instance, small_floor: bool| {
            instance
                .physical_devices()
                .map(|all| all.iter().any(|d| d.check_under(small_floor).is_ok()))
                .unwrap_or(false)
        };
        if passes(&normal, normal.small_floor()) {
            return Ok((normal, InstancePath::Normal));
        }
        // SAFETY: the system's loader; it stays loaded for the rest of the process (forgotten below).
        let Ok(entry) = (unsafe { load(None) }) else {
            return Ok((normal, InstancePath::Normal));
        };
        let mask = metal2vulkan_adapter::Mask {
            vouch,
            ..metal2vulkan_adapter::Mask::default()
        };
        let Ok(adapter) = metal2vulkan_adapter::install(entry.static_fn().get_instance_proc_addr, mask) else {
            return Ok((normal, InstancePath::Normal));
        };
        // SAFETY: the adapter's entry answers like a driver's; the loader behind it is never
        // unloaded, so it stays loaded for as long as the instance lives.
        let adapted = unsafe { Instance::from_driver_under(adapter.get_instance_proc_addr(), extensions, false) };
        std::mem::forget(entry);
        let Ok(instance) = adapted else {
            return Ok((normal, InstancePath::Normal));
        };
        let Some(small_floor) = adapted_floor(passes(&instance, false), || passes(&instance, true))
        else {
            return Ok((normal, InstancePath::Normal));
        };
        instance.shared.small_floor.store(small_floor, Ordering::Release);
        eprintln!(
            "metal2vulkan: this GPU's driver is older than Vulkan 1.3; running through the \
             experimental adapter layer (not verified on this hardware){}",
            if small_floor { ", under the small floor" } else { "" }
        );
        Ok((instance, InstancePath::Adapted { small_floor }))
    }
}

/// The Vulkan loader's standard names on this platform, in the order [`load`] tries them through
/// the system's library search.
const LOADER_NAMES: &[&str] = if cfg!(windows) {
    &["vulkan-1.dll"]
} else if cfg!(target_vendor = "apple") {
    &["libvulkan.dylib", "libvulkan.1.dylib"]
} else {
    &["libvulkan.so.1", "libvulkan.so"]
};

/// The Vulkan loader: the library at `path` where one is given, else the first of
/// [`LOADER_NAMES`] the system's library search finds. Err: the given path's failure, or the
/// first name's where none loads.
///
/// # Safety
///
/// `path`, where given, is a Vulkan loader.
unsafe fn load(path: Option<&Path>) -> Result<ash::Entry, ash::LoadingError> {
    // SAFETY: the library is the caller's loader, or the system's under a loader's standard name;
    // loading a loader runs its initialisation and nothing else.
    let from = |name: &std::ffi::OsStr| unsafe { ash::Entry::load_from(name) };
    match path {
        Some(path) => from(path.as_os_str()),
        None => from(LOADER_NAMES[0].as_ref()).or_else(|first| {
            (LOADER_NAMES[1..].iter())
                .find_map(|name| from(name.as_ref()).ok())
                .ok_or(first)
        }),
    }
}

/// The names of the instance extensions `listed` holds.
fn names(listed: Result<Vec<vk::ExtensionProperties>, vk::Result>) -> Result<Vec<CString>, Error> {
    let listed = listed.map_err(Error::vulkan("vkEnumerateInstanceExtensionProperties"))?;
    Ok((listed.iter())
        .filter_map(|properties| properties.extension_name_as_c_str().ok())
        .map(CStr::to_owned)
        .collect())
}

/// The instance extensions instance creation enables: the floor's, then each of the optional
/// ones' and of `extensions` that is offered, once each, and where the consumer gives drivers
/// (`direct`), direct driver loading, which only the loader offers. Without drivers, an extension
/// is offered where the `loader` lists it. With them (`drivers`, the names they list), the loader
/// loads no driver its manifests name, though its list holds their extensions too: there an
/// extension is offered where a given driver lists it, or, for the optional ones, which the loader
/// implements itself (`VK_KHR_portability_enumeration`), where the loader lists it. Err:
/// [`Error::NoDirectDriverLoading`] where `direct` and the loader does not list it.
pub(crate) fn enabled(
    loader: &[CString],
    drivers: &[CString],
    extensions: &[&CStr],
    direct: bool,
) -> Result<Vec<CString>, Error> {
    let mut names: Vec<CString> = (floor::INSTANCE_EXTENSIONS.iter())
        .map(|&name| name.to_owned())
        .collect();
    let lists =
        |list: &[CString], name: &CStr| list.iter().any(|offered| offered.as_c_str() == name);
    let optional = (floor::OPTIONAL_INSTANCE_EXTENSIONS.iter()).map(|&name| (name, true));
    let asked = extensions.iter().map(|&name| (name, false));
    for (name, in_the_loader) in optional.chain(asked) {
        let offered = lists(drivers, name) || ((!direct || in_the_loader) && lists(loader, name));
        if offered && !names.iter().any(|enabled| enabled.as_c_str() == name) {
            names.push(name.to_owned());
        }
    }
    if direct {
        let direct = ash::lunarg::direct_driver_loading::NAME;
        if !loader.iter().any(|offered| offered.as_c_str() == direct) {
            return Err(Error::NoDirectDriverLoading);
        }
        if !names.iter().any(|enabled| enabled.as_c_str() == direct) {
            names.push(direct.to_owned());
        }
    }
    Ok(names)
}

impl Drop for Shared {
    fn drop(&mut self) {
        // SAFETY: every physical device and device made from the instance holds a clone of it, so
        // none is alive; the consumer's own objects are gone by its contract.
        unsafe { self.instance.destroy_instance(None) };
    }
}

/// No Metal counterpart: one entry of `MTLCopyAllDevices` before it is opened, a physical device
/// of one [`Instance`]. [`Device::new`](crate::Device::new) opens it; holding it keeps the instance
/// alive.
#[derive(Clone)]
pub struct PhysicalDevice {
    instance: Instance,
    raw: vk::PhysicalDevice,
}

impl PhysicalDevice {
    /// No Metal counterpart: the Vulkan handle, for the consumer's own queries (its name, its
    /// surface support).
    pub fn raw(&self) -> vk::PhysicalDevice {
        self.raw
    }

    /// No Metal counterpart (every Metal device runs every program its family supports): checks
    /// the device against the runtime's floor. Returns what it offers above the floor, or every
    /// item of the floor it lacks; for memory it checks only that a type with each set of flags
    /// exists, and [`Device::new`](crate::Device::new) finishes the check on the created device.
    pub fn check(&self) -> Result<floor::Capabilities, floor::BelowFloor> {
        self.check_under(self.instance.small_floor())
    }

    /// [`PhysicalDevice::check`] under the floor (`small_floor` false) or the small floor.
    pub(crate) fn check_under(&self, small_floor: bool) -> Result<floor::Capabilities, floor::BelowFloor> {
        let (entry, instance) = self.instance.raw();
        // SAFETY: the instance listed the device, and was created at the floor's version.
        unsafe { floor::check(entry, instance, self.raw, small_floor) }
    }

    /// The instance that listed it.
    pub(crate) fn instance(&self) -> &Instance {
        &self.instance
    }
}
