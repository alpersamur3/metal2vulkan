//! Checkpoint pacing and real reaper lookup/write with a test Vulkan dispatch.

use super::*;

#[test]
fn idle_small_growth_checkpoints_once_without_a_new_creation() {
    let caches = Caches::new(None, DEFAULT_CAP, &Counters::new());
    let now = 100_000_000;
    assert_eq!(caches.look_in(now), None);
    let PipelineCheckpoint::Later(at) = pipeline_checkpoint(800, 820, now, 0) else {
        panic!("small growth should be deferred");
    };
    assert_eq!(at, now + SMALL_GROWTH_MIN_NANOS);
    caches.pipeline_checkpoint_at.store(at, Relaxed);
    assert_eq!(caches.look_in(now), Some(Duration::from_nanos(at - now)));
    assert_eq!(caches.look_in(at), Some(Duration::ZERO));
    assert_eq!(
        pipeline_checkpoint(800, 840, at - 1, at),
        PipelineCheckpoint::Later(at)
    );
    assert_eq!(
        pipeline_checkpoint(800, 840, at, at),
        PipelineCheckpoint::Write
    );
    assert_eq!(
        pipeline_checkpoint(840, 840, at, at),
        PipelineCheckpoint::Clean
    );
}

#[test]
fn large_blobs_do_not_checkpoint_tiny_changes_at_the_small_blob_rate() {
    let written = 64 << 20;
    let now = 100;
    assert_eq!(
        pipeline_checkpoint(written, written + 4096, now, 0),
        PipelineCheckpoint::Later(now + 40_000_000_000),
    );
}

#[test]
fn deferred_reaper_look_persists_a_blob_without_another_creation() {
    use ash::vk::Handle;
    use std::ffi::c_void;

    const SIZE: usize = 824;
    const DATA: [u8; SIZE] = [0xa3; SIZE];

    unsafe extern "system" fn get_cache_data(
        _: vk::Device,
        _: vk::PipelineCache,
        size: *mut usize,
        data: *mut c_void,
    ) -> vk::Result {
        if !data.is_null() {
            // SAFETY: this is the size of the caller's output buffer, per the Vulkan ABI.
            if unsafe { *size } < SIZE {
                return vk::Result::INCOMPLETE;
            }
            // SAFETY: we checked that the buffer can hold SIZE bytes; DATA is separate.
            unsafe { std::ptr::copy_nonoverlapping(DATA.as_ptr(), data.cast::<u8>(), SIZE) };
        }
        // SAFETY: Vulkan provides a writable size pointer even in the size-only query.
        unsafe { *size = SIZE };
        vk::Result::SUCCESS
    }

    // SAFETY: the only call made through this device is the named test getter.
    let device = unsafe {
        ash::Device::load_with(
            |name| match name.to_bytes() {
                b"vkGetPipelineCacheData" => get_cache_data as *const c_void,
                _ => std::ptr::null(),
            },
            vk::Device::from_raw(1),
        )
    };
    let counters = Counters::new();
    let dir = std::env::temp_dir().join(format!(
        "m2v-checkpoint-{}-{}",
        std::process::id(),
        host_time()
    ));
    let caches = Caches::new(Some(&dir), DEFAULT_CAP, &counters);
    let path = dir.join("pipelines-test");
    caches.blob.set(path.clone()).unwrap();
    {
        let mut pipelines = lock(&caches.pipelines);
        pipelines.written = 800;
        pipelines.current = Some(Arc::new(PipelineCache(vk::PipelineCache::from_raw(2))));
    }

    // SAFETY: the fake cache belongs to the fake device; no creation thread exists.
    unsafe { caches.look(&device, &counters) };
    assert!(!path.exists(), "quiet look must defer subthreshold growth");
    assert_ne!(caches.pipeline_checkpoint_at.load(Relaxed), 0);
    assert!(!caches.grown.load(SeqCst));

    // Simulate the timer expiring without a guest creation, then execute the real reaper
    // lookup and write path. No five-second test sleep or driver needed.
    let now = host_time().max(1);
    caches.pipeline_checkpoint_at.store(now, Relaxed);
    assert_eq!(caches.look_in(now), Some(Duration::ZERO));
    // SAFETY: same fake device and exclusive test ownership as above.
    unsafe { caches.look(&device, &counters) };
    assert_eq!(unframe(&fs::read(&path).unwrap()), Some(DATA.as_slice()));
    assert_eq!(lock(&caches.pipelines).written, SIZE as u64);
    assert_eq!(caches.look_in(host_time()), None);
    caches.join_removal();
    drop(caches);
    fs::remove_dir_all(dir).unwrap();
}

#[test]
fn substantial_growth_does_not_wait_and_checkpoint_respects_quiet_window() {
    let caches = Caches::new(None, DEFAULT_CAP, &Counters::new());
    let now = 100_000_000;
    let at = now + SMALL_GROWTH_MIN_NANOS;
    assert_eq!(
        pipeline_checkpoint(800, 1001, now, at),
        PipelineCheckpoint::Write
    );
    caches.pipeline_checkpoint_at.store(at, Relaxed);
    caches.grown.store(true, SeqCst);
    caches.created.store(now, Relaxed);
    assert_eq!(caches.look_in(now), Some(Duration::from_nanos(QUIET_NANOS)));
    caches.grown.store(false, SeqCst);
    caches.created.store(at - 1, Relaxed);
    assert_eq!(
        caches.look_in(at),
        Some(Duration::from_nanos(QUIET_NANOS - 1))
    );
}
