//! A driver's pipeline compile that faults, on Android: the vendor's shader compiler runs in this
//! process, and one shader it dereferences a null pointer over would end every consumer's device
//! with it. [`guarded`] runs a call into the driver so that a fault on its thread, inside the
//! call, ends the call alone: the thread leaves the driver's frames as they are (what they held
//! is lost) and the call is answered as failed.
//!
//! Elsewhere the call runs as it is.

#[cfg(target_os = "android")]
mod imp {
    use std::cell::UnsafeCell;
    use std::mem::MaybeUninit;
    use std::sync::Once;
    use std::sync::atomic::{AtomicI32, Ordering};

    /// A thread inside a guarded call: its id (0 free, negative taken and not yet armed), the
    /// signal that ended its call, and where it goes back to.
    struct Slot {
        tid: AtomicI32,
        signal: AtomicI32,
        env: Env,
    }

    /// A `sigjmp_buf`, larger than bionic's (32 words on arm64).
    #[repr(C, align(16))]
    struct Env(UnsafeCell<[u64; 64]>);

    // SAFETY: a slot's `env` is its one thread's, from its taking the slot to its giving it back.
    unsafe impl Sync for Slot {}

    const SLOTS: usize = 16;
    static TABLE: [Slot; SLOTS] = [const {
        Slot {
            tid: AtomicI32::new(0),
            signal: AtomicI32::new(0),
            env: Env(UnsafeCell::new([0; 64])),
        }
    }; SLOTS];

    const SIGNALS: [libc::c_int; 5] = [
        libc::SIGSEGV,
        libc::SIGBUS,
        libc::SIGILL,
        libc::SIGFPE,
        libc::SIGABRT,
    ];

    /// The handlers the process had, which take a signal that is not a guarded call's.
    struct Before(UnsafeCell<[MaybeUninit<libc::sigaction>; SIGNALS.len()]>);
    // SAFETY: written once, under `INSTALL`, before the handlers that read it are set.
    unsafe impl Sync for Before {}
    static BEFORE: Before = Before(UnsafeCell::new([MaybeUninit::uninit(); SIGNALS.len()]));
    static INSTALL: Once = Once::new();

    unsafe extern "C" {
        fn sigsetjmp(env: *mut u64, save_mask: libc::c_int) -> libc::c_int;
        fn siglongjmp(env: *mut u64, value: libc::c_int) -> !;
    }

    extern "C" fn on_signal(
        signal: libc::c_int,
        info: *mut libc::siginfo_t,
        context: *mut libc::c_void,
    ) {
        // SAFETY: `gettid` is async-signal-safe.
        let tid = unsafe { libc::gettid() };
        for slot in &TABLE {
            if slot.tid.load(Ordering::Acquire) == tid {
                slot.signal.store(signal, Ordering::Release);
                slot.tid.store(-tid, Ordering::Release);
                // SAFETY: the slot is this thread's and armed: `enter` filled `env` on this
                // thread, and its frame is live, below the driver's.
                unsafe { siglongjmp(slot.env.0.get().cast(), 1) }
            }
        }
        // Not a guarded call's: the handler the process had (the system's crash reporter).
        let index = SIGNALS.iter().position(|s| *s == signal);
        // SAFETY: `BEFORE` was written before this handler was set.
        let before = index.map(|i| unsafe { (*BEFORE.0.get())[i].assume_init() });
        match before {
            Some(before)
                if before.sa_sigaction != libc::SIG_DFL && before.sa_sigaction != libc::SIG_IGN =>
            {
                if before.sa_flags & libc::SA_SIGINFO != 0 {
                    // SAFETY: a handler of this signature, as its flags say.
                    let handler: extern "C" fn(libc::c_int, *mut libc::siginfo_t, *mut libc::c_void) =
                        unsafe { std::mem::transmute(before.sa_sigaction) };
                    handler(signal, info, context);
                } else {
                    // SAFETY: a handler of this signature, as its flags say.
                    let handler: extern "C" fn(libc::c_int) =
                        unsafe { std::mem::transmute(before.sa_sigaction) };
                    handler(signal);
                }
            }
            _ => {
                // SAFETY: sets the signal's default action; the fault runs again under it.
                unsafe { libc::signal(signal, libc::SIG_DFL) };
            }
        }
    }

    fn install() {
        INSTALL.call_once(|| {
            for (i, signal) in SIGNALS.iter().enumerate() {
                // SAFETY: a zeroed `sigaction` is valid; the handler is async-signal-safe.
                unsafe {
                    let mut action: libc::sigaction = std::mem::zeroed();
                    action.sa_sigaction = on_signal as *const () as usize;
                    action.sa_flags = libc::SA_SIGINFO | libc::SA_ONSTACK;
                    libc::sigemptyset(&mut action.sa_mask);
                    let before = (*BEFORE.0.get())[i].as_mut_ptr();
                    libc::sigaction(*signal, &action, before);
                }
            }
        });
    }

    /// Runs `call` armed. `false` where a signal ended it.
    #[inline(never)]
    unsafe fn enter(slot: &Slot, tid: libc::c_int, call: &mut dyn FnMut()) -> bool {
        // SAFETY: the slot is this thread's. Nothing this frame holds is read once the jump
        // comes back here.
        if unsafe { sigsetjmp(slot.env.0.get().cast(), 1) } != 0 {
            return false;
        }
        slot.tid.store(tid, Ordering::Release);
        call();
        slot.tid.store(-tid, Ordering::Release);
        true
    }

    /// `call`'s answer, or the signal that ended it on this thread.
    pub(crate) fn guarded<T>(call: impl FnOnce() -> T) -> Result<T, i32> {
        install();
        // SAFETY: no precondition.
        let tid = unsafe { libc::gettid() };
        let taken = TABLE.iter().find(|slot| {
            slot.tid
                .compare_exchange(0, -tid, Ordering::AcqRel, Ordering::Relaxed)
                .is_ok()
        });
        // More threads inside the driver than slots: the call as it is.
        let Some(slot) = taken else {
            return Ok(call());
        };
        let mut call = Some(call);
        let mut answer = None;
        // SAFETY: the slot is this thread's until it is given back below.
        let whole = unsafe {
            enter(slot, tid, &mut || {
                if let Some(call) = call.take() {
                    answer = Some(call());
                }
            })
        };
        let signal = slot.signal.swap(0, Ordering::AcqRel);
        slot.tid.store(0, Ordering::Release);
        match (whole, answer) {
            (true, Some(answer)) => Ok(answer),
            _ => Err(signal),
        }
    }
}

#[cfg(target_os = "android")]
pub(crate) use imp::guarded;

/// `call`'s answer: no driver is guarded here.
#[cfg(not(target_os = "android"))]
pub(crate) fn guarded<T>(call: impl FnOnce() -> T) -> Result<T, i32> {
    Ok(call())
}
