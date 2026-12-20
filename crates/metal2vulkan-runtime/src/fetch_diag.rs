//! A diagnostic for the draws refused as [`DrawKind::FetchedAttachment`](crate::DrawKind): which
//! predicate refused, and the facts of the attachment it refused. It changes nothing a draw does.
//!
//! The refusing code ([`RenderCommandEncoder`](crate::RenderCommandEncoder)'s draw and its
//! attachment reads) hands a line to [`note`]. The first [`FIRST`] refusals of the process keep
//! theirs, then every [`EVERY`]th one, with the number of refusals so far in it. The line waits in
//! a per-thread slot until the consumer, which gets the refusal as an `Err` on the same thread,
//! takes it with [`take_fetch_refusal`] and puts it into its own log. A refusal that keeps no line
//! clears the slot, so a stale line is never taken for a later error.

use std::cell::RefCell;
use std::sync::atomic::{AtomicU64, Ordering};

/// How many refusals of a process keep their line, from the first.
pub(crate) const FIRST: u64 = 12;
/// After those, every this many refusals keep theirs.
pub(crate) const EVERY: u64 = 256;

/// Refusals counted so far, in the process.
static REFUSALS: AtomicU64 = AtomicU64::new(0);

thread_local! {
    static LINE: RefCell<Option<String>> = const { RefCell::new(None) };
}

/// Whether the `n`th refusal (counted from 1) keeps its line.
pub(crate) fn keeps(n: u64) -> bool {
    n <= FIRST || n % EVERY == 0
}

/// Counts a refusal; where it keeps its line, `facts` makes it (the text after the count).
///
/// In the crate's own tests every refusal keeps its line, whichever the process has counted
/// (the tests of one process share the count and run in any order).
pub(crate) fn note(facts: impl FnOnce() -> String) {
    note_in(&REFUSALS, cfg!(test), facts)
}

fn note_in(count: &AtomicU64, all: bool, facts: impl FnOnce() -> String) {
    let n = count.fetch_add(1, Ordering::Relaxed) + 1;
    let line = (all || keeps(n)).then(|| format!("FA#{n} {}", facts()));
    LINE.with(|slot| *slot.borrow_mut() = line);
}

/// The line the last refusal of this thread kept, once: for the consumer to log beside the error
/// the refusal returned.
pub fn take_fetch_refusal() -> Option<String> {
    LINE.with(|slot| slot.borrow_mut().take())
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The first twelve refusals and then every 256th keep their line.
    #[test]
    fn refusals_are_kept_by_count() {
        let kept: Vec<u64> = (1..=1100).filter(|n| keeps(*n)).collect();
        let mut want: Vec<u64> = (1..=12).collect();
        want.extend([256, 512, 768, 1024]);
        assert_eq!(kept, want);
    }

    /// A line is taken once; a refusal that keeps none leaves nothing behind it. A count of
    /// this test's own, so draws refused by other tests do not move it.
    #[test]
    fn a_line_is_taken_once_and_never_stale() {
        let count = AtomicU64::new(0);
        for n in 1..=1100u64 {
            if keeps(n) {
                note_in(&count, false, || format!("facts {n}"));
                let line = take_fetch_refusal().expect("a kept refusal leaves its line");
                assert_eq!(line, format!("FA#{n} facts {n}"));
                assert_eq!(take_fetch_refusal(), None, "taken once");
            } else {
                LINE.with(|slot| *slot.borrow_mut() = Some("stale".into()));
                note_in(&count, false, || {
                    unreachable!("an unkept refusal asks for no facts")
                });
                assert_eq!(
                    take_fetch_refusal(),
                    None,
                    "an unkept refusal clears the slot"
                );
            }
        }
    }
}
