//! A diagnostic for the draws refused as [`DrawKind::FetchedAttachment`](crate::DrawKind): which
//! predicate refused, and the facts of the attachment it refused. It changes nothing a draw does.
//!
//! The refusing code ([`RenderCommandEncoder`](crate::RenderCommandEncoder)'s draw and its
//! attachment reads) hands the facts to [`note`]. A refusal whose facts are those of the thread's
//! previous refusal is a repeat (the draws a refused pass goes on to make): it is not counted and
//! keeps no line. The first [`FIRST`] other refusals of the process keep theirs, then every
//! [`EVERY`]th one, the count in it (`FA#n`). The line waits in a per-thread slot until the
//! consumer, which gets the refusal as an `Err` on the same thread, takes it with
//! [`take_fetch_refusal`] and puts it into its own log. A refusal that keeps no line clears the
//! slot, so a stale line is never taken for a later error.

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
    /// The facts of this thread's previous refusal.
    static PREVIOUS: RefCell<String> = const { RefCell::new(String::new()) };
}

/// Whether the `n`th refusal (counted from 1) keeps its line.
pub(crate) fn keeps(n: u64) -> bool {
    n <= FIRST || n % EVERY == 0
}

/// Counts a refusal that is not a repeat; where it keeps its line, the line is `facts`, after the count. `facts` is made
/// for every refusal, to tell a repeat (refusals are rare, and the text short).
///
/// In the crate's own tests every refusal that is not a repeat keeps its line, whichever the process has counted (the tests of
/// one process share the count and run in any order).
pub(crate) fn note(facts: impl FnOnce() -> String) {
    note_in(&REFUSALS, cfg!(test), facts)
}

fn note_in(count: &AtomicU64, all: bool, facts: impl FnOnce() -> String) {
    let facts = facts();
    let repeat = PREVIOUS.with(|previous| {
        let mut previous = previous.borrow_mut();
        let same = *previous == facts;
        if !same {
            previous.clone_from(&facts);
        }
        same
    });
    let line = if repeat {
        None
    } else {
        let n = count.fetch_add(1, Ordering::Relaxed) + 1;
        (all || keeps(n)).then(|| format!("FA#{n} {facts}"))
    };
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

    /// A line is taken once; a refusal that keeps none leaves nothing behind it; a repeat of the
    /// thread's previous refusal counts nothing and keeps nothing. A count of this test's own, so
    /// draws refused by other tests do not move it.
    #[test]
    fn a_line_is_taken_once_and_never_stale() {
        let count = AtomicU64::new(0);
        for n in 1..=1100u64 {
            let facts = || format!("facts {n}");
            if keeps(n) {
                note_in(&count, false, facts);
                let line = take_fetch_refusal().expect("a kept refusal leaves its line");
                assert_eq!(line, format!("FA#{n} facts {n}"));
                assert_eq!(take_fetch_refusal(), None, "taken once");
            } else {
                LINE.with(|slot| *slot.borrow_mut() = Some("stale".into()));
                note_in(&count, false, facts);
                assert_eq!(
                    take_fetch_refusal(),
                    None,
                    "an unkept refusal clears the slot"
                );
            }
            // The draws of the refused pass that follow, the same refusal again.
            LINE.with(|slot| *slot.borrow_mut() = Some("stale".into()));
            note_in(&count, false, facts);
            assert_eq!(take_fetch_refusal(), None, "a repeat keeps no line");
            assert_eq!(count.load(Ordering::Relaxed), n, "and is not counted");
        }
    }
}
