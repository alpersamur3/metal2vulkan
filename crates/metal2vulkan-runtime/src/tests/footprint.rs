//! The pool's footprint (`METAL2VULKAN_BLOCK_MIB`, `METAL2VULKAN_FREE_RESERVE_MS`): the unit's
//! default and its clamp; the staging region's length, the unit at most 16 MiB; the idle rule,
//! which keeps a class's reserve by default and frees it once idle past the reserve's age where
//! that is set, the surplus still at the idle age; the internals the device's making asks for,
//! the staging region only where the reserve is kept; and the texture blocks a set gives back. The
//! values are parsed apart from the process's environment, so no test races another on it.

use crate::memory::{
    first_asked, next_due, next_due_with_idle, next_due_with_idle_and_cap, Footprint, Internal,
    IDLE_AGE_NANOS,
};
use crate::places::returns;
use crate::staging::{Ring, REGION_LEN};

const MIB: u64 = 1 << 20;
const MS: u64 = 1_000_000;

#[test]
fn the_unit_is_16_mib_unless_set_and_clamps_to_1_through_64() {
    let unit = |mib: Option<&str>| Footprint::parse(mib, None).block_len;
    assert_eq!(Footprint::parse(None, None), Footprint::DEFAULT);
    assert_eq!(Footprint::DEFAULT.block_len, 16 * MIB);
    assert_eq!(Footprint::DEFAULT.free_reserve_nanos, 0);
    assert_eq!(unit(Some("4")), 4 * MIB);
    assert_eq!(unit(Some(" 8 ")), 8 * MIB, "blanks around the number");
    assert_eq!(unit(Some("0")), MIB, "below 1 MiB clamps up");
    assert_eq!(unit(Some("1")), MIB);
    assert_eq!(unit(Some("64")), 64 * MIB);
    assert_eq!(unit(Some("4096")), 64 * MIB, "past 64 MiB clamps down");
    for unset in ["", "four", "-4", "4.5", "4MiB"] {
        assert_eq!(unit(Some(unset)), 16 * MIB, "{unset:?} counts as unset");
    }
}

#[test]
fn the_reserve_age_is_milliseconds_and_0_keeps_the_reserve() {
    let footprint = |ms: Option<&str>| Footprint::parse(None, ms);
    assert!(footprint(None).keeps_reserve());
    assert!(footprint(Some("0")).keeps_reserve());
    assert!(footprint(Some("x")).keeps_reserve(), "not a number counts as unset");
    let set = footprint(Some("2000"));
    assert!(!set.keeps_reserve());
    assert_eq!(set.free_reserve_nanos, 2000 * MS);
    assert_eq!(set.block_len, 16 * MIB, "the unit stays the default");
    let huge = footprint(Some(&u64::MAX.to_string()));
    assert_eq!(huge.free_reserve_nanos, u64::MAX, "saturates");
}

#[test]
fn the_staging_region_is_the_unit_at_most_16_mib() {
    assert_eq!(REGION_LEN, 16 * MIB);
    assert_eq!(Footprint::DEFAULT.staging_len(), REGION_LEN);
    let len = |mib: &str| Footprint::parse(Some(mib), None).staging_len();
    assert_eq!(len("4"), 4 * MIB, "a 4 MiB client stages through 4 MiB");
    assert_eq!(len("1"), MIB);
    assert_eq!(len("16"), 16 * MIB, "the render server keeps 16 MiB");
    assert_eq!(len("64"), 16 * MIB, "never more than 16 MiB");
    // The ring of a smaller region takes spans up to its length, and is empty again once each is
    // given up and reclaimed.
    let mut ring = Ring::new(len("4"));
    assert!(ring.is_empty());
    let (number, offset) = ring.take(4 * MIB, false).expect("the whole region");
    assert_eq!(offset, 0);
    assert!(!ring.is_empty());
    assert!(ring.take(256, false).is_none(), "no room past a whole-region span");
    ring.set(number, crate::staging::At::Done);
    ring.reclaim(0);
    assert!(ring.is_empty(), "a region with no live span is one the idle rule may free");
}

#[test]
fn by_default_the_idle_rule_frees_the_surplus_at_the_idle_age_and_never_the_reserve() {
    let keep = Footprint::DEFAULT.free_reserve_nanos;
    let reserve = Some((0, 'r'));
    assert_eq!(next_due(None, reserve, keep), None, "the reserve alone is kept for good");
    assert_eq!(next_due(None::<(u64, char)>, None, keep), None);
    let surplus = Some((5 * MS, 's'));
    assert_eq!(
        next_due(surplus, reserve, keep),
        Some((5 * MS + IDLE_AGE_NANOS, 's')),
        "the surplus, 250 ms after it went idle"
    );
}

#[test]
fn a_reserve_age_frees_the_reserve_once_idle_that_long() {
    let age = Footprint::parse(None, Some("2000")).free_reserve_nanos;
    // The reserve alone: due 2 s after it went idle.
    assert_eq!(next_due(None, Some((7, 'r')), age), Some((7 + 2000 * MS, 'r')));
    // With surplus beside it the surplus goes first, at the idle age.
    let surplus = Some((10 * MS, 's'));
    assert_eq!(next_due(surplus, Some((0, 'r')), age), Some((10 * MS + IDLE_AGE_NANOS, 's')));
    // A reserve idle long before the surplus is due first.
    let late = Some((3000 * MS, 's'));
    assert_eq!(next_due(late, Some((0, 'r')), age), Some((2000 * MS, 'r')));
    // An age shorter than the idle age frees the reserve first.
    let short = Footprint::parse(None, Some("100")).free_reserve_nanos;
    assert_eq!(next_due(surplus, Some((10 * MS, 'r')), short), Some((110 * MS, 'r')));
    // Saturates rather than wrapping.
    assert_eq!(next_due(None, Some((u64::MAX - 1, 'r')), age), Some((u64::MAX, 'r')));
}

#[test]
fn the_staging_region_is_asked_at_the_making_only_where_the_reserve_is_kept() {
    let staging = Internal::StagingRegion as usize;
    let zero = Internal::ZeroSource as usize;
    let ring = Internal::RingBlock as usize;
    let kept = first_asked(Footprint::DEFAULT);
    assert!(kept.iter().all(|&asked| asked), "every internal, the staging region among them");
    let freed = first_asked(Footprint::parse(Some("4"), Some("2000")));
    assert!(!freed[staging], "the first copy makes the staging region");
    assert!(freed[zero] && freed[ring], "the zero source (64 KiB) and the ring's first block");
}

#[test]
fn a_set_gives_back_every_empty_block_where_the_pool_keeps_no_reserve() {
    // Kept: the last empty block of the unit stays for the next place; a second goes back.
    assert!(!returns(true, 1, true), "the one empty unit block is kept");
    assert!(returns(true, 2, true), "a second empty unit block goes back");
    assert!(returns(false, 0, true), "a longer block always goes back");
    // No reserve: even the last empty block goes back, for the pool's idle rule to free.
    assert!(returns(true, 1, false), "the last empty unit block goes back");
    assert!(returns(false, 0, false));
}

#[test]
fn the_surplus_idle_age_defaults_to_250_ms_and_clamps_to_50_ms_through_60_s() {
    let idle = |ms: Option<&str>| Footprint::parse_with_idle(None, None, ms).idle_age_nanos;
    assert_eq!(Footprint::DEFAULT.idle_age_nanos, IDLE_AGE_NANOS);
    assert_eq!(idle(None), IDLE_AGE_NANOS);
    assert_eq!(idle(Some("0")), IDLE_AGE_NANOS, "0 keeps the 250 ms default");
    assert_eq!(idle(Some("x")), IDLE_AGE_NANOS, "not a number counts as unset");
    assert_eq!(idle(Some("10")), 50 * MS, "below 50 ms clamps up");
    assert_eq!(idle(Some("5000")), 5000 * MS);
    assert_eq!(idle(Some("15000")), 15_000 * MS);
    assert_eq!(idle(Some("999999")), 60_000 * MS, "above 60 s clamps down");
    // Longer surplus idle age keeps long/surplus allocations warm past 250 ms.
    let five_s = idle(Some("5000"));
    assert_eq!(
        next_due_with_idle(Some((10 * MS, 's')), Some((0, 'r')), five_s, 0),
        Some((5010 * MS, 's'))
    );
    assert_eq!(
        next_due_with_idle(Some((10 * MS, 's')), Some((0, 'r')), five_s, 2000 * MS),
        Some((2000 * MS, 'r')),
        "a shorter reserve age still fires before the longer surplus idle age"
    );
}

#[test]
fn the_surplus_idle_cap_parses_clamps_and_evicts_excess_immediately() {
    let cap = |mib: Option<&str>| Footprint::parse_full(None, None, Some("2000"), mib).idle_max_bytes;
    assert_eq!(Footprint::DEFAULT.idle_max_bytes, 0);
    assert_eq!(cap(None), 0);
    assert_eq!(cap(Some("0")), 0, "0 means unlimited");
    assert_eq!(cap(Some("abc")), 0, "non-number counts as unset");
    assert_eq!(cap(Some("96")), 96 * MIB);
    assert_eq!(cap(Some("48")), 48 * MIB);
    assert_eq!(cap(Some("99999")), 2048 * MIB, "clamps to 2048 MiB");

    let two_s = 2000 * MS;
    let max = 96 * MIB;
    // At or below cap: waits for the configured idle age.
    assert_eq!(
        next_due_with_idle_and_cap(Some((10 * MS, 's')), Some((0, 'r')), two_s, 0, 96 * MIB, max),
        Some((2010 * MS, 's'))
    );
    // Above cap: oldest surplus allocation is evicted immediately (due = 0), regardless of idle age.
    assert_eq!(
        next_due_with_idle_and_cap(Some((10 * MS, 's')), Some((0, 'r')), two_s, 0, 112 * MIB, max),
        Some((0, 's'))
    );
    // Unlimited (cap == 0): even huge surplus still waits for idle age.
    assert_eq!(
        next_due_with_idle_and_cap(Some((10 * MS, 's')), Some((0, 'r')), two_s, 0, 580 * MIB, 0),
        Some((2010 * MS, 's'))
    );
    // No surplus: cap does not evict the reserve early.
    assert_eq!(
        next_due_with_idle_and_cap(None, Some((5 * MS, 'r')), two_s, 1000 * MS, 128 * MIB, max),
        Some((1005 * MS, 'r'))
    );
}
