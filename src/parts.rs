//! Helpers for code running inside a job that may run as parts.
//!
//! A job submitted with [`crate::JobSpec::parts`] may run as up to N parts on
//! separate machines at once. Every part runs the same command with the same
//! inputs, and each one learns which part it is from two environment
//! variables, `PGR_PART_INDEX` (from 0) and `PGR_PART_COUNT`. When the job
//! runs whole on one machine they are not set, and the job is part 0 of 1.
//!
//! ```
//! let mut files = vec!["a.mp4", "b.mp4", "c.mp4"];
//! files.sort();
//! let (index, count) = pogoro::part();
//! for f in pogoro::my_share(&files) {
//!     // ...
//! }
//! ```

/// The variable that holds this part's index, from 0.
pub const PART_INDEX_ENV: &str = "PGR_PART_INDEX";
/// The variable that holds how many parts the job runs as.
pub const PART_COUNT_ENV: &str = "PGR_PART_COUNT";

/// `(index, count)` of this part: `(0, 1)` when the job is not split. A value
/// that is missing or does not make sense counts as not split.
pub fn part() -> (usize, usize) {
    part_from(
        std::env::var(PART_INDEX_ENV).ok().as_deref(),
        std::env::var(PART_COUNT_ENV).ok().as_deref(),
    )
}

/// [`part`] from the two values as given (for tests).
pub fn part_from(index: Option<&str>, count: Option<&str>) -> (usize, usize) {
    let parse = |v: Option<&str>| v.and_then(|s| s.trim().parse::<i64>().ok());
    match (parse(index), parse(count)) {
        (Some(i), Some(n)) if n >= 1 && (0..n).contains(&i) => (i as usize, n as usize),
        _ => (0, 1),
    }
}

/// `[start, end)` of part `index` of `count` over `total` items: consecutive
/// slices whose sizes differ by at most one, the larger ones first. Panics when
/// that part does not exist (`index >= count`).
pub fn share_bounds(total: usize, index: usize, count: usize) -> (usize, usize) {
    assert!(index < count, "part {index} of {count} does not exist");
    let (size, extra) = (total / count, total % count);
    let start = index * size + index.min(extra);
    (start, start + size + usize::from(index < extra))
}

/// This part's consecutive slice of `items`. Every part must see the same items
/// in the same order (sort file lists first); together the parts cover each
/// item exactly once. Not split: every item.
pub fn my_share<T>(items: &[T]) -> &[T] {
    let (index, count) = part();
    share_of(items, index, count)
}

/// Part `index` of `count`'s slice of `items` (see [`my_share`]).
pub fn share_of<T>(items: &[T], index: usize, count: usize) -> &[T] {
    let (start, end) = share_bounds(items.len(), index, count);
    &items[start..end]
}
