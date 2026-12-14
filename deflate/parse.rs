#[cfg(feature = "internals")]
#[path = "band_probe.rs"]
pub(super) mod band_probe;

use super::bitstream::{
    Block, DISTANCE_EXTRA, LENGTH_EXTRA, Token, code_lengths, distance_slot, frequencies,
    length_slot,
};
use super::flags::*;

const SEED_MIN_MATCH: u16 = 5;
// A match spanning the greedy endpoint must include this four-byte suffix.
// Probe it once, then walk back to a legal pixel boundary.
#[inline(never)]
fn bridge(
    a: &mut Alternatives,
    raw: &[u8],
    origin: usize,
    base: usize,
    end: usize,
    cursor: usize,
    stop: usize,
    skip_until: usize,
    next_token: usize,
    heads: &[usize],
    recent: &mut [usize],
    row: usize,
    b: usize,
    period: usize,
) -> usize {
    let after = (skip_until - 4).min(stop);

    if next_token < end && next_token - cursor >= 8 {
        let t = next_token;
        let x = t - origin;
        let four = u32::from_le_bytes(raw[x - 3..=x].try_into().unwrap());
        let key = |v: u32| (v.wrapping_mul(0x1e35a7bd) >> 16) as usize;
        let old = heads[key(four)];
        let close = recent[key(four >> 8)];
        let ds = [
            b,
            row,
            (t - 3).wrapping_sub(old),
            (t - 2).wrapping_sub(close),
            row - b,
            row.saturating_add(b),
        ];
        let mut hits = [(0usize, Match::default()); 12];
        let mut count = 0;
        for (j, &d) in ds.iter().enumerate() {
            if d == 0
                || d > 32768
                || d + 3 > t
                || ds[..j].contains(&d)
                || raw[x - 3 - d..=x - d] != raw[x - 3..=x]
            {
                continue;
            }
            let mut left = t - 3;
            while left > cursor && left > d && raw[left - origin - 1] == raw[left - origin - 1 - d]
            {
                left -= 1;
            }
            let line = left / row * row;
            let mut start = line + 1 + (left - line).saturating_sub(1).div_ceil(b) * b;
            if start == line + row {
                start += 1;
            }
            if start >= after {
                continue;
            }
            let right = t + match_len(raw, x, d, (end - t).min(258));
            for k in 0..2 {
                if k == 1 {
                    let line = (after - 1) / row * row;
                    if line + 1 >= after {
                        break;
                    }
                    let near = line + 1 + (after - line - 2) / b * b;
                    if near <= start {
                        break;
                    }
                    start = near;
                }
                let len = (right - start).min(258);
                if len > t - start {
                    hits[count] = (
                        start,
                        Match {
                            len: len as u16,
                            distance: d as u16,
                        },
                    );
                    count += 1;
                }
            }
        }
        hits[..count].sort_unstable_by_key(|h| (h.0, h.1.len));
        for &(pos, m) in &hits[..count] {
            a.offsets.resize(pos - base + 1, a.items.len());
            a.items.push(m);
        }
    }
    let first = cursor.max(after.saturating_sub(period));
    for i in first..after {
        let x = i - origin;
        let word = u32::from_le_bytes([raw[x], raw[x + 1], raw[x + 2], 0]);
        recent[(word.wrapping_mul(0x1e35a7bd) >> 16) as usize] = i;
    }
    a.offsets.resize(after - base, a.items.len());

    after
}
const PRICE_PRIOR: f64 = 0.5;
const LITERAL_SEED_LENGTH_COST: u32 = 109 * 16;

#[derive(Clone, Copy, Default)]
struct Match {
    len: u16,
    distance: u16,
}

fn hash_prefix(word: u64, mask: u64) -> u64 {
    (word & mask).wrapping_mul(0x9e3779b97f4a7c15)
}

// Extend into literals since the last match without changing the end
// position or the dictionary. Those bytes were already counted as literals.
fn extend_back(
    raw: &[u8],
    literal_start: usize,
    mut at: usize,
    mut len: usize,
    distance: usize,
    literals: &mut [u32; 286],
) -> (usize, usize) {
    while at > literal_start && at > distance && len < 258 && raw[at - 1] == raw[at - 1 - distance]
    {
        at -= 1;
        len += 1;
        literals[raw[at] as usize] -= 1;
    }
    (at, len)
}

#[inline(always)]
fn match_len(data: &[u8], at: usize, distance: usize, limit: usize) -> usize {
    let left = &data[at..at + limit];
    let right = &data[at - distance..at - distance + limit];
    let mut n = 0;
    while n + 32 <= limit {
        let a = &left[n..][..32];
        let b = &right[n..][..32];
        for i in [0, 8, 16, 24] {
            let x = u64::from_le_bytes(a[i..i + 8].try_into().unwrap());
            let y = u64::from_le_bytes(b[i..i + 8].try_into().unwrap());
            if x != y {
                return n + i + (x ^ y).trailing_zeros() as usize / 8;
            }
        }
        n += 32;
    }
    while n + 8 <= limit {
        let x = u64::from_le_bytes(left[n..n + 8].try_into().unwrap());
        let y = u64::from_le_bytes(right[n..n + 8].try_into().unwrap());
        if x != y {
            return n + (x ^ y).trailing_zeros() as usize / 8;
        }
        n += 8;
    }
    while n < limit && left[n] == right[n] {
        n += 1;
    }
    n
}

struct Alternatives {
    offsets: Vec<usize>,
    items: Vec<Match>,
}

const ALTERNATIVES: u32 = TREE | SPECIAL;

// Insert the newest suffix at the root, splitting the old tree into smaller
// and larger suffixes. Each side supplies a known common prefix for the search.
fn tree_insert(
    children: &mut [[usize; 2]],
    raw: &[u8],
    origin: usize,
    at: usize,
    mut node: usize,
    depth: usize,
    nice: usize,
    collect: bool,
    found: &mut Vec<Match>,
) {
    // Each window position owns two consecutive edges. Keep both open
    // edges and their common prefix lengths in registers during the walk.
    let children = children
        .as_flattened_mut()
        .first_chunk_mut::<65536>()
        .unwrap();
    let mut left = (at & 32767) * 2;
    let mut right = left + 1;
    let (mut lo, mut hi) = (0, 0);
    let limit = nice.min(258).min(raw.len() - (at - origin));
    let mut record = 2;
    for _ in 0..depth {
        if node >= at || at - node > 32768 {
            break;
        }
        let mut common = lo.min(hi);
        let mut side = None;
        if limit - common >= 8 {
            // Big-endian words give both the first differing byte and the
            // tree direction without another dependent load from the window.
            let a = at - origin + common;
            let b = node - origin + common;
            let x = u64::from_be_bytes(raw[a..a + 8].try_into().unwrap());
            let y = u64::from_be_bytes(raw[b..b + 8].try_into().unwrap());
            common += (x ^ y).leading_zeros() as usize / 8;
            if x != y {
                side = Some(usize::from(y > x));
            }
        }
        let len = if side.is_some() {
            common
        } else {
            common + match_len(raw, at - origin + common, at - node, limit - common)
        };
        if collect && len > record {
            record = record.max(len);
            let full = if len == limit {
                len + match_len(
                    raw,
                    at - origin + len,
                    at - node,
                    (raw.len() - (at - origin)).min(258) - len,
                )
            } else {
                len
            };
            found.push(Match {
                len: full as u16,
                distance: (at - node) as u16,
            });
        }
        if at - node == 32768 {
            break;
        }
        let index = (node & 32767) * 2;
        if len == limit {
            children[left & 65535] = children[index];
            children[right & 65535] = children[index + 1];
            return;
        }
        let side =
            side.unwrap_or_else(|| usize::from(raw[node - origin + len] > raw[at - origin + len]));
        let parent = if side == 0 { left } else { right };
        children[parent & 65535] = node;
        let next = index + 1 - side;
        if side == 0 {
            left = next;
            lo = len;
        } else {
            right = next;
            hi = len;
        }
        node = children[next & 65535];
    }
    children[left & 65535] = usize::MAX;
    children[right & 65535] = usize::MAX;
}

enum Pricing<'a> {
    Entropy,
    FirstHigh,
    Previous(&'a Histogram),
    Integer,
    Mixed,
}

fn price<const FLAT: bool, const DENSE: bool>(
    raw: &[u8],
    matches: &[Match],
    extra: Option<&[Match]>,
    alternatives: Option<(&Alternatives, usize)>,
    seed: &[Token],
    pricing: Pricing<'_>,
    literal_seed: bool,
) -> Vec<Token> {
    #[cfg(target_arch = "x86_64")]
    // SAFETY: The shared backend checks the corresponding CPU feature.
    unsafe {
        match super::x86::backend() {
            super::x86::Backend::Avx2 => {
                return price_avx2::<FLAT, DENSE>(
                    raw,
                    matches,
                    extra,
                    alternatives,
                    seed,
                    pricing,
                    literal_seed,
                );
            }
            super::x86::Backend::Sse41 if !cfg!(target_feature = "sse4.1") => {
                return price_sse41::<FLAT, DENSE>(
                    raw,
                    matches,
                    extra,
                    alternatives,
                    seed,
                    pricing,
                    literal_seed,
                );
            }
            _ => {}
        }
    }
    price_inner::<FLAT, DENSE, false>(
        raw,
        matches,
        extra,
        alternatives,
        seed,
        pricing,
        literal_seed,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
unsafe fn price_avx2<const FLAT: bool, const DENSE: bool>(
    raw: &[u8],
    matches: &[Match],
    extra: Option<&[Match]>,
    alternatives: Option<(&Alternatives, usize)>,
    seed: &[Token],
    pricing: Pricing<'_>,
    literal_seed: bool,
) -> Vec<Token> {
    price_inner::<FLAT, DENSE, true>(
        raw,
        matches,
        extra,
        alternatives,
        seed,
        pricing,
        literal_seed,
    )
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "sse4.1")]
unsafe fn price_sse41<const FLAT: bool, const DENSE: bool>(
    raw: &[u8],
    matches: &[Match],
    extra: Option<&[Match]>,
    alternatives: Option<(&Alternatives, usize)>,
    seed: &[Token],
    pricing: Pricing<'_>,
    literal_seed: bool,
) -> Vec<Token> {
    price_inner::<FLAT, DENSE, false>(
        raw,
        matches,
        extra,
        alternatives,
        seed,
        pricing,
        literal_seed,
    )
}

// Short ranges fit in two overlapping groups of four. Lengths below
// three have infinite cost and remain excluded after saturating addition.
// For longer ranges, the first eight and complete groups from the right
// cover every length. Any overlap leaves the minimum unchanged.
#[inline(always)]
fn minimum_match_cost<const AVX2: bool>(
    length: &[u32; 259],
    first_costs: [u32; 8],
    suffix: &[u32],
    limit: usize,
    overlap: bool,
) -> u32 {
    #[cfg(target_arch = "x86_64")]
    if AVX2 && limit >= 18 {
        use std::arch::x86_64::*;
        // SAFETY: AVX2=true is only used by the AVX2 pricing specialization.
        // Each load covers eight valid costs; the final load overlaps the tail.
        unsafe {
            let mut best = _mm256_set1_epi32(-1);
            let mut at = 3;
            while at + 8 <= limit + 1 {
                let a = _mm256_lddqu_si256(length.as_ptr().add(at).cast());
                let b = _mm256_lddqu_si256(suffix.as_ptr().add(at).cast());
                best = _mm256_min_epu32(best, _mm256_add_epi32(a, b));
                at += 8;
            }
            let a = _mm256_lddqu_si256(length.as_ptr().add(limit - 7).cast());
            let b = _mm256_lddqu_si256(suffix.as_ptr().add(limit - 7).cast());
            best = _mm256_min_epu32(best, _mm256_add_epi32(a, b));
            let low = _mm_min_epu32(
                _mm256_castsi256_si128(best),
                _mm256_extracti128_si256::<1>(best),
            );
            let low = _mm_min_epu32(low, _mm_shuffle_epi32::<0x4e>(low));
            return _mm_cvtsi128_si32(_mm_min_epu32(low, _mm_shuffle_epi32::<0xb1>(low))) as u32;
        }
    }
    if limit >= 34 {
        // Use four independent 128-bit accumulators on long copies.
        let mut sums = [u32::MAX; 16];
        let source = &suffix[..=limit];
        let target = &length[..=limit];
        for j in 0..16 {
            sums[j] = source[3 + j] + target[3 + j];
        }
        let (_, a) = target[4..].as_rchunks::<16>();
        let (_, b) = source[4..].as_rchunks::<16>();
        for (x, y) in a.iter().zip(b).rev() {
            for j in 0..16 {
                sums[j] = sums[j].min(x[j] + y[j]);
            }
        }
        return sums.into_iter().min().unwrap();
    }
    if !overlap {
        return length[3..=limit]
            .iter()
            .zip(&suffix[3..=limit])
            .map(|(l, s)| l + s)
            .min()
            .unwrap();
    }
    let length = &length[..=limit];
    let suffix = &suffix[..=limit];
    if limit <= 10 {
        let last = limit - 3;
        let first = last.min(3);
        let mut best = u32::MAX;
        for j in 0..4 {
            best = best
                .min(length[first + j].saturating_add(suffix[first + j]))
                .min(length[last + j].saturating_add(suffix[last + j]));
        }
        return best;
    }
    let mut best = [u32::MAX; 8];
    for j in 0..8 {
        best[j] = first_costs[j] + suffix[3 + j];
    }
    // The first group already covers length 3, even for exact multiples of eight.
    let (_, a) = length[4..].as_rchunks::<8>();
    let (_, b) = suffix[4..].as_rchunks::<8>();
    for (a, b) in a.iter().zip(b).rev() {
        for j in 0..8 {
            best[j] = best[j].min(a[j] + b[j]);
        }
    }
    best.into_iter().min().unwrap()
}

#[inline(always)]
fn price_inner<const FLAT: bool, const DENSE: bool, const AVX2: bool>(
    raw: &[u8],
    matches: &[Match],
    extra: Option<&[Match]>,
    alternatives: Option<(&Alternatives, usize)>,
    seed: &[Token],
    pricing: Pricing<'_>,
    literal_seed: bool,
) -> Vec<Token> {
    let first_high = !FLAT && matches!(pricing, Pricing::FirstHigh);
    let mut literal_seed = literal_seed;
    let (mut lit, mut dist) = if literal_seed || first_high {
        let mut histograms = [[0u32; 256]; 4];
        let (groups, tail) = raw.as_chunks::<4>();
        for &[a, b, c, d] in groups {
            histograms[0][usize::from(a)] += 1;
            histograms[1][usize::from(b)] += 1;
            histograms[2][usize::from(c)] += 1;
            histograms[3][usize::from(d)] += 1;
        }
        for &byte in tail {
            histograms[0][usize::from(byte)] += 1;
        }
        let [a, b, c, d] = &histograms;
        let mut lit = [0; 286];
        for (i, count) in lit[..256].iter_mut().enumerate() {
            *count = a[i] + b[i] + c[i] + d[i];
        }
        lit[256] = 1;
        // An all-literal greedy parse already has this histogram.
        if first_high && seed.len() != raw.len() {
            // Choose the cheaper starting distribution before the backward pass.
            use super::bitstream::dynamic_bits_from_freqs;
            let (greedy, distances) = frequencies(seed);
            let empty = [0; 30];
            literal_seed = dynamic_bits_from_freqs(&lit, &empty, 0, 15)
                < dynamic_bits_from_freqs(&greedy, &distances, 0, 15);
            if literal_seed {
                (lit, empty)
            } else {
                (greedy, distances)
            }
        } else {
            (lit, [0; 30])
        }
    } else {
        frequencies(seed)
    };
    if !FLAT && !literal_seed && (first_high || matches!(pricing, Pricing::Previous(_))) {
        // High's greedy parse excludes triples and quadruples. Estimate their
        // frequency from the two shortest lengths it does collect.
        let short = (lit[259] + lit[260] + 2) / 4;
        lit[257] = short;
        lit[258] = short;
    }
    // Start with the previous parse's distribution. The current seed gives
    // newly appearing symbols a price even after an abrupt change in input.
    if let Pricing::Previous((prev_lit, prev_dist)) = pricing {
        for (n, prev) in lit.iter_mut().zip(prev_lit) {
            *n += 16 * prev;
        }
        for (n, prev) in dist.iter_mut().zip(prev_dist) {
            *n += 16 * prev;
        }
    }
    let entropy = matches!(
        pricing,
        Pricing::FirstHigh | Pricing::Entropy | Pricing::Previous(_)
    );
    let ll = if entropy {
        Vec::new()
    } else {
        code_lengths(&lit, 15)
    };
    let dd = if entropy {
        Vec::new()
    } else {
        code_lengths(&dist, 15)
    };
    let lt = lit.iter().sum::<u32>() as f64 + 286.0 * PRICE_PRIOR;
    let dt = dist.iter().sum::<u32>() as f64 + 30.0 * PRICE_PRIOR;
    // A small fractional component distinguishes symbols with equal code lengths.
    let cost = |n: u32, total: f64, lengths: &[u8], i: usize| {
        let fractional = || (total / (n as f64 + PRICE_PRIOR)).log2();
        if entropy {
            return (fractional() * 256.0) as u32;
        }
        let bits = u32::from(if lengths[i] == 0 { 15 } else { lengths[i] });
        if matches!(pricing, Pricing::Mixed) {
            bits * 224 + (fractional() * 32.0) as u32
        } else {
            bits * 256
        }
    };
    let literal_cost: Vec<u32> = lit
        .iter()
        .enumerate()
        .map(|(i, &n)| {
            if literal_seed && i >= 257 {
                LITERAL_SEED_LENGTH_COST
            } else {
                cost(n, lt, &ll, i)
            }
        })
        .collect();
    let distance_cost: Vec<u32> = dist
        .iter()
        .enumerate()
        .map(|(i, &n)| cost(n, dt, &dd, i) + u32::from(DISTANCE_EXTRA[i]) * 256)
        .collect();
    // Keep vector loads from the entire table within one 4 KiB or 16 KiB page.
    // Align the slice without forcing the whole stack frame to 2048-byte alignment.
    const ALIGN: usize = 2048;
    const WORDS: usize = ALIGN / size_of::<u32>();
    let mut table = [u32::MAX; 259 + WORDS - 1];
    let mut offset = table.as_ptr().align_offset(ALIGN);
    {
        // Place lengths 3..=10 at byte 32 of the same 2 KiB region.
        offset = (offset + 8 - 3) % WORDS;
    }
    let length_cost = table[offset..].first_chunk_mut::<259>().unwrap();
    for len in 3..=258 {
        let slot = length_slot(len as u16);
        length_cost[len] = literal_cost[257 + slot] + u32::from(LENGTH_EXTRA[slot]) * 256;
    }
    // Only byte values index this table after the length costs are built.
    let literal_cost = &literal_cost[..256];
    let mut costs = vec![0u32; raw.len() + 1];
    let mut chosen = vec![Match::default(); raw.len()];
    // Above 256, each group of 128 consecutive distances shares a slot.
    let mut by_distance = [0u32; 512];
    for (i, cost) in by_distance.iter_mut().enumerate() {
        let d = if i < 256 { i } else { (i - 256) << 7 };
        *cost = distance_cost[distance_slot((d + 1) as u16)];
    }
    let distance_bits_for = |distance: u16| {
        let d = usize::from(distance) - 1;
        by_distance[if d < 256 { d } else { 256 + (d >> 7) }]
    };
    let matches = if FLAT && !DENSE {
        matches
    } else {
        &matches[..raw.len()]
    };
    let extra = extra.map(|m| &m[..raw.len()]);
    let alternatives =
        alternatives.map(|(a, start)| (&a.items, &a.offsets[start..=start + raw.len()]));
    // Load after workspace allocation so these values can stay in SIMD registers.
    let first_costs = *length_cost[3..].first_chunk::<8>().unwrap();
    let mut at = raw.len();
    while at != 0 {
        at -= 1;
        let mut best = literal_cost[raw[at] as usize] + costs[at + 1];
        let mut long_limit = 0;
        let mut long_minimum = 0;
        let others = alternatives.map_or(&[][..], |(items, offsets)| {
            &items[offsets[at]..offsets[at + 1]]
        });
        let implicit =
            DENSE && matches[at].len == 258 && matches[at].distance == 1 && others.is_empty();
        let (m, near) = if implicit {
            (matches[at], Match::default())
        } else if FLAT {
            (others.last().copied().unwrap_or_default(), Match::default())
        } else {
            (matches[at], extra.map_or(Match::default(), |m| m[at]))
        };
        // Search stores every full zero run at distance one implicitly.
        // A local block boundary can still shorten its available match.
        if implicit && at + 258 <= raw.len() {
            let cost = length_cost[258] + distance_cost[0] + costs[at + 258];
            if cost <= best {
                best = cost;
                chosen[at] = Match {
                    len: 258,
                    distance: 1,
                };
            }
            costs[at] = best;
            continue;
        }
        if m.len == 0 && near.len == 0 && others.is_empty() {
            costs[at] = best;
            // Skipped match searches leave runs of literal-only positions.
            if FLAT && let Some((_, offsets)) = alternatives {
                let end = offsets[at];
                while at != 0 && offsets[at - 1] == end && !(DENSE && matches[at - 1].len != 0) {
                    at -= 1;
                    best += literal_cost[raw[at] as usize];
                    costs[at] = best;
                }
            } else if !FLAT
                && alternatives.is_none()
                && let Some(extra) = extra
            {
                while at != 0 && (matches[at - 1].len | extra[at - 1].len) == 0 {
                    at -= 1;
                    best += literal_cost[raw[at] as usize];
                    costs[at] = best;
                }
            }
            continue;
        }
        // A single distinct match needs only the minimum, not the whole
        // prefix table. Keep the longest length on ties, as below.
        let same = |other: Match| other.len == m.len && other.distance == m.distance;
        let limit = usize::from(m.len).min(raw.len() - at);
        if limit >= 3
            && (near.len == 0 || same(near))
            && (others.is_empty() || others.len() == 1 && same(others[0]))
        {
            let min =
                minimum_match_cost::<AVX2>(length_cost, first_costs, &costs[at..], limit, true);
            let cost = min + distance_bits_for(m.distance);
            if cost <= best {
                best = cost;
                chosen[at] = Match {
                    len: limit as u16,
                    distance: m.distance,
                };
            }
            costs[at] = best;
            continue;
        }
        let mut best_match = u32::MAX;
        let mut winner = Match::default();
        // Later candidates win ties. In reverse order a longer match with
        // an equal or cheaper distance covers every length of a shorter one.
        let mut covered = (0, u32::MAX);
        let pair = [m, near];
        let first = if FLAT { &pair[..0] } else { &pair[..] };
        for &m in first.iter().chain(others).rev() {
            let limit = usize::from(m.len).min(raw.len() - at);
            if limit < 3 {
                continue;
            }
            let distance_bits = distance_bits_for(m.distance);
            if limit <= covered.0 && distance_bits >= covered.1 {
                continue;
            }
            covered = (limit, distance_bits);
            // Equal limits share a length minimum, independently of distance.
            if limit != long_limit {
                long_minimum =
                    minimum_match_cost::<AVX2>(length_cost, first_costs, &costs[at..], limit, true);
                long_limit = limit;
            }
            let minimum = long_minimum;
            let cost = minimum + distance_bits;
            if cost < best_match {
                best_match = cost;
                winner = Match {
                    len: limit as u16,
                    distance: m.distance,
                };
            }
        }
        // A match wins a tie with a literal.
        if best_match <= best {
            best = best_match;
            chosen[at] = winner;
        }
        costs[at] = best;
    }
    let mut tokens = Vec::new();
    let mut at = 0;
    while at < raw.len() {
        let Match { mut len, distance } = chosen[at];
        // The stored length is exact or an upper bound. Search downward only
        // at visited positions so equal costs retain the longest match.
        if len != 0 {
            let target = costs[at] - distance_bits_for(distance);
            while length_cost[usize::from(len)] + costs[at + usize::from(len)] != target {
                len -= 1;
            }
        }
        if len == 0 {
            tokens.push(Token::Literal(raw[at]));
            at += 1;
        } else {
            tokens.push(Token::Match { len, distance });
            at += usize::from(len);
        }
    }
    tokens
}

use super::scanline::{Histogram, Options};

pub(super) struct Parser {
    options: Options,
    preset: super::Level,
    history: Option<Box<Histogram>>,
    use_history: bool,
    heads: Vec<usize>,
    long_heads: Vec<u16>,
    previous: Vec<u16>,
    recent: Vec<usize>,
    children: Vec<[usize; 2]>,
    found: Vec<Match>,
    run_end: usize,
    pub base: usize,
    layout: (usize, usize, u16),
    pub next: usize,
    next_token: usize,
    skip_until: usize,
    matches: Vec<Match>,
    near: Option<Vec<Match>>,
    alternatives: Option<Alternatives>,
    seed: Vec<Token>,
    sequences: Vec<super::bitstream::Sequence>,
}

const SLOTS: [usize; 259] = {
    let mut slots = [0; 259];
    let mut n = 3;
    while n <= 258 {
        slots[n] = length_slot(n as u16);
        n += 1;
    }
    slots
};

impl Parser {
    pub fn new(options: Options, level: super::Level) -> Self {
        use super::Level;
        let search = matches!(
            level,
            Level::High | Level::Extra | Level::MaxEffort | Level::Insane
        );
        let refine = options.refine;
        let tree = refine & TREE != 0;
        Self {
            options,
            preset: level,
            use_history: false,
            history: search.then(|| Box::new(([0; 286], [0; 30]))),
            heads: if matches!(level, Level::Fast) {
                Vec::new()
            } else {
                vec![usize::MAX; 65536]
            },
            long_heads: match level {
                Level::Fast => vec![0; 32768],
                Level::Balance | Level::High => vec![0; 65536],
                _ => Vec::new(),
            },
            previous: if tree || matches!(level, Level::Fast) {
                Vec::new()
            } else {
                vec![0; 32768]
            },
            recent: if search {
                vec![usize::MAX; 65536]
            } else {
                Vec::new()
            },
            children: if tree {
                vec![[usize::MAX; 2]; 32768]
            } else {
                Vec::new()
            },
            found: Vec::new(),
            run_end: 0,
            base: 0,
            layout: (0, 0, SEED_MIN_MATCH),
            next: 0,
            next_token: 0,
            skip_until: 0,
            matches: Vec::new(),
            near: matches!(level, Level::High).then(Vec::new),
            alternatives: (refine & ALTERNATIVES != 0).then(|| Alternatives {
                offsets: Vec::new(),
                items: Vec::new(),
            }),
            seed: Vec::new(),
            sequences: Vec::new(),
        }
    }

    #[cfg(any(feature = "internals", test))]
    pub fn pixel_layout(&mut self, row: usize, bpp: usize, rgb8: bool) {
        match self.preset {
            super::Level::Fast if rgb8 && bpp == 4 => self.layout.1 = bpp,
            super::Level::Balance => self.layout = (row, bpp, SEED_MIN_MATCH),
            super::Level::Extra => {
                self.layout = (row, bpp, if rgb8 { bpp as u16 } else { SEED_MIN_MATCH })
            }
            // Resume ordinary search before the end of a greedy copy.
            super::Level::High => self.options.tail = if rgb8 { 2 * bpp } else { bpp },
            _ => {}
        }
    }

    pub fn uses_sequences(&self) -> bool {
        matches!(self.preset, super::Level::Fast | super::Level::Balance)
    }

    pub fn block_history(&self) -> Option<&Histogram> {
        // Only the original global parse matches the parser history.
        if self.options.refine & LOCAL == 0 || self.use_history {
            self.history.as_deref()
        } else {
            None
        }
    }

    fn balance(
        &mut self,
        raw: &[u8],
        start: usize,
        len: usize,
        hints: &[usize],
    ) -> (&[super::bitstream::Sequence], Histogram) {
        let origin = self.base - start;
        let end = start + len;
        let heads: &mut [usize; 65536] = self.heads.as_mut_slice().try_into().unwrap();
        let links: &mut [u16; 32768] = self.previous.as_mut_slice().try_into().unwrap();
        let word = |i: usize| u32::from_le_bytes(raw[i..i + 4].try_into().unwrap());
        // An empty head (usize::MAX) wraps to a gap beyond the available history.
        let mut insert = |i: usize, links: &mut [u16; 32768]| {
            let prefix = if let Some(bytes) = raw[i..end].first_chunk() {
                u64::from_le_bytes(*bytes)
            } else {
                u64::from(word(i))
            };
            let key = (hash_prefix(prefix, 0xffff_ffff_ffff) >> 48) as usize;
            let pos = origin + i;
            let old = std::mem::replace(&mut heads[key], pos);
            let gap = pos.wrapping_sub(old).min(32769);
            links[pos & 32767] = gap as u16;
            gap
        };
        self.sequences.clear();
        let mut lit = [0; 286];
        let mut dist = [0; 30];
        lit[256] = 1;
        let mut at = start;
        let mut literal_start = start;
        let mut pending: Option<(usize, usize)> = None;
        let mut minimum = 4;
        let mut triples = false;
        let mut prices = [0u32; 256];
        let mut sample = 4096;
        while end - at >= 4 || pending.is_some() {
            let limit = (end - at).min(258);
            let mut best = 0;
            let mut distance = 0;
            if limit >= 4 {
                let mut gap = insert(at, links);
                // Update prices from emitted literals at doubling intervals, independent of writes.
                if at - start >= sample {
                    let total: u32 = lit[..256].iter().sum();
                    let alphabet = lit[..256].iter().filter(|&&f| f > total / 1024).count();
                    triples = alphabet >= 64;
                    if triples {
                        for (cost, &f) in prices.iter_mut().zip(&lit) {
                            *cost = (total + 256).ilog2() - (f + 1).ilog2();
                        }
                    }
                    minimum = match alphabet {
                        0..=5 => 9,
                        6..=7 => 8,
                        8..=9 => 7,
                        10..=15 => 6,
                        16..=44 => 5,
                        _ => 4,
                    };
                    // Short copies can hide a longer match in the next channel.
                    if self.layout.1 > 1 && minimum <= 6 {
                        minimum += 1;
                    }
                    sample *= 2;
                }
                // A lookahead match must at least tie the pending length. Test its
                // last required word before extending the common prefix.
                let mut need = pending.map_or(minimum, |(n, _)| n.max(4));
                let depth = if pending.is_some() { 5 } else { 10 };
                let prefix = word(at);
                let mut suffix = word(at + need.min(limit) - 4);
                for _ in 0..depth {
                    if gap > at.min(32768) || need > limit {
                        break;
                    }
                    let candidate = at - gap;
                    let next = links[(origin + candidate) & 32767] as usize;
                    if word(candidate + need - 4) == suffix && word(candidate) == prefix {
                        let n = 4 + match_len(raw, at + 4, gap, limit - 4);
                        if n >= need {
                            best = n;
                            distance = gap;
                            if n >= 30 || n == limit {
                                break;
                            }
                            need = n + 1;
                            suffix = word(at + need - 4);
                        }
                    }
                    gap += next;
                }
                for &d in hints {
                    if best == limit {
                        break;
                    }
                    if d == distance
                        || d > at.min(32768)
                        || prefix != word(at - d)
                        || raw[at + best] != raw[at + best - d]
                    {
                        continue;
                    }
                    let n = 4 + match_len(raw, at + 4, d, limit - 4);
                    if n >= minimum
                        && n > best
                        && (best == 0
                            || 4 * (n - best) as u32 + d.leading_zeros()
                                > distance.leading_zeros() + 2)
                    {
                        best = n;
                        distance = d;
                    }
                }
            }
            // A short match must pay for its length and distance codes.
            if triples && limit >= 4 && best == 0 && pending.is_none() {
                let key = ((word(at) & 0xffffff).wrapping_mul(0x1e35a7bd) >> 16) as usize;
                let pos = (origin + at) as u16;
                let d =
                    pos.wrapping_sub(std::mem::replace(&mut self.long_heads[key], pos)) as usize;
                if d > 0
                    && d <= at.min(8192)
                    && (word(at) ^ word(at - d)) & 0xffffff == 0
                    && prices[raw[at] as usize]
                        + prices[raw[at + 1] as usize]
                        + prices[raw[at + 2] as usize]
                        >= 9 + d.ilog2()
                {
                    best = 3 + match_len(raw, at + 3, d, limit - 3);
                    distance = d;
                }
            }
            // Defer a short match by one byte. If it wins, the next position
            // is already indexed and must not be inserted twice.
            let indexed = at + 1;
            if let Some((n, d)) = pending.take() {
                if best >= n
                    && 4 * (best - n) as u32 + distance.leading_zeros() > d.leading_zeros() + 2
                {
                    lit[raw[at - 1] as usize] += 1;
                } else {
                    at -= 1;
                    best = n;
                    distance = d;
                }
            }
            if best == 0 {
                lit[raw[at] as usize] += 1;
                at += 1;
                continue;
            }
            if best < 30 && indexed == at + 1 {
                pending = Some((best, distance));
                at += 1;
                continue;
            }
            let (pos, length) = extend_back(raw, literal_start, at, best, distance, &mut lit);
            let slot = distance_slot(distance as u16);
            lit[257 + SLOTS[length]] += 1;
            dist[slot] += 1;
            self.sequences.push(super::bitstream::Sequence::new(
                pos - start,
                length as u16,
                distance as u16,
                slot,
            ));
            at += best;
            literal_start = at;
            let stop = at.min(end.saturating_sub(3));
            // Repeated short periods only need their last keys and the three
            // keys that overlap the end of the match.
            let first = if distance <= 8 {
                indexed.max(at.saturating_sub(distance + 3))
            } else {
                indexed
            };
            // The preceding scanline already supplies the interior of long
            // vertical copies. Refresh both ends, including crossing prefixes.
            if distance == self.layout.0 && distance > 8 && best >= 64 {
                for i in first..first + 8 {
                    insert(i, links);
                }
                for i in stop - 10..stop {
                    insert(i, links);
                }
            } else {
                for i in first..stop {
                    insert(i, links);
                }
            }
        }
        for &byte in &raw[at..end] {
            lit[byte as usize] += 1;
        }
        self.base += len;
        (&self.sequences, (lit, dist))
    }

    pub fn sequences(
        &mut self,
        raw: &[u8],
        start: usize,
        len: usize,
        hints: &[usize],
    ) -> (&[super::bitstream::Sequence], Histogram) {
        if matches!(self.preset, super::Level::Balance) {
            return self.balance(raw, start, len, hints);
        }
        // In sparse RGBA8 residuals, five bytes can cover RGB between two
        // predictable alpha bytes. Sample each block since blank margins
        // can make the first scanlines unrepresentative of the whole image.
        if self.layout.1 == 4 {
            let sample = raw[start..start + len]
                .chunks_exact(4)
                .step_by((len / 1024).max(1));
            let count = sample.len();
            if sample.filter(|&word| word == [0; 4]).count() * 4 >= count * 3 {
                return self.fast::<0xff_ffff_ffff>(raw, start, len, hints);
            }
        }
        self.fast::<0xffff_ffff_ffff>(raw, start, len, hints)
    }

    fn fast<const MASK: u64>(
        &mut self,
        raw: &[u8],
        start: usize,
        len: usize,
        hints: &[usize],
    ) -> (&[super::bitstream::Sequence], Histogram) {
        let origin = self.base - start;
        let end = start + len;
        let raw = &raw[..end];
        let load = |bytes: &[u8]| u64::from_le_bytes(bytes.first_chunk().copied().unwrap());
        let hash = |word| (hash_prefix(word, MASK) >> 49) as usize;

        let heads: &mut [u16; 32768] = self.long_heads.as_mut_slice().try_into().unwrap();
        self.sequences.clear();
        let mut lit = [0; 286];
        let mut dist = [0; 30];
        lit[256] = 1;
        let mut at = start;
        let mut literal_start = start;
        // The last insertion reads eight bytes three positions ahead.
        let mut key = if len >= 11 { hash(load(&raw[at..])) } else { 0 };
        while let Some(front) = raw[at..].first_chunk::<11>() {
            let mut pos = origin + at;
            let previous = std::mem::replace(&mut heads[key], pos as u16);
            let mut a = load(front);
            key = hash(a >> 8);
            // Wrapped positions are safe because we verify the bytes and window.
            let mut distance = usize::from((pos as u16).wrapping_sub(previous));
            // Map stale entries to a safe load and force a mismatch.
            let candidate = at.saturating_sub(distance);
            let b = load(&raw[candidate..]);
            let mut diff = (a ^ b) | u64::from(distance.wrapping_sub(1) >= at.min(32768));
            if diff as u32 != 0 {
                lit[usize::from(a as u8)] += 1;
                at += 1;
            } else {
                // A short hit can hide a longer copy one byte ahead. Consume
                // the literal and reuse the verified eight bytes immediately.
                let mut front = &front[..];
                if diff != 0 && end - at >= 12 {
                    let d = ((pos + 1) as u16).wrapping_sub(heads[key]) as usize;
                    let next = load(&front[1..]);
                    if (d.wrapping_sub(1) < (at + 1).min(32768))
                        & (next == load(&raw[(at + 1).saturating_sub(d)..]))
                    {
                        lit[usize::from(a as u8)] += 1;
                        at += 1;
                        pos += 1;
                        heads[key] = pos as u16;
                        front = &raw[at..at + 11];
                        a = next;
                        key = hash(a >> 8);
                        distance = d;
                        diff = 0;
                    }
                }
                let limit = (end - at).min(258);
                let mut best = if diff != 0 {
                    diff.trailing_zeros() as usize / 8
                } else {
                    8 + match_len(raw, at + 8, distance, limit - 8)
                };
                // A row hint can recover a longer copy even after a short hit.
                for &d in hints {
                    if best == limit {
                        break;
                    }
                    if d == distance
                        || d > at.min(32768)
                        || (best >= 8 && raw[at + best] != raw[at + best - d])
                    {
                        continue;
                    }
                    if u64::from_le_bytes(raw[at - d..at - d + 8].try_into().unwrap()) != a {
                        continue;
                    }
                    let n = 8 + match_len(raw, at + 8, d, limit - 8);
                    if n > best {
                        best = n;
                        distance = d;
                    }
                }
                let (begin, length) = extend_back(raw, literal_start, at, best, distance, &mut lit);
                let slot = distance_slot(distance as u16);
                lit[257 + SLOTS[length]] += 1;
                dist[slot] += 1;
                self.sequences.push(super::bitstream::Sequence::new(
                    begin - start,
                    length as u16,
                    distance as u16,
                    slot,
                ));
                heads[key] = (pos + 1) as u16;
                heads[hash(a >> 16)] = (pos + 2) as u16;
                heads[hash(load(&front[3..]))] = (pos + 3) as u16;
                at += best;
                literal_start = at;
                if let Some(tail) = raw[at - 4..].first_chunk::<12>() {
                    // Keys spanning the end of a copy can introduce new prefixes.
                    let t = load(tail);
                    heads[hash(t)] = (origin + at - 4) as u16;
                    heads[hash(t >> 8)] = (origin + at - 3) as u16;
                    heads[hash(t >> 16)] = (origin + at - 2) as u16;
                    heads[hash(load(&tail[3..]))] = (origin + at - 1) as u16;
                    key = hash(load(&tail[4..]));
                }
            }
        }
        for &byte in &raw[at..end] {
            lit[byte as usize] += 1;
        }
        self.base += len;
        (&self.sequences, (lit, dist))
    }

    // Dictionary positions stay absolute when the caller discards old input.
    // Only the final call may inspect a suffix shorter than a full match.
    pub fn advance(
        &mut self,
        raw: &[u8],
        origin: usize,
        last: bool,
        extra_distances: &[usize],
    ) -> Option<Vec<Block>> {
        use super::Level;
        match self.preset {
            Level::Ultrafast | Level::Fast | Level::Balance => {
                unreachable!("lower presets use separate encoders or sequence parsing")
            }
            Level::High => self.search::<true, false, false>(raw, origin, last, extra_distances),
            Level::Extra => self.search::<false, false, true>(raw, origin, last, extra_distances),
            Level::MaxEffort => {
                self.search::<false, false, false>(raw, origin, last, extra_distances)
            }
            Level::Insane => self.search::<false, true, false>(raw, origin, last, extra_distances),
        }
    }

    fn search<const LONG_HASH: bool, const DENSE: bool, const EXTRA: bool>(
        &mut self,
        raw: &[u8],
        origin: usize,
        last: bool,
        extra_distances: &[usize],
    ) -> Option<Vec<Block>> {
        // Only High uses the long hash. Keep its preset constant so the
        // search loop can discard the Extra and MaxEffort branches.
        let preset = if LONG_HASH {
            super::Level::High
        } else if DENSE {
            super::Level::Insane
        } else if EXTRA {
            super::Level::Extra
        } else {
            self.preset
        };
        let Options {
            depth,
            nice,
            refine,
            ..
        } = if LONG_HASH {
            super::settings(super::Level::High)
        } else if DENSE {
            super::settings(super::Level::Insane)
        } else if EXTRA {
            super::settings(super::Level::Extra)
        } else {
            self.options
        };
        // On Extra, search at least one pixel before the greedy endpoint.
        let tail = if EXTRA {
            self.options.tail.max(self.layout.1)
        } else {
            self.options.tail
        };
        // The caller may have lowered the block limit for any preset.
        let block_size = self.options.block_size;
        let base = self.base;
        let (depth, nice, skip_length) = match preset {
            super::Level::High => {
                // Many short copies justify looking farther down the chain.
                // Symbols 258..261 encode lengths 4..7. The previous block's
                // counts stay fixed across writes, including partial rows.
                let dense = base == 0
                    || self.history.as_deref().is_some_and(|(lit, _)| {
                        lit[258..=261].iter().sum::<u32>() as usize >= block_size.div_ceil(16)
                    });
                if dense {
                    (depth, nice, 12)
                } else if self
                    .history
                    .as_deref()
                    .is_some_and(|(lit, _)| lit.iter().sum::<u32>() as usize * 8 < block_size)
                {
                    // With fewer than one token per eight bytes, longer copies
                    // are common and there are fewer positions to search.
                    (2, 32, 32)
                } else {
                    (1, nice, 15)
                }
            }
            super::Level::Extra => (depth, nice, 64),
            _ => (depth, nice, nice),
        };
        let available = origin + raw.len();
        let end = if last {
            (base + block_size).min(available)
        } else {
            base + block_size
        };
        let stop = if last {
            end
        } else {
            end.min(available.saturating_sub(257))
        };
        if !last && (stop <= self.next || (self.layout.1 > 0 && stop < end)) {
            return None;
        }
        let tree = refine & TREE != 0;
        let (row, b, seed_min) = self.layout;
        let Self {
            heads,
            long_heads,
            previous,
            recent,
            children,
            found,
            matches,
            near,
            alternatives,
            seed,
            ..
        } = self;
        let mut alternatives = if refine & ALTERNATIVES != 0 {
            alternatives.as_mut()
        } else {
            None
        };
        let (mut run_end, mut next_token, mut skip_until) =
            (self.run_end, self.next_token, self.skip_until);
        // Extra prices only the alternatives and never reads the per-byte
        // best match array. The other levels also use it for seeding or runs.
        let save_best = !matches!(preset, super::Level::Extra);
        if save_best {
            matches.resize(stop - base, Match::default());
        }
        if let Some(n) = near.as_mut() {
            n.resize(stop - base, Match::default());
        }
        let mut cursor = self.next;
        while cursor < stop {
            if EXTRA && b > 0 && cursor + 4 < skip_until && run_end < cursor + 3 {
                let period = match seed.last() {
                    Some(Token::Match { distance, .. }) => *distance as usize,
                    _ => usize::MAX,
                };
                cursor = bridge(
                    alternatives.as_mut().unwrap(),
                    raw,
                    origin,
                    base,
                    end,
                    cursor,
                    stop,
                    skip_until,
                    next_token,
                    heads,
                    recent,
                    row,
                    b,
                    period,
                );
                continue;
            }
            let at = cursor;
            cursor += 1;
            if let Some(a) = alternatives.as_mut() {
                a.offsets.push(a.items.len());
            }
            if at + 3 > available {
                if at >= next_token {
                    seed.push(Token::Literal(raw[at - origin]));
                }
                continue;
            }
            let input = &raw[at - origin..];
            let four = if let Some(bytes) = input.first_chunk() {
                u32::from_le_bytes(*bytes)
            } else {
                u32::from_le_bytes([input[0], input[1], input[2], 0])
            };
            let word = four & 0x00ff_ffff;
            let short = (word.wrapping_mul(0x1e35a7bd) >> 16) as usize;
            let closest = std::mem::replace(&mut recent[short], at);
            let mut hash = (four.wrapping_mul(0x1e35a7bd) >> 16) as usize;
            if word == u32::from(input[0]) * 0x010101 {
                run_end = run_end.max(at + 3);
                while run_end < available.min(at + 258) && raw[run_end - origin] == raw[at - origin]
                {
                    run_end += 1;
                }
                hash ^= (run_end - at).min(258) * 251;
            }
            // Extra keeps the short index throughout a skipped match, but
            // only inserts its last four skipped positions into the tree.
            // Full runs use the batched dictionary update below.
            if matches!(preset, super::Level::Extra) && at + 4 < skip_until && run_end != at + 258 {
                continue;
            }
            let mut candidate = heads[hash];
            // A long prefix can find a useful match beyond the short chain.
            // Wrapped positions are only hints. Check the window and the bytes.
            let mut long_hash = 0;
            let mut long_distance = 0;
            if LONG_HASH && let Some(bytes) = input.first_chunk() {
                long_hash =
                    (u64::from_le_bytes(*bytes).wrapping_mul(0x9e3779b97f4a7c15) >> 48) as usize;
                let old = std::mem::replace(&mut long_heads[long_hash], at as u16);
                long_distance = (at as u16).wrapping_sub(old) as usize;
            }
            if !tree {
                // Zero marks an empty head. Clamp stale links just beyond the window.
                previous[at & 32767] = at.saturating_sub(candidate).min(32769) as u16;
            }
            heads[hash] = at;
            if tree {
                found.clear();
                if depth > 0
                    && at > 0
                    && candidate == at - 1
                    && raw[at - origin] == raw[candidate - origin]
                    && run_end >= at + 258
                {
                    children[at & 32767] = children[candidate & 32767];
                    found.push(Match {
                        len: 258,
                        distance: 1,
                    });
                } else {
                    tree_insert(
                        children,
                        raw,
                        origin,
                        at,
                        candidate,
                        depth,
                        nice,
                        DENSE || at >= skip_until,
                        found,
                    );
                }
            }
            if DENSE
                && input[0] == 0
                && at > origin
                && raw[at - origin - 1] == 0
                && run_end == at + 258
                && at + 258 <= end
            {
                let room = stop
                    .min(end - 257)
                    .saturating_sub(cursor)
                    .min(available - run_end);
                let extra = match_len(raw, run_end - origin, 1, room);
                let after = cursor + extra;
                matches[at - base..after - base].fill(Match {
                    len: 258,
                    distance: 1,
                });
                if let Some(a) = alternatives.as_mut() {
                    a.offsets.resize(a.offsets.len() + extra, a.items.len());
                }
                if tree {
                    let links = children[at & 32767];
                    for pos in cursor..after {
                        children[pos & 32767] = links;
                    }
                } else {
                    for pos in cursor..after {
                        previous[pos & 32767] = 1;
                    }
                }
                while next_token < after {
                    let pos = next_token.max(at);
                    seed.push(Token::Match {
                        len: 258,
                        distance: 1,
                    });
                    next_token = pos + 258;
                    skip_until = next_token.saturating_sub(tail).max(pos + 1);
                }
                cursor = after;
                run_end += extra;
                heads[hash] = cursor - 1;
                if LONG_HASH {
                    long_heads[long_hash] = (cursor - 1) as u16;
                }
                recent[short] = cursor - 1;
                continue;
            }
            if !DENSE && at < skip_until {
                // Consecutive full-length runs hash identically. Link skipped
                // positions in order and publish only the last dictionary head.
                if run_end == at + 258 {
                    let room = (stop.min(skip_until) - cursor).min(available - run_end);
                    let extra = match_len(raw, run_end - origin, 1, room);
                    if let Some(a) = alternatives.as_mut() {
                        a.offsets.resize(a.offsets.len() + extra, a.items.len());
                    }
                    if tree {
                        let links = children[at & 32767];
                        for pos in cursor..cursor + extra {
                            children[pos & 32767] = links;
                        }
                    } else {
                        for pos in cursor..cursor + extra {
                            previous[pos & 32767] = 1;
                        }
                    }
                    cursor += extra;
                    run_end += extra;
                    heads[hash] = cursor - 1;
                    if LONG_HASH {
                        long_heads[long_hash] = (cursor - 1) as u16;
                    }
                    recent[short] = cursor - 1;
                }
                continue;
            }
            // High indexes every triple, including skipped positions. If even
            // the newest hash entry is stale, no legal copy can start here.
            if LONG_HASH && (closest >= at || at - closest > 32768) {
                if at >= next_token {
                    seed.push(Token::Literal(input[0]));
                    next_token = at + 1;
                }
                continue;
            }
            let limit = (end - at).min(258);
            let mut best = Match::default();
            if closest < at && at - closest <= 32768 {
                // The dense tree search already extended this candidate.
                // Keep the current block boundary and the original tie order.
                let len = if (DENSE || matches!(preset, super::Level::Extra))
                    && tree
                    && found
                        .first()
                        .is_some_and(|m| usize::from(m.distance) == at - closest)
                {
                    usize::from(found[0].len).min(limit)
                } else {
                    match_len(raw, at - origin, at - closest, limit)
                };
                if len >= 3 {
                    best = Match {
                        len: len as u16,
                        distance: (at - closest) as u16,
                    };
                    if let Some(near) = near {
                        near[at - base] = best;
                    } else {
                        // Extra, MaxEffort and Insane record all matches in priority order.
                        // The longest match used for seeding is already in this list.
                        if !matches!(preset, super::Level::Extra)
                            || found.first().is_none_or(|m| m.distance != best.distance)
                        {
                            alternatives.as_mut().unwrap().items.push(best);
                        }
                    }
                }
            }
            let closest_len = usize::from(best.len);
            for &distance in extra_distances {
                if refine & SPECIAL == 0 && usize::from(best.len) == limit {
                    break;
                }
                if distance == 0
                    || distance > at
                    || distance > 32768
                    || LONG_HASH && at - distance == closest
                {
                    continue;
                }
                // The candidate starts at least one byte before the current
                // triple, so its four-byte load fits even at the final triple.
                let p = at - origin - distance;
                let prefix = u32::from_le_bytes(raw[p..p + 4].try_into().unwrap());
                if limit < 3 || prefix & 0x00ff_ffff != word {
                    continue;
                }
                if matches!(preset, super::Level::Extra)
                    && found
                        .first()
                        .is_some_and(|m| m.distance as usize == distance)
                {
                    continue;
                }
                let len = if (DENSE || matches!(preset, super::Level::Extra))
                    && closest_len >= 3
                    && distance == at - closest
                {
                    closest_len
                } else {
                    3 + match_len(raw, at - origin + 3, distance, limit - 3)
                };
                if refine & SPECIAL != 0 && len >= 3 {
                    alternatives.as_mut().unwrap().items.push(Match {
                        len: len as u16,
                        distance: distance as u16,
                    });
                }
                if len >= 3 && len > usize::from(best.len) {
                    best = Match {
                        len: len as u16,
                        distance: distance as u16,
                    };
                }
            }
            if tree {
                for mut m in found.iter().copied() {
                    m.len = m.len.min(limit as u16);
                    if m.len < 3 {
                        continue;
                    }
                    if m.len > best.len {
                        best = m;
                    }
                    alternatives.as_mut().unwrap().items.push(m);
                }
            }
            let mut record = 0;
            let probes = if tree { 0 } else { depth };
            for step in 0..probes {
                if candidate >= at || at - candidate > 32768 || usize::from(best.len) >= nice {
                    break;
                }
                let distance = at - candidate;
                let check = if alternatives.is_some() {
                    record
                } else {
                    usize::from(best.len).saturating_sub(1)
                };
                if check == limit {
                    break;
                }
                if (!LONG_HASH || candidate != closest)
                    && raw[candidate - origin] == raw[at - origin]
                    && raw[candidate - origin + check] == raw[at - origin + check]
                {
                    let len = if candidate == closest {
                        closest_len
                    } else {
                        match_len(raw, at - origin, distance, limit)
                    };
                    if let Some(a) = alternatives.as_mut()
                        && len >= 3
                        && len > record
                    {
                        record = len;
                        a.items.push(Match {
                            len: len as u16,
                            distance: distance as u16,
                        });
                    }
                    if len >= 3
                        && (len > usize::from(best.len)
                            || len == usize::from(best.len)
                                && distance < usize::from(best.distance))
                    {
                        best = Match {
                            len: len as u16,
                            distance: distance as u16,
                        };
                    }
                }
                if step + 1 == probes {
                    break;
                }
                let gap = usize::from(previous[candidate & 32767]);
                if gap == 0 || gap > 32768 - distance {
                    break;
                }
                candidate -= gap;
            }
            if long_distance != 0
                && limit >= 8
                && usize::from(best.len) < limit
                && long_distance <= at.min(32768)
                && at - long_distance != closest
                && long_distance != usize::from(best.distance)
                && input[..8] == raw[at - origin - long_distance..][..8]
            {
                let len = 8 + match_len(raw, at - origin + 8, long_distance, limit - 8);
                if len > usize::from(best.len) {
                    best = Match {
                        len: len as u16,
                        distance: long_distance as u16,
                    };
                }
            }
            if save_best {
                matches[at - base] = best;
            }
            if matches!(preset, super::Level::MaxEffort | super::Level::Insane) {
                // Keep the last occurrence, which wins ties in the backward parse.
                let a = alternatives.as_mut().unwrap();
                let start = a.offsets[at - base];
                let mut end = start;
                for i in start..a.items.len() {
                    let m = a.items[i];
                    if !a.items[i + 1..]
                        .iter()
                        .any(|n| n.distance == m.distance && n.len >= m.len)
                    {
                        a.items[end] = m;
                        end += 1;
                    }
                }
                a.items.truncate(end);
            }
            if at >= next_token {
                if best.len >= seed_min {
                    seed.push(Token::Match {
                        len: best.len,
                        distance: best.distance,
                    });
                    next_token = at + usize::from(best.len);
                } else {
                    seed.push(Token::Literal(raw[at - origin]));
                    next_token = at + 1;
                }
            }
            if !DENSE && usize::from(best.len) >= skip_length {
                skip_until = next_token.saturating_sub(tail).max(at + 1);
            }
        }

        self.run_end = run_end;
        self.next = stop;
        self.next_token = next_token;
        self.skip_until = skip_until;
        if stop < end {
            return None;
        }
        let result = self.price_block(&raw[base - origin..end - origin]);
        self.base = end;
        self.next_token = end;
        self.skip_until = end;
        self.matches.clear();
        if let Some(n) = &mut self.near {
            n.clear();
        }
        if let Some(a) = &mut self.alternatives {
            a.items.clear();
            a.offsets.clear();
        }
        Some(result)
    }

    fn price_block(&mut self, raw: &[u8]) -> Vec<Block> {
        let Options { passes, refine, .. } = self.options;
        let max_effort = matches!(self.preset, super::Level::MaxEffort | super::Level::Insane);
        let price = if matches!(self.preset, super::Level::Insane) {
            price::<true, true>
        } else if max_effort || matches!(self.preset, super::Level::Extra) {
            price::<true, false>
        } else {
            price::<false, false>
        };
        let seed = std::mem::take(&mut self.seed);
        let matches = &mut self.matches;
        let near = &self.near;
        let mut alternatives = self.alternatives.as_mut();
        if let Some(a) = &mut alternatives {
            a.offsets.push(a.items.len());
        }
        let mut tokens = seed;
        let mut best_bits = usize::MAX;
        let mut best_tokens = None;
        let high = matches!(self.preset, super::Level::High);
        let mut converged = None; // A local retry on the same block and the same seed is redundant.
        let mut priced_winner = false;
        for pass in 0..passes {
            let entropy = !(refine & INTEGER != 0 && pass + 1 >= passes);
            if converged == Some(entropy) {
                continue;
            }
            let reprice = |seed: &[Token], literal_seed| {
                price(
                    raw,
                    matches,
                    near.as_deref(),
                    alternatives.as_deref().map(|a| (a, 0)),
                    seed,
                    match (entropy, self.history.as_deref()) {
                        _ if high && pass == 0 && self.base == 0 => Pricing::FirstHigh,
                        (true, Some(previous)) if pass == 0 => Pricing::Previous(previous),
                        (true, _) => Pricing::Entropy,
                        (false, Some(_)) => Pricing::Mixed,
                        (false, None) => Pricing::Integer,
                    },
                    literal_seed,
                )
            };
            let mut next = reprice(&tokens, false);
            // Once a previous block is available its prices replace the
            // competing starts.
            if pass == 0 && self.base == 0 && !high {
                // Compare with literal prices without building another greedy parse.
                let thresholds: &[u16] = if matches!(self.preset, super::Level::Extra) {
                    &[0]
                } else {
                    &[3, 0]
                };
                let mut bits = super::bitstream::dynamic_bits(&next, 0, 15);
                for &threshold in thresholds {
                    let mut alternate = Vec::new();
                    let mut i = 0;
                    while threshold != 0 && i < matches.len() {
                        let m = matches[i];
                        if m.len >= threshold {
                            alternate.push(Token::Match {
                                len: m.len,
                                distance: m.distance,
                            });
                            i += usize::from(m.len);
                        } else {
                            alternate.push(Token::Literal(raw[i]));
                            i += 1;
                        }
                    }
                    if threshold != 0 && alternate == tokens {
                        continue;
                    }
                    let trial = reprice(&alternate, threshold == 0);
                    let cost = super::bitstream::dynamic_bits(&trial, 0, 15);
                    if cost < bits {
                        bits = cost;
                        next = trial;
                    }
                }
            }
            if refine & BEST != 0 {
                let bits = super::bitstream::dynamic_bits(&next, 0, 15);
                if bits < best_bits {
                    best_bits = bits;
                    best_tokens = Some(next.clone());
                }
                if max_effort && !entropy {
                    priced_winner = best_tokens.as_ref() == Some(&tokens);
                }
                if pass >= 1 && next == tokens {
                    converged = Some(entropy);
                }
            }
            tokens = next;
        }
        if let Some(best) = best_tokens {
            tokens = best;
        }
        if let Some(history) = &mut self.history {
            **history = frequencies(&tokens);
            history.0[256] = 0; // Each new block has its own end symbol.
        }
        let block = Block {
            tokens,
            raw_len: raw.len(),
        };
        if refine & LOCAL == 0 {
            return vec![block];
        }
        // Reprice within the selected boundaries, retaining the window history.
        // A match may start before the next boundary but cannot cross it.
        let mut start = 0;
        let mut parts = super::scanline::partition(&block.tokens, 2048);
        if max_effort && parts.len() > 1 {
            // Refine the coarse token grid while matches are still available.
            // Each local parse can then learn prices on its actual interval.
            let mut coarse = parts.into_iter();
            let mut pending = coarse.next().unwrap();
            let mut prior = frequencies(&pending.tokens);
            parts = Vec::new();
            for next in coarse {
                let mut incoming = frequencies(&next.tokens);
                let (ready, rest) =
                    super::scanline::relocate(pending, next, 0, 15, &mut prior, &mut incoming);
                prior = incoming;
                parts.extend(ready);
                pending = rest;
            }
            parts.push(pending);
        }
        // Without a split, the global passes already estimated entropy on
        // this interval. Only try the final Huffman prices on the winner.
        let whole = max_effort && parts.len() == 1;
        if whole && priced_winner {
            self.use_history = true;
            return vec![block];
        }
        let original_bits = if max_effort {
            best_bits
        } else {
            super::bitstream::dynamic_bits(&block.tokens, 0, 15)
        };
        let mut total = 0;
        for part in &mut parts {
            let stop = start + part.raw_len;
            let mut best = if whole {
                original_bits
            } else {
                super::bitstream::dynamic_bits(&part.tokens, 0, 15)
            };
            let mut current = part.tokens.clone();
            let final_price = if self.history.is_some() {
                Pricing::Mixed
            } else {
                Pricing::Integer
            };
            for pricing in [Pricing::Entropy, final_price]
                .into_iter()
                .skip(usize::from(whole))
            {
                current = price(
                    &raw[start..stop],
                    &matches[start..stop],
                    near.as_ref().map(|m| &m[start..stop]),
                    alternatives.as_deref().map(|a| (a, start)),
                    &current,
                    pricing,
                    false,
                );
                let bits = super::bitstream::dynamic_bits(&current, 0, 15);
                if bits < best {
                    best = bits;
                    part.tokens.clone_from(&current);
                }
            }
            total += best;
            start = stop;
        }
        self.use_history = total >= original_bits;
        if total < original_bits {
            parts
        } else {
            vec![block]
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn match_cost_minimum_preserves_all_limits_and_ties() {
        #[cfg(target_arch = "x86_64")]
        #[target_feature(enable = "avx2")]
        unsafe fn avx_minimum(
            length: &[u32; 259],
            suffix: &[u32],
            limit: usize,
            overlap: bool,
        ) -> u32 {
            minimum_match_cost::<true>(
                length,
                *length[3..].first_chunk().unwrap(),
                suffix,
                limit,
                overlap,
            )
        }
        let mut state = 0x123456789abcdefu64;
        let mut random = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state as u32
        };
        for mask in [0, 3, 255, (1 << 28) - 1] {
            for _ in 0..256 {
                let mut length = [u32::MAX; 259];
                let mut suffix = [0; 259];
                for value in &mut length[3..] {
                    *value = random() & mask;
                }
                for value in &mut suffix {
                    *value = random() & mask;
                }
                let first_costs = *length[3..].first_chunk().unwrap();
                let mut expected = u32::MAX;
                for limit in 3..=258 {
                    expected = expected.min(length[limit] + suffix[limit]);
                    assert_eq!(
                        minimum_match_cost::<false>(
                            &length,
                            first_costs,
                            &suffix[..=limit],
                            limit,
                            true
                        ),
                        expected
                    );
                    assert_eq!(
                        minimum_match_cost::<false>(
                            &length,
                            first_costs,
                            &suffix[..=limit],
                            limit,
                            false
                        ),
                        expected
                    );
                    #[cfg(target_arch = "x86_64")]
                    if std::is_x86_feature_detected!("avx2") {
                        assert_eq!(
                            unsafe { avx_minimum(&length, &suffix[..=limit], limit, true) },
                            expected
                        );
                        assert_eq!(
                            unsafe { avx_minimum(&length, &suffix[..=limit], limit, false) },
                            expected
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn literal_runs_preserve_primary_and_extra_match_boundaries() {
        let raw = b"abcabcabcXYZXYZXYZ!";
        let expected = vec![
            Token::Literal(b'a'),
            Token::Literal(b'b'),
            Token::Literal(b'c'),
            Token::Match {
                len: 6,
                distance: 3,
            },
            Token::Literal(b'X'),
            Token::Literal(b'Y'),
            Token::Literal(b'Z'),
            Token::Match {
                len: 6,
                distance: 3,
            },
            Token::Literal(b'!'),
        ];
        let mut matches = vec![Match::default(); raw.len()];
        let mut extra = matches.clone();
        matches[3] = Match {
            len: 6,
            distance: 3,
        };
        extra[12] = Match {
            len: 6,
            distance: 3,
        };
        let alternatives = Alternatives {
            offsets: vec![0; raw.len() + 1],
            items: Vec::new(),
        };
        for alternatives in [None, Some((&alternatives, 0))] {
            assert_eq!(
                price::<false, false>(
                    raw,
                    &matches,
                    Some(&extra),
                    alternatives,
                    &expected,
                    Pricing::Integer,
                    false
                ),
                expected,
            );
        }
        matches[3] = Match::default();
        extra[12] = Match::default();
        assert_eq!(
            price::<false, false>(
                raw,
                &matches,
                Some(&extra),
                None,
                &expected,
                Pricing::Integer,
                false
            ),
            raw.iter().copied().map(Token::Literal).collect::<Vec<_>>(),
        );
    }

    #[test]
    fn flat_candidates_preserve_distance_ties_and_empty_ranges() {
        let raw = b"aaaaaaaaaaaaaaaaaaaaaaaa!";
        let longest = Match {
            len: 6,
            distance: 4,
        };
        let closest = Match {
            len: 6,
            distance: 3,
        };
        let mut matches = vec![Match::default(); raw.len()];
        let mut extra = matches.clone();
        let mut alternatives = Alternatives {
            offsets: Vec::new(),
            items: Vec::new(),
        };
        let mut flat = Alternatives {
            offsets: Vec::new(),
            items: Vec::new(),
        };
        for at in 0..raw.len() {
            alternatives.offsets.push(alternatives.items.len());
            flat.offsets.push(flat.items.len());
            if at == 4 || at == 13 {
                matches[at] = longest;
                extra[at] = closest;
                alternatives.items.push(longest);
                flat.items.extend([closest, longest]);
            }
        }
        alternatives.offsets.push(alternatives.items.len());
        flat.offsets.push(flat.items.len());
        let seed = [
            Token::Literal(b'a'),
            Token::Literal(b'!'),
            Token::Match {
                len: 6,
                distance: 3,
            },
            Token::Match {
                len: 6,
                distance: 4,
            },
        ];
        for entropy in [false, true] {
            let legacy = price::<false, false>(
                raw,
                &matches,
                Some(&extra),
                Some((&alternatives, 0)),
                &seed,
                if entropy {
                    Pricing::Entropy
                } else {
                    Pricing::Integer
                },
                false,
            );
            let flattened = price::<true, false>(
                raw,
                &matches,
                None,
                Some((&flat, 0)),
                &seed,
                if entropy {
                    Pricing::Entropy
                } else {
                    Pricing::Integer
                },
                false,
            );
            assert!(legacy.contains(&Token::Match {
                len: 6,
                distance: 4
            }));
            assert_eq!(flattened, legacy);
        }
    }
}
