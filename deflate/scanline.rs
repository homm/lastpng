//! Block selection and encoding.
use super::bitstream;
use super::flags::*;

#[derive(Clone, Copy)]
pub struct Options {
    pub header: u8,
    pub max_bits: u8,
    pub passes: usize,
    pub depth: usize,
    pub nice: usize,
    pub tail: usize,
    pub block_size: usize,
    pub max_block_bytes: usize,
    pub refine: u32,
}

// Minimize dynamic-block bits over a grid of token boundaries. Bound the
// lookback so the number of histogram evaluations stays linear in input size.
pub(super) fn partition(tokens: &[bitstream::Token], spacing: usize) -> Vec<bitstream::Block> {
    use bitstream::{Block, Token, dynamic_bits_from_freqs, frequencies};
    if tokens.is_empty() {
        return vec![Block {
            tokens: Vec::new(),
            raw_len: 0,
        }];
    }
    let hist: Vec<_> = tokens.chunks(spacing).map(frequencies).collect();
    let mut costs = vec![usize::MAX; hist.len() + 1];
    let mut previous = vec![0; costs.len()];
    costs[0] = 0;
    for end in 1..=hist.len() {
        let mut lit = [0; 286];
        let mut dist = [0; 30];
        lit[256] = 1;
        for start in (end.saturating_sub(16)..end).rev() {
            for (sum, n) in lit.iter_mut().zip(&hist[start].0) {
                *sum += n;
            }
            for (sum, n) in dist.iter_mut().zip(&hist[start].1) {
                *sum += n;
            }
            lit[256] -= 1;
            let cost = costs[start] + dynamic_bits_from_freqs(&lit, &dist, 0, 15);
            if cost < costs[end] {
                costs[end] = cost;
                previous[end] = start;
            }
        }
    }
    let mut result = Vec::new();
    let mut end = hist.len();
    while end > 0 {
        let start = previous[end];
        let slice = &tokens[start * spacing..tokens.len().min(end * spacing)];
        let raw_len = slice
            .iter()
            .map(|t| match t {
                Token::Literal(_) => 1,
                Token::Match { len, .. } => usize::from(*len),
            })
            .sum();
        result.push(Block {
            tokens: slice.to_vec(),
            raw_len,
        });
        end = start;
    }
    result.reverse();
    result
}

pub(super) type Histogram = ([u32; 286], [u32; 30]);

fn block_frequencies(block: &bitstream::Block, history: Option<&Histogram>) -> Histogram {
    if let Some(&(mut lit, dist)) = history {
        lit[256] = 1; // Parser history excludes the end symbol. Restore it for block scoring.
        debug_assert_eq!((lit, dist), bitstream::frequencies(&block.tokens));
        (lit, dist)
    } else {
        bitstream::frequencies(&block.tokens)
    }
}

#[derive(Default)]
pub(super) struct Pending {
    boundary: Option<(bitstream::Block, Histogram)>,
    merged: Option<(bitstream::Block, Histogram, Option<usize>)>,
}

impl Pending {
    // A movable boundary and a merge candidate each delay at most one block.
    // A merged block itself can grow across arbitrarily many input blocks.
    pub fn push(
        &mut self,
        block: bitstream::Block,
        options: Options,
        history: Option<&Histogram>,
    ) -> Option<bitstream::Block> {
        if options.refine & SHIFT == 0 {
            let freqs = block_frequencies(&block, history);
            return self.merge(block, options, &freqs);
        }
        self.shift(block, options, history)
    }

    #[inline(never)]
    fn shift(
        &mut self,
        block: bitstream::Block,
        options: Options,
        history: Option<&Histogram>,
    ) -> Option<bitstream::Block> {
        let mut freqs = block_frequencies(&block, history);
        let Some((left, mut prior)) = self.boundary.take() else {
            self.boundary = Some((block, freqs));
            return None;
        };
        let (ready, pending) = if left.raw_len + block.raw_len > options.max_block_bytes {
            (Some(left), block)
        } else {
            relocate(
                left,
                block,
                options.header,
                options.max_bits,
                &mut prior,
                &mut freqs,
            )
        };
        self.boundary = Some((pending, freqs));
        self.merge(ready?, options, &prior)
    }

    fn merge(
        &mut self,
        block: bitstream::Block,
        options: Options,
        freqs: &Histogram,
    ) -> Option<bitstream::Block> {
        use bitstream::dynamic_bits_from_freqs;
        if options.refine & MERGE == 0 {
            return Some(block);
        }
        let (lit, dist) = freqs;
        debug_assert_eq!(*freqs, bitstream::frequencies(&block.tokens));
        let bits = |l: &[u32; 286], d: &[u32; 30]| {
            dynamic_bits_from_freqs(l, d, options.header, options.max_bits)
        };
        let mut block_bits = None;
        if let Some((previous, (left_lit, left_dist), left_bits)) = &mut self.merged {
            if previous.raw_len + block.raw_len > options.max_block_bytes {
                return self.merged.replace((block, *freqs, None)).map(|p| p.0);
            }
            let mut ml = *left_lit;
            let mut md = *left_dist;
            for i in 0..286 {
                ml[i] += lit[i];
            }
            for i in 0..30 {
                md[i] += dist[i];
            }
            ml[256] -= 1;
            let combined = bits(&ml, &md);
            let right = bits(lit, dist);
            if combined < left_bits.unwrap_or_else(|| bits(left_lit, left_dist)) + right {
                previous.raw_len += block.raw_len;
                previous.tokens.extend(block.tokens);
                *left_lit = ml;
                *left_dist = md;
                *left_bits = Some(combined);
                return None;
            }
            block_bits = Some(right);
        }
        self.merged
            .replace((block, *freqs, block_bits))
            .map(|p| p.0)
    }
    pub fn finish(&mut self, options: Options) -> impl Iterator<Item = bitstream::Block> + use<> {
        let first = self
            .boundary
            .take()
            .and_then(|(b, h)| self.merge(b, options, &h));
        first.into_iter().chain(self.merged.take().map(|p| p.0))
    }
}

fn entropy_cut(left: &bitstream::Block, (mut rl, mut rd): Histogram) -> Option<(usize, usize)> {
    use bitstream::{Token, distance_slot, length_slot};
    debug_assert_eq!((rl, rd), bitstream::frequencies(&left.tokens));
    let mut ll = [0u32; 286];
    let mut ld = [0u32; 30];
    ll[256] = 1;
    // Approximate the marginal n log n cost by log2(n), interpolated
    // between powers of two. Constants cancel when moving a symbol.
    fn delta(n: u32) -> i64 {
        let k = n.ilog2();
        i64::from(k * 256 + (((n as u64) << 8) >> k) as u32)
    }
    let mut total_l = [1u32, 0];
    let mut total_r = [rl.iter().sum::<u32>(), rd.iter().sum::<u32>()];
    let mut score = 0i64;
    let mut lowest = i64::MAX;
    let mut best_cut = None;
    let mut bytes = 0;
    for (i, &token) in left.tokens.iter().enumerate() {
        let mut shift = |alphabet: usize, l: &mut u32, r: &mut u32| {
            total_l[alphabet] += 1;
            *l += 1;
            score += delta(total_l[alphabet]) - delta(*l) + delta(*r) - delta(total_r[alphabet]);
            total_r[alphabet] -= 1;
            *r -= 1;
        };
        let symbol = match token {
            Token::Literal(v) => {
                bytes += 1;
                v as usize
            }
            Token::Match { len, distance } => {
                bytes += len as usize;
                let d = distance_slot(distance);
                shift(1, &mut ld[d], &mut rd[d]);
                257 + length_slot(len)
            }
        };
        shift(0, &mut ll[symbol], &mut rl[symbol]);
        if bytes >= 1024 && left.raw_len - bytes >= 1024 && score < lowest {
            lowest = score;
            best_cut = Some((i + 1, bytes));
        }
    }
    best_cut
}

pub(super) fn relocate(
    mut left: bitstream::Block,
    right: bitstream::Block,
    header: u8,
    max_bits: u8,
    l: &mut Histogram,
    r: &mut Histogram,
) -> (Option<bitstream::Block>, bitstream::Block) {
    use bitstream::{Block, dynamic_bits_from_freqs, frequencies};
    if left.raw_len + right.raw_len > 2_000_000 {
        return (Some(left), right);
    }
    let bits = |h: &Histogram| dynamic_bits_from_freqs(&h.0, &h.1, header, max_bits);
    let original_cut = left.tokens.len();
    let original_bytes = left.raw_len;
    let original_cost = bits(l) + bits(r);
    let mut sum = *l;
    for (n, v) in sum.0.iter_mut().zip(&r.0) {
        *n += v;
    }
    for (n, v) in sum.1.iter_mut().zip(&r.1) {
        *n += v;
    }
    sum.0[256] -= 1;
    left.raw_len += right.raw_len;
    left.tokens.extend(right.tokens);
    let merged = bits(&sum);
    let mut cut = (original_cost <= merged).then_some((original_cut, original_bytes));
    if let Some((index, bytes)) = entropy_cut(&left, sum) {
        let first = frequencies(&left.tokens[..index]);
        let second = frequencies(&left.tokens[index..]);
        if bits(&first) + bits(&second) < merged.min(original_cost) {
            *l = first;
            *r = second;
            cut = Some((index, bytes));
        }
    }
    if let Some((index, bytes)) = cut {
        let right = left.tokens.split_off(index);
        let right_len = left.raw_len - bytes;
        left.raw_len = bytes;
        return (
            Some(left),
            Block {
                tokens: right,
                raw_len: right_len,
            },
        );
    }
    *r = sum;
    (None, left)
}

#[cfg(test)]
mod tests {
    use crate::{Level, Options, compress};

    #[test]
    fn run_hash_collision_does_not_invent_a_distance_one_match() {
        // AB F0 F0 F0 hashes to the same bucket as a long run of F0.
        let mut raw = vec![0xf0; 259];
        raw[0] = 0xab;
        for level in [Level::High, Level::Extra, Level::MaxEffort] {
            let stream = compress(
                &raw,
                level,
                Options {
                    extra_distances: [1, 259, 258, 260],
                    ..Default::default()
                },
            );
            assert_eq!(
                miniz_oxide::inflate::decompress_to_vec_zlib(&stream).unwrap(),
                raw
            );
        }
    }

    #[test]
    fn presets_preserve_short_tails_and_overlapping_matches() {
        let raw: Vec<_> = (0..100_000usize)
            .map(|i| {
                if i % 4093 < 600 {
                    0
                } else {
                    (i ^ (i / 32768)) as u8
                }
            })
            .collect();
        for len in [0, 1, 2, 3, 258, 32769, raw.len()] {
            for level in [Level::High, Level::Extra, Level::MaxEffort] {
                let encoded = compress(
                    &raw[..len],
                    level,
                    Options {
                        extra_distances: [3, 257, 254, 260],
                        max_block_bytes: std::num::NonZeroUsize::new(4097),
                    },
                );
                assert_eq!(
                    miniz_oxide::inflate::decompress_to_vec_zlib(&encoded).unwrap(),
                    raw[..len]
                );
            }
        }
    }
}
