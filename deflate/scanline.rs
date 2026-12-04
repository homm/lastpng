//! Block selection and encoding.
use super::bitstream;
use super::flags::*;
#[cfg(any(test, feature = "internals"))]
use super::parse;

#[derive(Clone, Copy)]
pub struct Options {
    pub header: u8,
    pub max_bits: u8,
    pub passes: usize,
    pub entropy: bool,
    pub depth: usize,
    pub nice: usize,
    pub tail: usize,
    pub block_size: usize,
    pub max_block_bytes: usize,
    #[cfg(any(test, feature = "internals"))]
    pub split: usize,
    pub refine: u32,
    #[cfg(any(test, feature = "internals"))]
    pub compare_local: bool,
}

#[cfg(any(test, feature = "internals"))]
pub fn compress_options(
    raw: &[u8],
    extra_distances: &[usize],
    options: Options,
    seed: Option<(Vec<u8>, &[usize])>,
    reassignment_distances: &[usize],
) -> Result<Vec<u8>, &'static str> {
    let (original, seed_distances) = match seed {
        Some((stream, distances)) => (Some(stream), distances),
        None => (None, &[][..]),
    };
    if options.header == 255 {
        return original.ok_or("missing seed compressor");
    }
    let mut fallback = Vec::new();
    let blocks = if let Some(ref stream) = original {
        let seed = bitstream::decode_zlib(stream)?;
        if options.passes > 0 {
            parse::reparse(
                raw,
                &seed,
                options.passes,
                options.entropy,
                options.refine & ENRICH != 0,
                seed_distances,
            )
        } else {
            seed
        }
    } else {
        let mut parser = parse::Parser::new(options, None);
        let mut blocks = Vec::new();
        loop {
            blocks.extend(
                parser
                    .advance(raw, 0, true, extra_distances, options.compare_local.then_some(&mut fallback))
                    .unwrap(),
            );
            if parser.base == raw.len() {
                break;
            }
        }
        blocks
    };
    let mut output = finish(raw, reassignment_distances, options, blocks);
    if !fallback.is_empty() {
        let other = finish(raw, reassignment_distances, options, fallback);
        if other.len() < output.len() {
            output = other;
        }
    }
    Ok(match original {
        Some(original) if original.len() <= output.len() => original,
        _ => output,
    })
}

#[cfg(any(test, feature = "internals"))]
fn finish(raw: &[u8], distances: &[usize], options: Options, mut blocks: Vec<bitstream::Block>) -> Vec<u8> {
    let final_header = options.header;
    let final_bits = options.max_bits;
    let options = if options.refine & FINAL_SEARCH != 0 {
        Options { header: 1, max_bits: 15, ..options }
    } else {
        options
    };
    if options.refine & REASSIGN != 0 {
        blocks = reassign_distances(raw, blocks, distances, options.header, options.max_bits);
    }
    let mut pending = Pending {
        grid_spacing: Some(if options.refine & FINE != 0 { 128 } else { 1024 }),
        ..Pending::default()
    };
    blocks = blocks.into_iter().filter_map(|b| pending.push(b, options)).collect();
    blocks.extend(pending.finish(options));
    if options.refine & PARTITION != 0 {
        let tokens: Vec<_> = blocks.into_iter().flat_map(|b| b.tokens).collect();
        blocks = partition(&tokens, options.split);
    } else if options.split > 0 {
        blocks = split_blocks(blocks, options.split, options.header, options.max_bits);
    }
    bitstream::encode_zlib(raw, &blocks, final_header, final_bits)
}

// Minimize dynamic-block bits over a grid of token boundaries. Bound the
// lookback so the number of histogram evaluations stays linear in input size.
pub(super) fn partition(tokens: &[bitstream::Token], spacing: usize) -> Vec<bitstream::Block> {
    use bitstream::{Block, Token, dynamic_bits_from_freqs, frequencies};
    if tokens.is_empty() {
        return vec![Block { tokens: Vec::new(), raw_len: 0 }];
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
        result.push(Block { tokens: slice.to_vec(), raw_len });
        end = start;
    }
    result.reverse();
    result
}

pub(super) type Histogram = ([u32; 286], [u32; 30]);

#[derive(Default)]
pub(super) struct Pending {
    // Historical research configurations used a fixed grid of token boundaries.
    grid_spacing: Option<usize>,
    boundary: Option<bitstream::Block>,
    merged: Option<(bitstream::Block, Histogram, Option<usize>)>,
}

impl Pending {
    // A movable boundary and a merge candidate each delay at most one block.
    // A merged block itself can grow across arbitrarily many input blocks.
    pub fn push(&mut self, mut block: bitstream::Block, options: Options) -> Option<bitstream::Block> {
        if options.refine & SHIFT != 0 {
            let left = self.boundary.take();
            let (ready, pending) = match left {
                None => (None, block),
                Some(left) if left.raw_len + block.raw_len > options.max_block_bytes => (Some(left), block),
                Some(left) => relocate(left, block, options.header, options.max_bits, self.grid_spacing),
            };
            self.boundary = Some(pending);
            block = ready?;
        }
        self.merge(block, options)
    }
    fn merge(&mut self, block: bitstream::Block, options: Options) -> Option<bitstream::Block> {
        use bitstream::{dynamic_bits_from_freqs, frequencies};
        if options.refine & MERGE == 0 {
            return Some(block);
        }
        let (lit, dist) = frequencies(&block.tokens);
        let bits =
            |l: &[u32; 286], d: &[u32; 30]| dynamic_bits_from_freqs(l, d, options.header, options.max_bits);
        let mut block_bits = None;
        if let Some((previous, (left_lit, left_dist), left_bits)) = &mut self.merged {
            if previous.raw_len + block.raw_len > options.max_block_bytes {
                return self.merged.replace((block, (lit, dist), None)).map(|p| p.0);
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
            let right = bits(&lit, &dist);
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
        self.merged.replace((block, (lit, dist), block_bits)).map(|p| p.0)
    }
    pub fn finish(&mut self, options: Options) -> impl Iterator<Item = bitstream::Block> + use<> {
        let first = self.boundary.take().and_then(|b| self.merge(b, options));
        first.into_iter().chain(self.merged.take().map(|p| p.0))
    }
}

fn grid_cut(left: &bitstream::Block, original_cut: usize, spacing: usize) -> Option<(usize, usize)> {
    use bitstream::{Token, distance_slot, dynamic_bits_from_freqs, frequencies, length_slot};
    let (mut rl, mut rd) = frequencies(&left.tokens);
    let mut ll = [0u32; 286];
    let mut ld = [0u32; 30];
    ll[256] = 1;
    let mut best_screen = dynamic_bits_from_freqs(&rl, &rd, 0, 15);
    let mut best_cut = None;
    let mut bytes = 0;
    for (i, &token) in left.tokens.iter().enumerate() {
        let (symbol, distance, len) = match token {
            Token::Literal(v) => (usize::from(v), None, 1),
            Token::Match { len, distance } => {
                (257 + length_slot(len), Some(distance_slot(distance)), usize::from(len))
            }
        };
        ll[symbol] += 1;
        rl[symbol] -= 1;
        if let Some(d) = distance {
            ld[d] += 1;
            rd[d] -= 1;
        }
        bytes += len;
        if bytes < 1024 || left.raw_len - bytes < 1024 || ((i + 1) % spacing != 0 && i + 1 != original_cut) {
            continue;
        }
        let bits = dynamic_bits_from_freqs(&ll, &ld, 0, 15) + dynamic_bits_from_freqs(&rl, &rd, 0, 15);
        if bits < best_screen {
            best_screen = bits;
            best_cut = Some((i + 1, bytes));
        }
    }
    // Refine the coarse winner first at 16-token intervals, then at
    // individual tokens. Only the small neighborhood needs rescoring.
    if spacing == 128 {
        for (radius, step) in [(128, 16), (16, 1)] {
            let Some((center, center_bytes)) = best_cut else {
                break;
            };
            let start = center.saturating_sub(radius);
            let end = (center + radius).min(left.tokens.len());
            let (mut ll, mut ld) = frequencies(&left.tokens[..start]);
            let (mut rl, mut rd) = frequencies(&left.tokens[start..]);
            let mut bytes = center_bytes
                - left.tokens[start..center]
                    .iter()
                    .map(|t| match t {
                        Token::Literal(_) => 1,
                        Token::Match { len, .. } => usize::from(*len),
                    })
                    .sum::<usize>();
            for i in start..end {
                let symbol = match left.tokens[i] {
                    Token::Literal(v) => {
                        bytes += 1;
                        usize::from(v)
                    }
                    Token::Match { len, distance } => {
                        bytes += usize::from(len);
                        let d = distance_slot(distance);
                        ld[d] += 1;
                        rd[d] -= 1;
                        257 + length_slot(len)
                    }
                };
                ll[symbol] += 1;
                rl[symbol] -= 1;
                if (i + 1).abs_diff(center) % step != 0 || i + 1 == left.tokens.len() {
                    continue;
                }
                let bits =
                    dynamic_bits_from_freqs(&ll, &ld, 0, 15) + dynamic_bits_from_freqs(&rl, &rd, 0, 15);
                if bits < best_screen {
                    best_screen = bits;
                    best_cut = Some((i + 1, bytes));
                }
            }
        }
    }
    best_cut
}

fn entropy_cut(left: &bitstream::Block) -> Option<(usize, usize)> {
    use bitstream::{Token, distance_slot, frequencies, length_slot};
    let (mut rl, mut rd) = frequencies(&left.tokens);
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
    spacing: Option<usize>,
) -> (Option<bitstream::Block>, bitstream::Block) {
    use bitstream::{Block, dynamic_bits};
    if left.raw_len + right.raw_len > 2_000_000 {
        return (Some(left), right);
    }
    let original_cut = left.tokens.len();
    let original_bytes = left.raw_len;
    let original_cost =
        dynamic_bits(&left.tokens, header, max_bits) + dynamic_bits(&right.tokens, header, max_bits);
    left.raw_len += right.raw_len;
    left.tokens.extend(right.tokens);
    let mut best_cut = match spacing {
        Some(step) => grid_cut(&left, original_cut, step),
        None => entropy_cut(&left),
    };
    let mut exact = if let Some((index, _)) = best_cut {
        dynamic_bits(&left.tokens[..index], header, max_bits)
            + dynamic_bits(&left.tokens[index..], header, max_bits)
    } else {
        dynamic_bits(&left.tokens, header, max_bits)
    };
    if spacing.is_none() && best_cut.is_some() {
        let merged = dynamic_bits(&left.tokens, header, max_bits);
        if merged <= exact {
            best_cut = None;
            exact = merged;
        }
    }
    let cut = if exact < original_cost { best_cut } else { Some((original_cut, original_bytes)) };
    if let Some((index, bytes)) = cut {
        let right = left.tokens.split_off(index);
        let right_len = left.raw_len - bytes;
        left.raw_len = bytes;
        return (Some(left), Block { tokens: right, raw_len: right_len });
    }
    (None, left)
}

#[cfg(any(test, feature = "internals"))]
fn reassign_distances(raw: &[u8], mut blocks: Vec<bitstream::Block>, distances: &[usize],
                       header: u8, max_bits: u8) -> Vec<bitstream::Block> {
    use bitstream::{DISTANCE_EXTRA, Token, code_lengths, distance_slot, dynamic_bits, frequencies};
    let mut base = 0;
    for block in &mut blocks {
        let mut counts = vec![0u32; 32769];
        for &token in &block.tokens {
            if let Token::Match { distance, .. } = token { counts[distance as usize] += 1; }
        }
        let mut frequent: Vec<_> = counts.iter().enumerate().filter(|(_, n)| **n > 0).collect();
        frequent.sort_unstable_by_key(|&(d, n)| (std::cmp::Reverse(*n), d));
        let mut candidates: Vec<_> = frequent.iter().take(8).map(|&(d, _)| d).collect();
        candidates.extend(1..=16);
        candidates.extend_from_slice(distances);
        candidates.sort_unstable(); candidates.dedup();
        candidates.retain(|&d| d > 0 && d <= 32768);
        let mut best = dynamic_bits(&block.tokens, header, max_bits);
        for _ in 0..2 {
            let (_, distances) = frequencies(&block.tokens);
            let lens = code_lengths(&distances, 15);
            let price = |d| {
                let slot = distance_slot(d as u16);
                usize::from(if lens[slot] == 0 { 15 } else { lens[slot] }) + usize::from(DISTANCE_EXTRA[slot])
            };
            let mut tokens = block.tokens.clone();
            let mut at = base;
            for token in &mut tokens {
                match token {
                    Token::Literal(_) => at += 1,
                    Token::Match { len, distance } => {
                        let mut current = price(usize::from(*distance));
                        for &candidate in &candidates {
                            if candidate > at { break; }
                            let cost = price(candidate);
                            if cost >= current { continue; }
                            if raw[at..at + usize::from(*len)] == raw[at - candidate..at - candidate + usize::from(*len)] {
                                current = cost; *distance = candidate as u16;
                            }
                        }
                        at += usize::from(*len);
                    }
                }
            }
            let bits = dynamic_bits(&tokens, header, max_bits);
            if bits >= best { break; }
            best = bits; block.tokens = tokens;
        }
        base += block.raw_len;
    }
    blocks
}

#[cfg(any(test, feature = "internals"))]
fn split_blocks(blocks: Vec<bitstream::Block>, spacing: usize, header: u8, max_bits: u8) -> Vec<bitstream::Block> {
    use bitstream::{Block, Token, distance_slot, dynamic_bits_from_freqs, frequencies, length_slot};
    let mut result = Vec::new();
    for block in blocks {
        let (mut right_lit, mut right_dist) = frequencies(&block.tokens);
        let mut left_lit = [0u32; 286];
        let mut left_dist = [0u32; 30];
        left_lit[256] = 1;
        let mut best = dynamic_bits_from_freqs(&right_lit, &right_dist, header, max_bits);
        let mut split = None;
        let mut bytes = 0;
        for (i, &token) in block.tokens.iter().enumerate() {
            let (symbol, distance, len) = match token {
                Token::Literal(v) => (usize::from(v), None, 1),
                Token::Match { len, distance } => (257 + length_slot(len), Some(distance_slot(distance)), usize::from(len)),
            };
            left_lit[symbol] += 1; right_lit[symbol] -= 1;
            if let Some(slot) = distance { left_dist[slot] += 1; right_dist[slot] -= 1; }
            bytes += len;
            if (i + 1) % spacing != 0 || bytes < 1024 || block.raw_len - bytes < 1024 { continue; }
            let cost = dynamic_bits_from_freqs(&left_lit, &left_dist, header, max_bits)
                + dynamic_bits_from_freqs(&right_lit, &right_dist, header, max_bits);
            if cost < best { best = cost; split = Some((i + 1, bytes)); }
        }
        if let Some((index, bytes)) = split {
            let mut tokens = block.tokens;
            let right = tokens.split_off(index);
            result.push(Block { tokens, raw_len: bytes });
            result.push(Block { tokens: right, raw_len: block.raw_len - bytes });
        } else { result.push(block); }
    }
    result
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn run_hash_collision_does_not_invent_a_distance_one_match() {
        // AB F0 F0 F0 hashes to the same bucket as a long run of F0.
        let mut raw = vec![0xf0; 259];
        raw[0] = 0xab;
        let options = Options {
            header: 1,
            max_bits: 15,
            passes: 1,
            entropy: true,
            depth: 32,
            nice: 128,
            tail: 8,
            block_size: 131072,
            max_block_bytes: usize::MAX,
            split: 0,
            compare_local: false,
            refine: DUAL | RUNS | TREE,
        };
        let stream = compress_options(&raw, &[1, 259, 258, 260], options, None, &[]).unwrap();
        assert_eq!(miniz_oxide::inflate::decompress_to_vec_zlib(&stream).unwrap(), raw);
    }

    #[test]
    fn tree_and_partition_preserve_short_tails_and_overlapping_matches() {
        let raw: Vec<_> =
            (0..100_000usize).map(|i| if i % 4093 < 600 { 0 } else { (i ^ (i / 32768)) as u8 }).collect();
        for len in [0, 1, 2, 3, 258, 32769, raw.len()] {
            let options = Options {
                header: 1,
                max_bits: 15,
                passes: 2,
                entropy: true,
                depth: 32,
                nice: 64,
                tail: 8,
                block_size: 4097,
                max_block_bytes: usize::MAX,
                split: 128,
                compare_local: false,
                refine: DUAL | PARTITION | TREE | BEST,
            };
            let hints = &[3, 257, 254, 260];
            let encoded = compress_options(&raw[..len], hints, options, None, &[]).unwrap();
            assert_eq!(miniz_oxide::inflate::decompress_to_vec_zlib(&encoded).unwrap(), raw[..len]);
            let local = Options { refine: options.refine | LOCAL, ..options };
            let repriced = compress_options(&raw[..len], hints, local, None, &[]).unwrap();
            let compare = Options { compare_local: true, ..local };
            let selected = compress_options(&raw[..len], hints, compare, None, &[]).unwrap();
            assert_eq!(selected.len(), encoded.len().min(repriced.len()));
            assert_eq!(miniz_oxide::inflate::decompress_to_vec_zlib(&selected).unwrap(), raw[..len]);
        }
    }
}
