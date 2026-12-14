//! RFC 1950/1951 framing and token costs for the compression experiments.

use super::scanline::Histogram;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Token {
    Literal(u8),
    Match { len: u16, distance: u16 },
}

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Block {
    pub tokens: Vec<Token>,
    pub raw_len: usize,
}

pub const LENGTH_BASE: [u16; 29] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 17, 19, 23, 27, 31, 35, 43, 51, 59, 67, 83, 99, 115, 131,
    163, 195, 227, 258,
];
pub const LENGTH_EXTRA: [u8; 29] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, 4, 4, 5, 5, 5, 5, 0,
];
pub const DISTANCE_BASE: [u16; 30] = [
    1, 2, 3, 4, 5, 7, 9, 13, 17, 25, 33, 49, 65, 97, 129, 193, 257, 385, 513, 769, 1025, 1537,
    2049, 3073, 4097, 6145, 8193, 12289, 16385, 24577,
];
pub const DISTANCE_EXTRA: [u8; 30] = [
    0, 0, 0, 0, 1, 1, 2, 2, 3, 3, 4, 4, 5, 5, 6, 6, 7, 7, 8, 8, 9, 9, 10, 10, 11, 11, 12, 12, 13,
    13,
];
const ORDER: [usize; 19] = [
    16, 17, 18, 0, 8, 7, 9, 6, 10, 5, 11, 4, 12, 3, 13, 2, 14, 1, 15,
];

#[inline]
pub const fn length_slot(len: u16) -> usize {
    match len {
        3..=10 => (len - 3) as usize,
        258 => 28,
        _ => {
            let x = len - 3;
            let extra = x.ilog2() - 2;
            (4 * (extra + 1) + ((x >> extra) & 3) as u32) as usize
        }
    }
}

#[inline]
pub fn distance_slot(distance: u16) -> usize {
    // The first four distances have no extra bits. Each subsequent
    // pair of symbols doubles the range represented by one symbol.
    let x = u32::from(distance) - 1;
    let extra = (x | 3).ilog2() - 1;
    (2 * extra + (x >> extra)) as usize
}

#[inline]
fn count_token((lit, dist): &mut Histogram, token: Token) {
    match token {
        Token::Literal(byte) => lit[byte as usize] += 1,
        Token::Match { len, distance } => {
            lit[257 + length_slot(len)] += 1;
            dist[distance_slot(distance)] += 1;
        }
    }
}

fn sum_histograms([a, b, c, d]: &[Histogram; 4]) -> Histogram {
    let mut lit = [0; 286];
    let mut dist = [0; 30];
    for (i, count) in lit.iter_mut().enumerate() {
        *count = a.0[i] + b.0[i] + c.0[i] + d.0[i];
    }
    for (i, count) in dist.iter_mut().enumerate() {
        *count = a.1[i] + b.1[i] + c.1[i] + d.1[i];
    }
    lit[256] = 1;
    (lit, dist)
}

pub fn frequencies(tokens: &[Token]) -> Histogram {
    let mut histograms = [([0; 286], [0; 30]); 4];
    let (groups, tail) = tokens.as_chunks::<4>();
    for &[a, b, c, d] in groups {
        count_token(&mut histograms[0], a);
        count_token(&mut histograms[1], b);
        count_token(&mut histograms[2], c);
        count_token(&mut histograms[3], d);
    }
    for &token in tail {
        count_token(&mut histograms[0], token);
    }
    sum_histograms(&histograms)
}

/// Build a complete tree, including a second one-bit code for singleton alphabets.
pub fn code_lengths(freqs: &[u32], max_bits: u8) -> Vec<u8> {
    let mut lens = vec![0; freqs.len()];
    // Preserve frequency and symbol tie order in one sortable key.
    let mut leaves = Vec::with_capacity(freqs.len());
    leaves.extend(
        freqs
            .iter()
            .enumerate()
            .filter_map(|(i, &f)| (f != 0).then_some((u64::from(f) << 32) | i as u64)),
    );
    let n = leaves.len();
    if n < 2 {
        lens[0] = 1;
        lens[leaves.first().map_or(1, |&v| (v as u32 as usize).max(1))] = 1;
        return lens;
    }
    assert!(n <= 1 << max_bits);
    leaves.sort_unstable();

    // Merge two sorted queues, then visit parents before children to get depths.
    let mut sums = Vec::with_capacity(n - 1);
    let mut parents = vec![0; 2 * n - 1];
    let (mut leaf, mut branch) = (0, 0);
    for parent in n..2 * n - 1 {
        let mut sum = 0;
        for _ in 0..2 {
            if leaf < n && (branch == sums.len() || (leaves[leaf] >> 32) <= sums[branch]) {
                parents[leaf] = parent;
                sum += leaves[leaf] >> 32;
                leaf += 1;
            } else {
                parents[n + branch] = parent;
                sum += sums[branch];
                branch += 1;
            }
        }
        sums.push(sum);
    }
    for i in (0..2 * n - 2).rev() {
        parents[i] = 1 + parents[parents[i]];
    }
    if parents[..n].iter().all(|&d| d <= max_bits as usize) {
        for (i, &v) in leaves.iter().enumerate() {
            let symbol = v as u32 as usize;
            lens[symbol] = parents[i] as u8;
        }
        return lens;
    }

    // Length-limited package-merge. Each level merges leaves with adjacent
    // pairs from the previous level. Unpack the cheapest 2n-2 final entries.
    let leaves: Vec<_> = leaves
        .into_iter()
        .map(|v| (v >> 32, v as u32 as usize))
        .collect();
    let mut level = leaves.clone();
    let mut pairs = Vec::new();
    for _ in 1..max_bits {
        let mut next = Vec::with_capacity(2 * n);
        let mut at = 0;
        for pair in level.as_chunks::<2>().0 {
            let weight = pair[0].0 + pair[1].0;
            while at < n && leaves[at].0 <= weight {
                next.push(leaves[at]);
                at += 1;
            }
            next.push((weight, freqs.len() + pairs.len()));
            pairs.push((pair[0].1, pair[1].1));
        }
        next.extend_from_slice(&leaves[at..]);
        level = next;
    }
    let mut pending: Vec<_> = level[..2 * n - 2].iter().map(|&(_, i)| i).collect();
    while let Some(i) = pending.pop() {
        if i < freqs.len() {
            lens[i] += 1;
        } else {
            let (left, right) = pairs[i - freqs.len()];
            pending.extend([left, right]);
        }
    }
    lens
}

// Deflate emits canonical codes most significant bit first into a little-endian stream.
pub(super) fn canonical(lens: &[u8]) -> Vec<u16> {
    let mut next = [0u32; 16];
    for &len in lens {
        if len != 0 {
            next[len as usize] += 1;
        }
    }
    let mut code = 0;
    for count in &mut next[1..] {
        let start = code;
        code = (code + *count) << 1;
        *count = start;
    }
    lens.iter()
        .map(|&len| {
            if len == 0 {
                return 0;
            }
            let code = &mut next[len as usize];
            *code += 1;
            ((*code - 1).reverse_bits() >> (32 - len)) as u16
        })
        .collect()
}

pub(super) fn run_header(bytes: &mut Vec<u8>, pending: &mut u64, count: &mut u32, lens: &[u8]) {
    let mut writer = Writer {
        bytes: std::mem::take(bytes),
        pending: *pending,
        count: *count as u8,
    };
    writer.put(4, 3);
    header(lens, &[1], 0).write(&mut writer, lens.len(), 1);
    writer.align_prefix();
    *bytes = writer.bytes;
    *pending = writer.pending;
    *count = writer.count.into();
}

fn fixed_lengths() -> ([u8; 288], [u8; 32]) {
    let mut lit = [8; 288];
    lit[144..256].fill(9);
    lit[256..280].fill(7);
    (lit, [5; 32])
}

#[derive(Default)]
struct Writer {
    bytes: Vec<u8>,
    pending: u64,
    count: u8,
}

impl Writer {
    fn put(&mut self, value: u16, bits: u8) {
        self.put_bits(u32::from(value), bits);
    }

    fn append(&mut self, used: &mut usize, (code, bits): (u64, u8)) {
        self.pending |= code << self.count;
        self.count += bits;
        self.bytes[*used..*used + 8].copy_from_slice(&self.pending.to_le_bytes());
        let bytes = self.count / 8;
        *used += usize::from(bytes);
        self.pending >>= bytes * 8;
        self.count %= 8;
    }

    fn align_prefix(&mut self) {
        let bytes = self.count / 8;
        self.bytes
            .extend_from_slice(&self.pending.to_le_bytes()[..usize::from(bytes)]);
        self.pending >>= bytes * 8;
        self.count %= 8;
    }

    fn put_bits(&mut self, value: u32, bits: u8) {
        debug_assert!(value < (1u32 << bits));
        self.pending |= u64::from(value) << self.count;
        self.count += bits;
        if self.count >= 32 {
            self.bytes
                .extend_from_slice(&(self.pending as u32).to_le_bytes());
            self.pending >>= 32;
            self.count -= 32;
        }
    }

    fn align(&mut self) {
        let bytes = self.count.div_ceil(8) as usize;
        self.bytes
            .extend_from_slice(&self.pending.to_le_bytes()[..bytes]);
        self.pending = 0;
        self.count = 0;
    }
}

const RUN_EXTRA: [u8; 19] = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 2, 3, 7];

struct Header {
    // Each pair holds a precode symbol and its extra-bit value.
    items: Vec<(u8, u8)>,
    lens: Vec<u8>,
    explicit: usize,
    bits: usize,
}

impl Header {
    fn new(items: Vec<(u8, u8)>) -> Self {
        let mut freq = [0; 19];
        for &(symbol, _) in &items {
            freq[symbol as usize] += 1;
        }
        let lens = code_lengths(&freq, 7);
        let explicit = (1 + ORDER.iter().rposition(|&i| lens[i] != 0).unwrap()).max(4);
        let mut bits = 5 + 5 + 4 + 3 * explicit;
        for i in 0..19 {
            bits += freq[i] as usize * (lens[i] + RUN_EXTRA[i]) as usize;
        }
        Self {
            items,
            lens,
            explicit,
            bits,
        }
    }

    fn write(&self, out: &mut Writer, nl: usize, nd: usize) {
        out.put((nl - 257) as u16, 5);
        out.put((nd - 1) as u16, 5);
        out.put((self.explicit - 4) as u16, 4);
        for &i in &ORDER[..self.explicit] {
            out.put(self.lens[i] as u16, 3);
        }
        let codes = canonical(&self.lens);
        for &(symbol, extra) in &self.items {
            let i = symbol as usize;
            out.put(codes[i], self.lens[i]);
            out.put(extra.into(), RUN_EXTRA[i]);
        }
    }
}

fn greedy_header(lens: &[u8], mask: u8) -> Header {
    let mut items = Vec::with_capacity(lens.len());
    for run in lens.chunk_by(|a, b| a == b) {
        let value = run[0];
        let mut left = run.len();
        while left != 0 {
            let (sym, minimum, take) = if value == 0 && mask & 4 != 0 && left >= 11 {
                (18, 11, left.min(138))
            } else if value == 0 && mask & 2 != 0 && left >= 3 {
                (17, 3, left.min(10))
            } else if mask & 1 != 0 && left < run.len() && left >= 3 {
                (16, 3, left.min(6))
            } else {
                (value, 1, 1)
            };
            items.push((sym, (take - minimum) as u8));
            left -= take;
        }
    }
    Header::new(items)
}

// For a fixed precode, minimize the cost of describing the two trees jointly.
// Symbol 16 can also repeat zero and runs may cross the alphabet boundary.
fn reprice_header(lens: &[u8], model: &[u8]) -> Header {
    let mut price = [0u16; 19];
    for (i, &n) in model.iter().enumerate() {
        price[i] = u16::from(if n == 0 { 7 } else { n }) + u16::from(RUN_EXTRA[i]);
    }
    let mut cost = [0u16; 317];
    let mut choice = [(0u8, 0u8, 0u8); 316]; // For code 18 the legal suffix window slides left by one.
    // Prefer the smaller take on a tie, as in the forward scan below.
    let mut zero_min = 0;
    let mut run = 0;
    for at in (0..lens.len()).rev() {
        let value = lens[at];
        run = if lens.get(at + 1) == Some(&value) {
            run + 1
        } else {
            1
        };
        cost[at] = price[value as usize] + cost[at + 1];
        choice[at] = (value, 0, 1);
        for (sym, min, max) in [(16, 3, 6), (17, 3, 10), (18, 11, 138)] {
            if sym == 16 {
                if at == 0 || lens[at - 1] != value {
                    continue;
                }
            } else if value != 0 {
                continue;
            }
            if sym == 18 && run >= 11 {
                if run == 11 || cost[at + 11] <= cost[zero_min] {
                    zero_min = at + 11;
                } else if zero_min > at + 138 {
                    zero_min = at + 11;
                    for pos in at + 12..=at + 138 {
                        if cost[pos] < cost[zero_min] {
                            zero_min = pos;
                        }
                    }
                }
                let bits = price[18] + cost[zero_min];
                if bits < cost[at] {
                    cost[at] = bits;
                    choice[at] = (18, (zero_min - at - 11) as u8, (zero_min - at) as u8);
                }
                continue;
            }
            for take in min..=max.min(run) {
                let bits = price[sym] + cost[at + take];
                if bits < cost[at] {
                    cost[at] = bits;
                    choice[at] = (sym as u8, (take - min) as u8, take as u8);
                }
            }
        }
    }
    let mut items = Vec::with_capacity(lens.len());
    let mut at = 0;
    while at < lens.len() {
        let (sym, extra, take) = choice[at];
        items.push((sym, extra));
        at += usize::from(take);
    }
    Header::new(items)
}

fn header(lit: &[u8], dist: &[u8], mode: u8) -> Header {
    let lens = [lit, dist].concat();
    let mut best = greedy_header(&lens, 7);
    if mode >= 1 {
        for mask in 0..7 {
            let trial = greedy_header(&lens, mask);
            if trial.bits < best.bits {
                best = trial;
            }
        }
    }
    if mode >= 2 {
        for _ in 0..3 {
            let trial = reprice_header(&lens, &best.lens);
            if trial.bits >= best.bits {
                break;
            }
            best = trial;
        }
    }
    best
}

fn payload_bits(lit: &[u32; 286], dist: &[u32; 30], ll: &[u8], dl: &[u8]) -> usize {
    let mut bits = 0;
    for (i, &n) in lit.iter().enumerate() {
        let extra = if i >= 257 { LENGTH_EXTRA[i - 257] } else { 0 };
        bits += n as usize * (ll[i] + extra) as usize;
    }
    for (i, &n) in dist.iter().enumerate() {
        bits += n as usize * (dl[i] + DISTANCE_EXTRA[i]) as usize;
    }
    bits
}

struct Dynamic {
    lit: Vec<u8>,
    dist: Vec<u8>,
    header: Header,
    bits: usize,
}

impl Dynamic {
    // Only run on final blocks. Candidate trees are scored with the original
    // counts, including the cost of transmitting both alphabets.
    fn tune(&mut self, lit: &[u32; 286], dist: &[u32; 30], mode: u8) {
        if mode == 3 || mode == 5 {
            for tolerance in [1, 2, 4] {
                let smooth = |counts: &[u32]| {
                    let mut result = counts.to_vec();
                    let mut start = 0;
                    while start < counts.len() {
                        let mut end = start + 1;
                        let mut sum = counts[start];
                        while end < counts.len() {
                            let mean = sum / (end - start) as u32;
                            if counts[end].abs_diff(mean) > tolerance + mean / 4 {
                                break;
                            }
                            sum += counts[end];
                            end += 1;
                        }
                        if end - start >= 4 && sum > 0 {
                            result[start..end].fill((sum / (end - start) as u32).max(1));
                        }
                        start = end;
                    }
                    code_lengths(&result, 15)
                };
                let trial = Self::from_lengths(lit, dist, smooth(lit), smooth(dist), 2);
                if trial.bits < self.bits {
                    *self = trial;
                }
            }
        }
        if mode >= 4 {
            for distance in [false, true] {
                let count = if distance {
                    self.dist.len()
                } else {
                    self.lit.len()
                };
                for i in 1..count {
                    let lens = if distance { &self.dist } else { &self.lit };
                    if lens[i] == 0 || lens[i - 1] == 0 || lens[i] == lens[i - 1] {
                        continue;
                    }
                    if !(i >= 2 && lens[i - 2] == lens[i] || lens.get(i + 1) == Some(&lens[i - 1]))
                    {
                        continue;
                    }
                    let mut ll = self.lit.clone();
                    let mut dl = self.dist.clone();
                    ll.resize(286, 0);
                    dl.resize(30, 0);
                    if distance {
                        dl.swap(i - 1, i);
                    } else {
                        ll.swap(i - 1, i);
                    }
                    let trial = Self::from_lengths(lit, dist, ll, dl, 2);
                    if trial.bits < self.bits {
                        *self = trial;
                    }
                }
            }
        }
    }

    fn new(lit: &[u32; 286], dist: &[u32; 30], mode: u8, max_bits: u8) -> Self {
        if max_bits >= 9 {
            return Self::from_lengths(
                lit,
                dist,
                code_lengths(lit, max_bits),
                code_lengths(dist, max_bits),
                mode,
            );
        }
        let mut best = Self::new(lit, dist, mode, 15);
        if max_bits == 0 || max_bits == 2 {
            // Larger limits reproduce the original tree.
            let max_depth = *best.lit.iter().chain(&best.dist).max().unwrap();
            for limit in 10..max_depth {
                let trial = Self::new(lit, dist, mode, limit);
                if trial.bits < best.bits {
                    best = trial;
                }
            }
        }
        if max_bits >= 1 {
            for quantum in [2, 4, 8, 16, 32] {
                let round = |n: &u32| {
                    if *n == 0 {
                        0
                    } else {
                        (((n + quantum / 2) / quantum) * quantum).max(1)
                    }
                };
                let lf: Vec<_> = lit.iter().map(round).collect();
                let df: Vec<_> = dist.iter().map(round).collect();
                let trial = Self::from_lengths(
                    lit,
                    dist,
                    code_lengths(&lf, 15),
                    code_lengths(&df, 15),
                    mode,
                );
                if trial.bits < best.bits {
                    best = trial;
                }
            }
            let mut lf = *lit;
            lf.reverse();
            let mut df = *dist;
            df.reverse();
            let mut ll = code_lengths(&lf, 15);
            ll.reverse();
            let mut dl = code_lengths(&df, 15);
            dl.reverse();
            let trial = Self::from_lengths(lit, dist, ll, dl, mode);
            if trial.bits < best.bits {
                best = trial;
            }
        }
        best
    }

    fn from_lengths(
        lit: &[u32; 286],
        dist: &[u32; 30],
        mut ll: Vec<u8>,
        mut dl: Vec<u8>,
        mode: u8,
    ) -> Self {
        let payload = payload_bits(lit, dist, &ll, &dl);
        ll.truncate((1 + ll.iter().rposition(|&n| n != 0).unwrap()).max(257));
        dl.truncate(1 + dl.iter().rposition(|&n| n != 0).unwrap());
        let header = header(&ll, &dl, mode);
        let bits = 3 + header.bits + payload;
        Self {
            lit: ll,
            dist: dl,
            header,
            bits,
        }
    }
}

/// Exact dynamic block size including BFINAL/BTYPE. The caller counts EOB.
pub fn dynamic_bits_from_freqs(
    lit: &[u32; 286],
    dist: &[u32; 30],
    header_mode: u8,
    max_bits: u8,
) -> usize {
    Dynamic::new(lit, dist, header_mode, max_bits).bits
}

pub fn dynamic_bits(tokens: &[Token], header_mode: u8, max_bits: u8) -> usize {
    let (lit, dist) = frequencies(tokens);
    dynamic_bits_from_freqs(&lit, &dist, header_mode, max_bits)
}

pub(super) struct Sequence {
    pos: u32,
    len_and_slot: u16,
    distance: u16,
}

impl Sequence {
    pub fn new(pos: usize, len: u16, distance: u16, slot: usize) -> Self {
        // Even merged blocks fit u32. Match lengths need only nine bits.
        Self {
            pos: pos as u32,
            len_and_slot: len | ((slot as u16) << 9),
            distance,
        }
    }
}

fn write_sequences(
    out: &mut Writer,
    sequences: &[Sequence],
    raw: &[u8],
    block_bits: usize,
    lit: &[u8],
    dist: &[u8],
) {
    let lc = canonical(lit);
    let dc = canonical(dist);
    let mut lengths = [(0u32, 0u8); 259];
    for len in 3..=258u16 {
        let l = length_slot(len);
        if 257 + l >= lit.len() {
            break;
        }
        let bits = lit[257 + l];
        let code = u32::from(lc[257 + l]) | (u32::from(len - LENGTH_BASE[l]) << bits);
        lengths[len as usize] = (code, bits + LENGTH_EXTRA[l]);
    }
    // Keep fewer than eight pending bits. Even a 48-bit match then fits
    // in one word. The next store overwrites the unused high bytes.
    out.align_prefix();
    let mut distances = [(0u16, 0u16, 0u8, 0u8); 32];
    for d in 0..dist.len().min(30) {
        distances[d] = (
            dc[d],
            DISTANCE_BASE[d],
            dist[d],
            dist[d] + DISTANCE_EXTRA[d],
        );
    }
    let match_code = |len: u16, distance: u16, d: usize| {
        let (code, bits) = lengths[len as usize];
        let (prefix, base, shift, size) = distances[d];
        let suffix = u64::from(prefix) | (u64::from(distance - base) << shift);
        (u64::from(code) | (suffix << bits), bits + size)
    };
    let literals: [(u16, u8); 256] = std::array::from_fn(|i| (lc[i], lit[i]));
    let literal = |byte: u8| {
        let (code, bits) = literals[byte as usize];
        (u64::from(code), bits)
    };
    let mut used = out.bytes.len();
    out.bytes.resize(used + block_bits.div_ceil(8) + 8, 0);
    let mut at = 0;
    for seq in sequences {
        let end = seq.pos as usize;
        let len = seq.len_and_slot & 511;
        while at < end {
            let (mut code, mut bits) = literal(raw[at]);
            at += 1;
            for _ in 0..2 {
                if at == end {
                    break;
                }
                let (next, n) = literal(raw[at]);
                code |= next << bits;
                bits += n;
                at += 1;
            }
            out.append(&mut used, (code, bits));
        }
        out.append(
            &mut used,
            match_code(len, seq.distance, (seq.len_and_slot >> 9) as usize),
        );
        at = end + len as usize;
    }
    for &byte in &raw[at..] {
        out.append(&mut used, literal(byte));
    }
    out.bytes.truncate(used);
    out.put(lc[256], lit[256]);
}

#[derive(Default)]
pub(super) struct Stream {
    out: Writer,
    scratch: Vec<Sequence>,
    started: bool,
}

impl Stream {
    fn stored(
        out: &mut Writer,
        sink: &mut impl std::io::Write,
        bytes: &[u8],
        last: bool,
    ) -> std::io::Result<()> {
        let len = bytes.len() as u16;
        out.put(u16::from(last), 3);
        out.align();
        out.put(len, 16);
        out.put(!len, 16);
        sink.write_all(&out.bytes)?;
        out.bytes.clear();
        sink.write_all(bytes)
    }

    pub fn block(
        &mut self,
        sink: &mut impl std::io::Write,
        block: &Block,
        raw: &[u8],
        last: bool,
        header: u8,
        max_bits: u8,
    ) -> std::io::Result<()> {
        let mut sequences = std::mem::take(&mut self.scratch);
        sequences.clear();
        let mut pos = 0;
        let mut histograms = [([0; 286], [0; 30]); 4];
        for (i, &token) in block.tokens.iter().enumerate() {
            let (lit, dist) = &mut histograms[i & 3];
            match token {
                Token::Literal(byte) => {
                    lit[byte as usize] += 1;
                    pos += 1;
                }
                Token::Match { len, distance } => {
                    let slot = distance_slot(distance);
                    lit[257 + length_slot(len)] += 1;
                    dist[slot] += 1;
                    sequences.push(Sequence::new(pos, len, distance, slot));
                    pos += len as usize;
                }
            }
        }
        debug_assert_eq!(pos, raw.len());
        let counts = sum_histograms(&histograms);
        let result = self.sequences(sink, &sequences, counts, raw, last, header, max_bits);
        self.scratch = sequences;
        result
    }

    pub fn sequences(
        &mut self,
        sink: &mut impl std::io::Write,
        sequences: &[Sequence],
        counts: super::scanline::Histogram,
        raw: &[u8],
        last: bool,
        header: u8,
        max_bits: u8,
    ) -> std::io::Result<()> {
        if !self.started {
            self.out.bytes.extend_from_slice(&[0x78, 0xda]);
            self.started = true;
        }
        let (fl, fd) = fixed_lengths();
        let (lit, dist) = counts;
        let mut dynamic = Dynamic::new(&lit, &dist, header, max_bits);
        if header >= 3 {
            dynamic.tune(&lit, &dist, header);
        }
        let fixed = 3 + payload_bits(&lit, &dist, &fl, &fd);
        let len = raw.len();
        let stored_bits = 3
            + (8 - (self.out.count as usize + 3) % 8) % 8
            + 32
            + 40 * len.saturating_sub(1).div_euclid(65535)
            + 8 * len;
        let stored = stored_bits <= fixed.min(dynamic.bits);
        let out = &mut self.out;
        if stored {
            for (i, chunk) in raw.chunks(65535).enumerate() {
                Self::stored(out, sink, chunk, last && i + 1 == len.div_ceil(65535))?;
            }
        } else if fixed <= dynamic.bits {
            out.put(2 | u16::from(last), 3);
            write_sequences(out, sequences, raw, fixed, &fl, &fd);
        } else {
            out.put(4 | u16::from(last), 3);
            dynamic
                .header
                .write(out, dynamic.lit.len(), dynamic.dist.len());
            write_sequences(
                out,
                sequences,
                raw,
                dynamic.bits,
                &dynamic.lit,
                &dynamic.dist,
            );
        }
        if last {
            out.align();
        }
        sink.write_all(&out.bytes)?;
        out.bytes.clear();
        Ok(())
    }
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use miniz_oxide::{deflate::compress_to_vec_zlib, inflate::decompress_to_vec_zlib};

    struct Reader<'a> {
        bytes: &'a [u8],
        bit: usize,
    }

    impl Reader<'_> {
        fn peek(&self, n: u8) -> u16 {
            let at = self.bit / 8;
            let mut word = 0u32;
            for (i, &byte) in self.bytes[at..].iter().take(3).enumerate() {
                word |= u32::from(byte) << (8 * i);
            }
            ((word >> (self.bit % 8)) & ((1 << n) - 1)) as u16
        }

        fn read(&mut self, n: u8) -> Result<u16, &'static str> {
            if self.bit + n as usize > self.bytes.len() * 8 {
                return Err("truncated deflate stream");
            }
            let value = self.peek(n);
            self.bit += n as usize;
            Ok(value)
        }
    }

    struct DecodeTable {
        width: u8,
        entries: Vec<(u16, u8)>,
    }

    impl DecodeTable {
        fn new(lens: &[u8], precode: bool) -> Result<Self, &'static str> {
            let width = *lens.iter().max().unwrap();
            let size = 1usize << width;
            let used: usize = lens.iter().filter(|&&n| n != 0).map(|&n| size >> n).sum();
            if used > size || (used < size && (precode || width > 1)) {
                return Err("invalid Huffman tree");
            }
            let mut entries = vec![(0, 0); size];
            for (sym, (&len, code)) in lens.iter().zip(canonical(lens)).enumerate() {
                if len != 0 {
                    for i in (code as usize..size).step_by(1 << len) {
                        entries[i] = (sym as u16, len);
                    }
                }
            }
            Ok(Self { width, entries })
        }

        fn symbol(&self, input: &mut Reader<'_>) -> Result<u16, &'static str> {
            let (sym, n) = self.entries[input.peek(self.width) as usize];
            if n == 0 || input.bit + n as usize > input.bytes.len() * 8 {
                return Err("invalid or truncated Huffman symbol");
            }
            input.bit += n as usize;
            Ok(sym)
        }
    }

    fn read_trees(input: &mut Reader<'_>) -> Result<(DecodeTable, DecodeTable), &'static str> {
        let nl = 257 + input.read(5)? as usize;
        let nd = 1 + input.read(5)? as usize;
        let nc = 4 + input.read(4)? as usize;
        if nl > 286 || nd > 30 {
            return Err("reserved deflate alphabet");
        }
        let mut alphabet = [0; 19];
        for &i in &ORDER[..nc] {
            alphabet[i] = input.read(3)? as u8;
        }
        let precode = DecodeTable::new(&alphabet, true)?;
        let mut lens = Vec::with_capacity(nl + nd);
        while lens.len() < nl + nd {
            let (value, repeat) = match precode.symbol(input)? {
                16 => (
                    *lens.last().ok_or("missing previous length")?,
                    3 + input.read(2)?,
                ),
                17 => (0, 3 + input.read(3)?),
                18 => (0, 11 + input.read(7)?),
                n => (n as u8, 1),
            };
            if lens.len() + repeat as usize > nl + nd {
                return Err("Huffman length run overflow");
            }
            lens.resize(lens.len() + repeat as usize, value);
        }
        if lens[256] == 0 {
            return Err("missing end-of-block code");
        }
        Ok((
            DecodeTable::new(&lens[..nl], false)?,
            DecodeTable::new(&lens[nl..], false)?,
        ))
    }

    pub(crate) fn decode_zlib(data: &[u8]) -> Result<Vec<Block>, &'static str> {
        if data.len() < 6
            || data[0] & 15 != 8
            || data[0] >> 4 > 7
            || data[1] & 32 != 0
            || u16::from_be_bytes([data[0], data[1]]) % 31 != 0
        {
            return Err("invalid or unsupported zlib header");
        }
        let window = 256usize << (data[0] >> 4);
        let mut input = Reader {
            bytes: &data[2..data.len() - 4],
            bit: 0,
        };
        let mut blocks = Vec::new();
        let mut raw = Vec::new();
        loop {
            let last = input.read(1)? != 0;
            let kind = input.read(2)?;
            let start = raw.len();
            let mut tokens = Vec::new();
            if kind == 0 {
                input.bit = input.bit.next_multiple_of(8);
                let len = input.read(16)?;
                if input.read(16)? != !len {
                    return Err("invalid stored length");
                }
                let at = input.bit / 8;
                let bytes = input
                    .bytes
                    .get(at..at + len as usize)
                    .ok_or("truncated stored block")?;
                raw.extend_from_slice(bytes);
                tokens.extend(bytes.iter().copied().map(Token::Literal));
                input.bit += bytes.len() * 8;
            } else {
                let (lit, dist) = match kind {
                    1 => {
                        let (l, d) = fixed_lengths();
                        (DecodeTable::new(&l, false)?, DecodeTable::new(&d, false)?)
                    }
                    2 => read_trees(&mut input)?,
                    _ => return Err("reserved deflate block"),
                };
                loop {
                    match lit.symbol(&mut input)? {
                        n @ 0..=255 => {
                            raw.push(n as u8);
                            tokens.push(Token::Literal(n as u8));
                        }
                        256 => break,
                        n @ 257..=285 => {
                            let slot = (n - 257) as usize;
                            let len = LENGTH_BASE[slot] + input.read(LENGTH_EXTRA[slot])?;
                            let d = dist.symbol(&mut input)? as usize;
                            if d >= 30 {
                                return Err("reserved distance");
                            }
                            let distance = DISTANCE_BASE[d] + input.read(DISTANCE_EXTRA[d])?;
                            if distance as usize > raw.len().min(window) {
                                return Err("invalid back-reference");
                            }
                            for _ in 0..len {
                                raw.push(raw[raw.len() - distance as usize]);
                            }
                            tokens.push(Token::Match { len, distance });
                        }
                        _ => return Err("reserved length"),
                    }
                }
            }
            blocks.push(Block {
                tokens,
                raw_len: raw.len() - start,
            });
            if last {
                break;
            }
        }
        if input.bit.div_ceil(8) != input.bytes.len() {
            return Err("trailing deflate data");
        }
        if crate::checksum::adler32(&raw).to_be_bytes() != data[data.len() - 4..] {
            return Err("zlib checksum mismatch");
        }
        Ok(blocks)
    }

    fn encode_zlib(raw: &[u8], blocks: &[Block], header: u8, max_bits: u8) -> Vec<u8> {
        let mut stream = Stream::default();
        let mut result = Vec::new();
        let mut at = 0;
        for (i, block) in blocks.iter().enumerate() {
            let end = at + block.raw_len;
            stream
                .block(
                    &mut result,
                    block,
                    &raw[at..end],
                    i + 1 == blocks.len(),
                    header,
                    max_bits,
                )
                .unwrap();
            at = end;
        }
        assert_eq!(at, raw.len());
        result.extend_from_slice(&crate::checksum::adler32(raw).to_be_bytes());
        result
    }

    #[test]
    fn every_length_and_distance_has_the_expected_slot() {
        for n in 3..=258 {
            let i = LENGTH_BASE.partition_point(|&x| x <= n) - 1;
            assert_eq!(length_slot(n), i);
            assert!(n - LENGTH_BASE[i] < 1 << LENGTH_EXTRA[i]);
        }
        for d in 1..=32768 {
            let i = DISTANCE_BASE.partition_point(|&x| x <= d) - 1;
            assert_eq!(distance_slot(d), i);
            assert!(d - DISTANCE_BASE[i] < 1 << DISTANCE_EXTRA[i]);
        }
    }

    #[test]
    fn limited_tree_keeps_all_symbols_and_minimizes_weighted_length() {
        // The length cap requires two two-bit and four three-bit codes.
        let lens = code_lengths(&[1, 2, 4, 8, 16, 32, 0], 3);
        assert_eq!(lens, [3, 3, 3, 3, 2, 2, 0]);
    }

    #[test]
    fn reencodes_external_streams_and_rejects_bad_framing() {
        let raw: Vec<_> = (0..80000).map(|i| ((i / 41 + i % 7) % 29) as u8).collect();
        for level in [0, 1, 9] {
            let mut stream = compress_to_vec_zlib(&raw, level);
            let blocks = decode_zlib(&stream).unwrap();
            assert_eq!(blocks.iter().map(|b| b.raw_len).sum::<usize>(), raw.len());
            let output = encode_zlib(&raw, &blocks, 2, 10);
            assert_eq!(decompress_to_vec_zlib(&output).unwrap(), raw);
            stream.pop();
            assert!(decode_zlib(&stream).is_err());
        }
        let mut empty = compress_to_vec_zlib(&[], 6);
        assert_eq!(decode_zlib(&empty).unwrap()[0].raw_len, 0);
        *empty.last_mut().unwrap() ^= 1;
        assert_eq!(decode_zlib(&empty), Err("zlib checksum mismatch"));
        assert!(decode_zlib(&[0x78, 0x01, 7, 0, 0, 0, 1]).is_err());
    }

    #[test]
    fn stored_chunks_and_cross_block_overlapping_matches_round_trip() {
        let mut raw: Vec<_> = (0..70000).map(|n| n as u8).collect();
        let mut blocks = vec![Block {
            tokens: raw.iter().copied().map(Token::Literal).collect(),
            raw_len: raw.len(),
        }];
        let tokens = vec![
            Token::Match {
                len: 257,
                distance: 32768,
            },
            Token::Match {
                len: 258,
                distance: 1,
            },
        ];
        for &token in &tokens {
            if let Token::Match { len, distance } = token {
                for _ in 0..len {
                    raw.push(raw[raw.len() - distance as usize]);
                }
            }
        }
        blocks.push(Block {
            tokens,
            raw_len: 515,
        });
        let stream = encode_zlib(&raw, &blocks, 2, 15);
        assert_eq!(stream[2] & 6, 0);
        assert_eq!(decompress_to_vec_zlib(&stream).unwrap(), raw);
        let decoded = decode_zlib(&stream).unwrap();
        assert_eq!(decoded.len(), 3);
        assert_eq!(decoded[2], blocks[1]);

        // A fixed block before the stored data leaves a partial byte to align.
        raw.insert(0, 42);
        blocks.insert(
            0,
            Block {
                tokens: vec![Token::Literal(42)],
                raw_len: 1,
            },
        );
        let stream = encode_zlib(&raw, &blocks, 2, 15);
        assert_eq!(stream[2] & 6, 2);
        assert_eq!(decompress_to_vec_zlib(&stream).unwrap(), raw);
    }

    #[test]
    fn literal_runs_match_scalar_output_at_every_bit_offset() {
        let mut lit = [0u8; 257];
        for (i, bits) in lit[..=15].iter_mut().enumerate() {
            *bits = i as u8;
        }
        lit[256] = 15;
        let codes = canonical(&lit);
        let raw = [
            15, 15, 15, 15, 14, 13, 12, 11, 1, 1, 1, 1, 1, 1, 1, 1, 15, 1, 15, 1, 15, 1, 15,
        ];
        for offset in 0..8 {
            for n in 0..=raw.len() {
                let mut expected = Writer::default();
                let mut actual = Writer::default();
                expected.put((1 << offset) - 1, offset);
                actual.put((1 << offset) - 1, offset);
                for &byte in &raw[..n] {
                    expected.put(codes[byte as usize], lit[byte as usize]);
                }
                expected.put(codes[256], lit[256]);
                expected.align();
                write_sequences(
                    &mut actual,
                    &[],
                    &raw[..n],
                    expected.bytes.len() * 8,
                    &lit,
                    &[1, 1],
                );
                actual.align();
                assert_eq!(actual.bytes, expected.bytes, "offset={offset}, n={n}");
            }
        }
    }

    #[test]
    fn dynamic_cost_matches_written_bits_and_header_search_never_grows() {
        let mut raw = Vec::new();
        for i in 0..18 {
            raw.extend(std::iter::repeat_n(i as u8, 1 << i));
        }
        let tokens: Vec<_> = raw.iter().copied().map(Token::Literal).collect();
        let (lit, dist) = frequencies(&tokens);
        for limit in [0, 1, 2, 3, 10, 14, 15] {
            let mut best = usize::MAX;
            for mode in 0..=2 {
                let bits = dynamic_bits(&tokens, mode, limit);
                assert!(bits <= best);
                best = bits;
                let tree = Dynamic::new(&lit, &dist, mode, limit);
                let mut out = Writer::default();
                out.put(5, 3);
                tree.header.write(&mut out, tree.lit.len(), tree.dist.len());
                let block = Block {
                    tokens: tokens.clone(),
                    raw_len: raw.len(),
                };
                write_sequences(&mut out, &[], &raw, bits, &tree.lit, &tree.dist);
                assert_eq!(out.bytes.len() * 8 + out.count as usize, bits);
                let stream = encode_zlib(&raw, std::slice::from_ref(&block), mode, limit);
                assert_eq!(stream.len(), bits.div_ceil(8) + 6);
                assert_eq!(decompress_to_vec_zlib(&stream).unwrap(), raw);
                if mode == 2 && limit == 15 {
                    for search in 3..=5 {
                        let tuned = encode_zlib(&raw, std::slice::from_ref(&block), search, limit);
                        assert!(tuned.len() <= stream.len());
                        assert_eq!(decompress_to_vec_zlib(&tuned).unwrap(), raw);
                    }
                }
                assert_eq!(decode_zlib(&stream).unwrap(), [block]);
            }
        }
    }
}
