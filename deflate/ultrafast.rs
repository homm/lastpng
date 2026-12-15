//! Low-latency DEFLATE for filtered scanlines, with distance-one byte runs.
use super::{Adler32, bitstream};
use std::collections::VecDeque;
use std::io::{self, Write};
use std::mem::MaybeUninit;

// Sampled histograms with nonzero priors, inspired by fpnge L4.
// https://github.com/veluca93/fpnge/blob/d7c0810f2d7029c58a054740c46ca131a6281410/fpnge.cc#L599
struct Tree {
    #[cfg(target_arch = "x86_64")]
    short_codes: [[u8; 16]; 4],
    #[cfg(not(target_arch = "x86_64"))]
    short_literals: bool,
    #[cfg(target_arch = "x86_64")]
    pairs: Vec<u64>,
    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_endian = "little"
    ))]
    lut: [[u8; 32]; 2],
    runs: [u32; 259],
    zero_runs: [u32; 259],
    lengths: Vec<u8>,
    codes: Vec<u16>,
    // The upper word holds the length. Adding up to four 14-bit codes
    // cannot carry into it, so one sum gives the combined length.
    literals: [u64; 256],
}

#[cfg(target_arch = "x86_64")]
fn fast_available() -> bool {
    matches!(super::x86::backend(), super::x86::Backend::Avx2)
        && is_x86_feature_detected!("bmi2")
        && is_x86_feature_detected!("popcnt")
}

impl Tree {
    fn new(mut sample: &[u8]) -> Self {
        let mut counts = [1u32; 286];
        counts[..16].copy_from_slice(&[113, 54, 28, 18, 12, 9, 7, 6, 5, 4, 3, 3, 2, 2, 2, 2]);
        counts[240..256].copy_from_slice(&[2, 2, 2, 2, 2, 3, 3, 4, 5, 6, 7, 9, 12, 18, 29, 54]);
        while let Some(word) = sample.first_chunk::<8>() {
            if *word == [0; 8] {
                let n = Bits::zero_run(sample);
                counts[0] += 1;
                counts[285] += ((n - 1) / 258) as u32;
                let tail = (n - 1) % 258;
                if tail <= 4 {
                    counts[0] += tail as u32;
                } else {
                    counts[257 + bitstream::length_slot(tail as u16)] += 1;
                }
                sample = &sample[n..];
            } else {
                for &x in word {
                    counts[x as usize] += 1;
                }
                sample = &sample[8..];
            }
        }
        for &x in sample {
            counts[x as usize] += 1;
        }
        let lengths = bitstream::code_lengths(&counts, 14);
        let codes = bitstream::canonical(&lengths);
        // Precompute length codes including extra bits as in fpnge FullHuffmanTable.
        // https://github.com/veluca93/fpnge/blob/d7c0810f2d7029c58a054740c46ca131a6281410/fpnge.cc#L1017
        let runs = std::array::from_fn(|i| {
            let len = i.max(3) as u16;
            let slot = bitstream::length_slot(len);
            let bits = lengths[257 + slot];
            let extra = len - bitstream::LENGTH_BASE[slot];
            (u32::from(bits + bitstream::LENGTH_EXTRA[slot] + 1) << 24)
                | u32::from(codes[257 + slot])
                | (u32::from(extra) << bits)
        });
        let literals = std::array::from_fn(|i| (u64::from(lengths[i]) << 32) | u64::from(codes[i]));
        Self {
            // Index positive residuals by x and negative ones by !x.
            // A zero mask sends the whole group to the full-width encoder.
            #[cfg(target_arch = "x86_64")]
            short_codes: std::array::from_fn(|table| {
                std::array::from_fn(|i| {
                    let x = if table % 2 == 0 { i } else { 255 - i };
                    if lengths[x] > 8 {
                        0
                    } else if table < 2 {
                        ((1u16 << lengths[x]) - 1) as u8
                    } else {
                        codes[x] as u8
                    }
                })
            }),
            #[cfg(not(target_arch = "x86_64"))]
            short_literals: false,
            #[cfg(target_arch = "x86_64")]
            pairs: Vec::new(),
            #[cfg(all(
                target_arch = "aarch64",
                target_feature = "neon",
                target_endian = "little"
            ))]
            lut: std::array::from_fn(|k| {
                std::array::from_fn(|i| {
                    let x = (i + 240) % 256;
                    if k == 0 {
                        if lengths[x] <= 7 { lengths[x] } else { 0 }
                    } else {
                        codes[x] as u8
                    }
                })
            }),
            runs,
            zero_runs: {
                let mut entries = runs;
                let bits = u32::from(lengths[0]);
                let mut value = 0;
                for n in 1..20 {
                    value = (value << bits) | u32::from(codes[0]);
                    let cost = bits * n as u32;
                    if cost < entries[n] >> 24 {
                        entries[n] = (cost << 24) | value;
                    }
                }
                entries
            },
            lengths,
            codes,
            literals,
        }
    }

    // In 16-bit residuals the high byte is often -4..=3. Store both
    // byte orders because runs and row tags can change alignment.
    #[cfg(all(target_arch = "x86_64", any(feature = "internals", test)))]
    fn prepare_pairs(&mut self) {
        self.pairs = (0usize..4096)
            .map(|i| {
                let high = (i >> 8) & 7;
                let high = if high < 4 { high } else { high + 248 };
                let low = i & 255;
                let (a, b) = if i < 2048 { (low, high) } else { (high, low) };
                let a = self.literals[a];
                let b = self.literals[b];
                let codes = u64::from(a as u32) | (u64::from(b as u32) << (a >> 32));
                ((a + b) & !0xffff_ffff) | codes
            })
            .collect();
    }

    #[inline(always)]
    fn four(&self, bytes: &[u8; 4]) -> (u64, u32) {
        let [a, b, c, d] = bytes.map(|x| self.literals[x as usize]);
        let lo = a as u32 | ((b as u32) << (a >> 32));
        let hi = c as u32 | ((d as u32) << (c >> 32));
        let n = (a + b) >> 32;
        (
            u64::from(lo) | (u64::from(hi) << n),
            ((a + b + c + d) >> 32) as u32,
        )
    }
}

#[cfg(feature = "internals")]
pub fn adaptive<W: Write>(
    out: W,
    short_literals: bool,
    bands: impl Iterator<Item = (usize, Vec<u8>)>,
) -> super::Compressor<W> {
    let mut enc = Encoder::new(out);
    enc.trees = bands
        .map(|(end, bytes)| {
            let mut tree = Tree::new(&bytes);
            #[cfg(not(target_arch = "x86_64"))]
            {
                tree.short_literals = short_literals;
            }
            #[cfg(target_arch = "x86_64")]
            if !short_literals && bytes.len() >= 4096 && fast_available() {
                tree.prepare_pairs();
            }
            (end, tree)
        })
        .collect();
    super::Compressor(super::Engine::Ultrafast(enc))
}

struct Bits<'a> {
    tree: &'a Tree,
    dst: &'a mut [MaybeUninit<u8>],
    position: usize,
    pending: u64,
}

impl Bits<'_> {
    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2,bmi2,popcnt")]
    unsafe fn encode_avx2(&mut self, input: &[u8]) {
        // SAFETY: This function requires AVX2, BMI2 and POPCNT.
        unsafe { self.encode::<true>(input) };
    }

    // Keep the hot loop independent of the output writer so the literal
    // and run paths can be compiled together inside this crate.
    #[cfg_attr(target_arch = "x86_64", inline(always))]
    #[cfg_attr(not(target_arch = "x86_64"), inline(never))]
    // SAFETY: FAST on x86_64 requires AVX2, BMI2 and POPCNT.
    unsafe fn encode<const FAST: bool>(&mut self, mut input: &[u8]) {
        let tree = self.tree;
        #[cfg(all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        ))]
        use std::arch::aarch64::*;
        // Short residual lookup inspired by fpnge:
        // https://github.com/veluca93/fpnge/blob/d7c0810f2d7029c58a054740c46ca131a6281410/fpnge.cc#L2945
        // SAFETY: Both tables contain exactly 32 bytes.
        #[cfg(all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        ))]
        let [sizes, low] = tree
            .lut
            .each_ref()
            .map(|a| unsafe { vld1q_u8_x2(a.as_ptr()) });
        while let Some(bytes) = input.first_chunk::<8>() {
            let byte = bytes[0];
            if *bytes == [byte; 8] {
                let n = if byte == 0 {
                    #[cfg(target_arch = "x86_64")]
                    if FAST {
                        // SAFETY: Only encode_avx2 instantiates FAST on x86.
                        unsafe { Self::zero_run_avx2(input) }
                    } else {
                        Self::zero_run(input)
                    }
                    #[cfg(not(target_arch = "x86_64"))]
                    Self::zero_run(input)
                } else {
                    8 + input[8..].iter().take_while(|&&x| x == byte).count()
                };
                let len = (n - 1).min(258);
                let first = if byte == 0 {
                    tree.zero_runs[len]
                } else {
                    tree.runs[len]
                };
                let literal = tree.literals[byte as usize];
                let bits = (literal >> 32) as u32;
                if byte != 0 && len as u32 * bits < first >> 24 {
                    for _ in 0..n {
                        self.put(u64::from(literal as u32), bits);
                    }
                    input = &input[n..];
                    continue;
                }
                self.put(
                    u64::from(literal as u32) | (u64::from(first & 0xffffff) << bits),
                    bits + (first >> 24),
                );
                let mut left = n - 1 - len;
                let full = tree.runs[258];
                let value = u64::from(full & 0xffffff);
                let size = full >> 24;
                while left >= 516 {
                    self.put(value | (value << size), size * 2);
                    left -= 516;
                }
                if left >= 258 {
                    self.put(value, size);
                    left -= 258;
                }
                if left > 4 {
                    let entry = tree.runs[left];
                    self.put(u64::from(entry & 0xffffff), entry >> 24);
                    left = 0;
                }
                for _ in 0..left {
                    self.symbol(byte as usize);
                }
                input = &input[n..];
            } else {
                #[cfg(all(
                    target_arch = "aarch64",
                    target_feature = "neon",
                    target_endian = "little"
                ))]
                if FAST && input.len() >= 16 && input[8..16] != [input[8]; 8] {
                    // SAFETY: Both eight-byte groups are present. TBL returns zero
                    // outside [-16, 15], and long codes have zero length in the table.
                    // USHL uses the low byte of each lane for the shift count.
                    unsafe {
                        let idx = vaddq_u8(vld1q_u8(input.as_ptr()), vdupq_n_u8(16));
                        let lens = vqtbl2q_u8(sizes, idx);
                        if vminvq_u8(lens) != 0 {
                            let x = vreinterpretq_u16_u8(vqtbl2q_u8(low, idx));
                            let pairs = vorrq_u16(
                                vandq_u16(x, vdupq_n_u16(255)),
                                vshlq_u16(vshrq_n_u16::<8>(x), vreinterpretq_s16_u8(lens)),
                            );
                            let lengths = vpaddlq_u8(lens);
                            let y = vreinterpretq_u32_u16(pairs);
                            let quads = vorrq_u32(
                                vandq_u32(y, vdupq_n_u32(65535)),
                                vshlq_u32(vshrq_n_u32::<16>(y), vreinterpretq_s32_u16(lengths)),
                            );
                            let sizes4 = vpaddlq_u16(lengths);
                            let z = vreinterpretq_u64_u32(quads);
                            let oct = vorrq_u64(
                                vandq_u64(z, vdupq_n_u64(0xffffffff)),
                                vshlq_u64(vshrq_n_u64::<32>(z), vreinterpretq_s64_u32(sizes4)),
                            );
                            let num = vpaddlq_u32(sizes4);
                            self.write_pair(
                                vgetq_lane_u64::<0>(oct),
                                vgetq_lane_u64::<0>(num) as u32,
                                vgetq_lane_u64::<1>(oct),
                                vgetq_lane_u64::<1>(num) as u32,
                            );
                            input = &input[16..];
                            continue;
                        }
                    }
                    for g in input[..16].as_chunks::<8>().0 {
                        let (a, n) = tree.four(g.first_chunk().unwrap());
                        let (b, m) = tree.four(g.last_chunk().unwrap());
                        self.write_pair(a, n, b, m);
                    }
                    input = &input[16..];
                    continue;
                }
                #[cfg(target_arch = "x86_64")]
                if FAST && input.len() >= 16 && input[8..16] != [input[8]; 8] {
                    use std::arch::x86_64::*;
                    // Short residual lookup inspired by fpnge.
                    // https://github.com/veluca93/fpnge/blob/d7c0810f2d7029c58a054740c46ca131a6281410/fpnge.cc#L2945
                    // SAFETY: encode_avx2 checks the CPU features. Both the
                    // input and each lookup table contain at least 16 bytes.
                    unsafe {
                        let x = _mm_loadu_si128(input.as_ptr().cast());
                        // Saturating addition sets the PSHUFB zero flag for indices >= 16.
                        let pos = _mm_adds_epu8(x, _mm_set1_epi8(112));
                        let neg =
                            _mm_adds_epu8(_mm_xor_si128(x, _mm_set1_epi8(-1)), _mm_set1_epi8(112));
                        let [mp, mn, cp, cn] = tree
                            .short_codes
                            .each_ref()
                            .map(|t| _mm_loadu_si128(t.as_ptr().cast()));
                        let masks =
                            _mm_or_si128(_mm_shuffle_epi8(mp, pos), _mm_shuffle_epi8(mn, neg));
                        if _mm_movemask_epi8(_mm_cmpeq_epi8(masks, _mm_setzero_si128())) == 0 {
                            let codes =
                                _mm_or_si128(_mm_shuffle_epi8(cp, pos), _mm_shuffle_epi8(cn, neg));
                            // PEXT concatenates eight codes into each word.
                            let [a, b]: [u64; 2] = std::mem::transmute(codes);
                            let [m, n]: [u64; 2] = std::mem::transmute(masks);
                            // Leave room for up to seven pending bits in the first word.
                            if m.count_ones() <= 56 {
                                self.write_pair(
                                    _pext_u64(a, m),
                                    m.count_ones(),
                                    _pext_u64(b, n),
                                    n.count_ones(),
                                );
                                input = &input[16..];
                                continue;
                            }
                        }
                    }
                    if let Some(table) = tree.pairs.first_chunk::<4096>() {
                        // SAFETY: The 16 input bytes are present and AVX2 is enabled.
                        // Wrapping by four then adding 120 with saturation flags bytes outside -4..=3.
                        let bad = unsafe {
                            let x = _mm_loadu_si128(input.as_ptr().cast());
                            _mm_movemask_epi8(_mm_adds_epu8(
                                _mm_add_epi8(x, _mm_set1_epi8(4)),
                                _mm_set1_epi8(120),
                            ))
                        };
                        if bad & 0xaaaa == 0 || bad & 0x5555 == 0 {
                            for g in input[..16].as_chunks::<8>().0 {
                                let get = |i: usize| {
                                    let v = u16::from_le_bytes([g[i], g[i + 1]]);
                                    let idx = if bad & 0xaaaa == 0 {
                                        v & 2047
                                    } else {
                                        2048 | (v.swap_bytes() & 2047)
                                    };
                                    table[idx as usize]
                                };
                                let pair = |i| {
                                    let a = get(i);
                                    let b = get(i + 2);
                                    (
                                        u64::from(a as u32) | (u64::from(b as u32) << (a >> 32)),
                                        ((a + b) >> 32) as u32,
                                    )
                                };
                                let (a, n) = pair(0);
                                let (b, m) = pair(4);
                                self.write_pair(a, n, b, m);
                            }
                            input = &input[16..];
                            continue;
                        }
                    }
                    for group in input[..16].as_chunks::<8>().0 {
                        let (a, n) = tree.four(group.first_chunk().unwrap());
                        let (b, m) = tree.four(group.last_chunk().unwrap());
                        self.write_pair(a, n, b, m);
                    }
                    input = &input[16..];
                    continue;
                }
                let (a, n) = tree.four(bytes.first_chunk().unwrap());
                let (b, m) = tree.four(bytes.last_chunk().unwrap());
                self.write_pair(a, n, b, m);
                input = &input[8..];
            }
        }
        for &x in input {
            self.symbol(x as usize);
        }
    }

    #[inline(always)]
    fn write_pair(&mut self, a: u64, n: u32, b: u64, m: u32) {
        let used = self.position / 8;
        let shift = self.position % 8;
        // The first group uses at most 56 bits, the second at most 64.
        let split = shift + n as usize;
        let end = split + m as usize;
        let lo = (a << shift) | (b << split);
        let hi = b >> (64 - split);
        let dst = &mut self.dst[used..used + 16];
        dst[..8].copy_from_slice(&(self.pending | lo).to_le_bytes().map(MaybeUninit::new));
        dst[8..].copy_from_slice(&hi.to_le_bytes().map(MaybeUninit::new));
        self.position += (n + m) as usize;
        // At least eight literals fill one byte. Only the final partial byte carries over.
        self.pending = (if end >= 64 { hi } else { lo }) >> (end & 56);
    }

    #[cfg(target_arch = "x86_64")]
    #[inline(always)]
    unsafe fn zero_run_avx2(input: &[u8]) -> usize {
        use std::arch::x86_64::*;
        let mut n = 8;
        while n + 32 <= input.len() {
            // SAFETY: The caller enables AVX2 and the entire load fits.
            let mask = unsafe {
                let x = _mm256_loadu_si256(input.as_ptr().add(n).cast());
                !(_mm256_movemask_epi8(_mm256_cmpeq_epi8(x, _mm256_setzero_si256())) as u32)
            };
            if mask != 0 {
                return n + mask.trailing_zeros() as usize;
            }
            n += 32;
        }
        // zero_run expects eight known zeros at the start.
        n - 8 + Self::zero_run(&input[n - 8..])
    }

    #[inline]
    fn zero_run(input: &[u8]) -> usize {
        let mut n = 8;
        const STEP: usize = if cfg!(target_arch = "aarch64") {
            64
        } else {
            32
        };
        while n + STEP <= input.len() && input[n..n + STEP] == [0; STEP] {
            n += STEP;
        }
        while n + 8 <= input.len() && input[n..n + 8] == [0; 8] {
            n += 8;
        }
        if let Some(word) = input[n..].first_chunk() {
            n += u64::from_le_bytes(*word).trailing_zeros() as usize / 8;
        } else {
            while n < input.len() && input[n] == 0 {
                n += 1;
            }
        }
        n
    }

    #[inline(always)]
    fn put(&mut self, value: u64, n: u32) {
        let used = self.position / 8;
        let shift = self.position % 8;
        let bits = self.pending | (value << shift);
        self.dst[used..used + 8].copy_from_slice(&bits.to_le_bytes().map(MaybeUninit::new));
        self.position += n as usize;
        // Once a whole byte was written, the remaining bits come entirely
        // from this code. Avoid a dependency on the previous pending value.
        self.pending = if n >= 8 {
            value >> (n as usize - self.position % 8)
        } else {
            bits >> ((shift + n as usize) & !7)
        };
    }

    fn align(&mut self) {
        let padding = self.position.next_multiple_of(8) - self.position;
        if padding != 0 {
            self.put(0, padding as u32);
        }
    }

    fn symbol(&mut self, symbol: usize) {
        self.put(
            self.tree.codes[symbol] as u64,
            self.tree.lengths[symbol] as u32,
        );
    }
}

// Also sets the sample size for raw streams without PNG row samples.
pub const BLOCK_BYTES: usize = 32 * 1024;

pub(super) struct Encoder<W> {
    trees: VecDeque<(usize, Tree)>,
    offset: usize,
    writer: W,
    input: Vec<u8>,
    out: Vec<u8>,
    pending: u64,
    count: u32,
    compressed: bool,
    checksum: Adler32,
    failed: bool,
}

impl<W: Write> Encoder<W> {
    pub(super) fn new(writer: W) -> Self {
        Self {
            trees: VecDeque::new(),
            offset: 0,
            writer,
            input: Vec::new(),
            out: vec![120, 1],
            pending: 0,
            count: 0,
            compressed: false,
            checksum: Adler32::new(),
            failed: false,
        }
    }

    fn append_bits(&mut self, capacity: usize, encode: impl FnOnce(&mut Bits<'_>)) {
        self.out.reserve(capacity);
        let start = self.out.len();
        let mut bits = Bits {
            tree: &self.trees[0].1,
            dst: self.out.spare_capacity_mut(),
            position: self.count as usize,
            pending: self.pending,
        };
        encode(&mut bits);
        self.pending = bits.pending;
        self.count = (bits.position % 8) as u32;
        let used = bits.position / 8;
        // Every put initializes the committed prefix, including overlapping stores.
        unsafe { self.out.set_len(start + used) };
    }

    fn chunk(&mut self, chunk: &[u8]) -> io::Result<()> {
        self.checksum.write_slice(chunk);
        if self
            .trees
            .front()
            .is_some_and(|(end, _)| self.offset >= *end)
        {
            if self.compressed {
                self.append_bits(16, |bits| bits.symbol(256));
                self.compressed = false;
            }
            self.trees.pop_front();
        }
        // Raw streams have no row samples. Use the first chunk of each
        // 2 MiB region, independent of the caller's write boundaries.
        if self.trees.is_empty() {
            self.offset = 0;
            self.trees.push_back((2 << 20, Tree::new(chunk)));
        }
        self.offset += chunk.len();
        let (before, pending, count) = (self.out.len(), self.pending, self.count);
        let lengths = &self.trees[0].1.lengths;
        let end_bits = usize::from(lengths[256]);
        if !self.compressed {
            bitstream::run_header(&mut self.out, &mut self.pending, &mut self.count, lengths);
        }
        // At most 14 bits per literal, plus room for the final wide store.
        self.append_bits((chunk.len() * 14).div_ceil(8) + 16, |bits| {
            #[cfg(target_arch = "x86_64")]
            {
                if fast_available() {
                    // SAFETY: All features required by encode_avx2 were checked.
                    unsafe { bits.encode_avx2(chunk) }
                } else {
                    // SAFETY: The portable path has no feature requirements.
                    unsafe { bits.encode::<false>(chunk) }
                }
            }
            #[cfg(not(target_arch = "x86_64"))]
            // SAFETY: Non-x86 SIMD is selected at compile time.
            unsafe {
                if bits.tree.short_literals {
                    bits.encode::<true>(chunk)
                } else {
                    bits.encode::<false>(chunk)
                }
            }
        });

        // Charge both alternatives for closing any compressed block they leave open.
        let compressed_bits = 8 * (self.out.len() - before) + self.count as usize + end_bits;
        let close_bits = if self.compressed { end_bits } else { 0 };
        let stored_bits =
            (count as usize + close_bits + 3).next_multiple_of(8) + 32 + 8 * chunk.len();
        let stored = stored_bits <= compressed_bits;
        if stored {
            self.out.truncate(before);
            self.pending = pending;
            self.count = count;
            let compressed = self.compressed;
            self.append_bits(16, |bits| {
                if compressed {
                    bits.symbol(256);
                }
                bits.put(0, 3);
                bits.align();
            });
            let len = chunk.len() as u16;
            self.out.extend_from_slice(&len.to_le_bytes());
            self.out.extend_from_slice(&(!len).to_le_bytes());
        }
        self.compressed = !stored;

        self.failed = true;
        self.writer.write_all(&self.out)?;
        if stored {
            self.writer.write_all(chunk)?;
        }
        self.failed = false;
        self.out.clear();
        Ok(())
    }

    pub(super) fn write(&mut self, mut bytes: &[u8]) -> io::Result<()> {
        if self.failed {
            return Err(io::Error::other("previous output write failed"));
        }
        while !bytes.is_empty() {
            if self.input.is_empty() && bytes.len() >= BLOCK_BYTES {
                self.chunk(&bytes[..BLOCK_BYTES])?;
                bytes = &bytes[BLOCK_BYTES..];
            } else {
                let take = bytes.len().min(BLOCK_BYTES - self.input.len());
                self.input.extend_from_slice(&bytes[..take]);
                bytes = &bytes[take..];
                if self.input.len() == BLOCK_BYTES {
                    let mut input = std::mem::take(&mut self.input);
                    self.chunk(&input)?;
                    input.clear();
                    self.input = input;
                }
            }
        }
        Ok(())
    }

    pub(super) fn finish(mut self) -> io::Result<W> {
        if self.failed {
            return Err(io::Error::other("previous output write failed"));
        }
        if !self.input.is_empty() {
            let input = std::mem::take(&mut self.input);
            self.chunk(&input)?;
        }
        if self.trees.is_empty() {
            // Empty input needs only a final fixed block.
            self.out.extend_from_slice(&[3, 0]);
        } else {
            let compressed = self.compressed;
            self.append_bits(16, |bits| {
                if compressed {
                    bits.symbol(256);
                }
                // A final fixed block with only the seven-bit end-of-block code.
                bits.put(0b011, 10);
                bits.align();
            });
        }
        self.out
            .extend_from_slice(&self.checksum.checksum().to_be_bytes());
        self.writer.write_all(&self.out)?;
        Ok(self.writer)
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Level, Options, compress};

    #[cfg(any(
        target_arch = "x86_64",
        all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_endian = "little"
        )
    ))]
    #[test]
    fn simd_matches_portable_stream_at_every_initial_bit_offset() {
        #[cfg(target_arch = "x86_64")]
        if !(is_x86_feature_detected!("avx2")
            && is_x86_feature_detected!("bmi2")
            && is_x86_feature_detected!("popcnt"))
        {
            return;
        }
        let short = [1, 0, 255, 2, 254, 3, 253, 4];
        let mut input = short.repeat(2);
        input.extend(short);
        input.extend([9; 16]);
        for n in [
            0, 1, 4, 7, 8, 9, 15, 16, 31, 32, 39, 40, 41, 258, 259, 516, 777,
        ] {
            input
                .extend_from_slice(&[0, 1, 255, 2, 254, 0, 1, 255, 1, 2, 3, 4, 255, 254, 253, 252]);
            input.extend(0..=255);
            input.resize(input.len() + n, 0);
        }
        let mut sample = short.repeat(1024);
        sample.extend([5; 16]);
        let tree = super::Tree::new(&sample);
        #[cfg(target_arch = "x86_64")]
        let tree = {
            let mut tree = tree;
            tree.prepare_pairs();
            tree
        };
        // The last zero run ends at the first nonzero byte below. Eight
        // 8-bit codes fill the second word, but must fall back in the first.
        assert_eq!(tree.lengths[5], 8);
        input.extend(short);
        input.extend([5; 24]);
        // Exercise the paired lookup in both orientations and at its signed limits.
        for high in [252, 255, 0, 3, 4, 251] {
            input.extend([high, 123].repeat(8));
            input.extend([127, high].repeat(8));
        }
        for shift in 0..8 {
            let encode = |fast| {
                let mut dst = vec![std::mem::MaybeUninit::new(0u8); 2 * input.len() + 16];
                let mut bits = super::Bits {
                    tree: &tree,
                    dst: &mut dst,
                    position: shift,
                    pending: (1 << shift) - 1,
                };
                // SAFETY: CPU features were checked above. The buffer starts initialized.
                unsafe {
                    if fast {
                        #[cfg(target_arch = "x86_64")]
                        bits.encode_avx2(&input);
                        #[cfg(target_arch = "aarch64")]
                        bits.encode::<true>(&input);
                    } else {
                        bits.encode::<false>(&input)
                    }
                    let bytes = bits.dst[..bits.position / 8]
                        .iter()
                        .map(|v| v.assume_init())
                        .collect::<Vec<_>>();
                    (bytes, bits.position, bits.pending)
                }
            };
            assert_eq!(encode(true), encode(false), "shift={shift}");
        }
    }

    #[cfg(feature = "internals")]
    #[test]
    fn adaptive_round_trips_unseen_literals_and_runs_across_trees() {
        let block = super::BLOCK_BYTES;
        let mut data = vec![0; block];
        // Force the unseen bytes into a compressed block, even with a zero-only sample.
        for (i, byte) in data[..256].iter_mut().enumerate() {
            *byte = i as u8;
        }
        for value in 0..=255u8 {
            data.extend_from_slice(&[value; 32]);
        }
        for n in (0..=521).chain(773..=780).chain(1031..=1038) {
            data.push(7);
            data.resize(data.len() + n, 0);
        }
        let samples = [
            (block, vec![0; 16384]),
            (2 * block, vec![0; 16384]),
            (data.len(), vec![37; 2048]),
        ];
        let mut encoder = super::adaptive(Vec::new(), true, samples.into_iter());
        for part in data.chunks(53) {
            encoder.write(part).unwrap();
        }
        let output = encoder.finish().unwrap();
        assert_eq!((output[2] >> 1) & 3, 2);
        assert_eq!(
            miniz_oxide::inflate::decompress_to_vec_zlib(&output).unwrap(),
            data
        );
    }

    #[test]
    fn partial_writes_keep_one_compressed_block_regardless_of_limit() {
        use super::super::Compressor;
        for limit in [None, Some(17), Some(32769)] {
            let options = Options {
                max_block_bytes: limit.and_then(std::num::NonZeroUsize::new),
                ..Default::default()
            };
            let boundary = super::BLOCK_BYTES;
            for n in [boundary - 1, boundary, boundary + 1, 2 * boundary] {
                let data = vec![0; n];
                let mut encoder = Compressor::new(Vec::new(), Level::Ultrafast, options);
                for part in data.chunks(13) {
                    encoder.write(part).unwrap();
                }
                let stream = encoder.finish().unwrap();
                assert_eq!(
                    miniz_oxide::inflate::decompress_to_vec_zlib(&stream).unwrap(),
                    data
                );
                let blocks = super::super::bitstream::tests::decode_zlib(&stream).unwrap();
                assert_eq!(blocks.iter().map(|b| b.raw_len).collect::<Vec<_>>(), [n, 0]);
                assert_eq!(
                    stream,
                    compress(&data, Level::Ultrafast, Options::default())
                );
            }
        }
    }

    #[test]
    fn stored_chunks_split_compressed_runs() {
        use super::super::bitstream::{Token, tests::decode_zlib};
        let block = super::BLOCK_BYTES;
        let mut data = vec![0; 2 * block];
        // Alternate unseen bytes so the middle chunks cannot use distance-one runs.
        data.extend_from_slice(&[b'a', b'b'].repeat(block));
        data.resize(6 * block, 0);

        let stream = compress(&data, Level::Ultrafast, Options::default());
        assert_eq!(
            miniz_oxide::inflate::decompress_to_vec_zlib(&stream).unwrap(),
            data
        );
        let blocks = decode_zlib(&stream).unwrap();
        assert_eq!(
            blocks.iter().map(|b| b.raw_len).collect::<Vec<_>>(),
            [2 * block, block, block, 2 * block, 0]
        );
        for b in &blocks[1..3] {
            assert!(
                b.tokens
                    .iter()
                    .copied()
                    .eq([Token::Literal(b'a'), Token::Literal(b'b')]
                        .into_iter()
                        .cycle()
                        .take(block))
            );
        }

        // Equal literal frequencies leave no room for header savings.
        let uniform: Vec<u8> = (0..block).map(|i| i as u8).collect();
        let stored = compress(&uniform, Level::Ultrafast, Options::default());
        assert_eq!(stored[2] & 7, 0);
        assert_eq!(
            miniz_oxide::inflate::decompress_to_vec_zlib(&stored).unwrap(),
            uniform
        );
    }

    #[test]
    fn direct_ultrafast_adapts_to_different_frequent_literals_across_regions() {
        let mut data = vec![b'a'; 2 << 20];
        data.extend_from_slice(&[b'z'; super::BLOCK_BYTES]);
        let stream = compress(&data, Level::Ultrafast, Options::default());
        let blocks = super::super::bitstream::tests::decode_zlib(&stream).unwrap();
        assert_eq!(
            blocks.iter().map(|b| b.raw_len).collect::<Vec<_>>(),
            [2 << 20, super::BLOCK_BYTES, 0]
        );
        assert!(stream.len() < data.len() / 7);
        assert_eq!(
            miniz_oxide::inflate::decompress_to_vec_zlib(&stream).unwrap(),
            data
        );
        let mut encoder =
            super::super::Compressor::new(Vec::new(), Level::Ultrafast, Options::default());
        for part in data.chunks(1559) {
            encoder.write(part).unwrap();
        }
        assert_eq!(encoder.finish().unwrap(), stream);
    }

    #[test]
    fn empty_stream_has_a_final_block() {
        let stream = compress(&[], Level::Ultrafast, Options::default());
        assert!(
            miniz_oxide::inflate::decompress_to_vec_zlib(&stream)
                .unwrap()
                .is_empty()
        );
        let blocks = super::super::bitstream::tests::decode_zlib(&stream).unwrap();
        assert_eq!(blocks.len(), 1);
        assert_eq!(blocks[0].raw_len, 0);
    }

    #[test]
    fn literals_and_byte_runs_round_trip_across_chunk_boundaries() {
        let mut data = Vec::new();
        for pair in 0..=u16::MAX {
            data.extend_from_slice(&pair.to_le_bytes());
        }
        for n in 0..=521 {
            data.push(255);
            data.resize(data.len() + n, 0);
        }
        for n in 0..=521 {
            data.resize(data.len() + n, 255);
            data.push(0);
        }
        let block = super::BLOCK_BYTES;
        for n in [
            1,
            2,
            3,
            4,
            5,
            6,
            7,
            8,
            9,
            block - 1,
            block,
            block + 1,
            data.len(),
        ] {
            let decoded = miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(
                &compress(&data[..n], Level::Ultrafast, Options::default()),
                n,
            )
            .unwrap();
            assert_eq!(decoded, data[..n]);
        }
    }
}
