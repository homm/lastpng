//! Low-latency DEFLATE for filtered scanlines, with distance-one zero runs.
use super::Adler32;
use std::io::{self, Write};
use std::mem::MaybeUninit;
use std::sync::LazyLock;

// The pretrained tree and its serialized header come from fdeflate 0.3.7.
// See licenses/fdeflate-LICENSE-MIT.
const HEADER: [u8; 54] = [
    120, 1, 237, 192, 3, 160, 36, 89, 150, 198, 241, 255, 119, 238, 141, 200, 204, 167, 114, 75,
    99, 174, 109, 219, 182, 109, 219, 182, 109, 219, 182, 109, 105, 140, 158, 150, 74, 175, 158,
    50, 51, 34, 238, 249, 118, 183, 106, 122, 166, 135, 59, 107, 213, 15,
];
const HUFFMAN_LENGTHS: [u8; 286] = [
    2, 3, 4, 5, 5, 6, 6, 7, 7, 7, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 10, 10, 10, 10, 10, 10, 10,
    10, 10, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 11, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12,
    12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12,
    12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12,
    12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12,
    12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12,
    12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12,
    12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12,
    12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 11, 11, 11, 11, 11, 11, 11,
    11, 11, 11, 10, 11, 10, 10, 10, 10, 10, 10, 10, 10, 10, 9, 9, 9, 9, 9, 8, 9, 8, 8, 8, 8, 8, 7,
    7, 7, 6, 6, 6, 5, 4, 3, 12, 12, 12, 9, 9, 11, 10, 11, 11, 10, 11, 11, 11, 11, 11, 11, 12, 11,
    12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 12, 9,
];

const CODES: [u16; 286] = {
    let mut counts = [0u16; 13];
    let mut i = 0;
    while i < 286 {
        counts[HUFFMAN_LENGTHS[i] as usize] += 1;
        i += 1;
    }
    let mut next = [0u16; 13];
    i = 1;
    while i <= 12 {
        next[i] = (next[i - 1] + counts[i - 1]) << 1;
        i += 1;
    }
    let mut codes = [0; 286];
    i = 0;
    while i < 286 {
        let n = HUFFMAN_LENGTHS[i] as usize;
        codes[i] = next[n].reverse_bits() >> (16 - n);
        next[n] += 1;
        i += 1;
    }
    codes
};

// Each entry packs two little-endian literal codes and their total bit count.
static PAIRS: LazyLock<[u32; 65536]> = LazyLock::new(|| {
    let mut pairs = [0; 65536];
    let mut i = 0;
    while i < pairs.len() {
        let a = i & 255;
        let b = i >> 8;
        pairs[i] = CODES[a] as u32
            | ((CODES[b] as u32) << HUFFMAN_LENGTHS[a])
            | (((HUFFMAN_LENGTHS[a] + HUFFMAN_LENGTHS[b]) as u32) << 24);
        i += 1;
    }
    pairs
});

// A zero run starts with a literal. Encode the remaining 0..257 zeros
// as literals or a single length with distance one (one zero bit).
const ZERO_TAIL: [(u32, u8); 258] = {
    let mut table = [(0, 0); 258];
    let mut n = 0;
    while n < table.len() {
        table[n] = if n <= 4 {
            (0, n as u8 * HUFFMAN_LENGTHS[0])
        } else {
            let x = n - 3;
            let extra = x.ilog2().saturating_sub(2);
            let symbol = if n <= 10 {
                257 + x
            } else {
                257 + ((extra as usize + 1) << 2) + ((x >> extra) & 3)
            };
            let bits = HUFFMAN_LENGTHS[symbol];
            let code = CODES[symbol] as u32 | (((x as u32) & ((1 << extra) - 1)) << bits);
            (code, bits + extra as u8 + 1)
        };
        n += 1;
    }
    table
};

struct Bits<'a> {
    dst: &'a mut [MaybeUninit<u8>],
    position: usize,
    pending: u64,
}

impl Bits<'_> {
    // Keep the hot loop independent of the output writer so the literal
    // and zero-run paths can be compiled together inside this crate.
    fn encode(&mut self, mut input: &[u8]) {
        let pairs = LazyLock::force(&PAIRS);
        // Four zeros already encode as four literals. Only longer runs
        // need a scan, and the last four bytes can always use symbol().
        while input.len() >= 5 {
            let word = u32::from_le_bytes(input[..4].try_into().unwrap());
            if word | u32::from(input[4]) == 0 {
                let mut n = 5;
                while n + 32 <= input.len() && input[n..n + 32] == [0; 32] {
                    n += 32;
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
                self.zeros(n);
                input = &input[n..];
                continue;
            }
            let (a, n) = Self::literal_codes(pairs, word);
            input = &input[4..];
            if let Some(next) = input.first_chunk() {
                let next = u32::from_le_bytes(*next);
                if next != 0 {
                    let (b, m) = Self::literal_codes(pairs, next);
                    self.put_pair(a, n, b, m);
                    input = &input[4..];
                    continue;
                }
            }
            self.put_code(a, n, true);
        }
        for &b in input {
            self.symbol(b as usize);
        }
    }

    #[inline(always)]
    fn put(&mut self, value: u64, n: u32) {
        self.put_code(value, n, false);
    }

    #[inline(always)]
    fn put_code(&mut self, value: u64, n: u32, whole_byte: bool) {
        let used = self.position / 8;
        let shift = self.position % 8;
        let bits = self.pending | (value << shift);
        self.dst[used..used + 8].copy_from_slice(&bits.to_le_bytes().map(MaybeUninit::new));
        self.position += n as usize;
        // Once a whole byte was written, the remaining bits come entirely
        // from this code. Avoid a dependency on the previous pending value.
        self.pending = if whole_byte || n >= 8 {
            value >> (n as usize - self.position % 8)
        } else {
            bits >> ((shift + n as usize) & !7)
        };
    }

    fn symbol(&mut self, symbol: usize) {
        self.put(CODES[symbol] as u64, HUFFMAN_LENGTHS[symbol] as u32);
    }

    fn zeros(&mut self, mut n: usize) {
        let mut prefix = u32::from(HUFFMAN_LENGTHS[0]);
        n -= 1;
        while n >= 258 {
            self.put(
                u64::from(CODES[285]) << prefix,
                prefix + u32::from(HUFFMAN_LENGTHS[285]) + 1,
            );
            prefix = 0;
            n -= 258;
        }
        let (code, bits) = ZERO_TAIL[n];
        self.put(u64::from(code) << prefix, prefix + u32::from(bits));
    }

    fn literal_codes(pairs: &[u32; 65536], word: u32) -> (u64, u32) {
        let lo = pairs[word as u16 as usize];
        let hi = pairs[(word >> 16) as usize];
        let bits = u64::from(lo & 0xffffff) | (u64::from(hi & 0xffffff) << (lo >> 24));
        (bits, (lo >> 24) + (hi >> 24))
    }

    fn put_pair(&mut self, a: u64, n: u32, b: u64, m: u32) {
        // Each group of four literals uses 8..=48 bits. Both stores can
        // use the original position, and only b can contribute pending bits.
        let start = self.position / 8;
        let shift = self.position % 8;
        let split = shift + n as usize;
        let lo = self.pending | (a << shift) | (b << split);
        let hi = b >> (64 - split);
        let dst = &mut self.dst[start..start + 16];
        dst[..8].copy_from_slice(&lo.to_le_bytes().map(MaybeUninit::new));
        dst[8..].copy_from_slice(&hi.to_le_bytes().map(MaybeUninit::new));
        self.position += (n + m) as usize;
        self.pending = b >> (m as usize - self.position % 8);
    }
}

pub const BLOCK_BYTES: usize = 32768;

pub(super) struct Encoder<W> {
    writer: W,
    input: Vec<u8>,
    out: Vec<u8>,
    pending: u64,
    count: u32,
    checksum: Adler32,
    failed: bool,
}

impl<W: Write> Encoder<W> {
    pub(super) fn new(writer: W) -> Self {
        Self {
            writer,
            input: Vec::new(),
            out: HEADER[..53].to_vec(),
            pending: u64::from(HEADER[53]),
            count: 5,
            checksum: Adler32::new(),
            failed: false,
        }
    }

    fn chunk(&mut self, chunk: &[u8], last: bool) -> io::Result<()> {
        self.checksum.write_slice(chunk);
        let start = self.out.len();
        // Twelve bits per literal, the trailer and a wide store.
        self.out.reserve((chunk.len() * 3).div_ceil(2) + 16);
        let mut bits = Bits {
            dst: self.out.spare_capacity_mut(),
            position: self.count as usize,
            pending: self.pending,
        };
        bits.encode(chunk);
        if last {
            bits.symbol(256);
            if !bits.position.is_multiple_of(8) {
                bits.put(0, 8 - (bits.position % 8) as u32);
            }
        }
        self.pending = bits.pending;
        self.count = (bits.position % 8) as u32;
        let used = bits.position / 8;
        // Every put initializes the entire committed prefix, including
        // overlapping stores. No uninitialized suffix is exposed.
        unsafe { self.out.set_len(start + used) };
        if last {
            self.out
                .extend_from_slice(&self.checksum.checksum().to_be_bytes());
        }
        self.failed = true;
        self.writer.write_all(&self.out)?;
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
                self.chunk(&bytes[..BLOCK_BYTES], false)?;
                bytes = &bytes[BLOCK_BYTES..];
            } else {
                let take = bytes.len().min(BLOCK_BYTES - self.input.len());
                self.input.extend_from_slice(&bytes[..take]);
                bytes = &bytes[take..];
                if self.input.len() == BLOCK_BYTES {
                    let mut input = std::mem::take(&mut self.input);
                    self.chunk(&input, false)?;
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
        let input = std::mem::take(&mut self.input);
        self.chunk(&input, true)?;
        Ok(self.writer)
    }
}

#[cfg(test)]
mod tests {
    use super::super::{Level, Options, compress};

    #[test]
    fn partial_writes_use_one_block_regardless_of_limit() {
        use super::super::Compressor;
        for limit in [None, Some(17), Some(32769)] {
            let options = Options {
                max_block_bytes: limit.and_then(std::num::NonZeroUsize::new),
                ..Default::default()
            };
            let boundary = limit.unwrap_or(32768);
            for n in [boundary - 1, boundary, boundary + 1, 2 * boundary] {
                let data: Vec<_> = (0..n).map(|i| (i % 257) as u8).collect();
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
                assert_eq!(blocks.len(), 1);
                assert_eq!(
                    stream,
                    compress(&data, Level::Ultrafast, Options::default())
                );
            }
        }
    }

    #[test]
    fn literals_zero_runs_and_chunk_boundaries_round_trip() {
        let mut data = Vec::new();
        for pair in 0..=u16::MAX {
            data.extend_from_slice(&pair.to_le_bytes());
        }
        for n in 0..=521 {
            data.push(255);
            data.resize(data.len() + n, 0);
        }
        for n in [1, 2, 3, 4, 32767, 32768, 32769, data.len()] {
            let decoded = miniz_oxide::inflate::decompress_to_vec_zlib_with_limit(
                &compress(&data[..n], Level::Ultrafast, Options::default()),
                n,
            )
            .unwrap();
            assert_eq!(decoded, data[..n]);
        }
    }
}
