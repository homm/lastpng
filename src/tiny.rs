//! A single fixed-Huffman block for short filtered streams.
use lastpng_deflate::internals::adler32;

struct Bits {
    bytes: Vec<u8>,
    pending: u32,
    count: u32,
}

impl Bits {
    fn put(&mut self, value: u32, n: u32) {
        self.pending |= value << self.count;
        self.count += n;
        while self.count >= 8 {
            self.bytes.push(self.pending as u8);
            self.pending >>= 8;
            self.count -= 8;
        }
    }

    fn symbol(&mut self, s: usize) {
        let (code, n) = match s {
            0..=143 => (0x30 + s, 8),
            144..=255 => (0x190 + s - 144, 9),
            256..=279 => (s - 256, 7),
            _ => (0xc0 + s - 280, 8),
        };
        self.put((code as u32).reverse_bits() >> (32 - n), n);
    }

    fn backref(&mut self, len: usize, distance: usize) {
        if len == 258 {
            self.symbol(285);
        } else if len <= 10 {
            self.symbol(257 + len - 3);
        } else {
            let x = len - 3;
            let extra = x.ilog2() - 2;
            let code = 257 + ((extra as usize + 1) << 2) + ((x >> extra) & 3);
            self.symbol(code);
            self.put(x as u32 & ((1 << extra) - 1), extra);
        }
        let d = distance - 1;
        let extra = d.max(2).ilog2() - 1;
        let symbol = if d < 4 {
            d
        } else {
            ((extra as usize + 1) << 1) + ((d >> extra) & 1)
        };
        self.put((symbol as u32).reverse_bits() >> 27, 5);
        self.put(d as u32 & ((1 << extra) - 1), extra);
    }
}

fn key(window: &[u8]) -> usize {
    let triple = u32::from_le_bytes([window[0], window[1], window[2], 0]);
    (triple.wrapping_mul(0x9e3779b1) >> 24) as usize
}

pub(super) fn compress(data: &[u8], row_bytes: usize, bpp: usize) -> Vec<u8> {
    debug_assert!(data.len() <= 512);
    let mut bits = Bits {
        bytes: vec![0x78, 0x01],
        pending: 0,
        count: 0,
    };
    bits.put(3, 3);
    let mut at = 0;
    let mut last = [0u16; 256];
    while at < data.len() {
        let v = data[at];
        let distance = if at + 3 <= data.len() {
            at + 1 - usize::from(last[key(&data[at..])])
        } else {
            0
        };
        let mut best = (0, 0);
        for d in [1, bpp, row_bytes, distance] {
            if d == 0 || d > at || data[at - d] != v {
                continue;
            }
            let mut n = 1;
            let end = (data.len() - at).min(258);
            while n < end && data[at + n] == data[at + n - d] {
                n += 1;
            }
            if n > best.0 || (n == best.0 && d < best.1) {
                best = (n, d);
            }
        }
        let consumed = if best.0 >= 3 {
            bits.backref(best.0, best.1);
            best.0
        } else {
            bits.symbol(v as usize);
            1
        };
        for j in at..(at + consumed).min(data.len().saturating_sub(2)) {
            last[key(&data[j..])] = (j + 1) as u16;
        }
        at += consumed;
    }
    bits.symbol(256);
    if bits.count > 0 {
        bits.bytes.push(bits.pending as u8);
    }
    if bits.bytes.len() > data.len() + 7 {
        let len = data.len() as u16;
        bits.bytes.truncate(2);
        bits.bytes.push(1);
        bits.bytes.extend_from_slice(&len.to_le_bytes());
        bits.bytes.extend_from_slice(&(!len).to_le_bytes());
        bits.bytes.extend_from_slice(data);
    }
    bits.bytes
        .extend_from_slice(&adler32(data).to_be_bytes());
    bits.bytes
}

#[cfg(test)]
mod tests {
    use super::*;
    use miniz_oxide::inflate::decompress_to_vec_zlib_with_limit;

    #[test]
    fn tiny_streams_round_trip_at_match_and_block_boundaries() {
        for n in 0..=512 {
            for period in [1, 3, 7, 19, 258, 511] {
                let data: Vec<_> = (0..n).map(|i| ((i % period) * 149 + 144) as u8).collect();
                let stream = compress(&data, period, 3);
                let decoded = decompress_to_vec_zlib_with_limit(&stream, 512).unwrap();
                assert_eq!(decoded, data);
                assert!(stream.len() <= n + 11);
            }
        }
    }

    #[test]
    fn fixed_codes_cover_overlaps_and_the_full_window() {
        for dist in [1, 2, 3, 4, 5, 7, 8, 9, 256, 257, 32767, 32768] {
            let mut bits = Bits {
                bytes: vec![0x78, 0x01],
                pending: 0,
                count: 0,
            };
            bits.put(3, 3);
            let mut plain: Vec<u8> = (0..dist).map(|i| (i * 73) as u8).collect();
            for &v in &plain {
                bits.symbol(v as usize);
            }
            for len in 3..=258 {
                bits.backref(len, dist);
                for _ in 0..len {
                    plain.push(plain[plain.len() - dist]);
                }
            }
            bits.symbol(256);
            if bits.count != 0 {
                bits.bytes.push(bits.pending as u8);
            }
            bits.bytes
                .extend_from_slice(&adler32(&plain).to_be_bytes());
            let actual = decompress_to_vec_zlib_with_limit(&bits.bytes, plain.len()).unwrap();
            assert_eq!(plain, actual);
        }
    }
}
