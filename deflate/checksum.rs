#[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
use std::arch::aarch64::*;

#[cfg(any(test, feature = "internals"))]
pub fn adler32(bytes: &[u8]) -> u32 {
    let mut state = Adler32::new();
    state.write_slice(bytes);
    state.checksum()
}

pub(super) struct Adler32(pub(super) u32);

impl Adler32 {
    pub fn new() -> Self {
        Self(1)
    }

    pub fn checksum(&self) -> u32 {
        self.0
    }

    pub fn write_slice(&mut self, bytes: &[u8]) {
        #[cfg(all(target_arch = "aarch64", target_feature = "neon"))]
        let bytes = {
            let (body, tail) = bytes.split_at(bytes.len() & !63);
            if !body.is_empty() {
                self.write_blocks(body);
            }
            tail
        };
        #[cfg(all(
            target_arch = "aarch64",
            target_feature = "neon",
            target_feature = "dotprod"
        ))]
        let bytes = if bytes.len() >= 16 {
            let mut chunks = bytes.chunks_exact(16);
            let mut a = self.0 & 65535;
            let mut b = self.0 >> 16;
            // SAFETY: Each load covers one complete vector.
            unsafe {
                let w = vld1q_u8([16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1].as_ptr());
                for chunk in &mut chunks {
                    let x = vld1q_u8(chunk.as_ptr());
                    b += 16 * a + vaddvq_u32(vdotq_u32(vdupq_n_u32(0), x, w));
                    a += vaddlvq_u8(x) as u32;
                }
            }
            self.0 = (a % 65521) | ((b % 65521) << 16);
            chunks.remainder()
        } else {
            bytes
        };
        #[cfg(target_arch = "x86_64")]
        let bytes = self.write_x86(bytes);
        if !bytes.is_empty() {
            self.write_scalar(bytes);
        }
    }

    fn write_scalar(&mut self, bytes: &[u8]) {
        let mut a = self.0 & 65535;
        let mut b = self.0 >> 16;
        // 5552 bytes keep both sums in u32 even for all-255 input.
        for batch in bytes.chunks(5552) {
            const N: usize = 8;
            let (chunks, tail) = batch.as_chunks::<N>();
            if !chunks.is_empty() {
                let mut columns = [0u32; N];
                let mut prior = columns;
                b += (chunks.len() * N) as u32 * a;
                for chunk in chunks {
                    let x = chunk.map(u32::from);
                    for i in 0..N {
                        prior[i] += columns[i];
                        columns[i] += x[i];
                    }
                }
                // Each later chunk adds N to the weight of every earlier byte.
                b += N as u32 * prior.iter().sum::<u32>();
                for i in 0..N {
                    a += columns[i];
                    b += (N - i) as u32 * columns[i];
                }
            }
            for &x in tail {
                a += x as u32;
                b += a;
            }
            a %= 65521;
            b %= 65521;
        }
        self.0 = a | (b << 16);
    }

    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        target_feature = "dotprod"
    ))]
    fn write_blocks(&mut self, body: &[u8]) {
        let mut a = self.0 & 65535;
        let mut b = self.0 >> 16;
        // SAFETY: NEON and dotprod are enabled. Each load reads 16 bytes
        // from the weight array or a complete 64-byte chunk.
        unsafe {
            let w = vld1q_u8([16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1].as_ptr());
            let weights = [
                vaddq_u8(w, vdupq_n_u8(48)),
                vaddq_u8(w, vdupq_n_u8(32)),
                vaddq_u8(w, vdupq_n_u8(16)),
                w,
            ];
            let sum = |v: [uint32x4_t; 4]| vaddq_u32(vaddq_u32(v[0], v[1]), vaddq_u32(v[2], v[3]));
            // Largest multiple of 64 below Adler's 5552-byte u32 limit.
            for batch in body.chunks(5504) {
                let mut sums = [vdupq_n_u32(0); 4];
                let mut weighted = sums;
                let mut prior = vdupq_n_u32(0);
                for chunk in batch.as_chunks::<64>().0 {
                    // Each later chunk adds another 64 to every earlier byte's weight.
                    prior = vaddq_u32(prior, sum(sums));
                    for i in 0..4 {
                        let x = vld1q_u8(chunk.as_ptr().add(16 * i));
                        sums[i] = vdotq_u32(sums[i], x, vdupq_n_u8(1));
                        weighted[i] = vdotq_u32(weighted[i], x, weights[i]);
                    }
                }
                let total = vaddq_u32(vshlq_n_u32(prior, 6), sum(weighted));
                b = (b + batch.len() as u32 * a + vaddvq_u32(total)) % 65521;
                a = (a + vaddvq_u32(sum(sums))) % 65521;
            }
        }
        self.0 = a | (b << 16);
    }

    #[cfg(all(
        target_arch = "aarch64",
        target_feature = "neon",
        not(target_feature = "dotprod")
    ))]
    fn write_blocks(&mut self, body: &[u8]) {
        let mut a = self.0 & 65535;
        let mut b = self.0 >> 16;
        // At most 4096 bytes keep B within u32. Each of the 16 combined
        // columns accumulates at most 256 bytes and therefore fits in u16.
        for batch in body.chunks(4096) {
            // SAFETY: NEON is enabled and each load is inside a full chunk.
            unsafe {
                let mut lo = [vdupq_n_u16(0); 4];
                let mut hi = lo;
                let mut prior = vdupq_n_u32(0);
                for chunk in batch.chunks_exact(64) {
                    let mut low = vdupq_n_u16(0);
                    let mut high = low;
                    for i in 0..4 {
                        let x = vld1q_u8(chunk.as_ptr().add(16 * i));
                        low = vaddq_u16(low, lo[i]);
                        high = vaddq_u16(high, hi[i]);
                        lo[i] = vaddw_u8(lo[i], vget_low_u8(x));
                        hi[i] = vaddw_high_u8(hi[i], x);
                    }
                    prior = vpadalq_u16(vpadalq_u16(prior, low), high);
                }
                b += batch.len() as u32 * a + 64 * vaddvq_u32(prior);
                let weights = vld1q_u16([8, 7, 6, 5, 4, 3, 2, 1].as_ptr());
                for i in 0..4 {
                    let z = vaddq_u16(weights, vdupq_n_u16(48 - 16 * i as u16));
                    let w = vaddq_u16(z, vdupq_n_u16(8));
                    let mut sum = vmull_u16(vget_low_u16(lo[i]), vget_low_u16(w));
                    sum = vmlal_high_u16(sum, lo[i], w);
                    sum = vmlal_u16(sum, vget_low_u16(hi[i]), vget_low_u16(z));
                    sum = vmlal_high_u16(sum, hi[i], z);
                    b += vaddvq_u32(sum);
                    a += vaddlvq_u16(lo[i]) + vaddlvq_u16(hi[i]);
                }
                a %= 65521;
                b %= 65521;
            }
        }
        self.0 = a | (b << 16);
    }
}

#[test]
fn incremental_checksum_matches_scalar_at_vector_and_batch_edges() {
    let mut actual = Adler32::new();
    let mut scalar = Adler32::new();
    let (mut a, mut b) = (1u32, 0u32);
    for len in (0..=128).chain([
        255, 256, 257, 4095, 4096, 4097, 5503, 5504, 5505, 5535, 5536, 5537, 5551, 5552, 5553,
        131072,
    ]) {
        for bytes in [vec![255; len], (0..len).map(|i| i as u8).collect()] {
            let mut unaligned = vec![0];
            unaligned.extend_from_slice(&bytes);
            let bytes = &unaligned[1..];
            actual.write_slice(&bytes);
            scalar.write_scalar(&bytes);
            for &x in bytes {
                a = (a + x as u32) % 65521;
                b = (b + a) % 65521;
            }
            assert_eq!(actual.checksum(), a | b << 16);
            assert_eq!(scalar.checksum(), actual.checksum());
        }
    }
}
