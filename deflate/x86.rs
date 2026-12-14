use super::Adler32;
use std::{arch::x86_64::*, sync::OnceLock};

#[derive(Clone, Copy)]
pub enum Backend {
    Scalar,
    Sse41,
    Avx2,
}

pub fn backend() -> Backend {
    static BACKEND: OnceLock<Backend> = OnceLock::new();
    *BACKEND.get_or_init(|| {
        if std::env::var_os("LASTPNG_DISABLE_AVX2").as_deref() != Some(std::ffi::OsStr::new("1"))
            && is_x86_feature_detected!("avx2")
        {
            Backend::Avx2
        } else if std::env::var_os("LASTPNG_DISABLE_SSE41").as_deref()
            != Some(std::ffi::OsStr::new("1"))
            && is_x86_feature_detected!("sse4.1")
        {
            Backend::Sse41
        } else {
            Backend::Scalar
        }
    })
}

impl Adler32 {
    pub(super) fn write_x86<'a>(&mut self, bytes: &'a [u8]) -> &'a [u8] {
        if bytes.len() < 16 {
            return bytes;
        }
        // SAFETY: backend() checks the required CPU features. Each body
        // contains whole vectors, leaving only the tail for scalar code.
        match backend() {
            Backend::Avx2 if bytes.len() >= 256 => {
                let (body, tail) = bytes.split_at(bytes.len() & !63);
                unsafe { self.write_avx2(body) };
                tail
            }
            Backend::Avx2 | Backend::Sse41 => {
                let (body, tail) = bytes.split_at(bytes.len() & !15);
                unsafe { self.write_sse41(body) };
                tail
            }
            _ => bytes,
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn write_avx2(&mut self, body: &[u8]) {
        let mut a = self.0 & 65535;
        let mut b = self.0 >> 16;
        let weights = _mm256_setr_epi8(
            32, 31, 30, 29, 28, 27, 26, 25, 24, 23, 22, 21, 20, 19, 18, 17, 16, 15, 14, 13, 12, 11,
            10, 9, 8, 7, 6, 5, 4, 3, 2, 1,
        );
        let zero = _mm256_setzero_si256();
        let ones = _mm256_set1_epi16(1);
        let high = _mm256_add_epi8(weights, _mm256_set1_epi8(32));
        // The largest weighted byte pair is 255 * (64 + 63), within i16.
        // Reduce before the Adler bound of 5552 bytes to keep all sums in u32.
        for batch in body.chunks(5504) {
            let mut sums = zero;
            let mut prior = zero;
            let mut weighted = zero;
            for chunk in batch.as_chunks::<64>().0 {
                // SAFETY: Each chunk contains two complete vectors.
                let x = unsafe { _mm256_loadu_si256(chunk.as_ptr().cast()) };
                let y = unsafe { _mm256_loadu_si256(chunk.as_ptr().add(32).cast()) };
                prior = _mm256_add_epi32(prior, sums);
                let bytes = _mm256_add_epi32(_mm256_sad_epu8(x, zero), _mm256_sad_epu8(y, zero));
                sums = _mm256_add_epi32(sums, bytes);
                let p = _mm256_madd_epi16(_mm256_maddubs_epi16(x, high), ones);
                let q = _mm256_madd_epi16(_mm256_maddubs_epi16(y, weights), ones);
                weighted = _mm256_add_epi32(weighted, _mm256_add_epi32(p, q));
            }
            // Each later chunk adds another 64 to all earlier byte weights.
            let total = _mm256_add_epi32(weighted, _mm256_slli_epi32::<6>(prior));
            let sum = |v: __m256i| {
                // SAFETY: The vector contains exactly eight u32 lanes.
                unsafe { std::mem::transmute::<__m256i, [u32; 8]>(v) }
                    .into_iter()
                    .sum::<u32>()
            };
            b = (b + batch.len() as u32 * a + sum(total)) % 65521;
            a = (a + sum(sums)) % 65521;
        }
        self.0 = a | (b << 16);
    }

    #[target_feature(enable = "sse4.1")]
    unsafe fn write_sse41(&mut self, body: &[u8]) {
        let mut a = self.0 & 65535;
        let mut b = self.0 >> 16;
        let weights = _mm_setr_epi8(16, 15, 14, 13, 12, 11, 10, 9, 8, 7, 6, 5, 4, 3, 2, 1);
        let zero = _mm_setzero_si128();
        let ones = _mm_set1_epi16(1);
        // The largest weighted byte pair is 255 * (16 + 15), within i16.
        // Reduce before the Adler bound of 5552 bytes to keep all sums in u32.
        for batch in body.chunks(5552) {
            let mut sums = zero;
            let mut prior = zero;
            let mut weighted = zero;
            for chunk in batch.as_chunks::<16>().0 {
                // SAFETY: Each chunk contains exactly one unaligned vector.
                let x = unsafe { _mm_loadu_si128(chunk.as_ptr().cast()) };
                prior = _mm_add_epi32(prior, sums);
                sums = _mm_add_epi32(sums, _mm_sad_epu8(x, zero));
                let pairs = _mm_maddubs_epi16(x, weights);
                weighted = _mm_add_epi32(weighted, _mm_madd_epi16(pairs, ones));
            }
            // Each later vector adds another 16 to all earlier byte weights.
            let total = _mm_add_epi32(weighted, _mm_slli_epi32::<4>(prior));
            let sum = |v: __m128i| {
                // SAFETY: The vector contains exactly four u32 lanes.
                unsafe { std::mem::transmute::<__m128i, [u32; 4]>(v) }
                    .into_iter()
                    .sum::<u32>()
            };
            b = (b + batch.len() as u32 * a + sum(total)) % 65521;
            a = (a + sum(sums)) % 65521;
        }
        self.0 = a | (b << 16);
    }
}
