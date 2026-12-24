use std::sync::OnceLock;

use crate::dtype::Dtype;

const U16_PER_U8: u32 = (Dtype::U16.full_scale() / Dtype::U8.full_scale()) as u32;
const U8_SCALE: f32 = 1.0 / Dtype::U8.full_scale() as f32;
const U16_SCALE: f32 = 1.0 / Dtype::U16.full_scale() as f32;

pub(super) fn available() -> bool {
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    *AVAILABLE.get_or_init(|| std::arch::is_x86_feature_detected!("avx2"))
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod kernels {
    use std::arch::x86_64::*;

    use super::{Dtype, U8_SCALE, U16_PER_U8, U16_SCALE};

    #[target_feature(enable = "avx2")]
    pub(super) fn u8_to_f32(src: *const u8, dst: *mut f32, len: usize) -> usize {
        let scale = _mm256_set1_ps(U8_SCALE);
        let mut index = 0usize;
        while index + 8 <= len {
            // SAFETY: 8 bytes of `src` and 8 f32 slots of `dst` are in range.
            unsafe {
                let bytes = _mm_loadl_epi64(src.add(index) as *const __m128i);
                let wide = _mm256_cvtepu8_epi32(bytes);
                let floats = _mm256_mul_ps(_mm256_cvtepi32_ps(wide), scale);
                _mm256_storeu_ps(dst.add(index), floats);
            }
            index += 8;
        }
        index
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn u16_to_f32(src: *const u8, dst: *mut f32, len: usize) -> usize {
        let scale = _mm256_set1_ps(U16_SCALE);
        let mut index = 0usize;
        while index + 8 <= len {
            // SAFETY: 8 u16 samples of `src` and 8 f32 slots of `dst` are in range.
            unsafe {
                let half = _mm_loadu_si128(src.add(index * 2) as *const __m128i);
                let wide = _mm256_cvtepu16_epi32(half);
                let floats = _mm256_mul_ps(_mm256_cvtepi32_ps(wide), scale);
                _mm256_storeu_ps(dst.add(index), floats);
            }
            index += 8;
        }
        index
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn f64_to_f32(src: *const u8, dst: *mut f32, len: usize) -> usize {
        let mut index = 0usize;
        while index + 4 <= len {
            // SAFETY: 4 f64 samples of `src` and 4 f32 slots of `dst` are in range.
            unsafe {
                let doubles = _mm256_loadu_pd(src.add(index * 8) as *const f64);
                _mm_storeu_ps(dst.add(index), _mm256_cvtpd_ps(doubles));
            }
            index += 4;
        }
        index
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn f32_to_u8(src: *const f32, dst: *mut u8, len: usize) -> usize {
        let scale = _mm256_set1_ps(Dtype::U8.full_scale() as f32);
        let max = _mm256_set1_ps(Dtype::U8.full_scale() as f32);
        let mut index = 0usize;
        while index + 8 <= len {
            // SAFETY: 8 f32 samples of `src` and 8 u8 slots of `dst` are in range.
            unsafe {
                let values = _mm256_loadu_ps(src.add(index));
                let scaled = _mm256_mul_ps(values, scale);
                let rounded = round_ties_away(scaled);
                let clamped = _mm256_min_ps(_mm256_max_ps(rounded, _mm256_setzero_ps()), max);
                let integers = _mm256_cvttps_epi32(clamped);
                store_u8x8(dst.add(index), integers);
            }
            index += 8;
        }
        index
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn f32_to_u16(src: *const f32, dst: *mut u8, len: usize) -> usize {
        let scale = _mm256_set1_ps(Dtype::U16.full_scale() as f32);
        let max = _mm256_set1_ps(Dtype::U16.full_scale() as f32);
        let mut index = 0usize;
        while index + 8 <= len {
            // SAFETY: 8 f32 samples of `src` and 8 u16 slots of `dst` are in range.
            unsafe {
                let values = _mm256_loadu_ps(src.add(index));
                let scaled = _mm256_mul_ps(values, scale);
                let rounded = round_ties_away(scaled);
                let clamped = _mm256_min_ps(_mm256_max_ps(rounded, _mm256_setzero_ps()), max);
                let integers = _mm256_cvttps_epi32(clamped);
                store_u16x8(dst.add(index * 2), integers);
            }
            index += 8;
        }
        index
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn f32_to_f64(src: *const f32, dst: *mut u8, len: usize) -> usize {
        let mut index = 0usize;
        while index + 4 <= len {
            // SAFETY: 4 f32 samples of `src` and 4 f64 slots of `dst` are in range.
            unsafe {
                let doubles = _mm256_cvtps_pd(_mm_loadu_ps(src.add(index)));
                _mm256_storeu_pd(dst.add(index * 8) as *mut f64, doubles);
            }
            index += 4;
        }
        index
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn u8_to_u16(src: *const u8, dst: *mut u16, len: usize) -> usize {
        let factor = _mm256_set1_epi16(U16_PER_U8 as i16);
        let mut index = 0usize;
        while index + 16 <= len {
            // SAFETY: 16 u8 samples of `src` and 16 u16 slots of `dst` are in range.
            unsafe {
                let bytes = _mm_loadu_si128(src.add(index) as *const __m128i);
                let wide = _mm256_cvtepu8_epi16(bytes);
                let scaled = _mm256_mullo_epi16(wide, factor);
                _mm256_storeu_si256(dst.add(index) as *mut __m256i, scaled);
            }
            index += 16;
        }
        index
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn u16_to_u8(src: *const u8, dst: *mut u8, len: usize) -> usize {
        // `(v + 128) / 257` equals `(v * 255 + 32895) >> 16` for every v in 0..=65535
        // (exhaustively verified; 257 * 255 == 65535).
        let color = _mm256_set1_epi32(255);
        let bias = _mm256_set1_epi32(32895);
        let mut index = 0usize;
        while index + 16 <= len {
            // SAFETY: 16 u16 samples of `src` and 16 u8 slots of `dst` are in range.
            unsafe {
                let half = _mm256_loadu_si256(src.add(index * 2) as *const __m256i);
                let low_in = _mm256_cvtepu16_epi32(_mm256_castsi256_si128(half));
                let high_in = _mm256_cvtepu16_epi32(_mm256_extracti128_si256(half, 1));
                let low = _mm256_srli_epi32(_mm256_add_epi32(_mm256_mullo_epi32(low_in, color), bias), 16);
                let high = _mm256_srli_epi32(_mm256_add_epi32(_mm256_mullo_epi32(high_in, color), bias), 16);
                let lo = _mm_packus_epi32(_mm256_castsi256_si128(low), _mm256_extracti128_si256(low, 1));
                let hi = _mm_packus_epi32(_mm256_castsi256_si128(high), _mm256_extracti128_si256(high, 1));
                let bytes = _mm_packus_epi16(lo, hi);
                _mm_storeu_si128(dst.add(index) as *mut __m128i, bytes);
            }
            index += 16;
        }
        index
    }

    #[target_feature(enable = "avx2")]
    fn round_ties_away(values: __m256) -> __m256 {
        let half = _mm256_set1_ps(0.5);
        let even = _mm256_round_ps(values, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        let up = _mm256_floor_ps(_mm256_add_ps(values, half));
        let down = _mm256_ceil_ps(_mm256_sub_ps(values, half));
        let fraction = _mm256_sub_ps(values, _mm256_floor_ps(values));
        let tie = _mm256_cmp_ps(fraction, half, _CMP_EQ_OQ);
        let negative = _mm256_cmp_ps(values, _mm256_setzero_ps(), _CMP_LT_OQ);
        let away_up = _mm256_and_ps(up, _mm256_andnot_ps(negative, tie));
        let away_down = _mm256_and_ps(down, _mm256_and_ps(negative, tie));
        _mm256_blendv_ps(even, _mm256_or_ps(away_up, away_down), tie)
    }

    #[target_feature(enable = "avx2")]
    fn store_u8x8(dst: *mut u8, integers: __m256i) {
        // SAFETY: pure register arithmetic; the caller guarantees 8 free bytes.
        unsafe {
            let low = _mm256_castsi256_si128(integers);
            let high = _mm256_extracti128_si256(integers, 1);
            *dst = _mm_extract_epi32::<0>(low) as u8;
            *dst.add(1) = _mm_extract_epi32::<1>(low) as u8;
            *dst.add(2) = _mm_extract_epi32::<2>(low) as u8;
            *dst.add(3) = _mm_extract_epi32::<3>(low) as u8;
            *dst.add(4) = _mm_extract_epi32::<0>(high) as u8;
            *dst.add(5) = _mm_extract_epi32::<1>(high) as u8;
            *dst.add(6) = _mm_extract_epi32::<2>(high) as u8;
            *dst.add(7) = _mm_extract_epi32::<3>(high) as u8;
        }
    }

    #[target_feature(enable = "avx2")]
    fn store_u16x8(dst: *mut u8, integers: __m256i) {
        // SAFETY: pure register arithmetic; the caller guarantees 16 free bytes.
        unsafe {
            let low = _mm256_castsi256_si128(integers);
            let high = _mm256_extracti128_si256(integers, 1);
            std::ptr::write_unaligned(dst as *mut u16, _mm_extract_epi32::<0>(low) as u16);
            std::ptr::write_unaligned(dst.add(2) as *mut u16, _mm_extract_epi32::<1>(low) as u16);
            std::ptr::write_unaligned(dst.add(4) as *mut u16, _mm_extract_epi32::<2>(low) as u16);
            std::ptr::write_unaligned(dst.add(6) as *mut u16, _mm_extract_epi32::<3>(low) as u16);
            std::ptr::write_unaligned(dst.add(8) as *mut u16, _mm_extract_epi32::<0>(high) as u16);
            std::ptr::write_unaligned(dst.add(10) as *mut u16, _mm_extract_epi32::<1>(high) as u16);
            std::ptr::write_unaligned(dst.add(12) as *mut u16, _mm_extract_epi32::<2>(high) as u16);
            std::ptr::write_unaligned(dst.add(14) as *mut u16, _mm_extract_epi32::<3>(high) as u16);
        }
    }
}

#[inline(always)]
pub(super) fn decode_u8_avx2(src: *const u8, dst: *mut f32, len: usize) -> usize {
    // SAFETY: AVX2 was detected before calling and buffers are in range.
    unsafe { kernels::u8_to_f32(src, dst, len) }
}

#[inline(always)]
pub(super) fn decode_u16_avx2(src: *const u8, dst: *mut f32, len: usize) -> usize {
    // SAFETY: AVX2 was detected before calling and buffers are in range.
    unsafe { kernels::u16_to_f32(src, dst, len) }
}

#[inline(always)]
pub(super) fn decode_f64_avx2(src: *const u8, dst: *mut f32, len: usize) -> usize {
    // SAFETY: AVX2 was detected before calling and buffers are in range.
    unsafe { kernels::f64_to_f32(src, dst, len) }
}

#[inline(always)]
pub(super) fn encode_u8_avx2(src: *const f32, dst: *mut u8, len: usize) -> usize {
    // SAFETY: AVX2 was detected before calling and buffers are in range.
    unsafe { kernels::f32_to_u8(src, dst, len) }
}

#[inline(always)]
pub(super) fn encode_u16_avx2(src: *const f32, dst: *mut u8, len: usize) -> usize {
    // SAFETY: AVX2 was detected before calling and buffers are in range.
    unsafe { kernels::f32_to_u16(src, dst, len) }
}

#[inline(always)]
pub(super) fn encode_f64_avx2(src: *const f32, dst: *mut u8, len: usize) -> usize {
    // SAFETY: AVX2 was detected before calling and buffers are in range.
    unsafe { kernels::f32_to_f64(src, dst, len) }
}

#[inline(always)]
pub(super) fn u8_to_u16_avx2(src: *const u8, dst: *mut u16, len: usize) -> usize {
    // SAFETY: AVX2 was detected before calling and buffers are in range.
    unsafe { kernels::u8_to_u16(src, dst, len) }
}

#[inline(always)]
pub(super) fn u16_to_u8_avx2(src: *const u8, dst: *mut u8, len: usize) -> usize {
    // SAFETY: AVX2 was detected before calling and buffers are in range.
    unsafe { kernels::u16_to_u8(src, dst, len) }
}
