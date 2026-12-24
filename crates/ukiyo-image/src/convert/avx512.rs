use std::sync::OnceLock;

use crate::dtype::Dtype;

const U16_PER_U8: u32 = (Dtype::U16.full_scale() / Dtype::U8.full_scale()) as u32;
const U8_SCALE: f32 = 1.0 / Dtype::U8.full_scale() as f32;
const U16_SCALE: f32 = 1.0 / Dtype::U16.full_scale() as f32;

pub(super) fn available() -> bool {
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
    })
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod kernels {
    use std::arch::x86_64::*;

    use super::{Dtype, U8_SCALE, U16_PER_U8, U16_SCALE};

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub(super) fn u8_to_f32(src: *const u8, dst: *mut f32, len: usize) -> usize {
        let scale = _mm512_set1_ps(U8_SCALE);
        let mut index = 0usize;
        while index + 16 <= len {
            // SAFETY: 16 bytes of `src` and 16 f32 slots of `dst` are in range.
            unsafe {
                let bytes = _mm_loadu_si128(src.add(index) as *const __m128i);
                let wide = _mm512_cvtepu8_epi32(bytes);
                let floats = _mm512_mul_ps(_mm512_cvtepi32_ps(wide), scale);
                _mm512_storeu_ps(dst.add(index), floats);
            }
            index += 16;
        }
        index
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub(super) fn u16_to_f32(src: *const u8, dst: *mut f32, len: usize) -> usize {
        let scale = _mm512_set1_ps(U16_SCALE);
        let mut index = 0usize;
        while index + 16 <= len {
            // SAFETY: 16 u16 samples of `src` and 16 f32 slots of `dst` are in range.
            unsafe {
                let half = _mm256_loadu_si256(src.add(index * 2) as *const __m256i);
                let wide = _mm512_cvtepu16_epi32(half);
                let floats = _mm512_mul_ps(_mm512_cvtepi32_ps(wide), scale);
                _mm512_storeu_ps(dst.add(index), floats);
            }
            index += 16;
        }
        index
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub(super) fn f64_to_f32(src: *const u8, dst: *mut f32, len: usize) -> usize {
        let mut index = 0usize;
        while index + 8 <= len {
            // SAFETY: 8 f64 samples of `src` and 8 f32 slots of `dst` are in range.
            unsafe {
                let doubles = _mm512_loadu_pd(src.add(index * 8) as *const f64);
                _mm256_storeu_ps(dst.add(index), _mm512_cvtpd_ps(doubles));
            }
            index += 8;
        }
        index
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub(super) fn f32_to_u8(src: *const f32, dst: *mut u8, len: usize) -> usize {
        let scale = _mm512_set1_ps(Dtype::U8.full_scale() as f32);
        let max = _mm512_set1_ps(Dtype::U8.full_scale() as f32);
        let zero = _mm512_setzero_ps();
        let mut index = 0usize;
        while index + 16 <= len {
            // SAFETY: 16 f32 samples of `src` and 16 u8 slots of `dst` are in range.
            unsafe {
                let values = _mm512_loadu_ps(src.add(index));
                let rounded = round_ties_away(_mm512_mul_ps(values, scale));
                let clamped = _mm512_min_ps(_mm512_max_ps(rounded, zero), max);
                let integers = _mm512_cvttps_epi32(clamped);
                _mm_storeu_si128(dst.add(index) as *mut __m128i, _mm512_cvtepi32_epi8(integers));
            }
            index += 16;
        }
        index
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub(super) fn f32_to_u16(src: *const f32, dst: *mut u8, len: usize) -> usize {
        let scale = _mm512_set1_ps(Dtype::U16.full_scale() as f32);
        let max = _mm512_set1_ps(Dtype::U16.full_scale() as f32);
        let zero = _mm512_setzero_ps();
        let mut index = 0usize;
        while index + 16 <= len {
            // SAFETY: 16 f32 samples of `src` and 16 u16 slots of `dst` are in range.
            unsafe {
                let values = _mm512_loadu_ps(src.add(index));
                let rounded = round_ties_away(_mm512_mul_ps(values, scale));
                let clamped = _mm512_min_ps(_mm512_max_ps(rounded, zero), max);
                let integers = _mm512_cvttps_epi32(clamped);
                _mm256_storeu_si256(dst.add(index * 2) as *mut __m256i, _mm512_cvtepi32_epi16(integers));
            }
            index += 16;
        }
        index
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    fn round_ties_away(values: __m512) -> __m512 {
        let half = _mm512_set1_ps(0.5);
        let zero = _mm512_setzero_ps();
        let even = _mm512_roundscale_ps::<{ _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC }>(values);
        let floor = _mm512_roundscale_ps::<{ _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC }>(values);
        let up = _mm512_roundscale_ps::<{ _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC }>(_mm512_add_ps(values, half));
        let down = _mm512_roundscale_ps::<{ _MM_FROUND_TO_POS_INF | _MM_FROUND_NO_EXC }>(_mm512_sub_ps(values, half));
        let fraction = _mm512_sub_ps(values, floor);
        let tie = _mm512_cmp_ps_mask::<_CMP_EQ_OQ>(fraction, half);
        let negative = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(values, zero);
        let away = _mm512_mask_blend_ps(negative, up, down);
        _mm512_mask_blend_ps(tie, even, away)
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub(super) fn f32_to_f64(src: *const f32, dst: *mut u8, len: usize) -> usize {
        let mut index = 0usize;
        while index + 8 <= len {
            // SAFETY: 8 f32 samples of `src` and 8 f64 slots of `dst` are in range.
            unsafe {
                let doubles = _mm512_cvtps_pd(_mm256_loadu_ps(src.add(index)));
                _mm512_storeu_pd(dst.add(index * 8) as *mut f64, doubles);
            }
            index += 8;
        }
        index
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub(super) fn u8_to_u16(src: *const u8, dst: *mut u16, len: usize) -> usize {
        let factor = _mm512_set1_epi16(U16_PER_U8 as i16);
        let mut index = 0usize;
        while index + 32 <= len {
            // SAFETY: 32 u8 samples of `src` and 32 u16 slots of `dst` are in range.
            unsafe {
                let bytes = _mm256_loadu_si256(src.add(index) as *const __m256i);
                let wide = _mm512_cvtepu8_epi16(bytes);
                let scaled = _mm512_mullo_epi16(wide, factor);
                _mm512_storeu_si512(dst.add(index) as *mut __m512i, scaled);
            }
            index += 32;
        }
        index
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub(super) fn u16_to_u8(src: *const u8, dst: *mut u8, len: usize) -> usize {
        // `(v + 128) / 257` equals `(v * 255 + 32895) >> 16` for every v in 0..=65535
        // (exhaustively verified; 257 * 255 == 65535).
        let color = _mm512_set1_epi32(255);
        let bias = _mm512_set1_epi32(32895);
        let mut index = 0usize;
        while index + 32 <= len {
            // SAFETY: 32 u16 samples of `src` and 32 u8 slots of `dst` are in range.
            unsafe {
                let wide = _mm512_loadu_si512(src.add(index * 2) as *const __m512i);
                let low_in = _mm512_cvtepu16_epi32(_mm512_castsi512_si256(wide));
                let high_in = _mm512_cvtepu16_epi32(_mm512_extracti64x4_epi64::<1>(wide));
                let low = _mm512_srli_epi32(_mm512_add_epi32(_mm512_mullo_epi32(low_in, color), bias), 16);
                let high = _mm512_srli_epi32(_mm512_add_epi32(_mm512_mullo_epi32(high_in, color), bias), 16);
                _mm_storeu_si128(dst.add(index) as *mut __m128i, _mm512_cvtepi32_epi8(low));
                _mm_storeu_si128(dst.add(index + 16) as *mut __m128i, _mm512_cvtepi32_epi8(high));
            }
            index += 32;
        }
        index
    }
}

#[inline(always)]
pub(super) fn decode_u8_avx512(src: *const u8, dst: *mut f32, len: usize) -> usize {
    // SAFETY: AVX-512 was detected before calling and buffers are in range.
    unsafe { kernels::u8_to_f32(src, dst, len) }
}

#[inline(always)]
pub(super) fn decode_u16_avx512(src: *const u8, dst: *mut f32, len: usize) -> usize {
    // SAFETY: AVX-512 was detected before calling and buffers are in range.
    unsafe { kernels::u16_to_f32(src, dst, len) }
}

#[inline(always)]
pub(super) fn decode_f64_avx512(src: *const u8, dst: *mut f32, len: usize) -> usize {
    // SAFETY: AVX-512 was detected before calling and buffers are in range.
    unsafe { kernels::f64_to_f32(src, dst, len) }
}

#[inline(always)]
pub(super) fn encode_u8_avx512(src: *const f32, dst: *mut u8, len: usize) -> usize {
    // SAFETY: AVX-512 was detected before calling and buffers are in range.
    unsafe { kernels::f32_to_u8(src, dst, len) }
}

#[inline(always)]
pub(super) fn encode_u16_avx512(src: *const f32, dst: *mut u8, len: usize) -> usize {
    // SAFETY: AVX-512 was detected before calling and buffers are in range.
    unsafe { kernels::f32_to_u16(src, dst, len) }
}

#[inline(always)]
pub(super) fn encode_f64_avx512(src: *const f32, dst: *mut u8, len: usize) -> usize {
    // SAFETY: AVX-512 was detected before calling and buffers are in range.
    unsafe { kernels::f32_to_f64(src, dst, len) }
}

#[inline(always)]
pub(super) fn u8_to_u16_avx512(src: *const u8, dst: *mut u16, len: usize) -> usize {
    // SAFETY: AVX-512 was detected before calling and buffers are in range.
    unsafe { kernels::u8_to_u16(src, dst, len) }
}

#[inline(always)]
pub(super) fn u16_to_u8_avx512(src: *const u8, dst: *mut u8, len: usize) -> usize {
    // SAFETY: AVX-512 was detected before calling and buffers are in range.
    unsafe { kernels::u16_to_u8(src, dst, len) }
}
