use std::sync::OnceLock;

use rayon::iter::{IntoParallelIterator, ParallelIterator};
use ukiyo_image::{Dtype, Layout};

use super::kernel::AxisKernel;

pub(super) fn available() -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        static AVAILABLE: OnceLock<bool> = OnceLock::new();
        *AVAILABLE.get_or_init(|| std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma"))
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    false
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod kernels {
    use std::arch::x86_64::*;

    use super::{AxisKernel, Dtype};

    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) fn horizontal_f32<const C: usize>(
        src: &[f32],
        src_stride: usize,
        dst: &mut [f32],
        rows: usize,
        dst_width: usize,
        kernel: &AxisKernel,
    ) {
        let taps = kernel.taps;
        let dst_stride = dst_width * C;
        match C {
            1 => {
                let row_offsets = _mm256_setr_epi32(
                    0,
                    src_stride as i32,
                    (2 * src_stride) as i32,
                    (3 * src_stride) as i32,
                    (4 * src_stride) as i32,
                    (5 * src_stride) as i32,
                    (6 * src_stride) as i32,
                    (7 * src_stride) as i32,
                );
                let mut y = 0usize;
                while y + 8 <= rows {
                    for x in 0..dst_width {
                        let start = kernel.starts[x];
                        let coeffs = &kernel.weights[x * taps..(x + 1) * taps];
                        let mut acc = _mm256_setzero_ps();
                        for (k, &coeff) in coeffs.iter().enumerate() {
                            // SAFETY: the tap window and eight source rows are inside the source buffer.
                            let values = unsafe {
                                let base = src.as_ptr().add(y * src_stride + start + k);
                                _mm256_i32gather_ps(base, row_offsets, 4)
                            };
                            acc = _mm256_fmadd_ps(values, _mm256_set1_ps(coeff), acc);
                        }
                        let mut values = [0.0f32; 8];
                        // SAFETY: `values` holds eight floats.
                        unsafe { _mm256_storeu_ps(values.as_mut_ptr(), acc) };
                        for (lane, value) in values.iter().enumerate() {
                            dst[(y + lane) * dst_stride + x] = *value;
                        }
                    }
                    y += 8;
                }
                for y in y..rows {
                    for x in 0..dst_width {
                        let start = kernel.starts[x];
                        let coeffs = &kernel.weights[x * taps..(x + 1) * taps];
                        let mut acc = 0.0f32;
                        for (k, &coeff) in coeffs.iter().enumerate() {
                            acc += src[y * src_stride + start + k] * coeff;
                        }
                        dst[y * dst_stride + x] = acc;
                    }
                }
            }
            2 => {
                for y in 0..rows {
                    let src_row = &src[y * src_stride..];
                    let dst_row = &mut dst[y * dst_stride..];
                    for x in 0..dst_width {
                        let start = kernel.starts[x];
                        let coeffs = &kernel.weights[x * taps..(x + 1) * taps];
                        // SAFETY: the tap window and the destination pixel are inside their rows.
                        unsafe {
                            let mut acc = _mm_setzero_ps();
                            for (k, &coeff) in coeffs.iter().enumerate() {
                                let offset = (start + k) * 2;
                                let value = _mm_castsi128_ps(_mm_loadl_epi64(src_row.as_ptr().add(offset) as *const __m128i));
                                acc = _mm_fmadd_ps(value, _mm_set1_ps(coeff), acc);
                            }
                            _mm_storel_epi64(dst_row.as_mut_ptr().add(x * 2) as *mut __m128i, _mm_castps_si128(acc));
                        }
                    }
                }
            }
            3 => {
                let mask3 = _mm_setr_epi32(-1, -1, -1, 0);
                for y in 0..rows {
                    let src_row = &src[y * src_stride..];
                    let dst_row = &mut dst[y * dst_stride..];
                    for x in 0..dst_width {
                        let start = kernel.starts[x];
                        let coeffs = &kernel.weights[x * taps..(x + 1) * taps];
                        let mut acc = _mm_setzero_ps();
                        for (k, &coeff) in coeffs.iter().enumerate() {
                            let offset = (start + k) * 3;
                            // SAFETY: the tap window is inside the source row; lane 3 is masked off.
                            let value = unsafe { _mm_maskload_ps(src_row.as_ptr().add(offset), mask3) };
                            acc = _mm_fmadd_ps(value, _mm_set1_ps(coeff), acc);
                        }
                        // SAFETY: the destination pixel is inside the destination row; lane 3 is masked off.
                        unsafe { _mm_maskstore_ps(dst_row.as_mut_ptr().add(x * 3), mask3, acc) };
                    }
                }
            }
            4 => {
                for y in 0..rows {
                    let src_row = &src[y * src_stride..];
                    let dst_row = &mut dst[y * dst_stride..];
                    for x in 0..dst_width {
                        let start = kernel.starts[x];
                        let coeffs = &kernel.weights[x * taps..(x + 1) * taps];
                        // SAFETY: the tap window and the destination pixel are inside their rows.
                        unsafe {
                            let mut acc = _mm_setzero_ps();
                            for (k, &coeff) in coeffs.iter().enumerate() {
                                let offset = (start + k) * 4;
                                let value = _mm_loadu_ps(src_row.as_ptr().add(offset));
                                acc = _mm_fmadd_ps(value, _mm_set1_ps(coeff), acc);
                            }
                            _mm_storeu_ps(dst_row.as_mut_ptr().add(x * 4), acc);
                        }
                    }
                }
            }
            _ => {
                for y in 0..rows {
                    let src_row = &src[y * src_stride..];
                    let dst_row = &mut dst[y * dst_stride..];
                    for x in 0..dst_width {
                        let start = kernel.starts[x];
                        let coeffs = &kernel.weights[x * taps..(x + 1) * taps];
                        let mut acc = [0.0f32; 4];
                        for (k, &coeff) in coeffs.iter().enumerate() {
                            let offset = (start + k) * C;
                            for (value, &source) in acc[..C].iter_mut().zip(&src_row[offset..offset + C]) {
                                *value += source * coeff;
                            }
                        }
                        dst_row[x * C..(x + 1) * C].copy_from_slice(&acc[..C]);
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) fn vertical_f32<const C: usize>(
        src: &[f32],
        src_stride: usize,
        dst: &mut [f32],
        y_start: usize,
        y_count: usize,
        kernel: &AxisKernel,
        source_start: usize,
    ) {
        let row_len = src_stride;
        let taps = kernel.taps;
        for local_y in 0..y_count {
            let y = y_start + local_y;
            let start = kernel.starts[y] - source_start;
            let coeffs = &kernel.weights[y * taps..(y + 1) * taps];
            let dst_row = &mut dst[local_y * row_len..(local_y + 1) * row_len];
            let mut x = 0usize;
            while x + 8 <= row_len {
                // SAFETY: 8 source floats per tap and 8 destination floats are in range.
                unsafe {
                    let mut acc = _mm256_setzero_ps();
                    for (k, &coeff) in coeffs.iter().enumerate() {
                        let value = _mm256_loadu_ps(src.as_ptr().add((start + k) * src_stride + x));
                        acc = _mm256_fmadd_ps(value, _mm256_set1_ps(coeff), acc);
                    }
                    _mm256_storeu_ps(dst_row.as_mut_ptr().add(x), acc);
                }
                x += 8;
            }
            for (offset, dst_value) in dst_row[x..].iter_mut().enumerate() {
                let mut acc = 0.0f32;
                for (k, &coeff) in coeffs.iter().enumerate() {
                    acc += src[(start + k) * src_stride + x + offset] * coeff;
                }
                *dst_value = acc;
            }
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    #[expect(clippy::too_many_arguments, reason = "mirrors the scalar u8 vertical kernel signature")]
    pub(super) fn vertical_u8_to_f32(
        src: &[u8],
        src_stride: usize,
        row_len: usize,
        dst: &mut [f32],
        dst_stride: usize,
        y_start: usize,
        y_count: usize,
        kernel: &AxisKernel,
        source_start: usize,
    ) {
        let taps = kernel.taps;
        let scale = 1.0 / ((1u32 << kernel.precision) as f32 * 255.0);
        for local_y in 0..y_count {
            let y = y_start + local_y;
            let start = kernel.starts[y] - source_start;
            let coeffs = &kernel.quantized[y * taps..(y + 1) * taps];
            let direct_start = local_y * dst_stride;
            let dst_row = &mut dst[direct_start..direct_start + row_len];
            let mut x = 0usize;
            while x + 8 <= row_len {
                // SAFETY: 8 source bytes per tap and 8 destination floats are in range.
                unsafe {
                    let mut acc = _mm256_setzero_si256();
                    for (k, &coeff) in coeffs.iter().enumerate() {
                        let bytes = _mm_loadl_epi64(src.as_ptr().add((start + k) * src_stride + x) as *const __m128i);
                        let wide = _mm256_cvtepu8_epi32(bytes);
                        acc = _mm256_add_epi32(acc, _mm256_mullo_epi32(wide, _mm256_set1_epi32(i32::from(coeff))));
                    }
                    let floats = _mm256_mul_ps(_mm256_cvtepi32_ps(acc), _mm256_set1_ps(scale));
                    _mm256_storeu_ps(dst_row.as_mut_ptr().add(x), floats);
                }
                x += 8;
            }
            for (offset, dst_value) in dst_row[x..].iter_mut().enumerate() {
                let mut acc = 0i32;
                for (k, &coeff) in coeffs.iter().enumerate() {
                    acc += i32::from(src[(start + k) * src_stride + x + offset]) * i32::from(coeff);
                }
                *dst_value = acc as f32 * scale;
            }
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) fn multiply_alpha_f32(values: &mut [f32], channels: usize) {
        let alpha_index = channels - 1;
        match channels {
            4 => {
                let mask = _mm_setr_ps(1.0, 1.0, 1.0, -1.0);
                for pixel in values.as_chunks_mut::<4>().0 {
                    // SAFETY: each chunk holds one full pixel.
                    unsafe {
                        let value = _mm_loadu_ps(pixel.as_ptr());
                        let alpha = _mm_shuffle_ps(value, value, 0xFF);
                        let scaled = _mm_mul_ps(value, alpha);
                        _mm_storeu_ps(pixel.as_mut_ptr(), _mm_blendv_ps(scaled, value, mask));
                    }
                }
            }
            2 => {
                let mask = _mm_setr_ps(1.0, -1.0, 0.0, 0.0);
                for pixel in values.as_chunks_mut::<2>().0 {
                    // SAFETY: each chunk holds one full pixel; only two floats are read and written.
                    unsafe {
                        let value = _mm_castsi128_ps(_mm_loadl_epi64(pixel.as_ptr() as *const __m128i));
                        let alpha = _mm_shuffle_ps(value, value, 0x55);
                        let scaled = _mm_mul_ps(value, alpha);
                        let result = _mm_blendv_ps(scaled, value, mask);
                        _mm_storel_epi64(pixel.as_mut_ptr() as *mut __m128i, _mm_castps_si128(result));
                    }
                }
            }
            _ => {
                for pixel in values.chunks_exact_mut(channels) {
                    let alpha = pixel[alpha_index];
                    for value in &mut pixel[..alpha_index] {
                        *value *= alpha;
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) fn divide_alpha_f32(values: &mut [f32], channels: usize) {
        let alpha_index = channels - 1;
        match channels {
            4 => {
                let mask = _mm_setr_ps(1.0, 1.0, 1.0, -1.0);
                for pixel in values.as_chunks_mut::<4>().0 {
                    // SAFETY: each chunk holds one full pixel.
                    unsafe {
                        let value = _mm_loadu_ps(pixel.as_ptr());
                        let alpha = _mm_shuffle_ps(value, value, 0xFF);
                        let zero = _mm_setzero_ps();
                        let is_zero = _mm_cmp_ps(alpha, zero, _CMP_EQ_OQ);
                        let scaled = _mm_div_ps(value, alpha);
                        let scaled = _mm_andnot_ps(is_zero, scaled);
                        _mm_storeu_ps(pixel.as_mut_ptr(), _mm_blendv_ps(scaled, value, mask));
                    }
                }
            }
            2 => {
                let mask = _mm_setr_ps(1.0, -1.0, 0.0, 0.0);
                for pixel in values.as_chunks_mut::<2>().0 {
                    // SAFETY: each chunk holds one full pixel; only two floats are read and written.
                    unsafe {
                        let value = _mm_castsi128_ps(_mm_loadl_epi64(pixel.as_ptr() as *const __m128i));
                        let alpha = _mm_shuffle_ps(value, value, 0x55);
                        let zero = _mm_setzero_ps();
                        let is_zero = _mm_cmp_ps(alpha, zero, _CMP_EQ_OQ);
                        let scaled = _mm_div_ps(value, alpha);
                        let scaled = _mm_andnot_ps(is_zero, scaled);
                        let result = _mm_blendv_ps(scaled, value, mask);
                        _mm_storel_epi64(pixel.as_mut_ptr() as *mut __m128i, _mm_castps_si128(result));
                    }
                }
            }
            _ => {
                for pixel in values.chunks_exact_mut(channels) {
                    let alpha = pixel[alpha_index];
                    if alpha == 0.0 {
                        for value in &mut pixel[..alpha_index] {
                            *value = 0.0;
                        }
                    } else {
                        for value in &mut pixel[..alpha_index] {
                            *value /= alpha;
                        }
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    unsafe fn round_half_away(value: __m128) -> __m128 {
        let sign_mask = _mm_set1_ps(-0.0);
        let half = _mm_set1_ps(0.5);
        let one = _mm_set1_ps(1.0);
        let sign = _mm_and_ps(value, sign_mask);
        let abs = _mm_andnot_ps(sign_mask, value);
        let floor = _mm_floor_ps(abs);
        let frac = _mm_sub_ps(abs, floor);
        let up = _mm_cmp_ps(frac, half, _CMP_GE_OQ);
        let rounded = _mm_add_ps(floor, _mm_and_ps(up, one));
        _mm_or_ps(rounded, sign)
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    fn divide255(x: __m256i) -> __m256i {
        let t = _mm256_add_epi16(x, _mm256_set1_epi16(127));
        let hi = _mm256_srli_epi16(t, 8);
        let s = _mm256_add_epi16(_mm256_add_epi16(t, hi), _mm256_set1_epi16(1));
        _mm256_srli_epi16(s, 8)
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    pub(super) fn multiply_alpha_u8_rows(src: &[u8], src_stride: usize, dst: &mut [u8], row_len: usize, height: usize, channels: usize) {
        const ALPHA4: [i8; 32] =
            [3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15, 19, 19, 19, 19, 23, 23, 23, 23, 27, 27, 27, 27, 31, 31, 31, 31];
        const MASK4: [i8; 32] =
            [-1, -1, -1, 0, -1, -1, -1, 0, -1, -1, -1, 0, -1, -1, -1, 0, -1, -1, -1, 0, -1, -1, -1, 0, -1, -1, -1, 0, -1, -1, -1, 0];
        const ALPHA2: [i8; 32] =
            [1, 1, 3, 3, 5, 5, 7, 7, 9, 9, 11, 11, 13, 13, 15, 15, 17, 17, 19, 19, 21, 21, 23, 23, 25, 25, 27, 27, 29, 29, 31, 31];
        const MASK2: [i8; 32] =
            [-1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0, -1, 0];
        let alpha_index = channels - 1;
        for y in 0..height {
            let source_row = &src[y * src_stride..y * src_stride + row_len];
            let dst_row = &mut dst[y * row_len..(y + 1) * row_len];
            let pixels = row_len / channels;
            match channels {
                4 => {
                    let (a4, m4) = unsafe {
                        (_mm256_loadu_si256(ALPHA4.as_ptr() as *const __m256i), _mm256_loadu_si256(MASK4.as_ptr() as *const __m256i))
                    };
                    let mut i = 0;
                    while i + 8 <= pixels {
                        // SAFETY: 32 source bytes and 32 destination bytes are inside their rows.
                        unsafe {
                            let v = _mm256_loadu_si256(source_row.as_ptr().add(i * 4) as *const __m256i);
                            let alpha = _mm256_shuffle_epi8(v, a4);
                            let m = _mm256_blendv_epi8(_mm256_set1_epi8(-1), alpha, m4);
                            let zero = _mm256_setzero_si256();
                            let vlo = _mm256_unpacklo_epi8(v, zero);
                            let vhi = _mm256_unpackhi_epi8(v, zero);
                            let mlo = _mm256_unpacklo_epi8(m, zero);
                            let mhi = _mm256_unpackhi_epi8(m, zero);
                            let qlo = divide255(_mm256_mullo_epi16(vlo, mlo));
                            let qhi = divide255(_mm256_mullo_epi16(vhi, mhi));
                            let packed = _mm256_packus_epi16(qlo, qhi);
                            _mm256_storeu_si256(dst_row.as_mut_ptr().add(i * 4) as *mut __m256i, packed);
                        }
                        i += 8;
                    }
                    while i < pixels {
                        let source = &source_row[i * 4..i * 4 + 4];
                        let target = &mut dst_row[i * 4..i * 4 + 4];
                        let alpha = u32::from(source[3]);
                        for channel in 0..3 {
                            target[channel] = ((u32::from(source[channel]) * alpha + 127) / 255) as u8;
                        }
                        target[3] = source[3];
                        i += 1;
                    }
                }
                2 => {
                    let (a2, m2) = unsafe {
                        (_mm256_loadu_si256(ALPHA2.as_ptr() as *const __m256i), _mm256_loadu_si256(MASK2.as_ptr() as *const __m256i))
                    };
                    let mut i = 0;
                    while i + 16 <= pixels {
                        // SAFETY: 32 source bytes and 32 destination bytes are inside their rows.
                        unsafe {
                            let v = _mm256_loadu_si256(source_row.as_ptr().add(i * 2) as *const __m256i);
                            let alpha = _mm256_shuffle_epi8(v, a2);
                            let m = _mm256_blendv_epi8(_mm256_set1_epi8(-1), alpha, m2);
                            let zero = _mm256_setzero_si256();
                            let vlo = _mm256_unpacklo_epi8(v, zero);
                            let vhi = _mm256_unpackhi_epi8(v, zero);
                            let mlo = _mm256_unpacklo_epi8(m, zero);
                            let mhi = _mm256_unpackhi_epi8(m, zero);
                            let qlo = divide255(_mm256_mullo_epi16(vlo, mlo));
                            let qhi = divide255(_mm256_mullo_epi16(vhi, mhi));
                            let packed = _mm256_packus_epi16(qlo, qhi);
                            _mm256_storeu_si256(dst_row.as_mut_ptr().add(i * 2) as *mut __m256i, packed);
                        }
                        i += 16;
                    }
                    while i < pixels {
                        let source = &source_row[i * 2..i * 2 + 2];
                        let target = &mut dst_row[i * 2..i * 2 + 2];
                        let alpha = u32::from(source[1]);
                        target[0] = ((u32::from(source[0]) * alpha + 127) / 255) as u8;
                        target[1] = source[1];
                        i += 1;
                    }
                }
                _ => {
                    for (source, target) in source_row.chunks_exact(channels).zip(dst_row.chunks_exact_mut(channels)) {
                        let alpha = u32::from(source[alpha_index]);
                        for channel in 0..alpha_index {
                            target[channel] = ((u32::from(source[channel]) * alpha + 127) / 255) as u8;
                        }
                        target[alpha_index] = source[alpha_index];
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx2", enable = "fma")]
    #[expect(clippy::too_many_arguments, reason = "mirrors the scalar resize strip kernel signature")]
    pub(super) unsafe fn horizontal_store_u8<const C: usize>(
        src: &[f32],
        src_stride: usize,
        dst: *mut u8,
        dst_stride: usize,
        rows: usize,
        dst_width: usize,
        kernel: &AxisKernel,
        need_alpha: bool,
    ) {
        let taps = kernel.taps;
        let scale = Dtype::U8.full_scale() as f32;
        let scale_vec = _mm_set1_ps(scale);
        let zero = _mm_setzero_ps();
        if C == 1 {
            let row_offsets = _mm256_setr_epi32(
                0,
                src_stride as i32,
                (2 * src_stride) as i32,
                (3 * src_stride) as i32,
                (4 * src_stride) as i32,
                (5 * src_stride) as i32,
                (6 * src_stride) as i32,
                (7 * src_stride) as i32,
            );
            let mut y = 0usize;
            while y + 8 <= rows {
                for x in 0..dst_width {
                    let start = kernel.starts[x];
                    let coeffs = &kernel.weights[x * taps..(x + 1) * taps];
                    let mut acc = _mm256_setzero_ps();
                    for (k, &coeff) in coeffs.iter().enumerate() {
                        // SAFETY: the tap window and eight source rows are inside the padded source buffer.
                        let values = unsafe {
                            let base = src.as_ptr().add(y * src_stride + start + k);
                            _mm256_i32gather_ps(base, row_offsets, 4)
                        };
                        acc = _mm256_fmadd_ps(values, _mm256_set1_ps(coeff), acc);
                    }
                    let mut values = [0.0f32; 8];
                    // SAFETY: `values` holds eight floats.
                    unsafe { _mm256_storeu_ps(values.as_mut_ptr(), acc) };
                    for (lane, value) in values.iter().enumerate() {
                        let encoded = (*value * scale).round().clamp(0.0, scale) as u8;
                        // SAFETY: the destination row and column are inside the destination buffer.
                        unsafe { *dst.add((y + lane) * dst_stride + x) = encoded };
                    }
                }
                y += 8;
            }
            for y in y..rows {
                let source_row = &src[y * src_stride..y * src_stride + src_stride];
                let destination_row = unsafe { dst.add(y * dst_stride) };
                for x in 0..dst_width {
                    let start = kernel.starts[x];
                    let coeffs = &kernel.weights[x * taps..(x + 1) * taps];
                    let mut acc = 0.0f32;
                    for (k, &coeff) in coeffs.iter().enumerate() {
                        acc += source_row[start + k] * coeff;
                    }
                    let encoded = (acc * scale).round().clamp(0.0, scale) as u8;
                    // SAFETY: the destination row and column are inside the destination buffer.
                    unsafe { *destination_row.add(x) = encoded };
                }
            }
            return;
        }
        for y in 0..rows {
            let source_row = &src[y * src_stride..y * src_stride + src_stride];
            let destination_row = unsafe { dst.add(y * dst_stride) };
            for x in 0..dst_width {
                let start = kernel.starts[x];
                let coeffs = &kernel.weights[x * taps..(x + 1) * taps];
                match C {
                    3 => {
                        let mask3 = _mm_setr_epi32(-1, -1, -1, 0);
                        // SAFETY: the tap window and the destination pixel are inside their rows; lane 3 is masked off.
                        unsafe {
                            let mut acc = _mm_setzero_ps();
                            for (k, &coeff) in coeffs.iter().enumerate() {
                                let offset = (start + k) * 3;
                                let value = _mm_maskload_ps(source_row.as_ptr().add(offset), mask3);
                                acc = _mm_fmadd_ps(value, _mm_set1_ps(coeff), acc);
                            }
                            let scaled = _mm_mul_ps(acc, scale_vec);
                            let rounded = round_half_away(scaled);
                            let clamped = _mm_min_ps(_mm_max_ps(rounded, zero), scale_vec);
                            let int = _mm_cvttps_epi32(clamped);
                            let packed = _mm_packus_epi16(_mm_packus_epi32(int, int), _mm_packus_epi32(int, int));
                            let value = _mm_cvtsi128_si32(packed) as u32;
                            (destination_row.add(x * 3) as *mut u16).write_unaligned(value as u16);
                            *destination_row.add(x * 3 + 2) = (value >> 16) as u8;
                        }
                    }
                    4 => {
                        // SAFETY: the tap window and the 4-byte destination pixel are inside their rows.
                        unsafe {
                            let mut acc = _mm_setzero_ps();
                            for (k, &coeff) in coeffs.iter().enumerate() {
                                let offset = (start + k) * 4;
                                acc = _mm_fmadd_ps(_mm_loadu_ps(source_row.as_ptr().add(offset)), _mm_set1_ps(coeff), acc);
                            }
                            if need_alpha {
                                let alpha = _mm_shuffle_ps(acc, acc, 0xFF);
                                let is_zero = _mm_cmp_ps(alpha, zero, _CMP_EQ_OQ);
                                let divided = _mm_div_ps(acc, alpha);
                                let divided_or_zero = _mm_blendv_ps(divided, zero, is_zero);
                                let lane3 = _mm_castsi128_ps(_mm_setr_epi32(0, 0, 0, -1));
                                acc = _mm_blendv_ps(divided_or_zero, acc, lane3);
                            }
                            let scaled = _mm_mul_ps(acc, scale_vec);
                            let rounded = round_half_away(scaled);
                            let clamped = _mm_min_ps(_mm_max_ps(rounded, zero), scale_vec);
                            let int = _mm_cvttps_epi32(clamped);
                            let packed = _mm_packus_epi16(_mm_packus_epi32(int, int), _mm_packus_epi32(int, int));
                            let value = _mm_cvtsi128_si32(packed) as u32;
                            (destination_row.add(x * 4) as *mut u32).write_unaligned(value);
                        }
                    }
                    2 => {
                        // SAFETY: the tap window and the 2-byte destination pixel are inside their rows.
                        unsafe {
                            let mut acc = _mm_setzero_ps();
                            for (k, &coeff) in coeffs.iter().enumerate() {
                                let offset = (start + k) * 2;
                                let value = _mm_castsi128_ps(_mm_loadl_epi64(source_row.as_ptr().add(offset) as *const __m128i));
                                acc = _mm_fmadd_ps(value, _mm_set1_ps(coeff), acc);
                            }
                            if need_alpha {
                                let alpha = _mm_shuffle_ps(acc, acc, 0x55);
                                let is_zero = _mm_cmp_ps(alpha, zero, _CMP_EQ_OQ);
                                let divided = _mm_div_ps(acc, alpha);
                                let divided_or_zero = _mm_blendv_ps(divided, zero, is_zero);
                                let lane1 = _mm_castsi128_ps(_mm_setr_epi32(0, -1, 0, 0));
                                acc = _mm_blendv_ps(divided_or_zero, acc, lane1);
                            }
                            let scaled = _mm_mul_ps(acc, scale_vec);
                            let rounded = round_half_away(scaled);
                            let clamped = _mm_min_ps(_mm_max_ps(rounded, zero), scale_vec);
                            let int = _mm_cvttps_epi32(clamped);
                            let packed = _mm_packus_epi16(_mm_packus_epi32(int, int), _mm_packus_epi32(int, int));
                            let value = _mm_cvtsi128_si32(packed) as u16;
                            (destination_row.add(x * 2) as *mut u16).write_unaligned(value);
                        }
                    }
                    _ => {
                        let mut acc = [0.0f32; 4];
                        for (k, &coeff) in coeffs.iter().enumerate() {
                            let offset = (start + k) * C;
                            for channel in 0..C {
                                acc[channel] += source_row[offset + channel] * coeff;
                            }
                        }
                        if need_alpha && (C == 2 || C == 4) {
                            let alpha = acc[C - 1];
                            if alpha == 0.0 {
                                for value in &mut acc[..C - 1] {
                                    *value = 0.0;
                                }
                            } else {
                                for value in &mut acc[..C - 1] {
                                    *value /= alpha;
                                }
                            }
                        }
                        for (channel, value) in acc.iter().enumerate().take(C) {
                            let encoded = (value * scale).round().clamp(0.0, scale) as u8;
                            // SAFETY: `x`, `channel`, and `y` are inside the destination row.
                            unsafe { *destination_row.add(x * C + channel) = encoded };
                        }
                    }
                }
            }
        }
    }
    #[target_feature(enable = "avx2", enable = "fma")]
    #[expect(clippy::too_many_arguments, reason = "nearest kernel carries row offsets and layout strides")]
    pub(super) unsafe fn nearest_rows(
        src: *const u8,
        dst: *mut u8,
        dst_stride: usize,
        y_start: usize,
        y_count: usize,
        pixel_bytes: usize,
        x_offsets: &[i32],
        y_sources: &[usize],
    ) {
        let width = x_offsets.len();
        for (row_offset, &source_offset) in y_sources[y_start..y_start + y_count].iter().enumerate() {
            let y = y_start + row_offset;
            // SAFETY: the source row offset and destination row lie inside their buffers.
            let source_row = unsafe { src.add(source_offset) };
            // SAFETY: the destination row lies inside the destination buffer.
            let target_row = unsafe { dst.add(y * dst_stride) };
            if pixel_bytes == 4 {
                let mut x = 0usize;
                while x + 8 <= width {
                    // SAFETY: eight source pixel offsets and eight destination pixels are in range.
                    unsafe {
                        let index = _mm256_loadu_si256(x_offsets.as_ptr().add(x) as *const __m256i);
                        let gathered = _mm256_i32gather_epi32(source_row as *const i32, index, 1);
                        _mm256_storeu_si256(target_row.add(x * 4) as *mut __m256i, gathered);
                    }
                    x += 8;
                }
                while x < width {
                    // SAFETY: the source pixel offset and destination pixel are in range.
                    unsafe {
                        let offset = x_offsets[x] as usize;
                        let value = (source_row.add(offset) as *const u32).read_unaligned();
                        (target_row.add(x * 4) as *mut u32).write_unaligned(value);
                    }
                    x += 1;
                }
            } else {
                let mut x = 0usize;
                while x + 4 <= width {
                    // SAFETY: four source pixel offsets and four destination pixels are in range.
                    unsafe {
                        let index = _mm_loadu_si128(x_offsets.as_ptr().add(x) as *const __m128i);
                        let gathered = _mm256_i32gather_epi64(source_row as *const i64, index, 1);
                        _mm256_storeu_si256(target_row.add(x * 8) as *mut __m256i, gathered);
                    }
                    x += 4;
                }
                while x < width {
                    // SAFETY: the source pixel offset and destination pixel are in range.
                    unsafe {
                        let offset = x_offsets[x] as usize;
                        let value = (source_row.add(offset) as *const u64).read_unaligned();
                        (target_row.add(x * 8) as *mut u64).write_unaligned(value);
                    }
                    x += 1;
                }
            }
        }
    }
}

pub(super) fn horizontal_f32<const C: usize>(
    src: &[f32],
    src_stride: usize,
    dst: &mut [f32],
    rows: usize,
    dst_width: usize,
    kernel: &AxisKernel,
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if available() {
        // SAFETY: the caller guarantees the slices match the kernel geometry.
        unsafe { kernels::horizontal_f32::<C>(src, src_stride, dst, rows, dst_width, kernel) };
        return;
    }
    super::scalar::horizontal_f32::<C>(src, src_stride, dst, rows, dst_width, kernel);
}

pub(super) fn vertical_f32<const C: usize>(
    src: &[f32],
    src_stride: usize,
    dst: &mut [f32],
    y_start: usize,
    y_count: usize,
    kernel: &AxisKernel,
    source_start: usize,
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if available() {
        // SAFETY: the caller guarantees the slices match the kernel geometry.
        unsafe { kernels::vertical_f32::<C>(src, src_stride, dst, y_start, y_count, kernel, source_start) };
        return;
    }
    super::scalar::vertical_f32::<C>(src, src_stride, dst, y_start, y_count, kernel, source_start);
}

#[expect(clippy::too_many_arguments, reason = "mirrors the scalar u8 vertical kernel signature")]
pub(super) fn vertical_u8_to_f32(
    src: &[u8],
    src_stride: usize,
    row_len: usize,
    dst: &mut [f32],
    dst_stride: usize,
    y_start: usize,
    y_count: usize,
    kernel: &AxisKernel,
    source_start: usize,
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if available() {
        // SAFETY: the caller guarantees the slices match the kernel geometry.
        unsafe { kernels::vertical_u8_to_f32(src, src_stride, row_len, dst, dst_stride, y_start, y_count, kernel, source_start) };
        return;
    }
    super::scalar::vertical_u8_to_f32(src, src_stride, row_len, dst, dst_stride, y_start, y_count, kernel, source_start);
}

pub(super) fn multiply_alpha_f32(values: &mut [f32], channels: usize) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if available() {
        // SAFETY: the caller guarantees `values` holds whole pixels.
        unsafe { kernels::multiply_alpha_f32(values, channels) };
        return;
    }
    super::scalar::multiply_alpha_f32(values, channels);
}

pub(super) fn divide_alpha_f32(values: &mut [f32], channels: usize) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if available() {
        // SAFETY: the caller guarantees `values` holds whole pixels.
        unsafe { kernels::divide_alpha_f32(values, channels) };
        return;
    }
    super::scalar::divide_alpha_f32(values, channels);
}

pub(super) fn multiply_alpha_u8_rows(src: &[u8], src_stride: usize, dst: &mut [u8], row_len: usize, height: usize, channels: usize) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if available() {
        // SAFETY: the caller guarantees the rows match the layout geometry.
        unsafe { kernels::multiply_alpha_u8_rows(src, src_stride, dst, row_len, height, channels) };
        return;
    }
    super::scalar::multiply_alpha_u8_rows(src, src_stride, dst, row_len, height, channels);
}

#[expect(clippy::too_many_arguments, reason = "mirrors the scalar resize strip kernel signature")]
pub(super) unsafe fn horizontal_store_u8<const C: usize>(
    src: &[f32],
    src_stride: usize,
    dst: *mut u8,
    dst_stride: usize,
    rows: usize,
    dst_width: usize,
    kernel: &AxisKernel,
    need_alpha: bool,
) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if available() {
        // SAFETY: the caller guarantees the slices and destination match the kernel geometry.
        unsafe { kernels::horizontal_store_u8::<C>(src, src_stride, dst, dst_stride, rows, dst_width, kernel, need_alpha) };
        return;
    }
    // SAFETY: the caller guarantees the slices and destination match the kernel geometry.
    unsafe {
        crate::resize::scalar::horizontal_store_u8::<C>(src, src_stride, dst, dst_stride, rows, dst_width, kernel, need_alpha);
    }
}

pub(super) fn nearest_plane(src: &[u8], src_layout: Layout, dst: *mut u8, dst_layout: Layout) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if available() {
        let width = dst_layout.width() as usize;
        let height = dst_layout.height() as usize;
        let src_width = src_layout.width() as usize;
        let src_height = src_layout.height() as usize;
        let pixel_bytes = src_layout.row_bytes() / src_width;
        if matches!(pixel_bytes, 4 | 8) && src_layout.row_bytes() <= i32::MAX as usize {
            let x_offsets: Vec<i32> =
                super::scalar::nearest_offsets(src_width, width).into_iter().map(|offset| (offset * pixel_bytes) as i32).collect();
            let y_sources: Vec<usize> =
                (0..height).map(|y| super::scalar::nearest_index(y, src_height, height) * src_layout.stride_bytes()).collect();
            let dst_addr = dst as usize;
            if super::should_parallel(height * width, 1) {
                (0..height).into_par_iter().for_each(|y| {
                    // SAFETY: the layouts guarantee the row offsets and buffers are valid.
                    unsafe {
                        kernels::nearest_rows(
                            src.as_ptr(),
                            dst_addr as *mut u8,
                            dst_layout.stride_bytes(),
                            y,
                            1,
                            pixel_bytes,
                            &x_offsets,
                            &y_sources,
                        )
                    };
                });
            } else {
                // SAFETY: the layouts guarantee the row offsets and buffers are valid.
                unsafe {
                    kernels::nearest_rows(src.as_ptr(), dst, dst_layout.stride_bytes(), 0, height, pixel_bytes, &x_offsets, &y_sources)
                };
            }
            return;
        }
    }
    // SAFETY: the caller guarantees both plane buffers match their layouts.
    unsafe { super::scalar::nearest_plane(src, src_layout, dst, dst_layout) };
}
