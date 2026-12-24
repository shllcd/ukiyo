use std::sync::OnceLock;

use ukiyo_image::{Dtype, Layout};

use super::kernel::AxisKernel;

pub(super) fn available() -> bool {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        static AVAILABLE: OnceLock<bool> = OnceLock::new();
        *AVAILABLE.get_or_init(|| {
            std::arch::is_x86_feature_detected!("avx512f")
                && std::arch::is_x86_feature_detected!("avx512bw")
                && std::arch::is_x86_feature_detected!("avx512vl")
        })
    }
    #[cfg(not(any(target_arch = "x86", target_arch = "x86_64")))]
    false
}

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod kernels {
    use std::arch::x86_64::*;

    use super::{AxisKernel, Dtype};

    const ALPHA4_512: [i8; 64] = [
        3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15, 3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15, 3, 3, 3, 3, 7, 7,
        7, 7, 11, 11, 11, 11, 15, 15, 15, 15, 3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15,
    ];
    const ALPHA2_512: [i8; 64] = [
        1, 1, 3, 3, 5, 5, 7, 7, 9, 9, 11, 11, 13, 13, 15, 15, 1, 1, 3, 3, 5, 5, 7, 7, 9, 9, 11, 11, 13, 13, 15, 15, 1, 1, 3, 3, 5, 5, 7, 7,
        9, 9, 11, 11, 13, 13, 15, 15, 1, 1, 3, 3, 5, 5, 7, 7, 9, 9, 11, 11, 13, 13, 15, 15,
    ];

    #[inline(always)]
    fn group_mask(lanes: usize) -> __mmask16 {
        if lanes >= 16 { 0xFFFF } else { ((1u32 << lanes) - 1) as __mmask16 }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    fn round_half_away(value: __m512) -> __m512 {
        let sign_mask = _mm512_set1_epi32(i32::MIN);
        let half = _mm512_set1_ps(0.5);
        let one = _mm512_set1_ps(1.0);
        let bits = _mm512_castps_si512(value);
        let sign = _mm512_and_si512(bits, sign_mask);
        let abs = _mm512_castsi512_ps(_mm512_andnot_si512(sign_mask, bits));
        let floor = _mm512_roundscale_ps::<{ _MM_FROUND_TO_NEG_INF | _MM_FROUND_NO_EXC }>(abs);
        let frac = _mm512_sub_ps(abs, floor);
        let up = _mm512_cmp_ps_mask::<_CMP_GE_OQ>(frac, half);
        let rounded = _mm512_add_ps(floor, _mm512_maskz_mov_ps(up, one));
        _mm512_castsi512_ps(_mm512_or_si512(_mm512_castps_si512(rounded), sign))
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    fn divide255(x: __m512i) -> __m512i {
        let t = _mm512_add_epi16(x, _mm512_set1_epi16(127));
        let hi = _mm512_srli_epi16(t, 8);
        let s = _mm512_add_epi16(_mm512_add_epi16(t, hi), _mm512_set1_epi16(1));
        _mm512_srli_epi16(s, 8)
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx2")]
    #[inline]
    fn load_pixel_lane<const C: usize>(ptr: *const f32) -> __m128 {
        match C {
            2 => unsafe { _mm_castsi128_ps(_mm_loadl_epi64(ptr.cast::<__m128i>())) },
            3 => unsafe { _mm_maskload_ps(ptr, _mm_setr_epi32(-1, -1, -1, 0)) },
            _ => unsafe { _mm_loadu_ps(ptr) },
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx2")]
    #[inline]
    unsafe fn store_pixel_lane<const C: usize>(ptr: *mut f32, value: __m128) {
        match C {
            2 => unsafe { _mm_storel_epi64(ptr.cast::<__m128i>(), _mm_castps_si128(value)) },
            3 => unsafe { _mm_maskstore_ps(ptr, _mm_setr_epi32(-1, -1, -1, 0), value) },
            _ => unsafe { _mm_storeu_ps(ptr, value) },
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx2")]
    fn horizontal_four<const C: usize>(src_row: *const f32, kernel: &AxisKernel, x0: usize) -> [__m128; 4] {
        let taps = kernel.taps;
        let s0 = kernel.starts[x0];
        let s1 = kernel.starts[x0 + 1];
        let s2 = kernel.starts[x0 + 2];
        let s3 = kernel.starts[x0 + 3];
        let mut a0 = _mm_setzero_ps();
        let mut a1 = _mm_setzero_ps();
        let mut a2 = _mm_setzero_ps();
        let mut a3 = _mm_setzero_ps();
        for k in 0..taps {
            let v0 = load_pixel_lane::<C>(unsafe { src_row.add((s0 + k) * C) });
            let v1 = load_pixel_lane::<C>(unsafe { src_row.add((s1 + k) * C) });
            let v2 = load_pixel_lane::<C>(unsafe { src_row.add((s2 + k) * C) });
            let v3 = load_pixel_lane::<C>(unsafe { src_row.add((s3 + k) * C) });
            a0 = _mm_fmadd_ps(v0, _mm_set1_ps(kernel.weights[x0 * taps + k]), a0);
            a1 = _mm_fmadd_ps(v1, _mm_set1_ps(kernel.weights[(x0 + 1) * taps + k]), a1);
            a2 = _mm_fmadd_ps(v2, _mm_set1_ps(kernel.weights[(x0 + 2) * taps + k]), a2);
            a3 = _mm_fmadd_ps(v3, _mm_set1_ps(kernel.weights[(x0 + 3) * taps + k]), a3);
        }
        [a0, a1, a2, a3]
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    fn apply_alpha_division<const C: usize>(acc: __m512, need_alpha: bool) -> __m512 {
        if !need_alpha || C == 1 || C == 3 {
            return acc;
        }
        let zero = _mm512_setzero_ps();
        let (alpha_index, non_alpha, alpha_lane) = if C == 4 {
            (_mm512_setr_epi32(3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15), 0x7777u32 as __mmask16, 0x8888u32 as __mmask16)
        } else {
            (_mm512_setr_epi32(1, 1, 1, 1, 5, 5, 5, 5, 9, 9, 9, 9, 13, 13, 13, 13), 0x1111u32 as __mmask16, 0x2222u32 as __mmask16)
        };
        let alpha = _mm512_permutexvar_ps(alpha_index, acc);
        let nonzero = _mm512_cmp_ps_mask::<_CMP_NEQ_OQ>(alpha, zero) & non_alpha;
        let divided = _mm512_maskz_div_ps(nonzero, acc, alpha);
        _mm512_mask_blend_ps(alpha_lane, divided, acc)
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx2")]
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
        if C == 1 {
            let gather_index = _mm512_setr_epi32(
                0,
                src_stride as i32,
                (2 * src_stride) as i32,
                (3 * src_stride) as i32,
                (4 * src_stride) as i32,
                (5 * src_stride) as i32,
                (6 * src_stride) as i32,
                (7 * src_stride) as i32,
                (8 * src_stride) as i32,
                (9 * src_stride) as i32,
                (10 * src_stride) as i32,
                (11 * src_stride) as i32,
                (12 * src_stride) as i32,
                (13 * src_stride) as i32,
                (14 * src_stride) as i32,
                (15 * src_stride) as i32,
            );
            let scatter_index = _mm512_setr_epi32(
                0,
                dst_stride as i32,
                (2 * dst_stride) as i32,
                (3 * dst_stride) as i32,
                (4 * dst_stride) as i32,
                (5 * dst_stride) as i32,
                (6 * dst_stride) as i32,
                (7 * dst_stride) as i32,
                (8 * dst_stride) as i32,
                (9 * dst_stride) as i32,
                (10 * dst_stride) as i32,
                (11 * dst_stride) as i32,
                (12 * dst_stride) as i32,
                (13 * dst_stride) as i32,
                (14 * dst_stride) as i32,
                (15 * dst_stride) as i32,
            );
            let mut y = 0usize;
            while y < rows {
                let count = (rows - y).min(16);
                let mask = group_mask(count);
                for x in 0..dst_width {
                    let start = kernel.starts[x];
                    let coeffs = &kernel.weights[x * taps..(x + 1) * taps];
                    let mut acc = _mm512_setzero_ps();
                    for (k, &coeff) in coeffs.iter().enumerate() {
                        // SAFETY: active lanes and the tap window are inside the source buffer.
                        let values = unsafe {
                            _mm512_mask_i32gather_ps::<4>(
                                _mm512_setzero_ps(),
                                mask,
                                gather_index,
                                src.as_ptr().add(y * src_stride + start + k),
                            )
                        };
                        acc = _mm512_fmadd_ps(values, _mm512_set1_ps(coeff), acc);
                    }
                    // SAFETY: active destination lanes are inside the destination buffer.
                    unsafe {
                        _mm512_mask_i32scatter_ps::<4>(dst.as_mut_ptr().add(y * dst_stride + x), mask, scatter_index, acc);
                    }
                }
                y += count;
            }
            return;
        }
        for y in 0..rows {
            let src_row = &src[y * src_stride..];
            let dst_row = &mut dst[y * dst_stride..];
            let mut x0 = 0usize;
            while x0 + 4 <= dst_width {
                let acc = horizontal_four::<C>(src_row.as_ptr(), kernel, x0);
                // SAFETY: `x0 + 4 <= dst_width` keeps the destination block in range.
                unsafe {
                    let pointer = dst_row.as_mut_ptr().add(x0 * C);
                    store_pixel_lane::<C>(pointer, acc[0]);
                    store_pixel_lane::<C>(pointer.add(C), acc[1]);
                    store_pixel_lane::<C>(pointer.add(2 * C), acc[2]);
                    store_pixel_lane::<C>(pointer.add(3 * C), acc[3]);
                }
                x0 += 4;
            }
            for x in x0..dst_width {
                let start = kernel.starts[x];
                let coeffs = &kernel.weights[x * taps..(x + 1) * taps];
                let mut acc = [0.0f32; 4];
                for (k, &coeff) in coeffs.iter().enumerate() {
                    let offset = (start + k) * C;
                    for (value, &source) in acc[..C].iter_mut().zip(&src_row[offset..offset + C]) {
                        *value = source.mul_add(coeff, *value);
                    }
                }
                dst_row[x * C..(x + 1) * C].copy_from_slice(&acc[..C]);
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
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
            while x + 32 <= row_len {
                // SAFETY: 32 source floats per tap and 32 destination floats are in range.
                unsafe {
                    let mut acc0 = _mm512_setzero_ps();
                    let mut acc1 = _mm512_setzero_ps();
                    for (k, &coeff) in coeffs.iter().enumerate() {
                        let coeff_vec = _mm512_set1_ps(coeff);
                        let base = src.as_ptr().add((start + k) * src_stride + x);
                        acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(base), coeff_vec, acc0);
                        acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(base.add(16)), coeff_vec, acc1);
                    }
                    _mm512_storeu_ps(dst_row.as_mut_ptr().add(x), acc0);
                    _mm512_storeu_ps(dst_row.as_mut_ptr().add(x + 16), acc1);
                }
                x += 32;
            }
            while x + 16 <= row_len {
                // SAFETY: 16 source floats per tap and 16 destination floats are in range.
                unsafe {
                    let mut acc = _mm512_setzero_ps();
                    for (k, &coeff) in coeffs.iter().enumerate() {
                        let value = _mm512_loadu_ps(src.as_ptr().add((start + k) * src_stride + x));
                        acc = _mm512_fmadd_ps(value, _mm512_set1_ps(coeff), acc);
                    }
                    _mm512_storeu_ps(dst_row.as_mut_ptr().add(x), acc);
                }
                x += 16;
            }
            for (offset, dst_value) in dst_row[x..].iter_mut().enumerate() {
                let mut acc = 0.0f32;
                for (k, &coeff) in coeffs.iter().enumerate() {
                    acc = src[(start + k) * src_stride + x + offset].mul_add(coeff, acc);
                }
                *dst_value = acc;
            }
        }
        let _ = C;
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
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
            while x + 16 <= row_len {
                // SAFETY: 16 source bytes per tap and 16 destination floats are in range.
                unsafe {
                    let mut acc = _mm512_setzero_si512();
                    for (k, &coeff) in coeffs.iter().enumerate() {
                        let bytes = _mm_loadu_si128(src.as_ptr().add((start + k) * src_stride + x) as *const __m128i);
                        let wide = _mm512_cvtepu8_epi32(bytes);
                        acc = _mm512_add_epi32(acc, _mm512_mullo_epi32(wide, _mm512_set1_epi32(i32::from(coeff))));
                    }
                    let floats = _mm512_mul_ps(_mm512_cvtepi32_ps(acc), _mm512_set1_ps(scale));
                    _mm512_storeu_ps(dst_row.as_mut_ptr().add(x), floats);
                }
                x += 16;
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

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub(super) fn multiply_alpha_f32(values: &mut [f32], channels: usize) {
        let alpha_index = channels - 1;
        match channels {
            4 => {
                let alpha_idx = _mm512_setr_epi32(3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15);
                let pixels = values.len() / 4;
                let chunks = pixels / 4 * 4;
                for pixel in 0..chunks / 4 {
                    // SAFETY: four full pixels are in range.
                    unsafe {
                        let ptr = values.as_mut_ptr().add(pixel * 16);
                        let value = _mm512_loadu_ps(ptr);
                        let alpha = _mm512_permutexvar_ps(alpha_idx, value);
                        let scaled = _mm512_mul_ps(value, alpha);
                        _mm512_storeu_ps(ptr, _mm512_mask_blend_ps(0x8888, scaled, value));
                    }
                }
                for pixel in values[chunks * 4..].as_chunks_mut::<4>().0 {
                    let alpha = pixel[3];
                    for value in &mut pixel[..3] {
                        *value *= alpha;
                    }
                }
            }
            2 => {
                let alpha_idx = _mm512_setr_epi32(1, 1, 3, 3, 5, 5, 7, 7, 9, 9, 11, 11, 13, 13, 15, 15);
                let pixels = values.len() / 2;
                let chunks = pixels / 8 * 8;
                for pixel in 0..chunks / 8 {
                    // SAFETY: eight full pixels are in range.
                    unsafe {
                        let ptr = values.as_mut_ptr().add(pixel * 16);
                        let value = _mm512_loadu_ps(ptr);
                        let alpha = _mm512_permutexvar_ps(alpha_idx, value);
                        let scaled = _mm512_mul_ps(value, alpha);
                        _mm512_storeu_ps(ptr, _mm512_mask_blend_ps(0xAAAA, scaled, value));
                    }
                }
                for pixel in values[chunks * 2..].as_chunks_mut::<2>().0 {
                    let alpha = pixel[1];
                    pixel[0] *= alpha;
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

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub(super) fn divide_alpha_f32(values: &mut [f32], channels: usize) {
        let alpha_index = channels - 1;
        match channels {
            4 => {
                let alpha_idx = _mm512_setr_epi32(3, 3, 3, 3, 7, 7, 7, 7, 11, 11, 11, 11, 15, 15, 15, 15);
                let pixels = values.len() / 4;
                let chunks = pixels / 4 * 4;
                for pixel in 0..chunks / 4 {
                    // SAFETY: four full pixels are in range.
                    unsafe {
                        let ptr = values.as_mut_ptr().add(pixel * 16);
                        let value = _mm512_loadu_ps(ptr);
                        let alpha = _mm512_permutexvar_ps(alpha_idx, value);
                        let nonzero = _mm512_cmp_ps_mask::<_CMP_NEQ_OQ>(alpha, _mm512_setzero_ps()) & 0x7777;
                        let divided = _mm512_maskz_div_ps(nonzero, value, alpha);
                        _mm512_storeu_ps(ptr, _mm512_mask_blend_ps(0x8888, divided, value));
                    }
                }
                for pixel in values[chunks * 4..].as_chunks_mut::<4>().0 {
                    let alpha = pixel[3];
                    if alpha == 0.0 {
                        for value in &mut pixel[..3] {
                            *value = 0.0;
                        }
                    } else {
                        for value in &mut pixel[..3] {
                            *value /= alpha;
                        }
                    }
                }
            }
            2 => {
                let alpha_idx = _mm512_setr_epi32(1, 1, 3, 3, 5, 5, 7, 7, 9, 9, 11, 11, 13, 13, 15, 15);
                let pixels = values.len() / 2;
                let chunks = pixels / 8 * 8;
                for pixel in 0..chunks / 8 {
                    // SAFETY: eight full pixels are in range.
                    unsafe {
                        let ptr = values.as_mut_ptr().add(pixel * 16);
                        let value = _mm512_loadu_ps(ptr);
                        let alpha = _mm512_permutexvar_ps(alpha_idx, value);
                        let nonzero = _mm512_cmp_ps_mask::<_CMP_NEQ_OQ>(alpha, _mm512_setzero_ps()) & 0x5555;
                        let divided = _mm512_maskz_div_ps(nonzero, value, alpha);
                        _mm512_storeu_ps(ptr, _mm512_mask_blend_ps(0xAAAA, divided, value));
                    }
                }
                for pixel in values[chunks * 2..].as_chunks_mut::<2>().0 {
                    let alpha = pixel[1];
                    if alpha == 0.0 {
                        pixel[0] = 0.0;
                    } else {
                        pixel[0] /= alpha;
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

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub(super) fn multiply_alpha_u8_rows(src: &[u8], src_stride: usize, dst: &mut [u8], row_len: usize, height: usize, channels: usize) {
        let alpha_index = channels - 1;
        for y in 0..height {
            let source_row = &src[y * src_stride..y * src_stride + row_len];
            let dst_row = &mut dst[y * row_len..(y + 1) * row_len];
            let pixels = row_len / channels;
            match channels {
                4 => {
                    // SAFETY: `ALPHA4_512` holds 64 initialized bytes.
                    let alpha_shuffle = unsafe { _mm512_loadu_si512(ALPHA4_512.as_ptr().cast()) };
                    let ones = _mm512_set1_epi8(-1);
                    let mut i = 0usize;
                    while i + 16 <= pixels {
                        // SAFETY: 64 source bytes and 64 destination bytes are inside their rows.
                        unsafe {
                            let v = _mm512_loadu_si512(source_row.as_ptr().add(i * 4) as *const __m512i);
                            let alpha = _mm512_shuffle_epi8(v, alpha_shuffle);
                            let m = _mm512_mask_blend_epi8(0x8888_8888_8888_8888u64, alpha, ones);
                            let zero = _mm512_setzero_si512();
                            let vlo = _mm512_unpacklo_epi8(v, zero);
                            let vhi = _mm512_unpackhi_epi8(v, zero);
                            let mlo = _mm512_unpacklo_epi8(m, zero);
                            let mhi = _mm512_unpackhi_epi8(m, zero);
                            let qlo = divide255(_mm512_mullo_epi16(vlo, mlo));
                            let qhi = divide255(_mm512_mullo_epi16(vhi, mhi));
                            let packed = _mm512_packus_epi16(qlo, qhi);
                            _mm512_storeu_si512(dst_row.as_mut_ptr().add(i * 4) as *mut __m512i, packed);
                        }
                        i += 16;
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
                    // SAFETY: `ALPHA2_512` holds 64 initialized bytes.
                    let alpha_shuffle = unsafe { _mm512_loadu_si512(ALPHA2_512.as_ptr().cast()) };
                    let ones = _mm512_set1_epi8(-1);
                    let mut i = 0usize;
                    while i + 32 <= pixels {
                        // SAFETY: 64 source bytes and 64 destination bytes are inside their rows.
                        unsafe {
                            let v = _mm512_loadu_si512(source_row.as_ptr().add(i * 2) as *const __m512i);
                            let alpha = _mm512_shuffle_epi8(v, alpha_shuffle);
                            let m = _mm512_mask_blend_epi8(0xAAAA_AAAA_AAAA_AAAAu64, alpha, ones);
                            let zero = _mm512_setzero_si512();
                            let vlo = _mm512_unpacklo_epi8(v, zero);
                            let vhi = _mm512_unpackhi_epi8(v, zero);
                            let mlo = _mm512_unpacklo_epi8(m, zero);
                            let mhi = _mm512_unpackhi_epi8(m, zero);
                            let qlo = divide255(_mm512_mullo_epi16(vlo, mlo));
                            let qhi = divide255(_mm512_mullo_epi16(vhi, mhi));
                            let packed = _mm512_packus_epi16(qlo, qhi);
                            _mm512_storeu_si512(dst_row.as_mut_ptr().add(i * 2) as *mut __m512i, packed);
                        }
                        i += 32;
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

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx2")]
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
        let scale_vec = _mm512_set1_ps(scale);
        let zero = _mm512_setzero_ps();
        let max_vec = _mm512_set1_ps(scale);
        if C == 1 {
            let gather_index = _mm512_setr_epi32(
                0,
                src_stride as i32,
                (2 * src_stride) as i32,
                (3 * src_stride) as i32,
                (4 * src_stride) as i32,
                (5 * src_stride) as i32,
                (6 * src_stride) as i32,
                (7 * src_stride) as i32,
                (8 * src_stride) as i32,
                (9 * src_stride) as i32,
                (10 * src_stride) as i32,
                (11 * src_stride) as i32,
                (12 * src_stride) as i32,
                (13 * src_stride) as i32,
                (14 * src_stride) as i32,
                (15 * src_stride) as i32,
            );
            let mut y = 0usize;
            while y < rows {
                let count = (rows - y).min(16);
                let mask = group_mask(count);
                for x in 0..dst_width {
                    let start = kernel.starts[x];
                    let coeffs = &kernel.weights[x * taps..(x + 1) * taps];
                    let mut acc = _mm512_setzero_ps();
                    for (k, &coeff) in coeffs.iter().enumerate() {
                        // SAFETY: active lanes and the tap window are inside the padded source buffer.
                        let values = unsafe {
                            _mm512_mask_i32gather_ps::<4>(
                                _mm512_setzero_ps(),
                                mask,
                                gather_index,
                                src.as_ptr().add(y * src_stride + start + k),
                            )
                        };
                        acc = _mm512_fmadd_ps(values, _mm512_set1_ps(coeff), acc);
                    }
                    let rounded = round_half_away(_mm512_mul_ps(acc, scale_vec));
                    let clamped = _mm512_min_ps(_mm512_max_ps(rounded, zero), max_vec);
                    let bytes_vec = _mm512_cvtepi32_epi8(_mm512_cvttps_epi32(clamped));
                    let mut bytes = [0u8; 16];
                    // SAFETY: `bytes` holds 16 bytes.
                    unsafe { _mm_storeu_si128(bytes.as_mut_ptr().cast(), bytes_vec) };
                    for (lane, byte) in bytes.iter().enumerate().take(count) {
                        // SAFETY: the destination row and column are inside the destination buffer.
                        unsafe { *dst.add((y + lane) * dst_stride + x) = *byte };
                    }
                }
                y += count;
            }
            return;
        }
        let pack2 = _mm512_setr_epi32(0, 1, 4, 5, 8, 9, 12, 13, 0, 0, 0, 0, 0, 0, 0, 0);
        let pack3 = _mm512_setr_epi32(0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14, 0, 0, 0, 0);
        for y in 0..rows {
            let source_row = &src[y * src_stride..y * src_stride + src_stride];
            // SAFETY: `y` is inside the destination buffer's rows.
            let destination_row = unsafe { dst.add(y * dst_stride) };
            let mut x0 = 0usize;
            while x0 + 4 <= dst_width {
                let pieces = horizontal_four::<C>(source_row.as_ptr(), kernel, x0);
                let mut acc = _mm512_castps128_ps512(pieces[0]);
                acc = _mm512_insertf32x4::<1>(acc, pieces[1]);
                acc = _mm512_insertf32x4::<2>(acc, pieces[2]);
                acc = _mm512_insertf32x4::<3>(acc, pieces[3]);
                acc = apply_alpha_division::<C>(acc, need_alpha);
                let rounded = round_half_away(_mm512_mul_ps(acc, scale_vec));
                let clamped = _mm512_min_ps(_mm512_max_ps(rounded, zero), max_vec);
                let integers = _mm512_cvttps_epi32(clamped);
                let packed = match C {
                    2 => _mm512_permutexvar_epi32(pack2, integers),
                    3 => _mm512_permutexvar_epi32(pack3, integers),
                    _ => integers,
                };
                let bytes_vec = _mm512_cvtepi32_epi8(packed);
                // SAFETY: `4 * C` bytes are inside the destination row.
                unsafe {
                    match C {
                        2 => _mm_storel_epi64(destination_row.add(x0 * 2).cast::<__m128i>(), bytes_vec),
                        3 => _mm_mask_storeu_epi8(destination_row.add(x0 * 3).cast(), 0x0FFF, bytes_vec),
                        _ => _mm_storeu_si128(destination_row.add(x0 * 4).cast::<__m128i>(), bytes_vec),
                    }
                }
                x0 += 4;
            }
            for x in x0..dst_width {
                let start = kernel.starts[x];
                let coeffs = &kernel.weights[x * taps..(x + 1) * taps];
                let mut acc = [0.0f32; 4];
                for (k, &coeff) in coeffs.iter().enumerate() {
                    let offset = (start + k) * C;
                    for channel in 0..C {
                        acc[channel] = source_row[offset + channel].mul_add(coeff, acc[channel]);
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

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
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
                while x + 16 <= width {
                    // SAFETY: 16 source pixel offsets and 16 destination pixels are in range.
                    unsafe {
                        let index = _mm512_loadu_si512(x_offsets.as_ptr().add(x) as *const __m512i);
                        let gathered = _mm512_i32gather_epi32(index, source_row as *const i32, 1);
                        _mm512_storeu_si512(target_row.add(x * 4) as *mut __m512i, gathered);
                    }
                    x += 16;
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
                while x + 8 <= width {
                    // SAFETY: 8 source pixel offsets and 8 destination pixels are in range.
                    unsafe {
                        let index = _mm256_loadu_si256(x_offsets.as_ptr().add(x) as *const __m256i);
                        let gathered = _mm512_i32gather_epi64(index, source_row as *const i64, 1);
                        _mm512_storeu_si512(target_row.add(x * 8) as *mut __m512i, gathered);
                    }
                    x += 8;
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
    // SAFETY: the caller guarantees the slices match the kernel geometry.
    unsafe {
        kernels::horizontal_f32::<C>(src, src_stride, dst, rows, dst_width, kernel)
    };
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
    // SAFETY: the caller guarantees the slices match the kernel geometry.
    unsafe {
        kernels::vertical_f32::<C>(src, src_stride, dst, y_start, y_count, kernel, source_start)
    };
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
    // SAFETY: the caller guarantees the slices match the kernel geometry.
    unsafe {
        kernels::vertical_u8_to_f32(src, src_stride, row_len, dst, dst_stride, y_start, y_count, kernel, source_start)
    };
}

pub(super) fn multiply_alpha_f32(values: &mut [f32], channels: usize) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    // SAFETY: the caller guarantees `values` holds whole pixels.
    unsafe {
        kernels::multiply_alpha_f32(values, channels)
    };
}

pub(super) fn divide_alpha_f32(values: &mut [f32], channels: usize) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    // SAFETY: the caller guarantees `values` holds whole pixels.
    unsafe {
        kernels::divide_alpha_f32(values, channels)
    };
}

pub(super) fn multiply_alpha_u8_rows(src: &[u8], src_stride: usize, dst: &mut [u8], row_len: usize, height: usize, channels: usize) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    // SAFETY: the caller guarantees the rows match the layout geometry.
    unsafe {
        kernels::multiply_alpha_u8_rows(src, src_stride, dst, row_len, height, channels)
    };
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
    // SAFETY: the caller guarantees the slices and destination match the kernel geometry.
    unsafe {
        kernels::horizontal_store_u8::<C>(src, src_stride, dst, dst_stride, rows, dst_width, kernel, need_alpha)
    };
}

pub(super) fn nearest_plane(src: &[u8], src_layout: Layout, dst: *mut u8, dst_layout: Layout) {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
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
            let dst_stride = dst_layout.stride_bytes();
            if super::should_parallel(height * width, 1) {
                use rayon::iter::{IntoParallelIterator, ParallelIterator};
                let dst_addr = dst as usize;
                (0..height).into_par_iter().for_each(|y| {
                    // SAFETY: the layouts guarantee the row offsets and buffers are valid.
                    unsafe {
                        kernels::nearest_rows(src.as_ptr(), dst_addr as *mut u8, dst_stride, y, 1, pixel_bytes, &x_offsets, &y_sources)
                    };
                });
            } else {
                // SAFETY: the layouts guarantee the row offsets and buffers are valid.
                unsafe { kernels::nearest_rows(src.as_ptr(), dst, dst_stride, 0, height, pixel_bytes, &x_offsets, &y_sources) };
            }
            return;
        }
    }
    // SAFETY: the caller guarantees both plane buffers match their layouts.
    unsafe { super::scalar::nearest_plane(src, src_layout, dst, dst_layout) };
}
