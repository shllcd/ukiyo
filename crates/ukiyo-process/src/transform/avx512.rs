use std::arch::x86_64::*;
use std::sync::OnceLock;

use std::mem::MaybeUninit;

use super::{DestinationPlane, Rotation, SourcePlane};

pub(super) fn available() -> bool {
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx2")
    })
}

const REVERSE_QWORDS: [i64; 8] = [6, 7, 4, 5, 2, 3, 0, 1];

mod kernels {
    use super::*;

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    unsafe fn shuffle_pattern(pixel_bytes: usize) -> Option<__m512i> {
        let mut pattern = [0i8; 64];
        let mut index = 0usize;
        while index < 64 {
            let lane = index % 16;
            let mapped = match pixel_bytes {
                1 => 15 - lane,
                2 => (7 - lane / 2) * 2 + lane % 2,
                4 => (3 - lane / 4) * 4 + lane % 4,
                8 => (1 - lane / 8) * 8 + lane % 8,
                16 => lane,
                _ => return None,
            };
            pattern[index] = mapped as i8;
            index += 1;
        }
        // SAFETY: `pattern` holds 64 initialized bytes.
        Some(unsafe { _mm512_loadu_si512(pattern.as_ptr().cast()) })
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub(super) unsafe fn reverse_pixels(src: *const u8, dst: *mut u8, pixels: usize, pixel_bytes: usize) -> usize {
        // SAFETY: the pattern is built on the stack and loaded as 64 initialized bytes.
        let Some(pattern) = (unsafe { shuffle_pattern(pixel_bytes) }) else {
            return 0;
        };
        // SAFETY: `REVERSE_QWORDS` holds 8 initialized i64 values.
        let qwords = unsafe { _mm512_loadu_si512(REVERSE_QWORDS.as_ptr().cast()) };
        let block = 64 / pixel_bytes;
        let blocks = pixels / block;
        let tail = pixels - blocks * block;
        if tail > 0 {
            // SAFETY: the tail ranges are inside both buffers.
            unsafe {
                crate::transform::scalar::reverse_pixels_range(
                    std::slice::from_raw_parts(src.add(blocks * block * pixel_bytes), tail * pixel_bytes),
                    std::slice::from_raw_parts_mut(dst.cast::<std::mem::MaybeUninit<u8>>(), tail * pixel_bytes),
                    pixel_bytes,
                    0,
                    tail,
                );
            }
        }
        let tail_off = tail * pixel_bytes;
        let mut index = 0usize;
        while index < blocks {
            // SAFETY: source and destination blocks are both in range.
            unsafe {
                let vector = _mm512_loadu_si512(src.add((blocks - 1 - index) * 64).cast());
                let shuffled = _mm512_shuffle_epi8(vector, pattern);
                let reversed = _mm512_permutexvar_epi64(qwords, shuffled);
                _mm512_storeu_si512(dst.add(tail_off + index * 64).cast(), reversed);
            }
            index += 1;
        }
        pixels
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub(super) unsafe fn reverse_pixels_rgb(src: *const u8, dst: *mut u8, pixels: usize) -> (usize, usize) {
        let mut left = 0usize;
        let mut right = pixels;
        while right - left >= 20 {
            // SAFETY: both 30-byte blocks and their destinations are inside the row.
            unsafe {
                reverse_rgb_block(src.add((right - 10) * 3), dst.add(left * 3));
                reverse_rgb_block(src.add(left * 3), dst.add((right - 10) * 3));
            }
            left += 10;
            right -= 10;
        }
        (left, right)
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    unsafe fn reverse_rgb_block(src: *const u8, dst: *mut u8) {
        let low = unsafe { _mm_loadu_si128(src.cast()) };
        let high = unsafe { _mm_loadu_si128(src.add(14).cast()) };
        let mask_high = _mm_setr_epi8(13, 14, 15, 10, 11, 12, 7, 8, 9, 4, 5, 6, 1, 2, 3, -1);
        let mask_low_tail = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 12);
        let out0 = _mm_or_si128(_mm_shuffle_epi8(high, mask_high), _mm_shuffle_epi8(low, mask_low_tail));
        let mask_low = _mm_setr_epi8(-1, 12, 13, 14, 9, 10, 11, 6, 7, 8, 3, 4, 5, 0, 1, 2);
        let mask_high_head = _mm_setr_epi8(3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        let out1 = _mm_or_si128(_mm_shuffle_epi8(low, mask_low), _mm_shuffle_epi8(high, mask_high_head));
        unsafe {
            _mm_storeu_si128(dst.cast(), out0);
            _mm_storeu_si128(dst.add(14).cast(), out1);
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    pub(super) fn rotate_180(source: &SourcePlane<'_>, destination: &mut DestinationPlane<'_>) {
        let pixel_bytes = source.pixel_bytes;
        for y in 0..source.height {
            let source_row = &source.bytes[y * source.stride..y * source.stride + source.width * pixel_bytes];
            let destination_offset = (source.height - 1 - y) * destination.stride;
            let destination_row = &mut destination.bytes[destination_offset..destination_offset + source.width * pixel_bytes];
            if pixel_bytes == 3 {
                // SAFETY: both rows hold `width * 3` valid bytes and do not alias.
                let (left, right) =
                    unsafe { reverse_pixels_rgb(source_row.as_ptr(), destination_row.as_mut_ptr().cast::<u8>(), source.width) };
                crate::transform::scalar::reverse_pixels_range(source_row, destination_row, 3, left, right);
                continue;
            }
            let done = unsafe { reverse_pixels(source_row.as_ptr(), destination_row.as_mut_ptr().cast::<u8>(), source.width, pixel_bytes) };
            if done < source.width {
                crate::transform::scalar::reverse_pixels_range(source_row, destination_row, pixel_bytes, done, source.width);
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx2")]
    pub(super) fn rotate_270(source: &SourcePlane<'_>, destination: &mut DestinationPlane<'_>) {
        if matches!(source.pixel_bytes, 1 | 2 | 4 | 8 | 16) {
            rotate_tiled(source, destination, false);
        } else {
            rotate_gather(source, destination, false);
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx2")]
    pub(super) fn rotate_90(source: &SourcePlane<'_>, destination: &mut DestinationPlane<'_>) {
        if matches!(source.pixel_bytes, 1 | 2 | 4 | 8 | 16) {
            rotate_tiled(source, destination, true);
        } else {
            rotate_gather(source, destination, true);
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx2")]
    fn transpose_u8_pair(rows: [__m256i; 8]) -> [__m256i; 8] {
        let t0 = _mm256_unpacklo_epi8(rows[0], rows[1]);
        let t1 = _mm256_unpacklo_epi8(rows[2], rows[3]);
        let t2 = _mm256_unpacklo_epi8(rows[4], rows[5]);
        let t3 = _mm256_unpacklo_epi8(rows[6], rows[7]);
        let s0 = _mm256_unpacklo_epi16(t0, t1);
        let s1 = _mm256_unpackhi_epi16(t0, t1);
        let s2 = _mm256_unpacklo_epi16(t2, t3);
        let s3 = _mm256_unpackhi_epi16(t2, t3);
        let p0 = _mm256_unpacklo_epi32(s0, s2);
        let p1 = _mm256_unpackhi_epi32(s0, s2);
        let p2 = _mm256_unpacklo_epi32(s1, s3);
        let p3 = _mm256_unpackhi_epi32(s1, s3);
        [
            _mm256_unpacklo_epi64(p0, p0),
            _mm256_unpackhi_epi64(p0, p0),
            _mm256_unpacklo_epi64(p1, p1),
            _mm256_unpackhi_epi64(p1, p1),
            _mm256_unpacklo_epi64(p2, p2),
            _mm256_unpackhi_epi64(p2, p2),
            _mm256_unpacklo_epi64(p3, p3),
            _mm256_unpackhi_epi64(p3, p3),
        ]
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx2")]
    fn transpose_u16_pair(rows: [__m256i; 8]) -> [__m256i; 8] {
        let t0 = _mm256_unpacklo_epi16(rows[0], rows[1]);
        let t1 = _mm256_unpackhi_epi16(rows[0], rows[1]);
        let t2 = _mm256_unpacklo_epi16(rows[2], rows[3]);
        let t3 = _mm256_unpackhi_epi16(rows[2], rows[3]);
        let t4 = _mm256_unpacklo_epi16(rows[4], rows[5]);
        let t5 = _mm256_unpackhi_epi16(rows[4], rows[5]);
        let t6 = _mm256_unpacklo_epi16(rows[6], rows[7]);
        let t7 = _mm256_unpackhi_epi16(rows[6], rows[7]);
        let s0 = _mm256_unpacklo_epi32(t0, t2);
        let s1 = _mm256_unpackhi_epi32(t0, t2);
        let s2 = _mm256_unpacklo_epi32(t1, t3);
        let s3 = _mm256_unpackhi_epi32(t1, t3);
        let s4 = _mm256_unpacklo_epi32(t4, t6);
        let s5 = _mm256_unpackhi_epi32(t4, t6);
        let s6 = _mm256_unpacklo_epi32(t5, t7);
        let s7 = _mm256_unpackhi_epi32(t5, t7);
        [
            _mm256_unpacklo_epi64(s0, s4),
            _mm256_unpackhi_epi64(s0, s4),
            _mm256_unpacklo_epi64(s1, s5),
            _mm256_unpackhi_epi64(s1, s5),
            _mm256_unpacklo_epi64(s2, s6),
            _mm256_unpackhi_epi64(s2, s6),
            _mm256_unpacklo_epi64(s3, s7),
            _mm256_unpackhi_epi64(s3, s7),
        ]
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    fn transpose_u32_pair(rows: [__m512i; 8]) -> [__m512i; 8] {
        let t0 = _mm512_unpacklo_epi32(rows[0], rows[1]);
        let t1 = _mm512_unpackhi_epi32(rows[0], rows[1]);
        let t2 = _mm512_unpacklo_epi32(rows[2], rows[3]);
        let t3 = _mm512_unpackhi_epi32(rows[2], rows[3]);
        let t4 = _mm512_unpacklo_epi32(rows[4], rows[5]);
        let t5 = _mm512_unpackhi_epi32(rows[4], rows[5]);
        let t6 = _mm512_unpacklo_epi32(rows[6], rows[7]);
        let t7 = _mm512_unpackhi_epi32(rows[6], rows[7]);
        let s0 = _mm512_unpacklo_epi64(t0, t2);
        let s1 = _mm512_unpackhi_epi64(t0, t2);
        let s2 = _mm512_unpacklo_epi64(t1, t3);
        let s3 = _mm512_unpackhi_epi64(t1, t3);
        let s4 = _mm512_unpacklo_epi64(t4, t6);
        let s5 = _mm512_unpackhi_epi64(t4, t6);
        let s6 = _mm512_unpacklo_epi64(t5, t7);
        let s7 = _mm512_unpackhi_epi64(t5, t7);
        let cross_lo = _mm512_setr_epi64(0, 1, 8, 9, 4, 5, 12, 13);
        let cross_hi = _mm512_setr_epi64(2, 3, 10, 11, 6, 7, 14, 15);
        [
            _mm512_permutex2var_epi64(s0, cross_lo, s4),
            _mm512_permutex2var_epi64(s1, cross_lo, s5),
            _mm512_permutex2var_epi64(s2, cross_lo, s6),
            _mm512_permutex2var_epi64(s3, cross_lo, s7),
            _mm512_permutex2var_epi64(s0, cross_hi, s4),
            _mm512_permutex2var_epi64(s1, cross_hi, s5),
            _mm512_permutex2var_epi64(s2, cross_hi, s6),
            _mm512_permutex2var_epi64(s3, cross_hi, s7),
        ]
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    fn transpose_u64_pair(rows: [__m512i; 4]) -> [__m512i; 4] {
        let t0 = _mm512_unpacklo_epi64(rows[0], rows[1]);
        let t1 = _mm512_unpackhi_epi64(rows[0], rows[1]);
        let t2 = _mm512_unpacklo_epi64(rows[2], rows[3]);
        let t3 = _mm512_unpackhi_epi64(rows[2], rows[3]);
        let cross_lo = _mm512_setr_epi64(0, 1, 8, 9, 4, 5, 12, 13);
        let cross_hi = _mm512_setr_epi64(2, 3, 10, 11, 6, 7, 14, 15);
        [
            _mm512_permutex2var_epi64(t0, cross_lo, t2),
            _mm512_permutex2var_epi64(t1, cross_lo, t3),
            _mm512_permutex2var_epi64(t0, cross_hi, t2),
            _mm512_permutex2var_epi64(t1, cross_hi, t3),
        ]
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    #[expect(clippy::too_many_arguments, reason = "pixel copy carries plane geometry and coordinates")]
    unsafe fn copy_pixel_rotated(
        src: *const u8,
        dst: *mut u8,
        src_stride: usize,
        dst_stride: usize,
        width: usize,
        height: usize,
        pixel_bytes: usize,
        x: usize,
        y: usize,
        clockwise: bool,
    ) {
        let (dest_x, dest_y) = if clockwise { (height - 1 - y, x) } else { (y, width - 1 - x) };
        let src_offset = y * src_stride + x * pixel_bytes;
        let dst_offset = dest_y * dst_stride + dest_x * pixel_bytes;
        // SAFETY: both pixels are inside their planes.
        unsafe {
            std::ptr::copy_nonoverlapping(src.add(src_offset), dst.add(dst_offset), pixel_bytes);
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl,avx2")]
    fn rotate_tiled(source: &SourcePlane<'_>, destination: &mut DestinationPlane<'_>, clockwise: bool) {
        let pixel_bytes = source.pixel_bytes;
        let width = source.width;
        let height = source.height;
        let src_stride = source.stride;
        let dst_stride = destination.stride;
        let src = source.bytes.as_ptr();
        let dst = destination.bytes.as_mut_ptr().cast::<u8>();
        let (step_x, group_y) = match pixel_bytes {
            1 | 2 => (8usize, 16usize),
            4 => (8, 16),
            8 => (4, 8),
            16 => (4, 2),
            _ => unreachable!(),
        };
        let full_x = width / step_x * step_x;
        let full_y = height / group_y * group_y;
        match pixel_bytes {
            1 => {
                let mut y0 = 0usize;
                while y0 < full_y {
                    let mut x0 = 0usize;
                    while x0 < full_x {
                        let mut rows = [_mm256_setzero_si256(); 8];
                        for (r, row) in rows.iter_mut().enumerate() {
                            let row_in_group = if clockwise { 7 - r } else { r };
                            let low_block = if clockwise { 1 } else { 0 };
                            let high_block = 1 - low_block;
                            let low_offset = (y0 + low_block * 8 + row_in_group) * src_stride + x0;
                            let high_offset = (y0 + high_block * 8 + row_in_group) * src_stride + x0;
                            // SAFETY: both 8-byte pixel runs are inside the source rows.
                            let (low, high) = unsafe {
                                (
                                    _mm_loadl_epi64(src.add(low_offset).cast::<__m128i>()),
                                    _mm_loadl_epi64(src.add(high_offset).cast::<__m128i>()),
                                )
                            };
                            *row = _mm256_inserti128_si256(_mm256_castsi128_si256(low), high, 1);
                        }
                        let transposed = transpose_u8_pair(rows);
                        let col = if clockwise { height - group_y - y0 } else { y0 };
                        for (j, row) in transposed.iter().enumerate() {
                            let dest_row = if clockwise { x0 + j } else { width - 1 - (x0 + j) };
                            let packed = _mm256_permute4x64_epi64::<0b1000>(*row);
                            // SAFETY: 16 transposed pixels fit in the destination row.
                            unsafe {
                                _mm_storeu_si128(dst.add(dest_row * dst_stride + col).cast::<__m128i>(), _mm256_castsi256_si128(packed));
                            }
                        }
                        x0 += step_x;
                    }
                    y0 += group_y;
                }
            }
            2 => {
                let mut y0 = 0usize;
                while y0 < full_y {
                    let mut x0 = 0usize;
                    while x0 < full_x {
                        let mut rows = [_mm256_setzero_si256(); 8];
                        for (r, row) in rows.iter_mut().enumerate() {
                            let row_in_group = if clockwise { 7 - r } else { r };
                            let low_block = if clockwise { 1 } else { 0 };
                            let high_block = 1 - low_block;
                            let low_offset = (y0 + low_block * 8 + row_in_group) * src_stride + x0 * 2;
                            let high_offset = (y0 + high_block * 8 + row_in_group) * src_stride + x0 * 2;
                            // SAFETY: both 16-byte pixel runs are inside the source rows.
                            let (low, high) = unsafe {
                                (
                                    _mm_loadu_si128(src.add(low_offset).cast::<__m128i>()),
                                    _mm_loadu_si128(src.add(high_offset).cast::<__m128i>()),
                                )
                            };
                            *row = _mm256_inserti128_si256(_mm256_castsi128_si256(low), high, 1);
                        }
                        let transposed = transpose_u16_pair(rows);
                        let col = if clockwise { (height - group_y - y0) * 2 } else { y0 * 2 };
                        for (j, row) in transposed.iter().enumerate() {
                            let dest_row = if clockwise { x0 + j } else { width - 1 - (x0 + j) };
                            // SAFETY: 32 transposed bytes fit in the destination row.
                            unsafe {
                                _mm256_storeu_si256(dst.add(dest_row * dst_stride + col).cast::<__m256i>(), *row);
                            }
                        }
                        x0 += step_x;
                    }
                    y0 += group_y;
                }
            }
            4 => {
                let mut y0 = 0usize;
                while y0 < full_y {
                    let mut x0 = 0usize;
                    while x0 < full_x {
                        let mut rows = [_mm512_setzero_si512(); 8];
                        for (r, row) in rows.iter_mut().enumerate() {
                            let (low_y, high_y) = if clockwise { (y0 + 15 - r, y0 + 7 - r) } else { (y0 + r, y0 + 8 + r) };
                            let low_offset = low_y * src_stride + x0 * 4;
                            let high_offset = high_y * src_stride + x0 * 4;
                            // SAFETY: both 32-byte pixel runs are inside the source plane.
                            let (low, high) = unsafe {
                                (
                                    _mm256_loadu_si256(src.add(low_offset).cast::<__m256i>()),
                                    _mm256_loadu_si256(src.add(high_offset).cast::<__m256i>()),
                                )
                            };
                            *row = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(low), high);
                        }
                        let transposed = transpose_u32_pair(rows);
                        let col = if clockwise { (height - group_y - y0) * 4 } else { y0 * 4 };
                        for (j, row) in transposed.iter().enumerate() {
                            let dest_row = if clockwise { x0 + j } else { width - 1 - (x0 + j) };
                            // SAFETY: 64 transposed bytes fit in the destination row.
                            unsafe {
                                _mm512_storeu_si512(dst.add(dest_row * dst_stride + col).cast(), *row);
                            }
                        }
                        x0 += step_x;
                    }
                    y0 += group_y;
                }
            }
            8 => {
                let mut y0 = 0usize;
                while y0 < full_y {
                    let mut x0 = 0usize;
                    while x0 < full_x {
                        let mut rows = [_mm512_setzero_si512(); 4];
                        for (r, row) in rows.iter_mut().enumerate() {
                            let (low_y, high_y) = if clockwise { (y0 + 7 - r, y0 + 3 - r) } else { (y0 + r, y0 + 4 + r) };
                            let low_offset = low_y * src_stride + x0 * 8;
                            let high_offset = high_y * src_stride + x0 * 8;
                            // SAFETY: both 32-byte pixel runs are inside the source plane.
                            let (low, high) = unsafe {
                                (
                                    _mm256_loadu_si256(src.add(low_offset).cast::<__m256i>()),
                                    _mm256_loadu_si256(src.add(high_offset).cast::<__m256i>()),
                                )
                            };
                            *row = _mm512_inserti64x4::<1>(_mm512_castsi256_si512(low), high);
                        }
                        let transposed = transpose_u64_pair(rows);
                        let col = if clockwise { (height - group_y - y0) * 8 } else { y0 * 8 };
                        for (j, row) in transposed.iter().enumerate() {
                            let dest_row = if clockwise { x0 + j } else { width - 1 - (x0 + j) };
                            // SAFETY: 64 transposed bytes fit in the destination row.
                            unsafe {
                                _mm512_storeu_si512(dst.add(dest_row * dst_stride + col).cast(), *row);
                            }
                        }
                        x0 += step_x;
                    }
                    y0 += group_y;
                }
            }
            16 => {
                let cross01 = _mm512_setr_epi64(0, 1, 8, 9, 2, 3, 10, 11);
                let cross23 = _mm512_setr_epi64(4, 5, 12, 13, 6, 7, 14, 15);
                let mut y0 = 0usize;
                while y0 < full_y {
                    let mut x0 = 0usize;
                    while x0 < full_x {
                        let (top_y, bottom_y) = if clockwise { (y0 + 1, y0) } else { (y0, y0 + 1) };
                        let top_offset = top_y * src_stride + x0 * 16;
                        let bottom_offset = bottom_y * src_stride + x0 * 16;
                        // SAFETY: both 64-byte pixel runs are inside the source plane.
                        let (a, b) =
                            unsafe { (_mm512_loadu_si512(src.add(top_offset).cast()), _mm512_loadu_si512(src.add(bottom_offset).cast())) };
                        let pack01 = _mm512_permutex2var_epi64(a, cross01, b);
                        let pack23 = _mm512_permutex2var_epi64(a, cross23, b);
                        let col = if clockwise { (height - 2 - y0) * 16 } else { y0 * 16 };
                        let rows = if clockwise {
                            [x0, x0 + 1, x0 + 2, x0 + 3]
                        } else {
                            [width - 1 - x0, width - 2 - x0, width - 3 - x0, width - 4 - x0]
                        };
                        // SAFETY: 32 transposed bytes fit in each of the four destination rows.
                        unsafe {
                            _mm256_storeu_si256(dst.add(rows[0] * dst_stride + col).cast::<__m256i>(), _mm512_castsi512_si256(pack01));
                            _mm256_storeu_si256(
                                dst.add(rows[1] * dst_stride + col).cast::<__m256i>(),
                                _mm512_extracti64x4_epi64::<1>(pack01),
                            );
                            _mm256_storeu_si256(dst.add(rows[2] * dst_stride + col).cast::<__m256i>(), _mm512_castsi512_si256(pack23));
                            _mm256_storeu_si256(
                                dst.add(rows[3] * dst_stride + col).cast::<__m256i>(),
                                _mm512_extracti64x4_epi64::<1>(pack23),
                            );
                        }
                        x0 += step_x;
                    }
                    y0 += group_y;
                }
            }
            _ => unreachable!(),
        }
        for x in full_x..width {
            for y in 0..height {
                // SAFETY: all pixels are inside their planes.
                unsafe {
                    copy_pixel_rotated(src, dst, src_stride, dst_stride, width, height, pixel_bytes, x, y, clockwise);
                }
            }
        }
        for x in 0..full_x {
            for y in full_y..height {
                // SAFETY: all pixels are inside their planes.
                unsafe {
                    copy_pixel_rotated(src, dst, src_stride, dst_stride, width, height, pixel_bytes, x, y, clockwise);
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    fn rotate_gather(source: &SourcePlane<'_>, destination: &mut DestinationPlane<'_>, clockwise: bool) {
        let pixel_bytes = source.pixel_bytes;
        if !matches!(pixel_bytes, 1 | 2 | 3 | 4 | 8 | 16) || source.bytes.len() > i32::MAX as usize {
            crate::transform::scalar::rotate_quarter_turn(*source, destination, if clockwise { Rotation::Cw90 } else { Rotation::Cw270 });
            return;
        }
        let stride = source.stride;
        let width = source.width;
        let height = source.height;
        let dst_height = width;
        let dst_width = height;
        let step = if clockwise { -(stride as i64) } else { stride as i64 };
        let src_ptr = source.bytes.as_ptr();
        let dst_ptr = destination.bytes.as_mut_ptr().cast::<u8>();
        let step_i32 = step as i32;
        let idx16 = _mm512_setr_epi32(
            0,
            step_i32,
            2 * step_i32,
            3 * step_i32,
            4 * step_i32,
            5 * step_i32,
            6 * step_i32,
            7 * step_i32,
            8 * step_i32,
            9 * step_i32,
            10 * step_i32,
            11 * step_i32,
            12 * step_i32,
            13 * step_i32,
            14 * step_i32,
            15 * step_i32,
        );
        let idx8 = _mm256_setr_epi32(0, step_i32, 2 * step_i32, 3 * step_i32, 4 * step_i32, 5 * step_i32, 6 * step_i32, 7 * step_i32);
        let idx4x16 = _mm256_setr_epi32(0, 8, step_i32, step_i32 + 8, 2 * step_i32, 2 * step_i32 + 8, 3 * step_i32, 3 * step_i32 + 8);
        for dy in 0..dst_height {
            // SAFETY: destination row lies inside the destination plane.
            let dst_row = unsafe { dst_ptr.add(dy * destination.stride) };
            let (row_valid, base_i64) = if clockwise {
                let x_src = dy;
                let row_ok = match pixel_bytes {
                    1 => x_src + 3 < width,
                    2 => x_src + 1 < width,
                    3 => x_src + 1 < width,
                    _ => true,
                };
                let base = (height as i64 - 1) * stride as i64 + (x_src * pixel_bytes) as i64;
                (row_ok, base)
            } else {
                let x_src = width - 1 - dy;
                let row_ok = match pixel_bytes {
                    1 => x_src + 3 < width,
                    2 => x_src + 1 < width,
                    3 => x_src + 1 < width,
                    _ => true,
                };
                let base = (x_src * pixel_bytes) as i64;
                (row_ok, base)
            };
            if !row_valid {
                // SAFETY: source and destination pixels are inside their planes.
                unsafe {
                    copy_scalar_column(src_ptr, dst_row, stride, width, height, pixel_bytes, dy, clockwise);
                }
                continue;
            }
            match pixel_bytes {
                1 => {
                    let mut x = 0usize;
                    while x + 16 <= dst_width {
                        let index = _mm512_add_epi32(idx16, _mm512_set1_epi32((base_i64 + x as i64 * step) as i32));
                        // SAFETY: active bytes are inside the source plane after the row-validity check.
                        unsafe {
                            let gathered = _mm512_i32gather_epi32(index, src_ptr.cast::<i32>(), 1);
                            let bytes = _mm512_cvtepi32_epi8(gathered);
                            _mm_storeu_si128(dst_row.add(x).cast(), bytes);
                        }
                        x += 16;
                    }
                    // SAFETY: source and destination pixels are inside their planes.
                    unsafe {
                        copy_scalar_tail(src_ptr, dst_row, stride, width, height, pixel_bytes, dy, clockwise, x, dst_width);
                    }
                }
                2 => {
                    let mut x = 0usize;
                    while x + 16 <= dst_width {
                        let index = _mm512_add_epi32(idx16, _mm512_set1_epi32((base_i64 + x as i64 * step) as i32));
                        // SAFETY: active bytes are inside the source plane after the row-validity check.
                        unsafe {
                            let gathered = _mm512_i32gather_epi32(index, src_ptr.cast::<i32>(), 1);
                            let samples = _mm512_cvtepi32_epi16(gathered);
                            _mm256_storeu_si256(dst_row.add(x * 2).cast(), samples);
                        }
                        x += 16;
                    }
                    // SAFETY: source and destination pixels are inside their planes.
                    unsafe {
                        copy_scalar_tail(src_ptr, dst_row, stride, width, height, pixel_bytes, dy, clockwise, x, dst_width);
                    }
                }
                3 => {
                    let mut x = 0usize;
                    while x + 16 <= dst_width {
                        let index = _mm512_add_epi32(idx16, _mm512_set1_epi32((base_i64 + x as i64 * step) as i32));
                        // SAFETY: active bytes are inside the source plane after the row-validity check.
                        unsafe {
                            let gathered = _mm512_i32gather_epi32(index, src_ptr.cast::<i32>(), 1);
                            let mut values = [0u32; 16];
                            _mm512_storeu_si512(values.as_mut_ptr().cast(), gathered);
                            for (lane, value) in values.iter().enumerate() {
                                let dst_offset = (x + lane) * 3;
                                *dst_row.add(dst_offset) = *value as u8;
                                *dst_row.add(dst_offset + 1) = (*value >> 8) as u8;
                                *dst_row.add(dst_offset + 2) = (*value >> 16) as u8;
                            }
                        }
                        x += 16;
                    }
                    // SAFETY: source and destination pixels are inside their planes.
                    unsafe {
                        copy_scalar_tail(src_ptr, dst_row, stride, width, height, pixel_bytes, dy, clockwise, x, dst_width);
                    }
                }
                4 => {
                    let mut x = 0usize;
                    while x + 16 <= dst_width {
                        let index = _mm512_add_epi32(idx16, _mm512_set1_epi32((base_i64 + x as i64 * step) as i32));
                        // SAFETY: active bytes are inside the source plane and destination row.
                        unsafe {
                            let gathered = _mm512_i32gather_epi32(index, src_ptr.cast::<i32>(), 1);
                            _mm512_storeu_si512(dst_row.add(x * 4).cast(), gathered);
                        }
                        x += 16;
                    }
                    // SAFETY: source and destination pixels are inside their planes.
                    unsafe {
                        copy_scalar_tail(src_ptr, dst_row, stride, width, height, pixel_bytes, dy, clockwise, x, dst_width);
                    }
                }
                8 => {
                    let mut x = 0usize;
                    while x + 8 <= dst_width {
                        let index = _mm256_add_epi32(idx8, _mm256_set1_epi32((base_i64 + x as i64 * step) as i32));
                        // SAFETY: active qwords are inside the source plane and destination row.
                        unsafe {
                            let gathered = _mm512_i32gather_epi64(index, src_ptr.cast::<i64>(), 1);
                            _mm512_storeu_si512(dst_row.add(x * 8).cast(), gathered);
                        }
                        x += 8;
                    }
                    // SAFETY: source and destination pixels are inside their planes.
                    unsafe {
                        copy_scalar_tail(src_ptr, dst_row, stride, width, height, pixel_bytes, dy, clockwise, x, dst_width);
                    }
                }
                _ => {
                    let mut x = 0usize;
                    while x + 4 <= dst_width {
                        let index = _mm256_add_epi32(idx4x16, _mm256_set1_epi32((base_i64 + x as i64 * step) as i32));
                        // SAFETY: active qwords are inside the source plane and destination row.
                        unsafe {
                            let gathered = _mm512_i32gather_epi64(index, src_ptr.cast::<i64>(), 1);
                            _mm512_storeu_si512(dst_row.add(x * 16).cast(), gathered);
                        }
                        x += 4;
                    }
                    // SAFETY: source and destination pixels are inside their planes.
                    unsafe {
                        copy_scalar_tail(src_ptr, dst_row, stride, width, height, pixel_bytes, dy, clockwise, x, dst_width);
                    }
                }
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    #[expect(clippy::too_many_arguments, reason = "scalar tail shares rotation geometry")]
    unsafe fn copy_scalar_tail(
        src: *const u8,
        dst_row: *mut u8,
        stride: usize,
        _width: usize,
        height: usize,
        pixel_bytes: usize,
        dy: usize,
        clockwise: bool,
        start: usize,
        end: usize,
    ) {
        for x in start..end {
            let source_y = if clockwise { height - 1 - x } else { x };
            let source_x = if clockwise { dy } else { _width - 1 - dy };
            let source_offset = source_y * stride + source_x * pixel_bytes;
            // SAFETY: the source and destination pixels are inside their planes.
            unsafe {
                std::ptr::copy_nonoverlapping(src.add(source_offset), dst_row.add(x * pixel_bytes), pixel_bytes);
            }
        }
    }

    #[target_feature(enable = "avx512f,avx512bw,avx512vl")]
    #[expect(clippy::too_many_arguments, reason = "scalar fallback shares rotation geometry")]
    unsafe fn copy_scalar_column(
        src: *const u8,
        dst_row: *mut u8,
        stride: usize,
        width: usize,
        height: usize,
        pixel_bytes: usize,
        dy: usize,
        clockwise: bool,
    ) {
        for x in 0..height {
            let source_y = if clockwise { height - 1 - x } else { x };
            let source_x = if clockwise { dy } else { width - 1 - dy };
            let source_offset = source_y * stride + source_x * pixel_bytes;
            // SAFETY: the source and destination pixels are inside their planes.
            unsafe {
                std::ptr::copy_nonoverlapping(src.add(source_offset), dst_row.add(x * pixel_bytes), pixel_bytes);
            }
        }
    }
}

/// SAFETY: the caller guarantees `src` and `dst` hold `pixels * pixel_bytes` bytes.
#[inline(always)]
pub(super) unsafe fn reverse_pixels(src: *const u8, dst: *mut u8, pixels: usize, pixel_bytes: usize) -> (usize, usize) {
    // SAFETY: AVX-512 was detected before calling and buffers are in range.
    let done = unsafe { kernels::reverse_pixels(src, dst, pixels, pixel_bytes) };
    (done, pixels)
}

/// SAFETY: the caller guarantees `src` and `dst` hold `pixels * 3` bytes.
#[inline(always)]
pub(super) unsafe fn reverse_pixels_rgb(src: *const u8, dst: *mut u8, pixels: usize) -> (usize, usize) {
    // SAFETY: AVX-512 was detected before calling and buffers are in range.
    unsafe { kernels::reverse_pixels_rgb(src, dst, pixels) }
}

pub(super) fn rotate(source: &SourcePlane<'_>, destination: &mut DestinationPlane<'_>, rotation: Rotation) {
    match rotation {
        Rotation::Cw180 => unsafe { kernels::rotate_180(source, destination) },
        Rotation::Cw270 => unsafe { kernels::rotate_270(source, destination) },
        Rotation::Cw90 => unsafe { kernels::rotate_90(source, destination) },
    }
}

pub(super) fn reverse_row(src: &[u8], dst: &mut [MaybeUninit<u8>], pixels: usize, pixel_bytes: usize) {
    debug_assert_eq!(src.len(), pixels * pixel_bytes);
    debug_assert_eq!(dst.len(), src.len());
    // SAFETY: both slices contain `pixels * pixel_bytes` valid bytes and do not alias.
    let (left, right) = unsafe { reverse_pixels(src.as_ptr(), dst.as_mut_ptr().cast::<u8>(), pixels, pixel_bytes) };
    crate::transform::scalar::reverse_pixels_range(src, dst, pixel_bytes, left, right);
}

pub(super) fn reverse_row_rgb(src: &[u8], dst: &mut [MaybeUninit<u8>], pixels: usize, pixel_bytes: usize) {
    debug_assert_eq!(pixel_bytes, 3);
    debug_assert_eq!(src.len(), pixels * 3);
    debug_assert_eq!(dst.len(), src.len());
    // SAFETY: both slices contain `pixels * 3` valid bytes and do not alias.
    let (left, right) = unsafe { reverse_pixels_rgb(src.as_ptr(), dst.as_mut_ptr().cast::<u8>(), pixels) };
    crate::transform::scalar::reverse_pixels_range(src, dst, 3, left, right);
}
