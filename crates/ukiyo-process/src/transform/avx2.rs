use std::arch::x86_64::*;
use std::sync::OnceLock;

use std::mem::MaybeUninit;

use super::{DestinationPlane, Rotation, SourcePlane};

pub(super) fn available() -> bool {
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    *AVAILABLE.get_or_init(|| std::arch::is_x86_feature_detected!("avx2"))
}

const REVERSE_U8: [i8; 32] = {
    let mut table = [0i8; 32];
    let mut index = 0;
    while index < 32 {
        table[index] = (31 - index) as i8;
        index += 1;
    }
    table
};
const REVERSE_U16: [i8; 32] = {
    let mut table = [0i8; 32];
    let mut index = 0;
    while index < 32 {
        let lane_index = index % 16;
        table[index] = ((7 - lane_index / 2) * 2 + lane_index % 2) as i8;
        index += 1;
    }
    table
};
const REVERSE_U32: [i8; 32] = {
    let mut table = [0i8; 32];
    let mut index = 0;
    while index < 32 {
        let lane_index = index % 16;
        table[index] = ((3 - lane_index / 4) * 4 + lane_index % 4) as i8;
        index += 1;
    }
    table
};
const REVERSE_U64: [i8; 32] = {
    let mut table = [0i8; 32];
    let mut index = 0;
    while index < 32 {
        let lane_index = index % 16;
        table[index] = ((1 - lane_index / 8) * 8 + lane_index % 8) as i8;
        index += 1;
    }
    table
};
const REVERSE_U128: [i8; 32] =
    [16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15];

mod kernels {
    use super::*;

    #[target_feature(enable = "avx2")]
    pub(super) unsafe fn reverse_pixels(src: *const u8, dst: *mut u8, pixels: usize, pixel_bytes: usize) -> usize {
        let pattern: __m256i = unsafe {
            match pixel_bytes {
                1 => _mm256_loadu_si256(REVERSE_U8.as_ptr() as *const __m256i),
                2 => _mm256_loadu_si256(REVERSE_U16.as_ptr() as *const __m256i),
                4 => _mm256_loadu_si256(REVERSE_U32.as_ptr() as *const __m256i),
                8 => _mm256_loadu_si256(REVERSE_U64.as_ptr() as *const __m256i),
                16 => _mm256_loadu_si256(REVERSE_U128.as_ptr() as *const __m256i),
                _ => return 0,
            }
        };
        let block = 32 / pixel_bytes;
        let blocks = pixels / block;
        let tail = pixels - blocks * block;
        if tail > 0 {
            // SAFETY: the tail sub-ranges are inside both planes.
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
                let vector = _mm256_loadu_si256(src.add((blocks - 1 - index) * 32) as *const __m256i);
                let reversed = _mm256_shuffle_epi8(vector, pattern);
                _mm256_storeu_si256(dst.add(tail_off + index * 32) as *mut __m256i, _mm256_permute2x128_si256(reversed, reversed, 0x01));
            }
            index += 1;
        }
        pixels
    }

    #[target_feature(enable = "avx2")]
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

    #[target_feature(enable = "avx2")]
    unsafe fn reverse_rgb_block(src: *const u8, dst: *mut u8) {
        let low = unsafe { _mm_loadu_si128(src as *const __m128i) };
        let high = unsafe { _mm_loadu_si128(src.add(14) as *const __m128i) };
        let mask_high = _mm_setr_epi8(13, 14, 15, 10, 11, 12, 7, 8, 9, 4, 5, 6, 1, 2, 3, -1);
        let mask_low_tail = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, 12);
        let out0 = _mm_or_si128(_mm_shuffle_epi8(high, mask_high), _mm_shuffle_epi8(low, mask_low_tail));
        let mask_low = _mm_setr_epi8(-1, 12, 13, 14, 9, 10, 11, 6, 7, 8, 3, 4, 5, 0, 1, 2);
        let mask_high_head = _mm_setr_epi8(3, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1, -1);
        let out1 = _mm_or_si128(_mm_shuffle_epi8(low, mask_low), _mm_shuffle_epi8(high, mask_high_head));
        unsafe {
            _mm_storeu_si128(dst as *mut __m128i, out0);
            _mm_storeu_si128(dst.add(14) as *mut __m128i, out1);
        }
    }

    #[target_feature(enable = "avx2")]
    fn transpose_u32(rows: [__m256i; 8]) -> [__m256i; 8] {
        let t0 = _mm256_unpacklo_epi32(rows[0], rows[1]);
        let t1 = _mm256_unpackhi_epi32(rows[0], rows[1]);
        let t2 = _mm256_unpacklo_epi32(rows[2], rows[3]);
        let t3 = _mm256_unpackhi_epi32(rows[2], rows[3]);
        let t4 = _mm256_unpacklo_epi32(rows[4], rows[5]);
        let t5 = _mm256_unpackhi_epi32(rows[4], rows[5]);
        let t6 = _mm256_unpacklo_epi32(rows[6], rows[7]);
        let t7 = _mm256_unpackhi_epi32(rows[6], rows[7]);
        let s0 = _mm256_unpacklo_epi64(t0, t2);
        let s1 = _mm256_unpackhi_epi64(t0, t2);
        let s2 = _mm256_unpacklo_epi64(t1, t3);
        let s3 = _mm256_unpackhi_epi64(t1, t3);
        let s4 = _mm256_unpacklo_epi64(t4, t6);
        let s5 = _mm256_unpackhi_epi64(t4, t6);
        let s6 = _mm256_unpacklo_epi64(t5, t7);
        let s7 = _mm256_unpackhi_epi64(t5, t7);
        [
            _mm256_permute2x128_si256(s0, s4, 0x20),
            _mm256_permute2x128_si256(s1, s5, 0x20),
            _mm256_permute2x128_si256(s2, s6, 0x20),
            _mm256_permute2x128_si256(s3, s7, 0x20),
            _mm256_permute2x128_si256(s0, s4, 0x31),
            _mm256_permute2x128_si256(s1, s5, 0x31),
            _mm256_permute2x128_si256(s2, s6, 0x31),
            _mm256_permute2x128_si256(s3, s7, 0x31),
        ]
    }

    #[target_feature(enable = "avx2")]
    fn transpose_u16(rows: [__m128i; 8]) -> [__m128i; 8] {
        let t0 = _mm_unpacklo_epi16(rows[0], rows[1]);
        let t1 = _mm_unpackhi_epi16(rows[0], rows[1]);
        let t2 = _mm_unpacklo_epi16(rows[2], rows[3]);
        let t3 = _mm_unpackhi_epi16(rows[2], rows[3]);
        let t4 = _mm_unpacklo_epi16(rows[4], rows[5]);
        let t5 = _mm_unpackhi_epi16(rows[4], rows[5]);
        let t6 = _mm_unpacklo_epi16(rows[6], rows[7]);
        let t7 = _mm_unpackhi_epi16(rows[6], rows[7]);
        let s0 = _mm_unpacklo_epi32(t0, t2);
        let s1 = _mm_unpackhi_epi32(t0, t2);
        let s2 = _mm_unpacklo_epi32(t1, t3);
        let s3 = _mm_unpackhi_epi32(t1, t3);
        let s4 = _mm_unpacklo_epi32(t4, t6);
        let s5 = _mm_unpackhi_epi32(t4, t6);
        let s6 = _mm_unpacklo_epi32(t5, t7);
        let s7 = _mm_unpackhi_epi32(t5, t7);
        [
            _mm_unpacklo_epi64(s0, s4),
            _mm_unpackhi_epi64(s0, s4),
            _mm_unpacklo_epi64(s1, s5),
            _mm_unpackhi_epi64(s1, s5),
            _mm_unpacklo_epi64(s2, s6),
            _mm_unpackhi_epi64(s2, s6),
            _mm_unpacklo_epi64(s3, s7),
            _mm_unpackhi_epi64(s3, s7),
        ]
    }

    #[target_feature(enable = "avx2")]
    fn transpose_u8(rows: [__m128i; 8]) -> [__m128i; 8] {
        let t0 = _mm_unpacklo_epi8(rows[0], rows[1]);
        let t1 = _mm_unpacklo_epi8(rows[2], rows[3]);
        let t2 = _mm_unpacklo_epi8(rows[4], rows[5]);
        let t3 = _mm_unpacklo_epi8(rows[6], rows[7]);
        let s0 = _mm_unpacklo_epi16(t0, t1);
        let s1 = _mm_unpackhi_epi16(t0, t1);
        let s2 = _mm_unpacklo_epi16(t2, t3);
        let s3 = _mm_unpackhi_epi16(t2, t3);
        let p0 = _mm_unpacklo_epi32(s0, s2);
        let p1 = _mm_unpackhi_epi32(s0, s2);
        let p2 = _mm_unpacklo_epi32(s1, s3);
        let p3 = _mm_unpackhi_epi32(s1, s3);
        [
            _mm_unpacklo_epi64(p0, p0),
            _mm_unpackhi_epi64(p0, p0),
            _mm_unpacklo_epi64(p1, p1),
            _mm_unpackhi_epi64(p1, p1),
            _mm_unpacklo_epi64(p2, p2),
            _mm_unpackhi_epi64(p2, p2),
            _mm_unpacklo_epi64(p3, p3),
            _mm_unpackhi_epi64(p3, p3),
        ]
    }

    #[target_feature(enable = "avx2")]
    fn transpose_qword4(rows: [__m256i; 4]) -> [__m256i; 4] {
        let t0 = _mm256_unpacklo_epi64(rows[0], rows[1]);
        let t1 = _mm256_unpackhi_epi64(rows[0], rows[1]);
        let t2 = _mm256_unpacklo_epi64(rows[2], rows[3]);
        let t3 = _mm256_unpackhi_epi64(rows[2], rows[3]);
        [
            _mm256_permute2x128_si256(t0, t2, 0x20),
            _mm256_permute2x128_si256(t1, t3, 0x20),
            _mm256_permute2x128_si256(t0, t2, 0x31),
            _mm256_permute2x128_si256(t1, t3, 0x31),
        ]
    }

    #[target_feature(enable = "avx2")]
    fn transpose_rgb(rows: [__m256i; 8], reverse_rows: bool) -> [__m256i; 8] {
        let mut grid = [[0u8; 24]; 8];
        let mut row = 0;
        while row < 8 {
            let mut buf = [0u8; 32];
            // SAFETY: `rows[row]` is a 32-byte vector; only its first 24 bytes are used.
            unsafe { _mm256_storeu_si256(buf.as_mut_ptr() as *mut __m256i, rows[row]) };
            grid[row].copy_from_slice(&buf[..24]);
            row += 1;
        }
        let mut out = [_mm256_setzero_si256(); 8];
        let mut column = 0;
        while column < 8 {
            let mut buf = [0u8; 32];
            let mut index = 0;
            while index < 8 {
                let source_row = if reverse_rows { 7 - index } else { index };
                buf[index * 3..index * 3 + 3].copy_from_slice(&grid[source_row][column * 3..column * 3 + 3]);
                index += 1;
            }
            // SAFETY: buf is 32 bytes.
            out[column] = unsafe { _mm256_loadu_si256(buf.as_ptr() as *const __m256i) };
            column += 1;
        }
        out
    }

    #[target_feature(enable = "avx2")]
    unsafe fn load_rgb_row(src: *const u8) -> __m256i {
        let mut buf = [0u8; 32];
        // SAFETY: the caller guarantees 24 readable bytes at `src`.
        unsafe {
            let lo = _mm_loadu_si128(src as *const __m128i);
            let hi = _mm_loadl_epi64(src.add(16) as *const __m128i);
            _mm_storeu_si128(buf.as_mut_ptr() as *mut __m128i, lo);
            _mm_storel_epi64(buf.as_mut_ptr().add(16) as *mut __m128i, hi);
        }
        // SAFETY: buf is 32 bytes.
        unsafe { _mm256_loadu_si256(buf.as_ptr() as *const __m256i) }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn store_rgb_row(dst: *mut u8, value: __m256i) {
        // SAFETY: the caller guarantees 24 writable bytes at `dst`.
        unsafe {
            let lo = _mm256_castsi256_si128(value);
            let hi = _mm256_extracti128_si256(value, 1);
            _mm_storeu_si128(dst as *mut __m128i, lo);
            _mm_storel_epi64(dst.add(16) as *mut __m128i, hi);
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn rotate_180(source: &SourcePlane<'_>, destination: &mut DestinationPlane<'_>) {
        let pixel_bytes = source.pixel_bytes;
        for y in 0..source.height {
            let source_row = &source.bytes[y * source.stride..y * source.stride + source.width * pixel_bytes];
            let destination_row = &mut destination.bytes
                [(source.height - 1 - y) * destination.stride..(source.height - 1 - y) * destination.stride + source.width * pixel_bytes];
            if pixel_bytes == 3 {
                // SAFETY: both rows hold `width * 3` valid bytes and do not alias.
                let (left, right) =
                    unsafe { reverse_pixels_rgb(source_row.as_ptr(), destination_row.as_mut_ptr().cast::<u8>(), source.width) };
                crate::transform::scalar::reverse_pixels_range(source_row, destination_row, 3, left, right);
                continue;
            }
            // SAFETY: both rows hold `width * pixel_bytes` valid bytes and do not alias.
            let done = unsafe { reverse_pixels(source_row.as_ptr(), destination_row.as_mut_ptr().cast::<u8>(), source.width, pixel_bytes) };
            if done < source.width {
                crate::transform::scalar::reverse_pixels_range(source_row, destination_row, pixel_bytes, done, source.width);
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn rotate_270(source: &SourcePlane<'_>, destination: &mut DestinationPlane<'_>) {
        let pixel_bytes = source.pixel_bytes;
        let width = source.width;
        let height = source.height;
        let step = match pixel_bytes {
            1..=4 => 8usize,
            8 => 4,
            16 => 2,
            _ => 0,
        };
        if step == 0 {
            crate::transform::scalar::rotate_quarter_turn(*source, destination, Rotation::Cw270);
            return;
        }
        let mut y0 = 0usize;
        while y0 + step <= height {
            let mut x0 = 0usize;
            while x0 + step <= width {
                // SAFETY: the tile of pixels lies inside both planes.
                unsafe { rotate_270_tile(source, destination, y0, x0, step, pixel_bytes) };
                x0 += step;
            }
            while x0 < width {
                let mut r = 0;
                while r < step {
                    let sy = y0 + r;
                    // SAFETY: source and destination pixel coordinates are inside their planes.
                    unsafe {
                        let source_offset = sy * source.stride + x0 * pixel_bytes;
                        let destination_offset = (width - 1 - x0) * destination.stride + sy * pixel_bytes;
                        std::ptr::copy_nonoverlapping(
                            source.bytes.as_ptr().add(source_offset),
                            destination.bytes.as_mut_ptr().cast::<u8>().add(destination_offset),
                            pixel_bytes,
                        );
                    }
                    r += 1;
                }
                x0 += 1;
            }
            y0 += step;
        }
        while y0 < height {
            let mut x = 0;
            while x < width {
                // SAFETY: source and destination pixel coordinates are inside their planes.
                unsafe {
                    let source_offset = y0 * source.stride + x * pixel_bytes;
                    let destination_offset = (width - 1 - x) * destination.stride + y0 * pixel_bytes;
                    std::ptr::copy_nonoverlapping(
                        source.bytes.as_ptr().add(source_offset),
                        destination.bytes.as_mut_ptr().cast::<u8>().add(destination_offset),
                        pixel_bytes,
                    );
                }
                x += 1;
            }
            y0 += 1;
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn rotate_270_tile(
        source: &SourcePlane<'_>,
        destination: &mut DestinationPlane<'_>,
        y0: usize,
        x0: usize,
        step: usize,
        pixel_bytes: usize,
    ) {
        // SAFETY: the tile lies inside both planes; loads/stores match the tile width per row.
        unsafe {
            let src_base = source.bytes.as_ptr();
            let dst_base = destination.bytes.as_mut_ptr().cast::<u8>();
            let width = source.width;
            match pixel_bytes {
                1 => {
                    let mut rows = [_mm_setzero_si128(); 8];
                    let mut index = 0;
                    while index < step {
                        rows[index] = _mm_loadl_epi64(src_base.add((y0 + index) * source.stride + x0) as *const __m128i);
                        index += 1;
                    }
                    let transposed = transpose_u8(rows);
                    index = 0;
                    while index < step {
                        let row = width - 1 - (x0 + index);
                        _mm_storel_epi64(dst_base.add(row * destination.stride + y0) as *mut __m128i, transposed[index]);
                        index += 1;
                    }
                }
                2 => {
                    let mut rows = [_mm_setzero_si128(); 8];
                    let mut index = 0;
                    while index < step {
                        rows[index] = _mm_loadu_si128(src_base.add((y0 + index) * source.stride + x0 * 2) as *const __m128i);
                        index += 1;
                    }
                    let transposed = transpose_u16(rows);
                    index = 0;
                    while index < step {
                        let row = width - 1 - (x0 + index);
                        _mm_storeu_si128(dst_base.add(row * destination.stride + y0 * 2) as *mut __m128i, transposed[index]);
                        index += 1;
                    }
                }
                3 => {
                    let mut rows = [_mm256_setzero_si256(); 8];
                    let mut index = 0;
                    while index < step {
                        rows[index] = load_rgb_row(src_base.add((y0 + index) * source.stride + x0 * 3));
                        index += 1;
                    }
                    let transposed = transpose_rgb(rows, false);
                    index = 0;
                    while index < step {
                        let row = width - 1 - (x0 + index);
                        store_rgb_row(dst_base.add(row * destination.stride + y0 * 3), transposed[index]);
                        index += 1;
                    }
                }
                4 => {
                    let mut rows = [_mm256_setzero_si256(); 8];
                    let mut index = 0;
                    while index < step {
                        rows[index] = _mm256_loadu_si256(src_base.add((y0 + index) * source.stride + x0 * 4) as *const __m256i);
                        index += 1;
                    }
                    let transposed = transpose_u32(rows);
                    index = 0;
                    while index < step {
                        let row = width - 1 - (x0 + index);
                        _mm256_storeu_si256(dst_base.add(row * destination.stride + y0 * 4) as *mut __m256i, transposed[index]);
                        index += 1;
                    }
                }
                8 => {
                    let mut rows = [_mm256_setzero_si256(); 4];
                    let mut index = 0;
                    while index < step {
                        rows[index] = _mm256_loadu_si256(src_base.add((y0 + index) * source.stride + x0 * 8) as *const __m256i);
                        index += 1;
                    }
                    let transposed = transpose_qword4(rows);
                    index = 0;
                    while index < step {
                        let row = width - 1 - (x0 + index);
                        _mm256_storeu_si256(dst_base.add(row * destination.stride + y0 * 8) as *mut __m256i, transposed[index]);
                        index += 1;
                    }
                }
                _ => {
                    let row0 = _mm256_loadu_si256(src_base.add(y0 * source.stride + x0 * 16) as *const __m256i);
                    let row1 = _mm256_loadu_si256(src_base.add((y0 + 1) * source.stride + x0 * 16) as *const __m256i);
                    let out0 = _mm256_permute2x128_si256(row0, row1, 0x20);
                    let out1 = _mm256_permute2x128_si256(row0, row1, 0x31);
                    let row_a = width - 1 - x0;
                    let row_b = width - 2 - x0;
                    _mm256_storeu_si256(dst_base.add(row_a * destination.stride + y0 * 16) as *mut __m256i, out0);
                    _mm256_storeu_si256(dst_base.add(row_b * destination.stride + y0 * 16) as *mut __m256i, out1);
                }
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub(super) fn rotate_90(source: &SourcePlane<'_>, destination: &mut DestinationPlane<'_>) {
        let pixel_bytes = source.pixel_bytes;
        let width = source.width;
        let height = source.height;
        let (step, _row_bytes) = match pixel_bytes {
            1 => (8usize, 8usize),
            2 => (8, 16),
            4 => (8, 32),
            3 => (8, 24),
            8 => (4, 32),
            16 => (2, 32),
            _ => (0, 0),
        };
        if step == 0 {
            crate::transform::scalar::rotate_quarter_turn(*source, destination, Rotation::Cw90);
            return;
        }
        let mut x0 = 0usize;
        while x0 + step <= height {
            let column = height - 1 - (x0 + step - 1);
            let mut y0 = 0usize;
            while y0 + step <= width {
                // SAFETY: the tile of pixels lies inside both planes.
                unsafe { rotate_tile(source, destination, x0, y0, column, step, pixel_bytes) };
                y0 += step;
            }
            while y0 < width {
                let mut index = 0;
                while index < step {
                    let source_row = x0 + index;
                    // SAFETY: source and destination pixel coordinates are inside their planes.
                    unsafe {
                        let source_offset = source_row * source.stride + y0 * pixel_bytes;
                        let destination_offset = y0 * destination.stride + (height - 1 - source_row) * pixel_bytes;
                        std::ptr::copy_nonoverlapping(
                            source.bytes.as_ptr().add(source_offset),
                            destination.bytes.as_mut_ptr().cast::<u8>().add(destination_offset),
                            pixel_bytes,
                        );
                    }
                    index += 1;
                }
                y0 += 1;
            }
            x0 += step;
        }
        while x0 < height {
            let mut y0 = 0;
            while y0 < width {
                // SAFETY: source and destination pixel coordinates are inside their planes.
                unsafe {
                    let source_offset = x0 * source.stride + y0 * pixel_bytes;
                    let destination_offset = y0 * destination.stride + (height - 1 - x0) * pixel_bytes;
                    std::ptr::copy_nonoverlapping(
                        source.bytes.as_ptr().add(source_offset),
                        destination.bytes.as_mut_ptr().cast::<u8>().add(destination_offset),
                        pixel_bytes,
                    );
                }
                y0 += 1;
            }
            x0 += 1;
        }
    }

    #[target_feature(enable = "avx2")]
    unsafe fn rotate_tile(
        source: &SourcePlane<'_>,
        destination: &mut DestinationPlane<'_>,
        x0: usize,
        y0: usize,
        column: usize,
        step: usize,
        pixel_bytes: usize,
    ) {
        // SAFETY: the tile lies inside both planes; loads/stores match the tile width per row.
        unsafe {
            let src_base = source.bytes.as_ptr();
            let dst_base = destination.bytes.as_mut_ptr().cast::<u8>();
            match pixel_bytes {
                1 => {
                    let mut rows = [_mm_setzero_si128(); 8];
                    let mut index = 0;
                    while index < step {
                        rows[index] = _mm_loadl_epi64(src_base.add((x0 + index) * source.stride + y0) as *const __m128i);
                        index += 1;
                    }
                    let transposed = transpose_u8(rows);
                    index = 0;
                    let pattern = _mm_setr_epi8(7, 6, 5, 4, 3, 2, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0);
                    while index < step {
                        let row = _mm_shuffle_epi8(transposed[index], pattern);
                        _mm_storel_epi64(dst_base.add((y0 + index) * destination.stride + column) as *mut __m128i, row);
                        index += 1;
                    }
                }
                2 => {
                    let mut rows = [_mm_setzero_si128(); 8];
                    let mut index = 0;
                    while index < step {
                        rows[index] = _mm_loadu_si128(src_base.add((x0 + index) * source.stride + y0 * 2) as *const __m128i);
                        index += 1;
                    }
                    let transposed = transpose_u16(rows);
                    index = 0;
                    let pattern = _mm_loadu_si128(REVERSE_U16.as_ptr() as *const __m128i);
                    while index < step {
                        let row = _mm_shuffle_epi8(transposed[index], pattern);
                        _mm_storeu_si128(dst_base.add((y0 + index) * destination.stride + column * 2) as *mut __m128i, row);
                        index += 1;
                    }
                }
                4 => {
                    let mut rows = [_mm256_setzero_si256(); 8];
                    let mut index = 0;
                    while index < step {
                        rows[index] = _mm256_loadu_si256(src_base.add((x0 + index) * source.stride + y0 * 4) as *const __m256i);
                        index += 1;
                    }
                    let transposed = transpose_u32(rows);
                    index = 0;
                    let pattern = _mm256_loadu_si256(REVERSE_U32.as_ptr() as *const __m256i);
                    while index < step {
                        let row = _mm256_permute2x128_si256(
                            _mm256_shuffle_epi8(transposed[index], pattern),
                            _mm256_shuffle_epi8(transposed[index], pattern),
                            0x01,
                        );
                        _mm256_storeu_si256(dst_base.add((y0 + index) * destination.stride + column * 4) as *mut __m256i, row);
                        index += 1;
                    }
                }
                3 => {
                    let mut rows = [_mm256_setzero_si256(); 8];
                    let mut index = 0;
                    while index < step {
                        rows[index] = load_rgb_row(src_base.add((x0 + index) * source.stride + y0 * 3));
                        index += 1;
                    }
                    let transposed = transpose_rgb(rows, true);
                    index = 0;
                    while index < step {
                        store_rgb_row(dst_base.add((y0 + index) * destination.stride + column * 3), transposed[index]);
                        index += 1;
                    }
                }
                8 => {
                    let mut rows = [_mm256_setzero_si256(); 4];
                    let mut index = 0;
                    while index < step {
                        rows[index] = _mm256_loadu_si256(src_base.add((x0 + index) * source.stride + y0 * 8) as *const __m256i);
                        index += 1;
                    }
                    let transposed = transpose_qword4(rows);
                    index = 0;
                    while index < step {
                        let swapped = _mm256_shuffle_epi32(transposed[index], 0x4E);
                        let row = _mm256_permute2x128_si256(swapped, swapped, 0x01);
                        _mm256_storeu_si256(dst_base.add((y0 + index) * destination.stride + column * 8) as *mut __m256i, row);
                        index += 1;
                    }
                }
                _ => {
                    let row0 = _mm256_loadu_si256(src_base.add(x0 * source.stride + y0 * 16) as *const __m256i);
                    let row1 = _mm256_loadu_si256(src_base.add((x0 + 1) * source.stride + y0 * 16) as *const __m256i);
                    let out0 = _mm256_permute2x128_si256(row1, row0, 0x20);
                    let out1 = _mm256_permute2x128_si256(row1, row0, 0x31);
                    _mm256_storeu_si256(dst_base.add(y0 * destination.stride + column * 16) as *mut __m256i, out0);
                    _mm256_storeu_si256(dst_base.add((y0 + 1) * destination.stride + column * 16) as *mut __m256i, out1);
                }
            }
        }
    }
}

/// SAFETY: the caller guarantees `src` and `dst` hold `pixels * pixel_bytes` bytes.
#[inline(always)]
pub(super) unsafe fn reverse_pixels(src: *const u8, dst: *mut u8, pixels: usize, pixel_bytes: usize) -> (usize, usize) {
    // SAFETY: AVX2 was detected before calling and buffers are in range.
    let done = unsafe { kernels::reverse_pixels(src, dst, pixels, pixel_bytes) };
    (done, pixels)
}

/// SAFETY: the caller guarantees `src` and `dst` hold `pixels * 3` bytes.
#[inline(always)]
pub(super) unsafe fn reverse_pixels_rgb(src: *const u8, dst: *mut u8, pixels: usize) -> (usize, usize) {
    // SAFETY: AVX2 was detected before calling and buffers are in range.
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
