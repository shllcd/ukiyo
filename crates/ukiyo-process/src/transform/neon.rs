use std::arch::aarch64::*;
use std::mem::MaybeUninit;
use std::ptr;

use super::{DestinationPlane, Rotation, SourcePlane, scalar};

#[target_feature(enable = "neon")]
fn reverse_lanes<const PIXEL_BYTES: usize>(value: uint8x16_t) -> uint8x16_t {
    match PIXEL_BYTES {
        1 => {
            let reversed = vrev64q_u8(value);
            vextq_u8::<8>(reversed, reversed)
        }
        2 => {
            let reversed = vrev64q_u16(vreinterpretq_u16_u8(value));
            let reversed = vreinterpretq_u8_u16(reversed);
            vextq_u8::<8>(reversed, reversed)
        }
        4 => {
            let reversed = vrev64q_u32(vreinterpretq_u32_u8(value));
            let reversed = vreinterpretq_u8_u32(reversed);
            vextq_u8::<8>(reversed, reversed)
        }
        8 => vextq_u8::<8>(value, value),
        _ => value,
    }
}

#[target_feature(enable = "neon")]
unsafe fn reverse_pixels_typed<const PIXEL_BYTES: usize>(src: *const u8, dst: *mut u8, pixels: usize) -> (usize, usize) {
    let chunk = 16 / PIXEL_BYTES;
    let mut left = 0usize;
    let mut right = pixels;
    while right - left >= chunk * 2 {
        let left_offset = left * PIXEL_BYTES;
        let right_offset = (right - chunk) * PIXEL_BYTES;
        // SAFETY: the loop bounds keep both 16-byte accesses inside `pixels * PIXEL_BYTES` bytes.
        unsafe {
            let from_right = vld1q_u8(src.add(right_offset));
            vst1q_u8(dst.add(left_offset), reverse_lanes::<PIXEL_BYTES>(from_right));
            let from_left = vld1q_u8(src.add(left_offset));
            vst1q_u8(dst.add(right_offset), reverse_lanes::<PIXEL_BYTES>(from_left));
        }
        left += chunk;
        right -= chunk;
    }
    (left, right)
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn reverse_pixels(src: *const u8, dst: *mut u8, pixels: usize, pixel_bytes: usize) -> (usize, usize) {
    // SAFETY: the caller guarantees both pointers are valid for `pixels * pixel_bytes` bytes and do not overlap.
    unsafe {
        match pixel_bytes {
            1 => reverse_pixels_typed::<1>(src, dst, pixels),
            2 => reverse_pixels_typed::<2>(src, dst, pixels),
            4 => reverse_pixels_typed::<4>(src, dst, pixels),
            8 => reverse_pixels_typed::<8>(src, dst, pixels),
            16 => reverse_pixels_typed::<16>(src, dst, pixels),
            _ => (0, pixels),
        }
    }
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn reverse_pixels_rgb(src: *const u8, dst: *mut u8, pixels: usize) {
    let mut index = 0usize;
    while index + 16 <= pixels {
        // SAFETY: the loop bounds keep both 48-byte accesses inside `pixels * 3` bytes.
        unsafe {
            let value = vld3q_u8(src.add(index * 3));
            let reversed = uint8x16x3_t(reverse_lanes::<1>(value.0), reverse_lanes::<1>(value.1), reverse_lanes::<1>(value.2));
            vst3q_u8(dst.add((pixels - index - 16) * 3), reversed);
        }
        index += 16;
    }
    while index < pixels {
        let source_offset = index * 3;
        let destination_offset = (pixels - 1 - index) * 3;
        // SAFETY: the loop bounds keep both three-byte pixel accesses inside `pixels * 3` bytes.
        unsafe { ptr::copy_nonoverlapping(src.add(source_offset), dst.add(destination_offset), 3) };
        index += 1;
    }
}

#[target_feature(enable = "neon")]
fn transpose_8x8_u8(rows: [uint8x8_t; 8]) -> [uint8x8_t; 8] {
    let a0 = vtrn1_u8(rows[0], rows[1]);
    let b0 = vtrn2_u8(rows[0], rows[1]);
    let a1 = vtrn1_u8(rows[2], rows[3]);
    let b1 = vtrn2_u8(rows[2], rows[3]);
    let a2 = vtrn1_u8(rows[4], rows[5]);
    let b2 = vtrn2_u8(rows[4], rows[5]);
    let a3 = vtrn1_u8(rows[6], rows[7]);
    let b3 = vtrn2_u8(rows[6], rows[7]);

    let c0 = vreinterpret_u8_u16(vtrn1_u16(vreinterpret_u16_u8(a0), vreinterpret_u16_u8(a1)));
    let d0 = vreinterpret_u8_u16(vtrn2_u16(vreinterpret_u16_u8(a0), vreinterpret_u16_u8(a1)));
    let c1 = vreinterpret_u8_u16(vtrn1_u16(vreinterpret_u16_u8(a2), vreinterpret_u16_u8(a3)));
    let d1 = vreinterpret_u8_u16(vtrn2_u16(vreinterpret_u16_u8(a2), vreinterpret_u16_u8(a3)));
    let e0 = vreinterpret_u8_u16(vtrn1_u16(vreinterpret_u16_u8(b0), vreinterpret_u16_u8(b1)));
    let f0 = vreinterpret_u8_u16(vtrn2_u16(vreinterpret_u16_u8(b0), vreinterpret_u16_u8(b1)));
    let e1 = vreinterpret_u8_u16(vtrn1_u16(vreinterpret_u16_u8(b2), vreinterpret_u16_u8(b3)));
    let f1 = vreinterpret_u8_u16(vtrn2_u16(vreinterpret_u16_u8(b2), vreinterpret_u16_u8(b3)));

    [
        vreinterpret_u8_u32(vtrn1_u32(vreinterpret_u32_u8(c0), vreinterpret_u32_u8(c1))),
        vreinterpret_u8_u32(vtrn1_u32(vreinterpret_u32_u8(e0), vreinterpret_u32_u8(e1))),
        vreinterpret_u8_u32(vtrn1_u32(vreinterpret_u32_u8(d0), vreinterpret_u32_u8(d1))),
        vreinterpret_u8_u32(vtrn1_u32(vreinterpret_u32_u8(f0), vreinterpret_u32_u8(f1))),
        vreinterpret_u8_u32(vtrn2_u32(vreinterpret_u32_u8(c0), vreinterpret_u32_u8(c1))),
        vreinterpret_u8_u32(vtrn2_u32(vreinterpret_u32_u8(e0), vreinterpret_u32_u8(e1))),
        vreinterpret_u8_u32(vtrn2_u32(vreinterpret_u32_u8(d0), vreinterpret_u32_u8(d1))),
        vreinterpret_u8_u32(vtrn2_u32(vreinterpret_u32_u8(f0), vreinterpret_u32_u8(f1))),
    ]
}

#[target_feature(enable = "neon")]
fn transpose_8x8_u16(rows: [uint16x8_t; 8]) -> [uint16x8_t; 8] {
    let a0 = vtrn1q_u16(rows[0], rows[1]);
    let b0 = vtrn2q_u16(rows[0], rows[1]);
    let a1 = vtrn1q_u16(rows[2], rows[3]);
    let b1 = vtrn2q_u16(rows[2], rows[3]);
    let a2 = vtrn1q_u16(rows[4], rows[5]);
    let b2 = vtrn2q_u16(rows[4], rows[5]);
    let a3 = vtrn1q_u16(rows[6], rows[7]);
    let b3 = vtrn2q_u16(rows[6], rows[7]);

    let c0 = vreinterpretq_u16_u32(vtrn1q_u32(vreinterpretq_u32_u16(a0), vreinterpretq_u32_u16(a1)));
    let d0 = vreinterpretq_u16_u32(vtrn2q_u32(vreinterpretq_u32_u16(a0), vreinterpretq_u32_u16(a1)));
    let c1 = vreinterpretq_u16_u32(vtrn1q_u32(vreinterpretq_u32_u16(a2), vreinterpretq_u32_u16(a3)));
    let d1 = vreinterpretq_u16_u32(vtrn2q_u32(vreinterpretq_u32_u16(a2), vreinterpretq_u32_u16(a3)));
    let e0 = vreinterpretq_u16_u32(vtrn1q_u32(vreinterpretq_u32_u16(b0), vreinterpretq_u32_u16(b1)));
    let f0 = vreinterpretq_u16_u32(vtrn2q_u32(vreinterpretq_u32_u16(b0), vreinterpretq_u32_u16(b1)));
    let e1 = vreinterpretq_u16_u32(vtrn1q_u32(vreinterpretq_u32_u16(b2), vreinterpretq_u32_u16(b3)));
    let f1 = vreinterpretq_u16_u32(vtrn2q_u32(vreinterpretq_u32_u16(b2), vreinterpretq_u32_u16(b3)));

    [
        vreinterpretq_u16_u64(vtrn1q_u64(vreinterpretq_u64_u16(c0), vreinterpretq_u64_u16(c1))),
        vreinterpretq_u16_u64(vtrn1q_u64(vreinterpretq_u64_u16(e0), vreinterpretq_u64_u16(e1))),
        vreinterpretq_u16_u64(vtrn1q_u64(vreinterpretq_u64_u16(d0), vreinterpretq_u64_u16(d1))),
        vreinterpretq_u16_u64(vtrn1q_u64(vreinterpretq_u64_u16(f0), vreinterpretq_u64_u16(f1))),
        vreinterpretq_u16_u64(vtrn2q_u64(vreinterpretq_u64_u16(c0), vreinterpretq_u64_u16(c1))),
        vreinterpretq_u16_u64(vtrn2q_u64(vreinterpretq_u64_u16(e0), vreinterpretq_u64_u16(e1))),
        vreinterpretq_u16_u64(vtrn2q_u64(vreinterpretq_u64_u16(d0), vreinterpretq_u64_u16(d1))),
        vreinterpretq_u16_u64(vtrn2q_u64(vreinterpretq_u64_u16(f0), vreinterpretq_u64_u16(f1))),
    ]
}

#[target_feature(enable = "neon")]
fn transpose_4x4_u32(rows: [uint32x4_t; 4]) -> [uint32x4_t; 4] {
    let a0 = vtrn1q_u32(rows[0], rows[1]);
    let b0 = vtrn2q_u32(rows[0], rows[1]);
    let a1 = vtrn1q_u32(rows[2], rows[3]);
    let b1 = vtrn2q_u32(rows[2], rows[3]);
    [
        vreinterpretq_u32_u64(vtrn1q_u64(vreinterpretq_u64_u32(a0), vreinterpretq_u64_u32(a1))),
        vreinterpretq_u32_u64(vtrn1q_u64(vreinterpretq_u64_u32(b0), vreinterpretq_u64_u32(b1))),
        vreinterpretq_u32_u64(vtrn2q_u64(vreinterpretq_u64_u32(a0), vreinterpretq_u64_u32(a1))),
        vreinterpretq_u32_u64(vtrn2q_u64(vreinterpretq_u64_u32(b0), vreinterpretq_u64_u32(b1))),
    ]
}

#[target_feature(enable = "neon")]
fn transpose_2x2_u64(rows: [uint64x2_t; 2]) -> [uint64x2_t; 2] {
    [vtrn1q_u64(rows[0], rows[1]), vtrn2q_u64(rows[0], rows[1])]
}

fn rotate_edges(source: SourcePlane<'_>, destination: &mut DestinationPlane<'_>, full_w: usize, full_h: usize, is_clockwise: bool) {
    let rotation = if is_clockwise { Rotation::Cw90 } else { Rotation::Cw270 };
    if full_w < source.width {
        scalar::rotate_region(source, destination, full_w..source.width, 0..source.height, rotation);
    }
    if full_h < source.height {
        scalar::rotate_region(source, destination, 0..full_w, full_h..source.height, rotation);
    }
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn rotate_u8(source: SourcePlane<'_>, destination: &mut DestinationPlane<'_>, is_clockwise: bool) {
    const TILE: usize = 8;
    let full_w = source.width - source.width % TILE;
    let full_h = source.height - source.height % TILE;
    {
        let src = source.bytes.as_ptr();
        let dst = destination.bytes.as_mut_ptr().cast::<u8>();
        let mut sy = 0usize;
        while sy < full_h {
            let mut sx = 0usize;
            while sx < full_w {
                let base = sy * source.stride + sx;
                // SAFETY: full tiles keep all loads and stores inside the source and destination slices.
                unsafe {
                    let pointer = src.add(base);
                    let rows = [
                        vld1_u8(pointer),
                        vld1_u8(pointer.add(source.stride)),
                        vld1_u8(pointer.add(2 * source.stride)),
                        vld1_u8(pointer.add(3 * source.stride)),
                        vld1_u8(pointer.add(4 * source.stride)),
                        vld1_u8(pointer.add(5 * source.stride)),
                        vld1_u8(pointer.add(6 * source.stride)),
                        vld1_u8(pointer.add(7 * source.stride)),
                    ];
                    let columns = transpose_8x8_u8(rows);
                    for (j, column) in columns.into_iter().enumerate() {
                        let value = if is_clockwise { vrev64_u8(column) } else { column };
                        let (row, column_pixel) =
                            if is_clockwise { (sx + j, source.height - sy - TILE) } else { (source.width - 1 - sx - j, sy) };
                        vst1_u8(dst.add(row * destination.stride + column_pixel), value);
                    }
                }
                sx += TILE;
            }
            sy += TILE;
        }
    }
    rotate_edges(source, destination, full_w, full_h, is_clockwise);
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn rotate_u16(source: SourcePlane<'_>, destination: &mut DestinationPlane<'_>, is_clockwise: bool) {
    const PIXEL_BYTES: usize = 2;
    const TILE: usize = 8;
    let full_w = source.width - source.width % TILE;
    let full_h = source.height - source.height % TILE;
    {
        let src = source.bytes.as_ptr();
        let dst = destination.bytes.as_mut_ptr().cast::<u8>();
        let mut sy = 0usize;
        while sy < full_h {
            let mut sx = 0usize;
            while sx < full_w {
                let base = sy * source.stride + sx * PIXEL_BYTES;
                // SAFETY: full tiles keep all loads and stores inside the source and destination slices.
                unsafe {
                    let pointer = src.add(base);
                    let rows = [
                        vreinterpretq_u16_u8(vld1q_u8(pointer)),
                        vreinterpretq_u16_u8(vld1q_u8(pointer.add(source.stride))),
                        vreinterpretq_u16_u8(vld1q_u8(pointer.add(2 * source.stride))),
                        vreinterpretq_u16_u8(vld1q_u8(pointer.add(3 * source.stride))),
                        vreinterpretq_u16_u8(vld1q_u8(pointer.add(4 * source.stride))),
                        vreinterpretq_u16_u8(vld1q_u8(pointer.add(5 * source.stride))),
                        vreinterpretq_u16_u8(vld1q_u8(pointer.add(6 * source.stride))),
                        vreinterpretq_u16_u8(vld1q_u8(pointer.add(7 * source.stride))),
                    ];
                    let columns = transpose_8x8_u16(rows);
                    for (j, column) in columns.into_iter().enumerate() {
                        let value = vreinterpretq_u8_u16(column);
                        let value = if is_clockwise { reverse_lanes::<2>(value) } else { value };
                        let (row, column_pixel) =
                            if is_clockwise { (sx + j, source.height - sy - TILE) } else { (source.width - 1 - sx - j, sy) };
                        vst1q_u8(dst.add(row * destination.stride + column_pixel * PIXEL_BYTES), value);
                    }
                }
                sx += TILE;
            }
            sy += TILE;
        }
    }
    rotate_edges(source, destination, full_w, full_h, is_clockwise);
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn rotate_u32(source: SourcePlane<'_>, destination: &mut DestinationPlane<'_>, is_clockwise: bool) {
    const PIXEL_BYTES: usize = 4;
    const TILE: usize = 4;
    let full_w = source.width - source.width % TILE;
    let full_h = source.height - source.height % TILE;
    {
        let src = source.bytes.as_ptr();
        let dst = destination.bytes.as_mut_ptr().cast::<u8>();
        let mut sy = 0usize;
        while sy < full_h {
            let mut sx = 0usize;
            while sx < full_w {
                let base = sy * source.stride + sx * PIXEL_BYTES;
                // SAFETY: full tiles keep all loads and stores inside the source and destination slices.
                unsafe {
                    let pointer = src.add(base);
                    let rows = [
                        vreinterpretq_u32_u8(vld1q_u8(pointer)),
                        vreinterpretq_u32_u8(vld1q_u8(pointer.add(source.stride))),
                        vreinterpretq_u32_u8(vld1q_u8(pointer.add(2 * source.stride))),
                        vreinterpretq_u32_u8(vld1q_u8(pointer.add(3 * source.stride))),
                    ];
                    let columns = transpose_4x4_u32(rows);
                    for (j, column) in columns.into_iter().enumerate() {
                        let value = vreinterpretq_u8_u32(column);
                        let value = if is_clockwise { reverse_lanes::<4>(value) } else { value };
                        let (row, column_pixel) =
                            if is_clockwise { (sx + j, source.height - sy - TILE) } else { (source.width - 1 - sx - j, sy) };
                        vst1q_u8(dst.add(row * destination.stride + column_pixel * PIXEL_BYTES), value);
                    }
                }
                sx += TILE;
            }
            sy += TILE;
        }
    }
    rotate_edges(source, destination, full_w, full_h, is_clockwise);
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn rotate_u64(source: SourcePlane<'_>, destination: &mut DestinationPlane<'_>, is_clockwise: bool) {
    const PIXEL_BYTES: usize = 8;
    const TILE: usize = 2;
    let full_w = source.width - source.width % TILE;
    let full_h = source.height - source.height % TILE;
    {
        let src = source.bytes.as_ptr();
        let dst = destination.bytes.as_mut_ptr().cast::<u8>();
        let mut sy = 0usize;
        while sy < full_h {
            let mut sx = 0usize;
            while sx < full_w {
                let base = sy * source.stride + sx * PIXEL_BYTES;
                // SAFETY: full tiles keep all loads and stores inside the source and destination slices.
                unsafe {
                    let pointer = src.add(base);
                    let rows = [vreinterpretq_u64_u8(vld1q_u8(pointer)), vreinterpretq_u64_u8(vld1q_u8(pointer.add(source.stride)))];
                    let columns = transpose_2x2_u64(rows);
                    for (j, column) in columns.into_iter().enumerate() {
                        let value = vreinterpretq_u8_u64(column);
                        let value = if is_clockwise { reverse_lanes::<8>(value) } else { value };
                        let (row, column_pixel) =
                            if is_clockwise { (sx + j, source.height - sy - TILE) } else { (source.width - 1 - sx - j, sy) };
                        vst1q_u8(dst.add(row * destination.stride + column_pixel * PIXEL_BYTES), value);
                    }
                }
                sx += TILE;
            }
            sy += TILE;
        }
    }
    rotate_edges(source, destination, full_w, full_h, is_clockwise);
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn rotate_u128(source: SourcePlane<'_>, destination: &mut DestinationPlane<'_>, is_clockwise: bool) {
    const PIXEL_BYTES: usize = 16;
    const TILE: usize = 32;
    let src = source.bytes.as_ptr();
    let dst = destination.bytes.as_mut_ptr().cast::<u8>();
    let mut tile_y = 0usize;
    while tile_y < source.height {
        let tile_y_end = (tile_y + TILE).min(source.height);
        let mut tile_x = 0usize;
        while tile_x < source.width {
            let tile_x_end = (tile_x + TILE).min(source.width);
            for y in tile_y..tile_y_end {
                for x in tile_x..tile_x_end {
                    let (destination_x, destination_y) = if is_clockwise { (source.height - 1 - y, x) } else { (y, source.width - 1 - x) };
                    let source_offset = y * source.stride + x * PIXEL_BYTES;
                    let destination_offset = destination_y * destination.stride + destination_x * PIXEL_BYTES;
                    // SAFETY: the pixel coordinates are inside the source dimensions and destination dimensions match the rotation.
                    unsafe {
                        let value = vld1q_u8(src.add(source_offset));
                        vst1q_u8(dst.add(destination_offset), value);
                    }
                }
            }
            tile_x = tile_x_end;
        }
        tile_y = tile_y_end;
    }
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn rotate_rgb(source: SourcePlane<'_>, destination: &mut DestinationPlane<'_>, is_clockwise: bool) {
    const PIXEL_BYTES: usize = 3;
    const TILE: usize = 8;
    let full_w = source.width - source.width % TILE;
    let full_h = source.height - source.height % TILE;
    {
        let src = source.bytes.as_ptr();
        let dst = destination.bytes.as_mut_ptr().cast::<u8>();
        let zero = vdup_n_u8(0);
        const BLOCK: usize = 32;
        let mut block_y = 0usize;
        while block_y < full_h {
            let block_y_end = (block_y + BLOCK).min(full_h);
            let mut block_x = 0usize;
            while block_x < full_w {
                let block_x_end = (block_x + BLOCK).min(full_w);
                let mut sy = block_y;
                while sy < block_y_end {
                    let mut sx = block_x;
                    while sx < block_x_end {
                        let base = sy * source.stride + sx * PIXEL_BYTES;
                        // SAFETY: full tiles keep all loads and stores inside the source and destination slices.
                        unsafe {
                            let pointer = src.add(base);
                            let mut red = [zero; TILE];
                            let mut green = [zero; TILE];
                            let mut blue = [zero; TILE];
                            for row in 0..TILE {
                                let value = vld3_u8(pointer.add(row * source.stride));
                                red[row] = value.0;
                                green[row] = value.1;
                                blue[row] = value.2;
                            }
                            let red = transpose_8x8_u8(red);
                            let green = transpose_8x8_u8(green);
                            let blue = transpose_8x8_u8(blue);
                            for (col, ((red, green), blue)) in red.into_iter().zip(green).zip(blue).enumerate() {
                                let source_x = sx + col;
                                let (row, column) =
                                    if is_clockwise { (source_x, source.height - sy - TILE) } else { (source.width - 1 - source_x, sy) };
                                let (red, green, blue) =
                                    if is_clockwise { (vrev64_u8(red), vrev64_u8(green), vrev64_u8(blue)) } else { (red, green, blue) };
                                vst3_u8(dst.add(row * destination.stride + column * PIXEL_BYTES), uint8x8x3_t(red, green, blue));
                            }
                        }
                        sx += TILE;
                    }
                    sy += TILE;
                }
                block_x = block_x_end;
            }
            block_y = block_y_end;
        }
    }
    rotate_edges(source, destination, full_w, full_h, is_clockwise);
}

pub(super) fn reverse_row(src: &[u8], dst: &mut [MaybeUninit<u8>], pixels: usize, pixel_bytes: usize) {
    debug_assert_eq!(src.len(), pixels * pixel_bytes);
    debug_assert_eq!(dst.len(), src.len());
    // SAFETY: both slices contain `pixels * pixel_bytes` valid bytes and do not alias.
    let (left, right) = unsafe { reverse_pixels(src.as_ptr(), dst.as_mut_ptr().cast::<u8>(), pixels, pixel_bytes) };
    scalar::reverse_pixels_range(src, dst, pixel_bytes, left, right);
}

pub(super) fn reverse_row_rgb(src: &[u8], dst: &mut [MaybeUninit<u8>], pixels: usize, pixel_bytes: usize) {
    debug_assert_eq!(pixel_bytes, 3);
    debug_assert_eq!(src.len(), pixels * 3);
    debug_assert_eq!(dst.len(), src.len());
    // SAFETY: both slices contain `pixels * 3` valid bytes and do not alias.
    unsafe { reverse_pixels_rgb(src.as_ptr(), dst.as_mut_ptr().cast::<u8>(), pixels) };
}
