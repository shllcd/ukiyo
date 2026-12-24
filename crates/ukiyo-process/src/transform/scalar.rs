use std::mem::MaybeUninit;
use std::ops::Range;
use std::ptr;

use super::{DestinationPlane, Rotation, SourcePlane};

pub(super) fn copy_bytes(src: &[u8], dst: &mut [MaybeUninit<u8>]) {
    debug_assert_eq!(src.len(), dst.len());
    // SAFETY: both slices have the same length and belong to distinct allocations.
    unsafe { ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr().cast::<u8>(), src.len()) };
}

#[inline]
fn copy_pixel(src: &[u8], dst: &mut [MaybeUninit<u8>], source_offset: usize, destination_offset: usize, pixel_bytes: usize) {
    let source = &src[source_offset..source_offset + pixel_bytes];
    let destination = &mut dst[destination_offset..destination_offset + pixel_bytes];
    // SAFETY: the bounded slices have equal length and do not alias.
    unsafe { ptr::copy_nonoverlapping(source.as_ptr(), destination.as_mut_ptr().cast::<u8>(), pixel_bytes) };
}

pub(super) fn reverse_pixels_range(src: &[u8], dst: &mut [MaybeUninit<u8>], pixel_bytes: usize, start: usize, end: usize) {
    debug_assert_eq!(src.len(), dst.len());
    debug_assert_eq!(src.len() % pixel_bytes, 0);
    let pixels = src.len() / pixel_bytes;
    debug_assert!(start <= end && end <= pixels);
    for index in start..end {
        let source_index = start + end - 1 - index;
        copy_pixel(src, dst, source_index * pixel_bytes, index * pixel_bytes, pixel_bytes);
    }
}

pub(super) fn rotate_quarter_turn(source: SourcePlane<'_>, destination: &mut DestinationPlane<'_>, rotation: Rotation) {
    const TILE: usize = 32;
    let mut y = 0usize;
    while y < source.height {
        let y_end = (y + TILE).min(source.height);
        let mut x = 0usize;
        while x < source.width {
            let x_end = (x + TILE).min(source.width);
            rotate_region(source, destination, x..x_end, y..y_end, rotation);
            x = x_end;
        }
        y = y_end;
    }
}

pub(super) fn rotate_region(
    source: SourcePlane<'_>,
    destination: &mut DestinationPlane<'_>,
    x_range: Range<usize>,
    y_range: Range<usize>,
    rotation: Rotation,
) {
    for y in y_range {
        let source_row = y * source.stride;
        for x in x_range.clone() {
            let source_offset = source_row + x * source.pixel_bytes;
            let (destination_x, destination_y) = match rotation {
                Rotation::Cw90 => (source.height - 1 - y, x),
                Rotation::Cw180 => (source.width - 1 - x, source.height - 1 - y),
                Rotation::Cw270 => (y, source.width - 1 - x),
            };
            let destination_offset = destination_y * destination.stride + destination_x * source.pixel_bytes;
            copy_pixel(source.bytes, destination.bytes, source_offset, destination_offset, source.pixel_bytes);
        }
    }
}
