use std::ptr;

use rayon::iter::{IntoParallelIterator, ParallelIterator};
use ukiyo_image::Layout;

#[cfg(not(target_arch = "aarch64"))]
use super::kernel::AxisKernel;
#[cfg(not(target_arch = "aarch64"))]
use ukiyo_image::Dtype;

#[cfg(not(target_arch = "aarch64"))]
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
                    *value = source.mul_add(coeff, *value);
                }
            }
            dst_row[x * C..(x + 1) * C].copy_from_slice(&acc[..C]);
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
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
        for (x, dst_value) in dst_row.iter_mut().enumerate() {
            let mut acc = 0.0f32;
            for (k, &coeff) in coeffs.iter().enumerate() {
                acc = src[(start + k) * src_stride + x].mul_add(coeff, acc);
            }
            *dst_value = acc;
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[expect(clippy::too_many_arguments, reason = "u8 vertical kernel carries source and padded destination parameters")]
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
        for (x, dst_value) in dst_row.iter_mut().enumerate() {
            let mut acc = 0i32;
            for (k, &coeff) in coeffs.iter().enumerate() {
                acc += i32::from(src[(start + k) * src_stride + x]) * i32::from(coeff);
            }
            *dst_value = acc as f32 * scale;
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub(super) fn multiply_alpha_f32(values: &mut [f32], channels: usize) {
    let alpha_index = channels - 1;
    for pixel in values.chunks_exact_mut(channels) {
        let alpha = pixel[alpha_index];
        for value in &mut pixel[..alpha_index] {
            *value *= alpha;
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
pub(super) fn divide_alpha_f32(values: &mut [f32], channels: usize) {
    let alpha_index = channels - 1;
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

#[cfg(not(target_arch = "aarch64"))]
pub(super) fn multiply_alpha_u8_rows(src: &[u8], src_stride: usize, dst: &mut [u8], row_len: usize, height: usize, channels: usize) {
    let alpha_index = channels - 1;
    for y in 0..height {
        let source_row = &src[y * src_stride..y * src_stride + row_len];
        let dst_row = &mut dst[y * row_len..(y + 1) * row_len];
        for (source, target) in source_row.chunks_exact(channels).zip(dst_row.chunks_exact_mut(channels)) {
            let alpha = u32::from(source[alpha_index]);
            for channel in 0..alpha_index {
                target[channel] = ((u32::from(source[channel]) * alpha + 127) / 255) as u8;
            }
            target[alpha_index] = source[alpha_index];
        }
    }
}

#[cfg(not(target_arch = "aarch64"))]
#[expect(clippy::too_many_arguments, reason = "resize strip kernel shares tap and layout parameters")]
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
    for y in 0..rows {
        let source_row = &src[y * src_stride..y * src_stride + src_stride];
        let destination_row = unsafe { dst.add(y * dst_stride) };
        for x in 0..dst_width {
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

pub(super) unsafe fn copy_plane(src: &[u8], src_layout: Layout, dst: *mut u8, dst_layout: Layout) {
    let row_bytes = src_layout.row_bytes();
    let src_stride = src_layout.stride_bytes();
    let dst_stride = dst_layout.stride_bytes();
    let height = src_layout.height() as usize;
    if src_stride == row_bytes && dst_stride == row_bytes {
        // SAFETY: both contiguous planes contain the same number of initialized bytes.
        unsafe { ptr::copy_nonoverlapping(src.as_ptr(), dst, row_bytes * height) };
        return;
    }
    for y in 0..height {
        let source = src.as_ptr().wrapping_add(y * src_stride);
        let target = dst.wrapping_add(y * dst_stride);
        // SAFETY: both layouts have the same dimensions and the caller guarantees both buffers are valid.
        unsafe { ptr::copy_nonoverlapping(source, target, row_bytes) };
    }
}

#[inline]
pub(super) fn nearest_index(index: usize, in_len: usize, out_len: usize) -> usize {
    let scale = in_len as f64 / out_len as f64;
    (((index as f64 + 0.5) * scale) as usize).min(in_len - 1)
}

pub(super) fn nearest_offsets(in_len: usize, out_len: usize) -> Vec<usize> {
    (0..out_len).map(|index| nearest_index(index, in_len, out_len)).collect()
}

unsafe fn nearest_copy<const N: usize>(
    src: &[u8],
    src_stride: usize,
    src_height: usize,
    dst: *mut u8,
    dst_stride: usize,
    height: usize,
    x_offsets: &[usize],
) {
    let src_addr = src.as_ptr() as usize;
    let dst_addr = dst as usize;
    let process = |y: usize| {
        let source_y = nearest_index(y, src_height, height);
        let source_row = (src_addr as *const u8).wrapping_add(source_y * src_stride);
        let target_row = (dst_addr as *mut u8).wrapping_add(y * dst_stride);
        for (x, &source_offset) in x_offsets.iter().enumerate() {
            // SAFETY: the source and destination pixel coordinates are inside their layouts.
            unsafe {
                ptr::copy_nonoverlapping(source_row.add(source_offset), target_row.add(x * N), N);
            }
        }
    };
    if super::should_parallel(height * x_offsets.len(), 1) {
        (0..height).into_par_iter().for_each(process);
    } else {
        for y in 0..height {
            process(y);
        }
    }
}

pub(super) unsafe fn nearest_plane(src: &[u8], src_layout: Layout, dst: *mut u8, dst_layout: Layout) {
    let width = dst_layout.width() as usize;
    let height = dst_layout.height() as usize;
    let src_width = src_layout.width() as usize;
    let src_height = src_layout.height() as usize;
    let pixel_bytes = src_layout.row_bytes() / src_width;
    let src_stride = src_layout.stride_bytes();
    let dst_stride = dst_layout.stride_bytes();
    let x_offsets: Vec<usize> = nearest_offsets(src_width, width).into_iter().map(|offset| offset * pixel_bytes).collect();
    match pixel_bytes {
        1 => unsafe { nearest_copy::<1>(src, src_stride, src_height, dst, dst_stride, height, &x_offsets) },
        2 => unsafe { nearest_copy::<2>(src, src_stride, src_height, dst, dst_stride, height, &x_offsets) },
        3 => unsafe { nearest_copy::<3>(src, src_stride, src_height, dst, dst_stride, height, &x_offsets) },
        4 => unsafe { nearest_copy::<4>(src, src_stride, src_height, dst, dst_stride, height, &x_offsets) },
        8 => unsafe { nearest_copy::<8>(src, src_stride, src_height, dst, dst_stride, height, &x_offsets) },
        16 => unsafe { nearest_copy::<16>(src, src_stride, src_height, dst, dst_stride, height, &x_offsets) },
        _ => {
            let src_addr = src.as_ptr() as usize;
            let dst_addr = dst as usize;
            let process = |y: usize| {
                let source_y = nearest_index(y, src_height, height);
                let source_row = (src_addr as *const u8).wrapping_add(source_y * src_stride);
                let target_row = (dst_addr as *mut u8).wrapping_add(y * dst_stride);
                for (x, &source_offset) in x_offsets.iter().enumerate() {
                    // SAFETY: the source and destination pixel coordinates are inside their layouts.
                    unsafe {
                        ptr::copy_nonoverlapping(source_row.add(source_offset), target_row.add(x * pixel_bytes), pixel_bytes);
                    }
                }
            };
            if super::should_parallel(height * width, 1) {
                (0..height).into_par_iter().for_each(process);
            } else {
                for y in 0..height {
                    process(y);
                }
            }
        }
    }
}
