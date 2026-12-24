use std::mem::{align_of, size_of};
use std::slice;
use std::sync::atomic::{AtomicUsize, Ordering};

use rayon::iter::{IndexedParallelIterator, IntoParallelRefMutIterator, ParallelIterator};
use rayon::slice::ParallelSliceMut;
use ukiyo_image::{Dtype, Layout};

#[cfg(not(target_arch = "aarch64"))]
use super::avx2;
#[cfg(not(target_arch = "aarch64"))]
use super::avx512;
use super::cache::KernelCache;
use super::kernel::{AxisKernel, KernelKey};
#[cfg(target_arch = "aarch64")]
use super::neon;
use super::scalar;
use super::{Error, ResizeAlg, ResizeOptions, should_parallel};

const STRIP_PADDING: usize = 4;

const fn strip_rows<const C: usize>() -> usize {
    if C == 1 { 8 } else { 4 }
}

#[derive(Default)]
struct Scratch {
    strip: Vec<f32>,
    rows: Vec<f32>,
    band: Vec<f32>,
    premul: Vec<u8>,
}

impl Scratch {
    fn size_bytes(&self) -> usize {
        (self.strip.capacity() + self.rows.capacity() + self.band.capacity()) * size_of::<f32>() + self.premul.capacity()
    }
}

#[derive(Default)]
struct Buffers {
    source: Vec<f32>,
    temp: Vec<f32>,
    scratch: Vec<Scratch>,
}

#[derive(Default)]
pub(super) struct Engine {
    cache: KernelCache,
    buffers: Buffers,
}

impl Engine {
    pub(super) fn resize_plane(
        &mut self,
        src_layout: Layout,
        src_bytes: &[u8],
        dst_layout: Layout,
        dst_ptr: *mut u8,
        options: ResizeOptions,
    ) -> Result<(), Error> {
        match src_layout.channels() {
            1 => self.resize_plane_c::<1>(src_layout, src_bytes, dst_layout, dst_ptr, options),
            2 => self.resize_plane_c::<2>(src_layout, src_bytes, dst_layout, dst_ptr, options),
            3 => self.resize_plane_c::<3>(src_layout, src_bytes, dst_layout, dst_ptr, options),
            4 => self.resize_plane_c::<4>(src_layout, src_bytes, dst_layout, dst_ptr, options),
            channels => Err(Error::UnsupportedChannels(channels)),
        }
    }

    pub(super) fn size_of_internal_buffers(&self) -> usize {
        let Buffers { source, temp, scratch } = &self.buffers;
        let scratch_bytes = scratch.iter().map(Scratch::size_bytes).sum::<usize>();
        source.capacity() * size_of::<f32>() + temp.capacity() * size_of::<f32>() + scratch_bytes + self.cache.size_bytes()
    }

    pub(super) fn reset_internal_buffers(&mut self) {
        self.cache.clear();
        self.buffers = Buffers::default();
    }

    fn resize_plane_c<const C: usize>(
        &mut self,
        src_layout: Layout,
        src_bytes: &[u8],
        dst_layout: Layout,
        dst_ptr: *mut u8,
        options: ResizeOptions,
    ) -> Result<(), Error> {
        if src_layout.width() == dst_layout.width() && src_layout.height() == dst_layout.height() {
            // SAFETY: the caller guarantees both plane buffers match their layouts.
            unsafe { scalar::copy_plane(src_bytes, src_layout, dst_ptr, dst_layout) };
            return Ok(());
        }
        let need_alpha = options.is_alpha_used && (C == 2 || C == 4);
        match options.algorithm {
            ResizeAlg::Nearest => {
                nearest_dispatch(src_bytes, src_layout, dst_ptr, dst_layout);
                Ok(())
            }
            algorithm @ (ResizeAlg::Convolution(_) | ResizeAlg::Interpolation(_)) => {
                self.convolve::<C>(src_layout, src_bytes, dst_layout, dst_ptr, algorithm, need_alpha)
            }
        }
    }

    fn convolve<const C: usize>(
        &mut self,
        src_layout: Layout,
        src_bytes: &[u8],
        dst_layout: Layout,
        dst_ptr: *mut u8,
        algorithm: ResizeAlg,
        need_alpha: bool,
    ) -> Result<(), Error> {
        let (filter, adaptive) = match algorithm {
            ResizeAlg::Convolution(filter) => (filter, true),
            ResizeAlg::Interpolation(filter) => (filter, false),
            ResizeAlg::Nearest => return Ok(()),
        };
        let in_w = src_layout.width() as usize;
        let in_h = src_layout.height() as usize;
        let out_w = dst_layout.width() as usize;
        let out_h = dst_layout.height() as usize;
        let src_row_len = in_w * C;
        let Engine { cache, buffers } = self;
        let h_key = KernelKey { in_len: in_w, out_len: out_w, filter, adaptive };
        let v_key = KernelKey { in_len: in_h, out_len: out_h, filter, adaptive };
        let (h_kernel, v_kernel) = cache.pair(h_key, v_key);
        let vertical_first = vertical_first(h_kernel.taps, v_kernel.taps, in_w, in_h, out_w, out_h);
        if src_layout.dtype() == Dtype::U8 {
            let Buffers { scratch, .. } = buffers;
            let source_stride = src_layout.stride_bytes();
            if vertical_first {
                vertical_first_u8_fused::<C>(
                    src_bytes,
                    source_stride,
                    src_row_len,
                    dst_ptr,
                    dst_layout,
                    h_kernel,
                    v_kernel,
                    need_alpha,
                    scratch,
                )?;
            } else {
                horizontal_first_u8_fused::<C>(
                    src_bytes,
                    source_stride,
                    src_row_len,
                    in_h,
                    dst_ptr,
                    dst_layout,
                    h_kernel,
                    v_kernel,
                    need_alpha,
                    scratch,
                )?;
            }
            return Ok(());
        }
        let Buffers { source, temp, scratch, .. } = buffers;
        if !need_alpha
            && src_layout.dtype() == Dtype::F32
            && src_layout.stride_bytes() == src_layout.row_bytes()
            && let Some(values) = aligned_f32_slice(src_bytes, in_h * src_row_len)
        {
            run_f32_pipeline::<C>(
                values,
                src_row_len,
                temp,
                scratch,
                in_h,
                out_w,
                dst_ptr,
                dst_layout,
                h_kernel,
                v_kernel,
                need_alpha,
                vertical_first,
            )?;
            return Ok(());
        }
        prepare_source_f32::<C>(src_layout, src_bytes, source, need_alpha)?;
        run_f32_pipeline::<C>(
            source,
            src_row_len,
            temp,
            scratch,
            in_h,
            out_w,
            dst_ptr,
            dst_layout,
            h_kernel,
            v_kernel,
            need_alpha,
            vertical_first,
        )?;
        Ok(())
    }
}

fn vertical_first(h_taps: usize, v_taps: usize, src_width: usize, src_height: usize, dst_width: usize, dst_height: usize) -> bool {
    let h_taps = h_taps as u128;
    let v_taps = v_taps as u128;
    let h_first_cost = 2 * h_taps * dst_width as u128 * src_height as u128 + v_taps * dst_width as u128 * dst_height as u128;
    let v_first_cost = v_taps * src_width as u128 * dst_height as u128 + 2 * h_taps * dst_width as u128 * dst_height as u128;
    v_first_cost < h_first_cost
}

fn band_rows(rows: usize) -> usize {
    let tasks = rayon::current_num_threads().max(1) * 4;
    rows.div_ceil(tasks).max(1)
}

fn ensure_len<T: Clone>(values: &mut Vec<T>, len: usize, fill: T) {
    if values.len() < len {
        values.resize(len, fill);
    }
}

fn source_range(kernel: &AxisKernel, y0: usize, y1: usize) -> (usize, usize) {
    let mut start = kernel.starts[y0];
    let mut end = start + kernel.taps;
    for &row_start in &kernel.starts[y0 + 1..y1] {
        start = start.min(row_start);
        end = end.max(row_start + kernel.taps);
    }
    (start, end)
}

fn run_bands<E: Send>(
    scratches: &mut Vec<Scratch>,
    bands: usize,
    parallel: bool,
    process: impl Fn(&mut Scratch, usize) -> Result<(), E> + Sync,
) -> Result<(), E> {
    if bands == 0 {
        return Ok(());
    }
    if !parallel || rayon::current_num_threads() <= 1 {
        if scratches.is_empty() {
            scratches.push(Scratch::default());
        }
        let scratch = &mut scratches[0];
        for band_index in 0..bands {
            process(scratch, band_index)?;
        }
        return Ok(());
    }
    let workers = rayon::current_num_threads().min(bands).max(1);
    if scratches.len() < workers {
        scratches.resize_with(workers, Scratch::default);
    }
    let next_band = AtomicUsize::new(0);
    scratches[..workers].par_iter_mut().try_for_each(|scratch| {
        loop {
            let band_index = next_band.fetch_add(1, Ordering::Relaxed);
            if band_index >= bands {
                return Ok(());
            }
            process(scratch, band_index)?;
        }
    })
}

#[expect(clippy::too_many_arguments, reason = "fused strip pipeline shares layout, kernels and scratch pool")]
fn vertical_first_u8_fused<const C: usize>(
    source: &[u8],
    source_stride: usize,
    src_row_len: usize,
    dst_ptr: *mut u8,
    dst_layout: Layout,
    h_kernel: &AxisKernel,
    v_kernel: &AxisKernel,
    need_alpha: bool,
    scratches: &mut Vec<Scratch>,
) -> Result<(), Error> {
    let dst_width = dst_layout.width() as usize;
    let dst_height = dst_layout.height() as usize;
    let dst_stride = dst_layout.stride_bytes();
    let strip_stride = src_row_len + STRIP_PADDING;
    let band = band_rows(dst_height);
    let bands = dst_height.div_ceil(band);
    let parallel = should_parallel(dst_height * src_row_len, v_kernel.taps) || should_parallel(dst_height * dst_width * C, h_kernel.taps);
    let dst_addr = dst_ptr as usize;
    let process = |scratch: &mut Scratch, band_index: usize| -> Result<(), Error> {
        let Scratch { strip, premul, .. } = scratch;
        let y0 = band_index * band;
        let rows = (dst_height - y0).min(band);
        let source_start = if need_alpha {
            let (source_start, source_end) = source_range(v_kernel, y0, y0 + rows);
            let source_rows = source_end - source_start;
            let len = source_rows * src_row_len;
            ensure_len(premul, len, 0);
            let source_offset = source_start * source_stride;
            alpha_multiply_u8_rows(&source[source_offset..], source_stride, &mut premul[..len], src_row_len, source_rows, C);
            source_start
        } else {
            0
        };
        let (band_source, band_stride) = if need_alpha { (&premul[..], src_row_len) } else { (source, source_stride) };
        let mut done = 0usize;
        while done < rows {
            let count = (rows - done).min(strip_rows::<C>());
            let strip_len = count * strip_stride;
            ensure_len(strip, strip_len, 0.0);
            let strip_slice = &mut strip[..strip_len];
            vertical_u8_dispatch(
                band_source,
                band_stride,
                src_row_len,
                strip_slice,
                strip_stride,
                y0 + done,
                count,
                v_kernel,
                source_start,
            );
            let dst_row = (dst_addr as *mut u8).wrapping_add((y0 + done) * dst_stride);
            horizontal_store_dispatch::<C>(strip_slice, strip_stride, dst_row, dst_stride, count, dst_width, h_kernel, need_alpha);
            done += count;
        }
        Ok(())
    };
    run_bands(scratches, bands, parallel, process)
}

#[expect(clippy::too_many_arguments, reason = "fused strip pipeline shares layout, kernels and scratch pool")]
fn horizontal_first_u8_fused<const C: usize>(
    source: &[u8],
    source_stride: usize,
    src_row_len: usize,
    src_height: usize,
    dst_ptr: *mut u8,
    dst_layout: Layout,
    h_kernel: &AxisKernel,
    v_kernel: &AxisKernel,
    need_alpha: bool,
    scratches: &mut Vec<Scratch>,
) -> Result<(), Error> {
    let dst_width = dst_layout.width() as usize;
    let dst_height = dst_layout.height() as usize;
    let row_len = dst_width * C;
    let dst_stride = dst_layout.stride_bytes();
    let strip_stride = src_row_len + STRIP_PADDING;
    let parallel = should_parallel(dst_height * dst_width * C, h_kernel.taps) || should_parallel(dst_height * dst_width * C, v_kernel.taps);
    let tasks = if parallel { rayon::current_num_threads().max(1).min(dst_height) } else { 1 };
    let dst_addr = dst_ptr as usize;
    let process = |scratch: &mut Scratch, task_index: usize| -> Result<(), Error> {
        let Scratch { strip, rows: output_rows, band, premul } = scratch;
        let y0 = task_index * dst_height / tasks;
        let y1 = (task_index + 1) * dst_height / tasks;
        if y0 >= y1 {
            return Ok(());
        }
        let (source_start, source_end) = source_range(v_kernel, y0, y1);
        debug_assert!(source_end <= src_height);
        let source_rows = source_end - source_start;
        let band_len = source_rows * row_len;
        ensure_len(band, band_len, 0.0);
        let mut sy = source_start;
        while sy < source_end {
            let count = (source_end - sy).min(strip_rows::<C>());
            let strip_len = count * strip_stride;
            ensure_len(strip, strip_len, 0.0);
            if need_alpha {
                let premul_len = count * src_row_len;
                ensure_len(premul, premul_len, 0);
                let source_offset = sy * source_stride;
                alpha_multiply_u8_rows(&source[source_offset..], source_stride, &mut premul[..premul_len], src_row_len, count, C);
            }
            let strip_slice = &mut strip[..strip_len];
            for row_index in 0..count {
                let dst_offset = row_index * strip_stride;
                let dst_row = &mut strip_slice[dst_offset..dst_offset + src_row_len];
                let src_row = if need_alpha {
                    let offset = row_index * src_row_len;
                    &premul[offset..offset + src_row_len]
                } else {
                    let offset = (sy + row_index) * source_stride;
                    &source[offset..offset + src_row_len]
                };
                ukiyo_image::f32_from_bytes(src_row, Dtype::U8, dst_row)?;
            }
            let band_offset = (sy - source_start) * row_len;
            let band_slice = &mut band[band_offset..band_offset + count * row_len];
            horizontal_dispatch::<C>(strip_slice, strip_stride, band_slice, count, dst_width, h_kernel);
            sy += count;
        }
        let mut y = y0;
        while y < y1 {
            let count = (y1 - y).min(4);
            ensure_len(output_rows, count * row_len, 0.0);
            let output = &mut output_rows[..count * row_len];
            vertical_dispatch_from::<C>(&band[..band_len], row_len, output, y, count, v_kernel, source_start);
            if need_alpha {
                for row in output.chunks_exact_mut(row_len) {
                    alpha_divide_f32(row, C);
                }
            }
            for row_index in 0..count {
                let dst = (dst_addr as *mut u8).wrapping_add((y + row_index) * dst_stride);
                let values = &output[row_index * row_len..(row_index + 1) * row_len];
                // SAFETY: the destination address covers the full plane and rows are disjoint.
                unsafe { write_row(values, dst, Dtype::U8) };
            }
            y += count;
        }
        Ok(())
    };
    run_bands(scratches, tasks, parallel, process)
}
fn aligned_f32_slice(bytes: &[u8], samples: usize) -> Option<&[f32]> {
    let needed = samples.checked_mul(size_of::<f32>())?;
    if bytes.len() < needed || !(bytes.as_ptr() as usize).is_multiple_of(align_of::<f32>()) {
        return None;
    }
    // SAFETY: alignment, length, and non-null slice origin were checked.
    Some(unsafe { slice::from_raw_parts(bytes.as_ptr().cast::<f32>(), samples) })
}

fn prepare_source_f32<const C: usize>(src_layout: Layout, src_bytes: &[u8], dst: &mut Vec<f32>, need_alpha: bool) -> Result<(), Error> {
    let width = src_layout.width() as usize;
    let height = src_layout.height() as usize;
    let row_len = width * C;
    let total = height * row_len;
    ensure_len(dst, total, 0.0);
    let dst_values = &mut dst[..total];
    let src_stride = src_layout.stride_bytes();
    let src_row_bytes = src_layout.row_bytes();
    let dtype = src_layout.dtype();
    for y in 0..height {
        let source = &src_bytes[y * src_stride..y * src_stride + src_row_bytes];
        let target = &mut dst_values[y * row_len..(y + 1) * row_len];
        ukiyo_image::f32_from_bytes(source, dtype, target)?;
    }
    if need_alpha {
        alpha_multiply_f32(dst_values, C);
    }
    Ok(())
}

fn nearest_dispatch(src: &[u8], src_layout: Layout, dst: *mut u8, dst_layout: Layout) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: the caller guarantees both plane buffers match their layouts.
    unsafe {
        scalar::nearest_plane(src, src_layout, dst, dst_layout)
    };
    #[cfg(not(target_arch = "aarch64"))]
    {
        if avx512::available() {
            avx512::nearest_plane(src, src_layout, dst, dst_layout);
        } else {
            avx2::nearest_plane(src, src_layout, dst, dst_layout);
        }
    }
}

fn alpha_multiply_f32(values: &mut [f32], channels: usize) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: the slice length is a multiple of the supported channel count and NEON is available.
    unsafe {
        neon::multiply_alpha_f32(values, channels)
    };
    #[cfg(not(target_arch = "aarch64"))]
    if avx512::available() {
        avx512::multiply_alpha_f32(values, channels);
    } else {
        avx2::multiply_alpha_f32(values, channels);
    }
}

fn alpha_multiply_u8_rows(src: &[u8], src_stride: usize, dst: &mut [u8], row_len: usize, height: usize, channels: usize) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: source and destination hold complete rows and NEON is available.
    unsafe {
        neon::multiply_alpha_u8_rows(src, src_stride, dst, row_len, height, channels)
    };
    #[cfg(not(target_arch = "aarch64"))]
    if avx512::available() {
        avx512::multiply_alpha_u8_rows(src, src_stride, dst, row_len, height, channels);
    } else {
        avx2::multiply_alpha_u8_rows(src, src_stride, dst, row_len, height, channels);
    }
}

fn alpha_divide_f32(values: &mut [f32], channels: usize) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: the slice length is a multiple of the supported channel count and NEON is available.
    unsafe {
        neon::divide_alpha_f32(values, channels)
    };
    #[cfg(not(target_arch = "aarch64"))]
    if avx512::available() {
        avx512::divide_alpha_f32(values, channels);
    } else {
        avx2::divide_alpha_f32(values, channels);
    }
}

fn horizontal_dispatch<const C: usize>(
    src: &[f32],
    src_stride: usize,
    dst: &mut [f32],
    rows: usize,
    dst_width: usize,
    kernel: &AxisKernel,
) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: slices cover `rows` source and destination rows and NEON is available.
    unsafe {
        neon::horizontal_f32::<C>(src, src_stride, dst, rows, dst_width, kernel)
    };
    #[cfg(not(target_arch = "aarch64"))]
    if avx512::available() {
        avx512::horizontal_f32::<C>(src, src_stride, dst, rows, dst_width, kernel);
    } else {
        avx2::horizontal_f32::<C>(src, src_stride, dst, rows, dst_width, kernel);
    }
}

fn vertical_dispatch<const C: usize>(src: &[f32], src_stride: usize, dst: &mut [f32], y_start: usize, y_count: usize, kernel: &AxisKernel) {
    vertical_dispatch_from::<C>(src, src_stride, dst, y_start, y_count, kernel, 0);
}

fn vertical_dispatch_from<const C: usize>(
    src: &[f32],
    src_stride: usize,
    dst: &mut [f32],
    y_start: usize,
    y_count: usize,
    kernel: &AxisKernel,
    source_start: usize,
) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: slices cover the requested output rows and NEON is available.
        unsafe { neon::vertical_f32::<C>(src, src_stride, dst, y_start, y_count, kernel, source_start) };
    }
    #[cfg(not(target_arch = "aarch64"))]
    if avx512::available() {
        avx512::vertical_f32::<C>(src, src_stride, dst, y_start, y_count, kernel, source_start);
    } else {
        avx2::vertical_f32::<C>(src, src_stride, dst, y_start, y_count, kernel, source_start);
    }
}

#[expect(clippy::too_many_arguments, reason = "strip dispatch carries source, destination and kernel parameters")]
fn horizontal_store_dispatch<const C: usize>(
    src: &[f32],
    src_stride: usize,
    dst: *mut u8,
    dst_stride: usize,
    rows: usize,
    dst_width: usize,
    kernel: &AxisKernel,
    need_alpha: bool,
) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: source rows contain the required padding and destination rows are valid and disjoint.
    unsafe {
        neon::horizontal_store_u8::<C>(src, src_stride, dst, dst_stride, rows, dst_width, kernel, need_alpha);
    };
    #[cfg(not(target_arch = "aarch64"))]
    // SAFETY: source rows contain the required padding and destination rows are valid and disjoint.
    unsafe {
        if avx512::available() {
            avx512::horizontal_store_u8::<C>(src, src_stride, dst, dst_stride, rows, dst_width, kernel, need_alpha);
        } else {
            avx2::horizontal_store_u8::<C>(src, src_stride, dst, dst_stride, rows, dst_width, kernel, need_alpha);
        }
    };
}

#[expect(clippy::too_many_arguments, reason = "u8 vertical dispatch carries source and padded destination parameters")]
fn vertical_u8_dispatch(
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
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: slices cover the requested output rows and NEON is available.
        unsafe { neon::vertical_u8_to_f32(src, src_stride, row_len, dst, dst_stride, y_start, y_count, kernel, source_start) };
    }
    #[cfg(not(target_arch = "aarch64"))]
    if avx512::available() {
        avx512::vertical_u8_to_f32(src, src_stride, row_len, dst, dst_stride, y_start, y_count, kernel, source_start);
    } else {
        avx2::vertical_u8_to_f32(src, src_stride, row_len, dst, dst_stride, y_start, y_count, kernel, source_start);
    }
}

fn horizontal_pass_f32<const C: usize>(
    src: &[f32],
    src_stride: usize,
    temp: &mut Vec<f32>,
    height: usize,
    dst_width: usize,
    kernel: &AxisKernel,
) {
    let dst_row_len = dst_width * C;
    let len = height * dst_row_len;
    ensure_len(temp, len, 0.0);
    let dst = &mut temp[..len];
    if !should_parallel(height * dst_row_len, kernel.taps) {
        horizontal_dispatch::<C>(src, src_stride, dst, height, dst_width, kernel);
        return;
    }
    let band = band_rows(height);
    dst.par_chunks_mut(band * dst_row_len).enumerate().for_each(|(band_index, dst_rows)| {
        let y0 = band_index * band;
        let rows = dst_rows.len() / dst_row_len;
        horizontal_dispatch::<C>(&src[y0 * src_stride..], src_stride, dst_rows, rows, dst_width, kernel);
    });
}

#[expect(clippy::too_many_arguments, reason = "separable pipeline shares the kernel and destination layout")]
fn run_f32_pipeline<const C: usize>(
    source: &[f32],
    src_row_len: usize,
    temp: &mut Vec<f32>,
    scratches: &mut Vec<Scratch>,
    in_h: usize,
    out_w: usize,
    dst_ptr: *mut u8,
    dst_layout: Layout,
    h_kernel: &AxisKernel,
    v_kernel: &AxisKernel,
    need_alpha: bool,
    vertical_first: bool,
) -> Result<(), Error> {
    if vertical_first {
        vertical_pass_f32::<C>(source, src_row_len, temp, dst_layout.height() as usize, v_kernel);
        finish_horizontal::<C>(temp, src_row_len, dst_ptr, dst_layout, h_kernel, need_alpha, scratches)
    } else {
        horizontal_pass_f32::<C>(source, src_row_len, temp, in_h, out_w, h_kernel);
        finish_vertical::<C>(temp, out_w * C, dst_ptr, dst_layout, v_kernel, need_alpha, scratches)
    }
}

fn vertical_pass_f32<const C: usize>(src: &[f32], src_row_len: usize, temp: &mut Vec<f32>, dst_height: usize, kernel: &AxisKernel) {
    let len = dst_height * src_row_len;
    ensure_len(temp, len, 0.0);
    let dst = &mut temp[..len];
    if !should_parallel(dst_height * src_row_len, kernel.taps) {
        vertical_dispatch::<C>(src, src_row_len, dst, 0, dst_height, kernel);
        return;
    }
    let band = band_rows(dst_height);
    dst.par_chunks_mut(band * src_row_len).enumerate().for_each(|(band_index, dst_rows)| {
        let y0 = band_index * band;
        let rows = dst_rows.len() / src_row_len;
        vertical_dispatch::<C>(src, src_row_len, dst_rows, y0, rows, kernel);
    });
}

unsafe fn write_row(values: &[f32], dst: *mut u8, dtype: Dtype) {
    // SAFETY: the caller guarantees `dst` is valid for `values.len()` samples of `dtype`.
    unsafe { ukiyo_image::f32_to_bytes(values, dtype, dst) };
}

fn finish_horizontal<const C: usize>(
    temp: &[f32],
    temp_stride: usize,
    dst_ptr: *mut u8,
    dst_layout: Layout,
    kernel: &AxisKernel,
    need_alpha: bool,
    scratches: &mut Vec<Scratch>,
) -> Result<(), Error> {
    let dst_width = dst_layout.width() as usize;
    let dst_height = dst_layout.height() as usize;
    let row_len = dst_width * C;
    let dst_stride = dst_layout.stride_bytes();
    let dtype = dst_layout.dtype();
    let dst_addr = dst_ptr as usize;
    let band = band_rows(dst_height);
    let bands = dst_height.div_ceil(band);
    let process = |scratch: &mut Scratch, band_index: usize| -> Result<(), Error> {
        ensure_len(&mut scratch.rows, strip_rows::<C>() * row_len, 0.0);
        let y0 = band_index * band;
        let rows = (dst_height - y0).min(band);
        let mut done = 0usize;
        while done < rows {
            let count = (rows - done).min(strip_rows::<C>());
            let source_start = (y0 + done) * temp_stride;
            let output = &mut scratch.rows[..count * row_len];
            horizontal_dispatch::<C>(&temp[source_start..], temp_stride, output, count, dst_width, kernel);
            if need_alpha {
                for row in output.chunks_exact_mut(row_len) {
                    alpha_divide_f32(row, C);
                }
            }
            for row_index in 0..count {
                let dst = (dst_addr as *mut u8).wrapping_add((y0 + done + row_index) * dst_stride);
                let values = &output[row_index * row_len..(row_index + 1) * row_len];
                // SAFETY: the destination address covers the full plane and rows are disjoint.
                unsafe { write_row(values, dst, dtype) };
            }
            done += count;
        }
        Ok(())
    };
    let parallel = should_parallel(dst_height * dst_width * C, kernel.taps);
    run_bands(scratches, bands, parallel, process)
}

fn finish_vertical<const C: usize>(
    temp: &[f32],
    temp_stride: usize,
    dst_ptr: *mut u8,
    dst_layout: Layout,
    kernel: &AxisKernel,
    need_alpha: bool,
    scratches: &mut Vec<Scratch>,
) -> Result<(), Error> {
    let dst_width = dst_layout.width() as usize;
    let dst_height = dst_layout.height() as usize;
    let row_len = dst_width * C;
    let dst_stride = dst_layout.stride_bytes();
    let dtype = dst_layout.dtype();
    let dst_addr = dst_ptr as usize;
    let band = band_rows(dst_height);
    let bands = dst_height.div_ceil(band);
    let process = |scratch: &mut Scratch, band_index: usize| -> Result<(), Error> {
        ensure_len(&mut scratch.rows, strip_rows::<C>() * row_len, 0.0);
        let y0 = band_index * band;
        let rows = (dst_height - y0).min(band);
        let mut done = 0usize;
        while done < rows {
            let count = (rows - done).min(strip_rows::<C>());
            let output = &mut scratch.rows[..count * row_len];
            vertical_dispatch::<C>(temp, temp_stride, output, y0 + done, count, kernel);
            if need_alpha {
                for row in output.chunks_exact_mut(row_len) {
                    alpha_divide_f32(row, C);
                }
            }
            for row_index in 0..count {
                let dst = (dst_addr as *mut u8).wrapping_add((y0 + done + row_index) * dst_stride);
                let values = &output[row_index * row_len..(row_index + 1) * row_len];
                // SAFETY: the destination address covers the full plane and rows are disjoint.
                unsafe { write_row(values, dst, dtype) };
            }
            done += count;
        }
        Ok(())
    };
    let parallel = should_parallel(dst_height * dst_width * C, kernel.taps);
    run_bands(scratches, bands, parallel, process)
}
