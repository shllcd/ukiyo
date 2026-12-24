use std::mem::MaybeUninit;

use rayon::iter::{IndexedParallelIterator, ParallelIterator};
use rayon::slice::{ParallelSlice, ParallelSliceMut};

use super::Error;
use super::dtype::{Dtype, Sample};
use super::image::{Image, ImageData, ImageView};
use super::layout::{Layout, Layouts};
use super::plane::PlaneRef;

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod avx2;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod avx512;
#[cfg(target_arch = "aarch64")]
mod neon;
mod scalar;

const PARALLEL_THRESHOLD_SAMPLES: usize = 16_384;

pub(crate) trait Cast<D>: Sample
where
    D: Sample,
{
    fn convert_slice(src: &[Self], dst: &mut [MaybeUninit<D>]);
}

pub(crate) trait IntoStorage: Sample {
    fn into_storage(data: Vec<Self>) -> ImageData;
}

macro_rules! impl_into_storage {
    ($ty:ty) => {
        impl IntoStorage for $ty {
            #[inline(always)]
            fn into_storage(data: Vec<Self>) -> ImageData {
                data.into()
            }
        }
    };
}

impl_into_storage!(u8);
impl_into_storage!(u16);
impl_into_storage!(f32);
impl_into_storage!(f64);

#[inline(always)]
unsafe fn decode_u8(src: *const u8, dst: *mut f32, len: usize) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: the caller guarantees both buffers are valid for `len` samples and NEON is available.
        let start = unsafe { neon::u8_to_f32(src, dst, len) };
        if start < len {
            // SAFETY: the remaining ranges stay inside both buffers.
            unsafe { scalar::u8_to_f32(src.add(start), dst.add(start), len - start) };
        }
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if avx512::available() {
            // SAFETY: the caller guarantees both buffers are valid for `len` samples and AVX-512 is available.
            let start = avx512::decode_u8_avx512(src, dst, len);
            if start < len {
                // SAFETY: the remaining ranges stay inside both buffers.
                unsafe { scalar::u8_to_f32(src.add(start), dst.add(start), len - start) };
            }
        } else if avx2::available() {
            // SAFETY: the caller guarantees both buffers are valid for `len` samples and AVX2 is available.
            let start = avx2::decode_u8_avx2(src, dst, len);
            if start < len {
                // SAFETY: the remaining ranges stay inside both buffers.
                unsafe { scalar::u8_to_f32(src.add(start), dst.add(start), len - start) };
            }
        } else {
            // SAFETY: the caller guarantees both buffers are valid for `len` samples.
            unsafe { scalar::u8_to_f32(src, dst, len) };
        }
    }
    #[cfg(not(any(target_arch = "aarch64", any(target_arch = "x86", target_arch = "x86_64"))))]
    // SAFETY: the caller guarantees both buffers are valid for `len` samples.
    unsafe {
        scalar::u8_to_f32(src, dst, len)
    };
}

#[inline(always)]
unsafe fn decode_u16(src: *const u8, dst: *mut f32, len: usize) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: the caller guarantees both buffers are valid for `len` samples and NEON is available.
        let start = unsafe { neon::u16_to_f32(src, dst, len) };
        if start < len {
            // SAFETY: the remaining ranges stay inside both buffers.
            unsafe { scalar::u16_to_f32(src.add(start * 2), dst.add(start), len - start) };
        }
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if avx512::available() {
            // SAFETY: the caller guarantees both buffers are valid for `len` samples and AVX-512 is available.
            let start = avx512::decode_u16_avx512(src, dst, len);
            if start < len {
                // SAFETY: the remaining ranges stay inside both buffers.
                unsafe { scalar::u16_to_f32(src.add(start * 2), dst.add(start), len - start) };
            }
        } else if avx2::available() {
            // SAFETY: the caller guarantees both buffers are valid for `len` samples and AVX2 is available.
            let start = avx2::decode_u16_avx2(src, dst, len);
            if start < len {
                // SAFETY: the remaining ranges stay inside both buffers.
                unsafe { scalar::u16_to_f32(src.add(start * 2), dst.add(start), len - start) };
            }
        } else {
            // SAFETY: the caller guarantees both buffers are valid for `len` samples.
            unsafe { scalar::u16_to_f32(src, dst, len) };
        }
    }
    #[cfg(not(any(target_arch = "aarch64", any(target_arch = "x86", target_arch = "x86_64"))))]
    // SAFETY: the caller guarantees both buffers are valid for `len` samples.
    unsafe {
        scalar::u16_to_f32(src, dst, len)
    };
}

#[inline(always)]
unsafe fn decode_f64(src: *const u8, dst: *mut f32, len: usize) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: the caller guarantees both buffers are valid for `len` samples and NEON is available.
        let start = unsafe { neon::f64_to_f32(src, dst, len) };
        if start < len {
            // SAFETY: the remaining ranges stay inside both buffers.
            unsafe { scalar::f64_to_f32(src.add(start * 8), dst.add(start), len - start) };
        }
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if avx512::available() {
            // SAFETY: the caller guarantees both buffers are valid for `len` samples and AVX-512 is available.
            let start = avx512::decode_f64_avx512(src, dst, len);
            if start < len {
                // SAFETY: the remaining ranges stay inside both buffers.
                unsafe { scalar::f64_to_f32(src.add(start * 8), dst.add(start), len - start) };
            }
        } else if avx2::available() {
            // SAFETY: the caller guarantees both buffers are valid for `len` samples and AVX2 is available.
            let start = avx2::decode_f64_avx2(src, dst, len);
            if start < len {
                // SAFETY: the remaining ranges stay inside both buffers.
                unsafe { scalar::f64_to_f32(src.add(start * 8), dst.add(start), len - start) };
            }
        } else {
            // SAFETY: the caller guarantees both buffers are valid for `len` samples.
            unsafe { scalar::f64_to_f32(src, dst, len) };
        }
    }
    #[cfg(not(any(target_arch = "aarch64", any(target_arch = "x86", target_arch = "x86_64"))))]
    // SAFETY: the caller guarantees both buffers are valid for `len` samples.
    unsafe {
        scalar::f64_to_f32(src, dst, len)
    };
}

#[inline(always)]
unsafe fn encode_u8(src: *const f32, dst: *mut u8, len: usize) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: the caller guarantees both buffers are valid for `len` samples and NEON is available.
        let start = unsafe { neon::f32_to_u8(src, dst, len) };
        if start < len {
            // SAFETY: the remaining ranges stay inside both buffers.
            unsafe { scalar::f32_to_u8(src.add(start), dst.add(start), len - start) };
        }
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if avx512::available() {
            // SAFETY: the caller guarantees both buffers are valid for `len` samples and AVX-512 is available.
            let start = avx512::encode_u8_avx512(src, dst, len);
            if start < len {
                // SAFETY: the remaining ranges stay inside both buffers.
                unsafe { scalar::f32_to_u8(src.add(start), dst.add(start), len - start) };
            }
        } else if avx2::available() {
            // SAFETY: the caller guarantees both buffers are valid for `len` samples and AVX2 is available.
            let start = avx2::encode_u8_avx2(src, dst, len);
            if start < len {
                // SAFETY: the remaining ranges stay inside both buffers.
                unsafe { scalar::f32_to_u8(src.add(start), dst.add(start), len - start) };
            }
        } else {
            // SAFETY: the caller guarantees both buffers are valid for `len` samples.
            unsafe { scalar::f32_to_u8(src, dst, len) };
        }
    }
    #[cfg(not(any(target_arch = "aarch64", any(target_arch = "x86", target_arch = "x86_64"))))]
    // SAFETY: the caller guarantees both buffers are valid for `len` samples.
    unsafe {
        scalar::f32_to_u8(src, dst, len)
    };
}

#[inline(always)]
unsafe fn encode_u16(src: *const f32, dst: *mut u8, len: usize) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: the caller guarantees both buffers are valid for `len` samples and NEON is available.
        let start = unsafe { neon::f32_to_u16(src, dst, len) };
        if start < len {
            // SAFETY: the remaining ranges stay inside both buffers.
            unsafe { scalar::f32_to_u16(src.add(start), dst.add(start * 2), len - start) };
        }
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if avx512::available() {
            // SAFETY: the caller guarantees both buffers are valid for `len` samples and AVX-512 is available.
            let start = avx512::encode_u16_avx512(src, dst, len);
            if start < len {
                // SAFETY: the remaining ranges stay inside both buffers.
                unsafe { scalar::f32_to_u16(src.add(start), dst.add(start * 2), len - start) };
            }
        } else if avx2::available() {
            // SAFETY: the caller guarantees both buffers are valid for `len` samples and AVX2 is available.
            let start = avx2::encode_u16_avx2(src, dst, len);
            if start < len {
                // SAFETY: the remaining ranges stay inside both buffers.
                unsafe { scalar::f32_to_u16(src.add(start), dst.add(start * 2), len - start) };
            }
        } else {
            // SAFETY: the caller guarantees both buffers are valid for `len` samples.
            unsafe { scalar::f32_to_u16(src, dst, len) };
        }
    }
    #[cfg(not(any(target_arch = "aarch64", any(target_arch = "x86", target_arch = "x86_64"))))]
    // SAFETY: the caller guarantees both buffers are valid for `len` samples.
    unsafe {
        scalar::f32_to_u16(src, dst, len)
    };
}

#[inline(always)]
unsafe fn encode_f64(src: *const f32, dst: *mut u8, len: usize) {
    #[cfg(target_arch = "aarch64")]
    {
        // SAFETY: the caller guarantees both buffers are valid for `len` samples and NEON is available.
        let start = unsafe { neon::f32_to_f64(src, dst, len) };
        if start < len {
            // SAFETY: the remaining ranges stay inside both buffers.
            unsafe { scalar::f32_to_f64(src.add(start), dst.add(start * 8), len - start) };
        }
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    {
        if avx512::available() {
            // SAFETY: the caller guarantees both buffers are valid for `len` samples and AVX-512 is available.
            let start = avx512::encode_f64_avx512(src, dst, len);
            if start < len {
                // SAFETY: the remaining ranges stay inside both buffers.
                unsafe { scalar::f32_to_f64(src.add(start), dst.add(start * 8), len - start) };
            }
        } else if avx2::available() {
            // SAFETY: the caller guarantees both buffers are valid for `len` samples and AVX2 is available.
            let start = avx2::encode_f64_avx2(src, dst, len);
            if start < len {
                // SAFETY: the remaining ranges stay inside both buffers.
                unsafe { scalar::f32_to_f64(src.add(start), dst.add(start * 8), len - start) };
            }
        } else {
            // SAFETY: the caller guarantees both buffers are valid for `len` samples.
            unsafe { scalar::f32_to_f64(src, dst, len) };
        }
    }
    #[cfg(not(any(target_arch = "aarch64", any(target_arch = "x86", target_arch = "x86_64"))))]
    // SAFETY: the caller guarantees both buffers are valid for `len` samples.
    unsafe {
        scalar::f32_to_f64(src, dst, len)
    };
}

impl Cast<u16> for u8 {
    #[inline(always)]
    fn convert_slice(src: &[Self], dst: &mut [MaybeUninit<u16>]) {
        debug_assert_eq!(src.len(), dst.len());
        #[cfg(target_arch = "aarch64")]
        // SAFETY: NEON is available on aarch64 and both slices share the same bounds-checked length.
        let start = unsafe { neon::u8_to_u16(src, dst) };
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        // SAFETY: AVX-512/AVX2 is dispatched only when available and both slices share the same bounds-checked length.
        let start = if avx512::available() {
            avx512::u8_to_u16_avx512(src.as_ptr(), dst.as_mut_ptr().cast::<u16>(), src.len())
        } else if avx2::available() {
            avx2::u8_to_u16_avx2(src.as_ptr(), dst.as_mut_ptr().cast::<u16>(), src.len())
        } else {
            0
        };
        #[cfg(not(any(target_arch = "aarch64", any(target_arch = "x86", target_arch = "x86_64"))))]
        let start = 0usize;
        scalar::u8_to_u16(&src[start..], &mut dst[start..]);
    }
}

impl Cast<f32> for u8 {
    #[inline(always)]
    fn convert_slice(src: &[Self], dst: &mut [MaybeUninit<f32>]) {
        debug_assert_eq!(src.len(), dst.len());
        // SAFETY: both slices share the same length and their pointers are valid for it.
        unsafe { decode_u8(src.as_ptr(), dst.as_mut_ptr().cast::<f32>(), src.len()) };
    }
}

impl Cast<u8> for u16 {
    #[inline(always)]
    fn convert_slice(src: &[Self], dst: &mut [MaybeUninit<u8>]) {
        debug_assert_eq!(src.len(), dst.len());
        #[cfg(target_arch = "aarch64")]
        // SAFETY: NEON is available on aarch64 and both slices share the same bounds-checked length.
        let start = unsafe { neon::u16_to_u8(src, dst) };
        #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
        // SAFETY: AVX-512/AVX2 is dispatched only when available and both slices share the same bounds-checked length.
        let start = if avx512::available() {
            avx512::u16_to_u8_avx512(src.as_ptr().cast::<u8>(), dst.as_mut_ptr().cast::<u8>(), src.len())
        } else if avx2::available() {
            avx2::u16_to_u8_avx2(src.as_ptr().cast::<u8>(), dst.as_mut_ptr().cast::<u8>(), src.len())
        } else {
            0
        };
        #[cfg(not(any(target_arch = "aarch64", any(target_arch = "x86", target_arch = "x86_64"))))]
        let start = 0usize;
        scalar::u16_to_u8(&src[start..], &mut dst[start..]);
    }
}

impl Cast<f32> for u16 {
    #[inline(always)]
    fn convert_slice(src: &[Self], dst: &mut [MaybeUninit<f32>]) {
        debug_assert_eq!(src.len(), dst.len());
        // SAFETY: both slices share the same length and their pointers are valid for it.
        unsafe { decode_u16(src.as_ptr().cast::<u8>(), dst.as_mut_ptr().cast::<f32>(), src.len()) };
    }
}

impl Cast<f32> for f64 {
    #[inline(always)]
    fn convert_slice(src: &[Self], dst: &mut [MaybeUninit<f32>]) {
        debug_assert_eq!(src.len(), dst.len());
        // SAFETY: both slices share the same length and their pointers are valid for it.
        unsafe { decode_f64(src.as_ptr().cast::<u8>(), dst.as_mut_ptr().cast::<f32>(), src.len()) };
    }
}

impl Cast<u8> for f32 {
    #[inline(always)]
    fn convert_slice(src: &[Self], dst: &mut [MaybeUninit<u8>]) {
        debug_assert_eq!(src.len(), dst.len());
        // SAFETY: both slices share the same length and their pointers are valid for it.
        unsafe { encode_u8(src.as_ptr(), dst.as_mut_ptr().cast::<u8>(), src.len()) };
    }
}

impl Cast<u16> for f32 {
    #[inline(always)]
    fn convert_slice(src: &[Self], dst: &mut [MaybeUninit<u16>]) {
        debug_assert_eq!(src.len(), dst.len());
        // SAFETY: both slices share the same length and their pointers are valid for it.
        unsafe { encode_u16(src.as_ptr(), dst.as_mut_ptr().cast::<u8>(), src.len()) };
    }
}

impl Cast<f64> for f32 {
    #[inline(always)]
    fn convert_slice(src: &[Self], dst: &mut [MaybeUninit<f64>]) {
        debug_assert_eq!(src.len(), dst.len());
        // SAFETY: both slices share the same length and their pointers are valid for it.
        unsafe { encode_f64(src.as_ptr(), dst.as_mut_ptr().cast::<u8>(), src.len()) };
    }
}

pub fn f32_from_bytes(src: &[u8], dtype: Dtype, dst: &mut [f32]) -> Result<(), Error> {
    let required = dst.len().checked_mul(dtype.size()).ok_or(Error::Overflow)?;
    if src.len() < required {
        return Err(Error::BufferTooSmall { required, available: src.len() });
    }
    let len = dst.len();
    if len == 0 {
        return Ok(());
    }
    match dtype {
        Dtype::U8 => {
            // SAFETY: the length check guarantees `src` holds `dst.len()` u8 samples.
            unsafe { decode_u8(src.as_ptr(), dst.as_mut_ptr(), len) };
        }
        Dtype::U16 => {
            // SAFETY: the length check guarantees `src` holds `dst.len()` u16 samples.
            unsafe { decode_u16(src.as_ptr(), dst.as_mut_ptr(), len) };
        }
        Dtype::F32 => {
            // SAFETY: the length check guarantees `src` holds `dst.len()` f32 samples and the ranges do not overlap.
            unsafe { std::ptr::copy_nonoverlapping(src.as_ptr(), dst.as_mut_ptr().cast::<u8>(), required) };
        }
        Dtype::F64 => {
            // SAFETY: the length check guarantees `src` holds `dst.len()` f64 samples.
            unsafe { decode_f64(src.as_ptr(), dst.as_mut_ptr(), len) };
        }
    }
    Ok(())
}

#[expect(clippy::missing_safety_doc, reason = "private crate API; callers guarantee destination length and validity")]
pub unsafe fn f32_to_bytes(src: &[f32], dtype: Dtype, dst: *mut u8) {
    let len = src.len();
    if len == 0 {
        return;
    }
    match dtype {
        Dtype::U8 => {
            // SAFETY: the caller guarantees `dst` is valid for `len` u8 samples.
            unsafe { encode_u8(src.as_ptr(), dst, len) };
        }
        Dtype::U16 => {
            // SAFETY: the caller guarantees `dst` is valid for `len` u16 samples.
            unsafe { encode_u16(src.as_ptr(), dst, len) };
        }
        Dtype::F32 => {
            // SAFETY: the caller guarantees `dst` is valid for `len` f32 samples and does not overlap `src`.
            unsafe { std::ptr::copy_nonoverlapping(src.as_ptr().cast::<u8>(), dst, std::mem::size_of_val(src)) };
        }
        Dtype::F64 => {
            // SAFETY: the caller guarantees `dst` is valid for `len` f64 samples.
            unsafe { encode_f64(src.as_ptr(), dst, len) };
        }
    }
}

fn convert_buffer<S, D>(src: &[S], dst: &mut [MaybeUninit<D>])
where
    S: Cast<D>,
    D: Sample,
{
    if src.len() <= PARALLEL_THRESHOLD_SAMPLES {
        S::convert_slice(src, dst);
        return;
    }
    src.par_chunks(PARALLEL_THRESHOLD_SAMPLES)
        .zip(dst.par_chunks_mut(PARALLEL_THRESHOLD_SAMPLES))
        .for_each(|(src_chunk, dst_chunk)| S::convert_slice(src_chunk, dst_chunk));
}

fn convert_plane<S, D>(plane: PlaneRef<'_, S>, dst: &mut [MaybeUninit<D>])
where
    S: Cast<D>,
    D: Sample,
{
    let layout = plane.layout();
    if layout.is_contiguous() {
        convert_buffer(plane.as_slice(), dst);
        return;
    }
    let row_samples = layout.row_samples();
    if layout.required_samples() <= PARALLEL_THRESHOLD_SAMPLES {
        for (src_row, dst_row) in plane.rows().zip(dst.chunks_mut(row_samples)) {
            S::convert_slice(src_row, dst_row);
        }
        return;
    }
    plane.par_rows().zip(dst.par_chunks_mut(row_samples)).for_each(|(src_row, dst_row)| S::convert_slice(src_row, dst_row));
}

fn convert_typed<S, D>(view: &ImageView<'_>, dtype: Dtype) -> Result<Image, Error>
where
    S: Cast<D>,
    D: Sample + IntoStorage,
{
    let mut layouts = Vec::with_capacity(view.plane_count());
    let mut total_samples = 0usize;
    for layout in view.layouts() {
        let converted = Layout::new(layout.width(), layout.height(), layout.channels(), dtype)?;
        total_samples = total_samples.checked_add(converted.required_samples()).ok_or(Error::Overflow)?;
        layouts.push(converted);
    }
    let layouts = Layouts::new(&layouts)?;
    let mut storage = Vec::<D>::new();
    storage.try_reserve_exact(total_samples).map_err(|_| Error::AllocationFailed)?;
    let spare = storage.spare_capacity_mut().get_mut(..total_samples).ok_or(Error::Overflow)?;
    let mut offset = 0usize;
    for index in 0..view.plane_count() {
        let plane = view.plane_at::<S>(index)?;
        let len = layouts.layout_at(index)?.required_samples();
        let end = offset.checked_add(len).ok_or(Error::Overflow)?;
        let dst = spare.get_mut(offset..end).ok_or(Error::Overflow)?;
        convert_plane::<S, D>(plane, dst);
        offset = end;
    }
    // SAFETY: every slot in `storage[..total_samples]` was written by `convert_plane`.
    unsafe { storage.set_len(total_samples) };
    Ok(Image::from_parts(D::into_storage(storage), layouts))
}

pub(crate) fn convert_view(view: &ImageView<'_>, dtype: Dtype) -> Result<Image, Error> {
    match (view.dtype(), dtype) {
        (Dtype::U8, Dtype::U8) => convert_typed::<u8, u8>(view, dtype),
        (Dtype::U8, Dtype::U16) => convert_typed::<u8, u16>(view, dtype),
        (Dtype::U8, Dtype::F32) => convert_typed::<u8, f32>(view, dtype),
        (Dtype::U8, Dtype::F64) => convert_typed::<u8, f64>(view, dtype),
        (Dtype::U16, Dtype::U8) => convert_typed::<u16, u8>(view, dtype),
        (Dtype::U16, Dtype::U16) => convert_typed::<u16, u16>(view, dtype),
        (Dtype::U16, Dtype::F32) => convert_typed::<u16, f32>(view, dtype),
        (Dtype::U16, Dtype::F64) => convert_typed::<u16, f64>(view, dtype),
        (Dtype::F32, Dtype::U8) => convert_typed::<f32, u8>(view, dtype),
        (Dtype::F32, Dtype::U16) => convert_typed::<f32, u16>(view, dtype),
        (Dtype::F32, Dtype::F32) => convert_typed::<f32, f32>(view, dtype),
        (Dtype::F32, Dtype::F64) => convert_typed::<f32, f64>(view, dtype),
        (Dtype::F64, Dtype::U8) => convert_typed::<f64, u8>(view, dtype),
        (Dtype::F64, Dtype::U16) => convert_typed::<f64, u16>(view, dtype),
        (Dtype::F64, Dtype::F32) => convert_typed::<f64, f32>(view, dtype),
        (Dtype::F64, Dtype::F64) => convert_typed::<f64, f64>(view, dtype),
    }
}
