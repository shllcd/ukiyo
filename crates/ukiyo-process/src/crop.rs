use std::mem::MaybeUninit;
use std::slice;

use ukiyo_image::{Dtype, Error, Image, ImageData, ImageView, ImageViewMut, Layout, MAX_PLANES, Sample};

use rayon::iter::{IndexedParallelIterator, ParallelIterator};
use rayon::slice::ParallelSliceMut;

use crate::transform::{build_output, copy_row as copy_row_scalar, should_parallel};

#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod avx2;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod avx512;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Rect {
    left: u32,
    top: u32,
    right: u32,
    bottom: u32,
}

impl Rect {
    pub fn new(left: u32, top: u32, right: u32, bottom: u32) -> Result<Self, Error> {
        if right <= left || bottom <= top {
            return Err(Error::InvalidRegion { left, top, right, bottom });
        }
        Ok(Self { left, top, right, bottom })
    }

    #[inline]
    pub const fn left(self) -> u32 {
        self.left
    }

    #[inline]
    pub const fn top(self) -> u32 {
        self.top
    }

    #[inline]
    pub const fn right(self) -> u32 {
        self.right
    }

    #[inline]
    pub const fn bottom(self) -> u32 {
        self.bottom
    }

    #[inline]
    pub const fn width(self) -> u32 {
        self.right - self.left
    }

    #[inline]
    pub const fn height(self) -> u32 {
        self.bottom - self.top
    }
}

pub fn crop(view: &ImageView<'_>, rect: Rect) -> Result<Image, Error> {
    match view.dtype() {
        Dtype::U8 => crop_typed::<u8>(view, rect),
        Dtype::U16 => crop_typed::<u16>(view, rect),
        Dtype::F32 => crop_typed::<f32>(view, rect),
        Dtype::F64 => crop_typed::<f64>(view, rect),
    }
}

pub fn crop_into(view: &ImageView<'_>, rect: Rect, dst: &mut ImageViewMut<'_>) -> Result<(), Error> {
    if view.plane_count() != dst.plane_count() {
        return Err(Error::PlaneCountMismatch { expected: view.plane_count(), found: dst.plane_count() });
    }
    for index in 0..view.plane_count() {
        let source_layout = view.layout_at(index)?;
        let expected = cropped_layout(source_layout, rect)?;
        let destination_layout = dst.layout_at(index)?;
        if destination_layout.width() != expected.width()
            || destination_layout.height() != expected.height()
            || destination_layout.channels() != expected.channels()
            || destination_layout.dtype() != expected.dtype()
        {
            return Err(Error::PlaneLayoutMismatch { index });
        }
    }
    for index in 0..view.plane_count() {
        let source_layout = view.layout_at(index)?;
        let source = view.plane_bytes(index)?;
        let destination_layout = dst.layout_at(index)?;
        let destination = dst.plane_bytes_mut(index)?;
        // SAFETY: `MaybeUninit<u8>` has the same layout as `u8` and no initialization invariant; the bytes are overwritten through `copy_plane`.
        let destination = unsafe { slice::from_raw_parts_mut(destination.as_mut_ptr().cast::<MaybeUninit<u8>>(), destination.len()) };
        copy_plane(source_layout, source, rect, destination, destination_layout.stride_bytes())?;
    }
    Ok(())
}

pub fn subview<'a>(view: &ImageView<'a>, rect: Rect) -> Result<ImageView<'a>, Error> {
    let mut planes = [(&[][..], view.layout()); MAX_PLANES];
    for (index, plane) in planes.iter_mut().enumerate().take(view.plane_count()) {
        let layout = view.layout_at(index)?;
        check_bounds(layout, rect)?;
        let pixel_bytes = layout.row_bytes() / layout.width() as usize;
        let offset = (rect.top() as usize)
            .checked_mul(layout.stride_bytes())
            .and_then(|offset| (rect.left() as usize).checked_mul(pixel_bytes).and_then(|pixel| offset.checked_add(pixel)))
            .ok_or(Error::Overflow)?;
        let bytes = view.plane_bytes(index)?;
        let source = bytes.get(offset..).ok_or(Error::BufferTooSmall { required: offset, available: bytes.len() })?;
        let sub_layout = Layout::with_stride(rect.width(), rect.height(), layout.channels(), layout.stride_bytes(), layout.dtype())?;
        *plane = (source, sub_layout);
    }
    ImageView::from_planes(&planes[..view.plane_count()])
}

fn crop_typed<T: Sample>(view: &ImageView<'_>, rect: Rect) -> Result<Image, Error>
where
    Vec<T>: Into<ImageData>,
{
    let mut layouts = Vec::with_capacity(view.plane_count());
    for layout in view.layouts() {
        layouts.push(cropped_layout(*layout, rect)?);
    }
    build_output::<T>(view, &layouts, |source_layout, source, destination, destination_layout| {
        copy_plane(source_layout, source, rect, destination, destination_layout.stride_bytes())
    })
}

fn check_bounds(layout: Layout, rect: Rect) -> Result<(), Error> {
    if rect.right() > layout.width() || rect.bottom() > layout.height() {
        return Err(Error::RegionOutOfBounds {
            left: rect.left(),
            top: rect.top(),
            right: rect.right(),
            bottom: rect.bottom(),
            width: layout.width(),
            height: layout.height(),
        });
    }
    Ok(())
}

fn cropped_layout(layout: Layout, rect: Rect) -> Result<Layout, Error> {
    check_bounds(layout, rect)?;
    Layout::new(rect.width(), rect.height(), layout.channels(), layout.dtype())
}

fn copy_plane(
    source_layout: Layout,
    source: &[u8],
    rect: Rect,
    destination: &mut [MaybeUninit<u8>],
    destination_stride: usize,
) -> Result<(), Error> {
    let pixel_bytes = source_layout.row_bytes() / source_layout.width() as usize;
    let row_bytes = (rect.width() as usize)
        .checked_mul(source_layout.channels() as usize)
        .and_then(|samples| samples.checked_mul(source_layout.dtype().size()))
        .ok_or(Error::Overflow)?;
    let source_stride = source_layout.stride_bytes();
    let rows = rect.height() as usize;
    let first_source = (rect.top() as usize)
        .checked_mul(source_stride)
        .and_then(|row| (rect.left() as usize).checked_mul(pixel_bytes).and_then(|pixel| row.checked_add(pixel)))
        .ok_or(Error::Overflow)?;
    let source_end = (rows - 1)
        .checked_mul(source_stride)
        .and_then(|rows| rows.checked_add(row_bytes))
        .and_then(|bytes| first_source.checked_add(bytes))
        .ok_or(Error::Overflow)?;
    if source_end > source.len() {
        return Err(Error::BufferTooSmall { required: source_end, available: source.len() });
    }
    let destination_required =
        (rows - 1).checked_mul(destination_stride).and_then(|rows| rows.checked_add(row_bytes)).ok_or(Error::Overflow)?;
    if destination_required > destination.len() {
        return Err(Error::BufferTooSmall { required: destination_required, available: destination.len() });
    }
    let copied_bytes = rows.checked_mul(row_bytes).ok_or(Error::Overflow)?;
    let copy_row = copy_row_selector(row_bytes);
    if should_parallel(copied_bytes) {
        let band = band_rows(rows);
        if let Some(chunk_bytes) = band.checked_mul(destination_stride) {
            destination.par_chunks_mut(chunk_bytes).enumerate().for_each(|(band_index, chunk)| {
                let base_row = band_index * band;
                for (local_y, row) in chunk.chunks_mut(destination_stride).enumerate() {
                    let y = base_row + local_y;
                    if y >= rows {
                        break;
                    }
                    let source_start = first_source + y * source_stride;
                    copy_row(&source[source_start..source_start + row_bytes], &mut row[..row_bytes]);
                }
            });
            return Ok(());
        }
    }
    for y in 0..rows {
        let source_start = first_source + y * source_stride;
        let destination_start = y * destination_stride;
        copy_row(&source[source_start..source_start + row_bytes], &mut destination[destination_start..destination_start + row_bytes]);
    }
    Ok(())
}

fn band_rows(rows: usize) -> usize {
    let threads = rayon::current_num_threads().max(1);
    rows.div_ceil(threads * 4).max(1)
}

const AVX512_ROW_BYTES: usize = 16 * 1024;
const SCALAR_ROW_BYTES: usize = 32 * 1024;

type CopyRow = fn(&[u8], &mut [MaybeUninit<u8>]);

fn copy_row_selector(row_bytes: usize) -> CopyRow {
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if row_bytes < SCALAR_ROW_BYTES {
        if row_bytes >= AVX512_ROW_BYTES && avx512::available() {
            return avx512::copy_row;
        }
        if avx2::available() {
            return avx2::copy_row;
        }
    }
    copy_row_scalar
}
