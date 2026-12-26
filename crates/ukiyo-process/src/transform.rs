#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod avx2;
#[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
mod avx512;
mod flip;
#[cfg(target_arch = "aarch64")]
mod neon;
mod rotate;
mod scalar;

use std::mem::{MaybeUninit, size_of};
use std::slice;

use ukiyo_image::{Error, Image, ImageData, ImageView, Layout, Layouts, Sample};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Rotation {
    Cw90,
    Cw180,
    Cw270,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Flip {
    Horizontal,
    Vertical,
}

pub fn rotate(image: &ImageView<'_>, rotation: Rotation) -> Result<Image, Error> {
    rotate::rotate(image, rotation)
}

pub fn flip(image: &ImageView<'_>, flip: Flip) -> Result<Image, Error> {
    flip::flip(image, flip)
}

#[derive(Clone, Copy)]
pub(super) struct SourcePlane<'a> {
    pub bytes: &'a [u8],
    pub stride: usize,
    pub width: usize,
    pub height: usize,
    pub pixel_bytes: usize,
}

pub(super) struct DestinationPlane<'a> {
    pub bytes: &'a mut [MaybeUninit<u8>],
    pub stride: usize,
}

#[inline]
pub(super) fn pixel_bytes(layout: Layout) -> usize {
    layout.row_bytes() / layout.width() as usize
}

pub(super) fn build_output<T: Sample>(
    view: &ImageView<'_>,
    layouts: &[Layout],
    mut write: impl FnMut(Layout, &[u8], &mut [MaybeUninit<u8>], Layout) -> Result<(), Error>,
) -> Result<Image, Error>
where
    Vec<T>: Into<ImageData>,
{
    let checked = Layouts::new(layouts)?;
    let total_samples = checked.byte_len() / size_of::<T>();
    let mut storage = Vec::<T>::new();
    storage.try_reserve_exact(total_samples).map_err(|_| Error::AllocationFailed)?;
    let base = storage.as_mut_ptr().cast::<u8>();
    for index in 0..view.plane_count() {
        let source_layout = view.layout_at(index)?;
        let source = view.plane_bytes(index)?;
        let destination_layout = checked.layout_at(index)?;
        let offset = checked.offset_bytes(index)?;
        let len = destination_layout.required_bytes();
        // SAFETY: `offset..offset + len` is inside the reserved capacity and each plane is exposed once and fully written.
        let destination = unsafe { slice::from_raw_parts_mut(base.add(offset).cast::<MaybeUninit<u8>>(), len) };
        write(source_layout, source, destination, destination_layout)?;
    }
    // SAFETY: every byte of every plane was initialized by `write`.
    unsafe { storage.set_len(total_samples) };
    Image::from_layouts_with_data(storage, layouts)
}

const PARALLEL_MIN_BYTES: usize = 128 * 1024;

pub(super) fn should_parallel(bytes: usize) -> bool {
    rayon::current_num_threads() > 1 && bytes >= PARALLEL_MIN_BYTES
}

pub(super) type ReverseRow = fn(&[u8], &mut [MaybeUninit<u8>], usize, usize);

pub(super) fn reverse_row_selector(pixel_bytes: usize) -> ReverseRow {
    #[cfg(target_arch = "aarch64")]
    if pixel_bytes == 3 {
        return neon::reverse_row_rgb;
    }
    #[cfg(target_arch = "aarch64")]
    if matches!(pixel_bytes, 1 | 2 | 4 | 8 | 16) {
        return neon::reverse_row;
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if avx512::available() {
        if pixel_bytes == 3 {
            return avx512::reverse_row_rgb;
        }
        if matches!(pixel_bytes, 1 | 2 | 4 | 8 | 16) {
            return avx512::reverse_row;
        }
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    if avx2::available() {
        if pixel_bytes == 3 {
            return avx2::reverse_row_rgb;
        }
        if matches!(pixel_bytes, 1 | 2 | 4 | 8 | 16) {
            return avx2::reverse_row;
        }
    }
    reverse_row_scalar
}

fn reverse_row_scalar(src: &[u8], dst: &mut [MaybeUninit<u8>], pixels: usize, pixel_bytes: usize) {
    debug_assert_eq!(src.len(), pixels * pixel_bytes);
    debug_assert_eq!(dst.len(), src.len());
    scalar::reverse_pixels_range(src, dst, pixel_bytes, 0, pixels);
}

pub(super) fn copy_row(src: &[u8], dst: &mut [MaybeUninit<u8>]) {
    debug_assert_eq!(src.len(), dst.len());
    scalar::copy_bytes(src, dst);
}
