use std::mem::MaybeUninit;

use ukiyo_image::{Dtype, Error, Image, ImageData, ImageView, Layout, Sample};

use rayon::iter::{IndexedParallelIterator, ParallelIterator};
use rayon::slice::ParallelSliceMut;

use super::{DestinationPlane, Rotation, SourcePlane, build_output, pixel_bytes, reverse_row_selector, should_parallel};

pub(super) fn rotate(view: &ImageView<'_>, rotation: Rotation) -> Result<Image, Error> {
    let layouts = destination_layouts(view, rotation)?;
    match view.dtype() {
        Dtype::U8 => rotate_typed::<u8>(view, &layouts, rotation),
        Dtype::U16 => rotate_typed::<u16>(view, &layouts, rotation),
        Dtype::F32 => rotate_typed::<f32>(view, &layouts, rotation),
        Dtype::F64 => rotate_typed::<f64>(view, &layouts, rotation),
    }
}

fn destination_layouts(view: &ImageView<'_>, rotation: Rotation) -> Result<Vec<Layout>, Error> {
    let mut layouts = Vec::with_capacity(view.plane_count());
    for layout in view.layouts() {
        let (width, height) = match rotation {
            Rotation::Cw90 | Rotation::Cw270 => (layout.height(), layout.width()),
            Rotation::Cw180 => (layout.width(), layout.height()),
        };
        layouts.push(Layout::new(width, height, layout.channels(), layout.dtype())?);
    }
    Ok(layouts)
}

fn rotate_typed<T: Sample>(view: &ImageView<'_>, layouts: &[Layout], rotation: Rotation) -> Result<Image, Error>
where
    Vec<T>: Into<ImageData>,
{
    build_output::<T>(view, layouts, |source_layout, source, destination, destination_layout| {
        rotate_plane(source_layout, source, destination, destination_layout, rotation);
        Ok(())
    })
}

fn rotate_plane(source_layout: Layout, source: &[u8], destination: &mut [MaybeUninit<u8>], destination_layout: Layout, rotation: Rotation) {
    let pixel = pixel_bytes(source_layout);
    let width = source_layout.width() as usize;
    let height = source_layout.height() as usize;
    let source_row_bytes = source_layout.row_bytes();
    let source_stride = source_layout.stride_bytes();
    let destination_row_bytes = destination_layout.row_bytes();
    match rotation {
        Rotation::Cw180 => {
            let reverse = reverse_row_selector(pixel);
            if should_parallel(destination.len()) {
                destination.par_chunks_mut(destination_row_bytes).enumerate().for_each(|(y, destination_row)| {
                    let start = (height - 1 - y) * source_stride;
                    reverse(&source[start..start + source_row_bytes], destination_row, width, pixel);
                });
            } else {
                for (y, destination_row) in destination.chunks_mut(destination_row_bytes).enumerate() {
                    let start = (height - 1 - y) * source_stride;
                    reverse(&source[start..start + source_row_bytes], destination_row, width, pixel);
                }
            }
        }
        Rotation::Cw90 | Rotation::Cw270 => {
            quarter_turn(source_layout, source, destination, destination_layout, rotation);
        }
    }
}

fn quarter_turn(source_layout: Layout, source: &[u8], destination: &mut [MaybeUninit<u8>], destination_layout: Layout, rotation: Rotation) {
    let plane = SourcePlane {
        bytes: source,
        stride: source_layout.stride_bytes(),
        width: source_layout.width() as usize,
        height: source_layout.height() as usize,
        pixel_bytes: pixel_bytes(source_layout),
    };
    let mut output = DestinationPlane { bytes: destination, stride: destination_layout.stride_bytes() };
    if !should_parallel(plane.width * plane.height * plane.pixel_bytes) {
        quarter_turn_dispatch(plane, &mut output, rotation);
        return;
    }
    let dest_rows = plane.width;
    let dest_stride = output.stride;
    let threads = rayon::current_num_threads().max(1);
    let band = dest_rows.div_ceil(threads * 4).max(1);
    output.bytes.par_chunks_mut(band * dest_stride).enumerate().for_each(|(band_index, chunk)| {
        let d0 = band_index * band;
        let rows = chunk.len() / dest_stride;
        let d1 = d0 + rows;
        let column_start = match rotation {
            Rotation::Cw90 => d0,
            Rotation::Cw270 => plane.width - d1,
            Rotation::Cw180 => d0,
        };
        let sub_plane = SourcePlane {
            bytes: &plane.bytes[column_start * plane.pixel_bytes..],
            stride: plane.stride,
            width: rows,
            height: plane.height,
            pixel_bytes: plane.pixel_bytes,
        };
        let mut sub_output = DestinationPlane { bytes: chunk, stride: dest_stride };
        quarter_turn_dispatch(sub_plane, &mut sub_output, rotation);
    });
}

fn quarter_turn_dispatch(plane: SourcePlane<'_>, output: &mut DestinationPlane<'_>, rotation: Rotation) {
    #[cfg(target_arch = "aarch64")]
    // SAFETY: slices match their layouts and the swapped destination dimensions match the rotation.
    unsafe {
        let is_clockwise = matches!(rotation, Rotation::Cw90);
        match plane.pixel_bytes {
            1 => {
                super::neon::rotate_u8(plane, output, is_clockwise);
                return;
            }
            2 => {
                super::neon::rotate_u16(plane, output, is_clockwise);
                return;
            }
            3 => {
                super::neon::rotate_rgb(plane, output, is_clockwise);
                return;
            }
            4 => {
                super::neon::rotate_u32(plane, output, is_clockwise);
                return;
            }
            8 => {
                super::neon::rotate_u64(plane, output, is_clockwise);
                return;
            }
            16 => {
                super::neon::rotate_u128(plane, output, is_clockwise);
                return;
            }
            _ => {}
        }
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    // SAFETY: slices match their layouts and the swapped destination dimensions match the rotation.
    if super::avx512::available() {
        super::avx512::rotate(&plane, output, rotation);
        return;
    }
    #[cfg(any(target_arch = "x86", target_arch = "x86_64"))]
    // SAFETY: slices match their layouts and the swapped destination dimensions match the rotation.
    if super::avx2::available() {
        super::avx2::rotate(&plane, output, rotation);
        return;
    }
    super::scalar::rotate_quarter_turn(plane, output, rotation);
}
