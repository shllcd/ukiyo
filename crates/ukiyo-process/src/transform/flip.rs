use std::mem::MaybeUninit;

use ukiyo_image::{Dtype, Error, Image, ImageData, ImageView, Layout, Sample};

use rayon::iter::{IndexedParallelIterator, ParallelIterator};
use rayon::slice::ParallelSliceMut;

use super::{Flip, build_output, copy_row, pixel_bytes, reverse_row_selector, should_parallel};

pub(super) fn flip(view: &ImageView<'_>, flip: Flip) -> Result<Image, Error> {
    match view.dtype() {
        Dtype::U8 => flip_typed::<u8>(view, flip),
        Dtype::U16 => flip_typed::<u16>(view, flip),
        Dtype::F32 => flip_typed::<f32>(view, flip),
        Dtype::F64 => flip_typed::<f64>(view, flip),
    }
}

fn flip_typed<T: Sample>(view: &ImageView<'_>, flip: Flip) -> Result<Image, Error>
where
    Vec<T>: Into<ImageData>,
{
    let mut layouts = Vec::with_capacity(view.plane_count());
    for layout in view.layouts() {
        layouts.push(Layout::new(layout.width(), layout.height(), layout.channels(), layout.dtype())?);
    }
    build_output::<T>(view, &layouts, |source_layout, source, destination, destination_layout| {
        apply_plane(source_layout, source, destination, destination_layout, flip);
        Ok(())
    })
}

fn apply_plane(source_layout: Layout, source: &[u8], destination: &mut [MaybeUninit<u8>], destination_layout: Layout, flip: Flip) {
    let pixel = pixel_bytes(source_layout);
    let width = source_layout.width() as usize;
    let height = source_layout.height() as usize;
    let source_row_bytes = source_layout.row_bytes();
    let source_stride = source_layout.stride_bytes();
    let destination_row_bytes = destination_layout.row_bytes();
    match flip {
        Flip::Horizontal => {
            let reverse = reverse_row_selector(pixel);
            if should_parallel(destination.len()) {
                destination.par_chunks_mut(destination_row_bytes).enumerate().for_each(|(y, destination_row)| {
                    let start = y * source_stride;
                    reverse(&source[start..start + source_row_bytes], destination_row, width, pixel);
                });
            } else {
                for (y, destination_row) in destination.chunks_mut(destination_row_bytes).enumerate() {
                    let start = y * source_stride;
                    reverse(&source[start..start + source_row_bytes], destination_row, width, pixel);
                }
            }
        }
        Flip::Vertical => {
            if should_parallel(destination.len()) {
                destination.par_chunks_mut(destination_row_bytes).enumerate().for_each(|(y, destination_row)| {
                    let start = (height - 1 - y) * source_stride;
                    copy_row(&source[start..start + source_row_bytes], destination_row);
                });
            } else {
                for (y, destination_row) in destination.chunks_mut(destination_row_bytes).enumerate() {
                    let start = (height - 1 - y) * source_stride;
                    copy_row(&source[start..start + source_row_bytes], destination_row);
                }
            }
        }
    }
}
