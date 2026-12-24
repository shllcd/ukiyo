use std::mem::MaybeUninit;

use ukiyo_image::{Dtype, Error, Image, ImageData, ImageView, Layout, Sample};

use super::{DestinationPlane, Rotation, SourcePlane, build_output, pixel_bytes, reverse_row};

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
            for (y, destination_row) in destination.chunks_mut(destination_row_bytes).enumerate() {
                let start = (height - 1 - y) * source_stride;
                reverse_row(&source[start..start + source_row_bytes], destination_row, width, pixel);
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
    #[cfg(target_arch = "aarch64")]
    // SAFETY: slices match their layouts and the swapped destination dimensions match the rotation.
    unsafe {
        let is_clockwise = matches!(rotation, Rotation::Cw90);
        match plane.pixel_bytes {
            1 => {
                super::neon::rotate_u8(plane, &mut output, is_clockwise);
                return;
            }
            2 => {
                super::neon::rotate_u16(plane, &mut output, is_clockwise);
                return;
            }
            3 => {
                super::neon::rotate_rgb(plane, &mut output, is_clockwise);
                return;
            }
            4 => {
                super::neon::rotate_u32(plane, &mut output, is_clockwise);
                return;
            }
            8 => {
                super::neon::rotate_u64(plane, &mut output, is_clockwise);
                return;
            }
            16 => {
                super::neon::rotate_u128(plane, &mut output, is_clockwise);
                return;
            }
            _ => {}
        }
    }
    super::scalar::rotate_quarter_turn(plane, &mut output, rotation);
}
