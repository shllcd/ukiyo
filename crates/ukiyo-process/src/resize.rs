#[cfg(not(target_arch = "aarch64"))]
mod avx2;
#[cfg(not(target_arch = "aarch64"))]
mod avx512;
mod cache;
mod engine;
mod kernel;
#[cfg(target_arch = "aarch64")]
mod neon;
mod scalar;

use std::mem::size_of;

use ukiyo_image::{Dtype, Image, ImageData, ImageView, ImageViewMut, Layout, Layouts, Sample};

use crate::filter::Filter;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ResizeAlg {
    Nearest,
    Convolution(Filter),
    Interpolation(Filter),
}

impl Default for ResizeAlg {
    fn default() -> Self {
        Self::Convolution(Filter::Lanczos3)
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ResizeOptions {
    pub algorithm: ResizeAlg,
    pub is_alpha_used: bool,
}

impl Default for ResizeOptions {
    fn default() -> Self {
        Self { algorithm: ResizeAlg::default(), is_alpha_used: true }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Image(#[from] ukiyo_image::Error),
    #[error("source has {src_channels} channels but destination has {dst_channels}")]
    Channels { src_channels: u32, dst_channels: u32 },
    #[error("{0} channels are not supported")]
    UnsupportedChannels(u32),
    #[error("source has {src_planes} planes but destination has {dst_planes}")]
    Planes { src_planes: usize, dst_planes: usize },
}

const PARALLEL_MIN_OPS: usize = 1_000_000;

pub(super) fn should_parallel(samples: usize, taps: usize) -> bool {
    rayon::current_num_threads() > 1 && samples.saturating_mul(taps) >= PARALLEL_MIN_OPS
}

#[derive(Default)]
pub struct Resizer {
    engine: engine::Engine,
}

impl Resizer {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn resize(&mut self, src: &ImageView<'_>, width: u32, height: u32, options: ResizeOptions) -> Result<Image, Error> {
        for layout in src.layouts() {
            let channels = layout.channels();
            if !(1..=4).contains(&channels) {
                return Err(Error::UnsupportedChannels(channels));
            }
        }
        let mut layouts = Vec::with_capacity(src.plane_count());
        for layout in src.layouts() {
            layouts.push(Layout::new(width, height, layout.channels(), layout.dtype())?);
        }
        match src.dtype() {
            Dtype::U8 => self.resize_typed::<u8>(src, &layouts, options),
            Dtype::U16 => self.resize_typed::<u16>(src, &layouts, options),
            Dtype::F32 => self.resize_typed::<f32>(src, &layouts, options),
            Dtype::F64 => self.resize_typed::<f64>(src, &layouts, options),
        }
    }

    pub fn resize_into(&mut self, src: &ImageView<'_>, dst: &mut ImageViewMut<'_>, options: ResizeOptions) -> Result<(), Error> {
        if src.plane_count() != dst.plane_count() {
            return Err(Error::Planes { src_planes: src.plane_count(), dst_planes: dst.plane_count() });
        }
        let plane_count = src.plane_count();
        for index in 0..plane_count {
            let src_layout = src.layout_at(index)?;
            let dst_layout = dst.layout_at(index)?;
            if src_layout.channels() != dst_layout.channels() {
                return Err(Error::Channels { src_channels: src_layout.channels(), dst_channels: dst_layout.channels() });
            }
            if src_layout.dtype() != dst_layout.dtype() {
                return Err(Error::Image(ukiyo_image::Error::WrongDtype { expected: src_layout.dtype(), found: dst_layout.dtype() }));
            }
            let channels = src_layout.channels();
            if !(1..=4).contains(&channels) {
                return Err(Error::UnsupportedChannels(channels));
            }
            let src_bytes = src.plane_bytes(index)?;
            let dst_bytes = dst.plane_bytes_mut(index)?;
            self.engine.resize_plane(src_layout, src_bytes, dst_layout, dst_bytes.as_mut_ptr(), options)?;
        }
        Ok(())
    }

    pub fn size_of_internal_buffers(&self) -> usize {
        self.engine.size_of_internal_buffers()
    }

    pub fn reset_internal_buffers(&mut self) {
        self.engine.reset_internal_buffers();
    }

    fn resize_typed<T: Sample>(&mut self, src: &ImageView<'_>, layouts: &[Layout], options: ResizeOptions) -> Result<Image, Error>
    where
        Vec<T>: Into<ImageData>,
    {
        let checked = Layouts::new(layouts)?;
        let total_samples = checked.byte_len() / size_of::<T>();
        let mut storage = Vec::<T>::new();
        storage.try_reserve_exact(total_samples).map_err(|_| Error::Image(ukiyo_image::Error::AllocationFailed))?;
        let base = storage.as_mut_ptr().cast::<u8>();
        for index in 0..src.plane_count() {
            let src_layout = src.layout_at(index)?;
            let src_bytes = src.plane_bytes(index)?;
            let dst_layout = checked.layout_at(index)?;
            let offset = checked.offset_bytes(index)?;
            // SAFETY: `offset..offset + dst_layout.required_bytes()` is inside the reserved capacity.
            let dst_bytes = unsafe { base.add(offset) };
            self.engine.resize_plane(src_layout, src_bytes, dst_layout, dst_bytes, options)?;
        }
        // SAFETY: every byte of every output plane was initialized by `resize_plane`.
        unsafe { storage.set_len(total_samples) };
        Ok(Image::from_layouts_with_data(storage, layouts)?)
    }
}

pub fn resize(src: &ImageView<'_>, width: u32, height: u32, options: ResizeOptions) -> Result<Image, Error> {
    Resizer::new().resize(src, width, height, options)
}
