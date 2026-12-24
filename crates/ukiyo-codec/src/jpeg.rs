use std::io::Write;

use turbojpeg::{Colorspace, Compressor, Decompressor, Image as TurboImage, PixelFormat, Subsamp, read_header};
use ukiyo_image::{Dtype, Image, ImageView, Layout};

use crate::{Error, ImageFormat, ImageInfo, Quality};

#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct JpegOptions {
    quality: Quality,
}

impl JpegOptions {
    pub fn new(quality: Quality) -> Self {
        Self { quality }
    }

    pub const fn quality(self) -> Quality {
        self.quality
    }
}

#[inline]
fn dimension(value: usize) -> Result<u32, Error> {
    u32::try_from(value).map_err(|_| Error::Image(ukiyo_image::Error::Overflow))
}

fn output_format(colorspace: Colorspace) -> Result<(PixelFormat, u32), Error> {
    match colorspace {
        Colorspace::Gray => Ok((PixelFormat::GRAY, 1)),
        Colorspace::RGB | Colorspace::YCbCr => Ok((PixelFormat::RGB, 3)),
        Colorspace::CMYK | Colorspace::YCCK => Err(Error::UnsupportedColorspace),
    }
}

pub fn probe(bytes: &[u8]) -> Result<ImageInfo, Error> {
    let header = read_header(bytes)?;
    let (_, channels) = output_format(header.colorspace)?;
    Ok(ImageInfo {
        format: ImageFormat::Jpeg,
        width: dimension(header.width)?,
        height: dimension(header.height)?,
        channels,
        dtype: Dtype::U8,
        orientation: crate::Orientation::default(),
    })
}

pub fn decode(bytes: &[u8]) -> Result<Image, Error> {
    let header = read_header(bytes)?;
    let (format, channels) = output_format(header.colorspace)?;
    let width = dimension(header.width)?;
    let height = dimension(header.height)?;
    let layout = Layout::new(width, height, channels, Dtype::U8)?;
    let total = layout.required_bytes();
    let mut decompressor = Decompressor::new()?;
    // SAFETY: `decompress` writes every byte of the buffer before returning `Ok`.
    let pixels = unsafe {
        crate::uninit_vec::<u8>(total, |buf| {
            let turbo_image = TurboImage { pixels: buf, width: width as usize, pitch: layout.row_bytes(), height: height as usize, format };
            decompressor.decompress(bytes, turbo_image)?;
            Ok(())
        })
    }?;
    Ok(Image::from_vec(pixels, width, height, channels)?)
}

pub fn encode(image: &ImageView<'_>, options: JpegOptions, out: &mut dyn Write) -> Result<(), Error> {
    if image.plane_count() != 1 {
        return Err(Error::UnsupportedPlanes(image.plane_count()));
    }
    let layout = image.layout();
    if layout.dtype() != Dtype::U8 {
        return Err(Error::UnsupportedDtype(layout.dtype()));
    }
    let (format, subsamp) = match layout.channels() {
        1 => (PixelFormat::GRAY, Subsamp::Gray),
        3 => (PixelFormat::RGB, Subsamp::Sub2x2),
        4 => (PixelFormat::RGBA, Subsamp::Sub2x2),
        channels => return Err(Error::UnsupportedChannels(channels)),
    };
    let width = layout.width() as usize;
    let height = layout.height() as usize;
    let pitch = layout.row_bytes();
    let mut packed = Vec::new();
    let pixels = if let Some(bytes) = image.contiguous_bytes() {
        bytes
    } else {
        let len = pitch.checked_mul(height).ok_or(Error::Image(ukiyo_image::Error::Overflow))?;
        packed.reserve_exact(len);
        for row in image.plane_rows(0)? {
            packed.extend_from_slice(row);
        }
        &packed
    };
    let mut compressor = Compressor::new()?;
    compressor.set_quality(i32::from(options.quality().value()))?;
    compressor.set_subsamp(subsamp)?;
    let turbo_image = TurboImage { pixels, width, pitch, height, format };
    let data = compressor.compress_to_owned(turbo_image)?;
    out.write_all(&data)?;
    Ok(())
}
