use std::io::Write;

use image::ImageEncoder;
use ukiyo_image::{Dtype, Image, ImageView};

use crate::{Error, ImageFormat, ImageInfo};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TgaOptions;

pub fn probe(bytes: &[u8]) -> Result<ImageInfo, Error> {
    let image = decode(bytes)?;
    Ok(ImageInfo {
        format: ImageFormat::Tga,
        width: image.width(),
        height: image.height(),
        channels: image.channels(),
        dtype: image.dtype(),
        orientation: crate::Orientation::default(),
    })
}

pub fn decode(bytes: &[u8]) -> Result<Image, Error> {
    crate::decode_dynamic(bytes, image::ImageFormat::Tga, ImageFormat::Tga)
}

pub fn encode(image: &ImageView<'_>, _options: TgaOptions, out: &mut dyn Write) -> Result<(), Error> {
    let image = crate::convert_image(image, Dtype::U8, image.layout().channels())?;
    let layout = image.layout();
    let color_type = crate::extended_color_type(layout.dtype(), layout.channels())?;
    image::codecs::tga::TgaEncoder::new(out)
        .write_image(image.as_bytes(), layout.width(), layout.height(), color_type)
        .map_err(|error| crate::encode_error(ImageFormat::Tga, error))
}
