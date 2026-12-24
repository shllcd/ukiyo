use std::io::Write;

use image::ImageEncoder;
use ukiyo_image::{Dtype, Image, ImageView};

use crate::{Error, ImageFormat, ImageInfo};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FarbfeldOptions;

pub fn probe(bytes: &[u8]) -> Result<ImageInfo, Error> {
    let image = decode(bytes)?;
    Ok(ImageInfo {
        format: ImageFormat::Farbfeld,
        width: image.width(),
        height: image.height(),
        channels: image.channels(),
        dtype: image.dtype(),
        orientation: crate::Orientation::default(),
    })
}

pub fn decode(bytes: &[u8]) -> Result<Image, Error> {
    crate::decode_dynamic(bytes, image::ImageFormat::Farbfeld, ImageFormat::Farbfeld)
}

pub fn encode(image: &ImageView<'_>, _options: FarbfeldOptions, out: &mut dyn Write) -> Result<(), Error> {
    let image = crate::convert_image(image, Dtype::U16, 4)?;
    let layout = image.layout();
    let color_type = crate::extended_color_type(layout.dtype(), layout.channels())?;
    image::codecs::farbfeld::FarbfeldEncoder::new(out)
        .write_image(image.as_bytes(), layout.width(), layout.height(), color_type)
        .map_err(|error| crate::encode_error(ImageFormat::Farbfeld, error))
}
