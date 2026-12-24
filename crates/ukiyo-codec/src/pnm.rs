use std::io::Write;

use image::ImageEncoder;
use ukiyo_image::{Dtype, Image, ImageView};

use crate::{Error, ImageFormat, ImageInfo};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct PnmOptions;

pub fn probe(bytes: &[u8]) -> Result<ImageInfo, Error> {
    let image = decode(bytes)?;
    Ok(ImageInfo {
        format: ImageFormat::Pnm,
        width: image.width(),
        height: image.height(),
        channels: image.channels(),
        dtype: image.dtype(),
        orientation: crate::Orientation::default(),
    })
}

pub fn decode(bytes: &[u8]) -> Result<Image, Error> {
    crate::decode_dynamic(bytes, image::ImageFormat::Pnm, ImageFormat::Pnm)
}

pub fn encode(image: &ImageView<'_>, _options: PnmOptions, out: &mut dyn Write) -> Result<(), Error> {
    let dtype = match image.layout().dtype() {
        Dtype::U8 => Dtype::U8,
        _ => Dtype::U16,
    };
    let image = crate::convert_image(image, dtype, image.layout().channels())?;
    let layout = image.layout();
    let color_type = crate::extended_color_type(layout.dtype(), layout.channels())?;
    image::codecs::pnm::PnmEncoder::new(out)
        .write_image(image.as_bytes(), layout.width(), layout.height(), color_type)
        .map_err(|error| crate::encode_error(ImageFormat::Pnm, error))
}
