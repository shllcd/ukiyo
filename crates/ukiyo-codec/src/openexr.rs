use std::io::{Cursor, Write};

use image::ImageEncoder;
use ukiyo_image::{Dtype, Image, ImageView};

use crate::{Error, ImageFormat, ImageInfo};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct OpenExrOptions;

pub fn probe(bytes: &[u8]) -> Result<ImageInfo, Error> {
    let image = decode(bytes)?;
    Ok(ImageInfo {
        format: ImageFormat::OpenExr,
        width: image.width(),
        height: image.height(),
        channels: image.channels(),
        dtype: image.dtype(),
        orientation: crate::Orientation::default(),
    })
}

pub fn decode(bytes: &[u8]) -> Result<Image, Error> {
    crate::decode_dynamic(bytes, image::ImageFormat::OpenExr, ImageFormat::OpenExr)
}

pub fn encode(image: &ImageView<'_>, _options: OpenExrOptions, out: &mut dyn Write) -> Result<(), Error> {
    let channels = match image.layout().channels() {
        2 | 4 => 4,
        _ => 3,
    };
    let image = crate::convert_image(image, Dtype::F32, channels)?;
    let layout = image.layout();
    let color_type = crate::extended_color_type(layout.dtype(), layout.channels())?;
    let mut cursor = Cursor::new(Vec::new());
    image::codecs::openexr::OpenExrEncoder::new(&mut cursor)
        .write_image(image.as_bytes(), layout.width(), layout.height(), color_type)
        .map_err(|error| crate::encode_error(ImageFormat::OpenExr, error))?;
    out.write_all(cursor.get_ref())?;
    Ok(())
}
