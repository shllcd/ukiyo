use std::io::{Cursor, Write};

use image::ImageEncoder;
use ukiyo_image::{Dtype, Image, ImageView};

use crate::{Error, ImageFormat, ImageInfo};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct TiffOptions;

pub fn probe(bytes: &[u8]) -> Result<ImageInfo, Error> {
    let image = decode(bytes)?;
    Ok(ImageInfo {
        format: ImageFormat::Tiff,
        width: image.width(),
        height: image.height(),
        channels: image.channels(),
        dtype: image.dtype(),
        orientation: crate::Orientation::default(),
    })
}

pub fn decode(bytes: &[u8]) -> Result<Image, Error> {
    crate::decode_dynamic(bytes, image::ImageFormat::Tiff, ImageFormat::Tiff)
}

pub fn encode(image: &ImageView<'_>, _options: TiffOptions, out: &mut dyn Write) -> Result<(), Error> {
    let dtype = match image.layout().dtype() {
        Dtype::U8 => Dtype::U8,
        Dtype::U16 => Dtype::U16,
        Dtype::F32 => Dtype::F32,
        Dtype::F64 => Dtype::F32,
    };
    let channels = if image.layout().channels() == 2 { 4 } else { image.layout().channels() };
    let image = crate::convert_image(image, dtype, channels)?;
    let layout = image.layout();
    let color_type = crate::extended_color_type(layout.dtype(), layout.channels())?;
    let mut cursor = Cursor::new(Vec::new());
    image::codecs::tiff::TiffEncoder::new(&mut cursor)
        .write_image(image.as_bytes(), layout.width(), layout.height(), color_type)
        .map_err(|error| crate::encode_error(ImageFormat::Tiff, error))?;
    out.write_all(cursor.get_ref())?;
    Ok(())
}
