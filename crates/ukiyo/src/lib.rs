use std::fs::{File, read};
use std::io::{BufWriter, Write};
use std::path::Path;

use ukiyo_image::{Image, ImageView};

pub use ukiyo_codec::{
    AnimationDecodeOptions, AnimationInfo, AvifOptions, BmpOptions, Compression, EncodeOptions, Error, FarbfeldOptions, Filter, GifOptions,
    HdrOptions, HeicOptions, HeifOptions, IcoOptions, ImageFormat, ImageInfo, JpegOptions, JxlColorEncoding, JxlOptions, JxlSpeed,
    MirrorAxis, OpenExrOptions, Orientation, PngOptions, PnmOptions, QoiOptions, Quality, TgaOptions, TiffOptions, WebpFilterType,
    WebpImageHint, WebpOptions, decode, decode_animation, decode_animation_as, decode_animation_as_with_options,
    decode_animation_with_options, decode_as, encode, encode_animation, encode_animation_to_vec, encode_to_vec, probe, probe_animation,
    probe_animation_as, probe_as,
};
pub use ukiyo_image as image;
pub use ukiyo_image::{Animation, Frame, Repeat};
pub use ukiyo_process::Filter as ResizeFilter;
pub use ukiyo_process::{
    Flip, Rect, ResizeAlg, ResizeError, ResizeOptions, Resizer, Rotation, crop, crop_into, flip, resize, rotate, subview,
};

pub fn read_from_file(path: impl AsRef<Path>) -> Result<Image, Error> {
    ukiyo_codec::decode(&read(path)?)
}

pub fn write_to_file(path: impl AsRef<Path>, image: &ImageView<'_>) -> Result<(), Error> {
    let path = path.as_ref();
    let format =
        path.extension().and_then(|extension| extension.to_str()).and_then(ImageFormat::from_extension).ok_or(Error::UnknownFormat)?;
    write_to_file_with(path, image, EncodeOptions::default_for(format))
}

pub fn write_to_file_with(path: impl AsRef<Path>, image: &ImageView<'_>, options: EncodeOptions) -> Result<(), Error> {
    let file = File::create(path)?;
    let mut writer = BufWriter::with_capacity(256 * 1024, file);
    ukiyo_codec::encode(image, options, &mut writer)?;
    writer.flush()?;
    Ok(())
}

pub fn read_animation_from_file(path: impl AsRef<Path>) -> Result<Animation, Error> {
    ukiyo_codec::decode_animation(&read(path)?)
}

pub fn write_animation_to_file(path: impl AsRef<Path>, animation: &Animation) -> Result<(), Error> {
    let path = path.as_ref();
    let format =
        path.extension().and_then(|extension| extension.to_str()).and_then(ImageFormat::from_extension).ok_or(Error::UnknownFormat)?;
    write_animation_to_file_with(path, animation, EncodeOptions::default_for(format))
}

pub fn write_animation_to_file_with(path: impl AsRef<Path>, animation: &Animation, options: EncodeOptions) -> Result<(), Error> {
    let file = File::create(path)?;
    let mut writer = BufWriter::with_capacity(256 * 1024, file);
    ukiyo_codec::encode_animation(animation, options, &mut writer)?;
    writer.flush()?;
    Ok(())
}
