use std::io::{Cursor, Write};

use image::codecs::gif::{GifDecoder, GifEncoder, Repeat as ImageRepeat};
use image::metadata::LoopCount;
use image::{AnimationDecoder, Delay, Frame as ImageFrame, ImageDecoder, RgbaImage};
use ukiyo_image::{Animation, Dtype, Frame, Image, ImageView, Repeat};

use crate::{AnimationBudget, AnimationDecodeOptions, AnimationInfo, Error, ImageFormat, ImageInfo};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GifOptions {
    pub speed: u8,
}

impl Default for GifOptions {
    fn default() -> Self {
        Self { speed: 10 }
    }
}

fn gif_decode_error(error: image::ImageError) -> Error {
    Error::GifDecode(error.to_string())
}

fn gif_encode_error(error: image::ImageError) -> Error {
    Error::GifEncode(error.to_string())
}

fn validate_speed(speed: u8) -> Result<i32, Error> {
    if (1..=30).contains(&speed) { Ok(i32::from(speed)) } else { Err(Error::InvalidGifSpeed(speed)) }
}

fn repeat_from_loop(loop_count: LoopCount) -> Repeat {
    match loop_count {
        LoopCount::Infinite => Repeat::Infinite,
        LoopCount::Finite(count) => Repeat::Finite(count),
    }
}

fn repeat_to_image(repeat: Repeat) -> ImageRepeat {
    match repeat {
        Repeat::Infinite => ImageRepeat::Infinite,
        Repeat::Finite(count) => ImageRepeat::Finite(u16::try_from(count.get()).unwrap_or(u16::MAX)),
    }
}

fn delay_ms(delay: Delay) -> u32 {
    let (numerator, denominator) = delay.numer_denom_ms();
    if denominator == 0 {
        return 0;
    }
    let value = (u64::from(numerator) + u64::from(denominator) / 2) / u64::from(denominator);
    u32::try_from(value).unwrap_or(u32::MAX)
}

fn rgba8(image: &ImageView<'_>) -> Result<Vec<u8>, Error> {
    if image.plane_count() != 1 {
        return Err(Error::UnsupportedPlanes(image.plane_count()));
    }
    let layout = image.layout();
    if layout.dtype() != Dtype::U8 {
        return Err(Error::UnsupportedDtype(layout.dtype()));
    }
    let channels = layout.channels();
    if !(1..=4).contains(&channels) {
        return Err(Error::UnsupportedChannels(channels));
    }
    let pixels = (layout.width() as usize).checked_mul(layout.height() as usize).ok_or(Error::Image(ukiyo_image::Error::Overflow))?;
    let len = pixels.checked_mul(4).ok_or(Error::Image(ukiyo_image::Error::Overflow))?;
    let mut data = Vec::new();
    data.try_reserve_exact(len).map_err(|_| Error::Image(ukiyo_image::Error::AllocationFailed))?;
    for row in image.plane_rows(0)? {
        match channels {
            1 => {
                for &gray in row {
                    data.extend_from_slice(&[gray, gray, gray, 255]);
                }
            }
            2 => {
                for pixel in row.as_chunks::<2>().0 {
                    data.extend_from_slice(&[pixel[0], pixel[0], pixel[0], pixel[1]]);
                }
            }
            3 => {
                for pixel in row.as_chunks::<3>().0 {
                    data.extend_from_slice(&[pixel[0], pixel[1], pixel[2], 255]);
                }
            }
            4 => data.extend_from_slice(row),
            _ => return Err(Error::UnsupportedChannels(channels)),
        }
    }
    Ok(data)
}

fn rgba_image(image: &ImageView<'_>) -> Result<RgbaImage, Error> {
    let layout = image.layout();
    let data = rgba8(image)?;
    RgbaImage::from_raw(layout.width(), layout.height(), data).ok_or(Error::Image(ukiyo_image::Error::Overflow))
}

pub fn probe(bytes: &[u8]) -> Result<ImageInfo, Error> {
    let decoder = GifDecoder::new(Cursor::new(bytes)).map_err(gif_decode_error)?;
    let (width, height) = decoder.dimensions();
    Ok(ImageInfo { format: ImageFormat::Gif, width, height, channels: 4, dtype: Dtype::U8, orientation: crate::Orientation::default() })
}

pub fn decode(bytes: &[u8]) -> Result<Image, Error> {
    let decoder = GifDecoder::new(Cursor::new(bytes)).map_err(gif_decode_error)?;
    let (width, height) = decoder.dimensions();
    let len = usize::try_from(decoder.total_bytes()).map_err(|_| Error::Image(ukiyo_image::Error::Overflow))?;
    let mut data = Vec::new();
    data.try_reserve_exact(len).map_err(|_| Error::Image(ukiyo_image::Error::AllocationFailed))?;
    data.resize(len, 0);
    decoder.read_image(&mut data).map_err(gif_decode_error)?;
    Ok(Image::from_vec(data, width, height, 4)?)
}

pub fn probe_animation(bytes: &[u8]) -> Result<AnimationInfo, Error> {
    let decoder = GifDecoder::new(Cursor::new(bytes)).map_err(gif_decode_error)?;
    let (width, height) = decoder.dimensions();
    let repeat = repeat_from_loop(decoder.loop_count());
    let mut frame_count = 0u32;
    for frame in decoder.into_frames() {
        frame.map_err(gif_decode_error)?;
        frame_count = frame_count.checked_add(1).ok_or(Error::Image(ukiyo_image::Error::Overflow))?;
    }
    if frame_count == 0 {
        return Err(Error::Image(ukiyo_image::Error::ZeroFrames));
    }
    Ok(AnimationInfo {
        format: ImageFormat::Gif,
        width,
        height,
        channels: 4,
        dtype: Dtype::U8,
        frame_count,
        repeat,
        orientation: crate::Orientation::default(),
    })
}

pub fn decode_animation(bytes: &[u8]) -> Result<Animation, Error> {
    decode_animation_with_options(bytes, AnimationDecodeOptions::default())
}

pub fn decode_animation_with_options(bytes: &[u8], options: AnimationDecodeOptions) -> Result<Animation, Error> {
    let decoder = GifDecoder::new(Cursor::new(bytes)).map_err(gif_decode_error)?;
    let (width, height) = decoder.dimensions();
    let repeat = repeat_from_loop(decoder.loop_count());
    let frame_bytes = (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(4))
        .ok_or(Error::Image(ukiyo_image::Error::Overflow))?;
    let mut budget = AnimationBudget::new(options);
    let mut frames = Vec::new();
    for frame in decoder.into_frames() {
        let frame = frame.map_err(gif_decode_error)?;
        budget.reserve(frame_bytes)?;
        let delay = delay_ms(frame.delay());
        let buffer = frame.into_buffer();
        let (width, height) = buffer.dimensions();
        let image = Image::from_vec(buffer.into_raw(), width, height, 4)?;
        frames.push(Frame::new(image, delay));
    }
    Animation::new(frames, repeat).map_err(Error::Image)
}

pub fn encode(image: &ImageView<'_>, options: GifOptions, out: &mut dyn Write) -> Result<(), Error> {
    let speed = validate_speed(options.speed)?;
    let rgba = rgba_image(image)?;
    let mut encoder = GifEncoder::new_with_speed(out, speed);
    encoder.encode_frame(ImageFrame::new(rgba)).map_err(gif_encode_error)
}

pub fn encode_animation(animation: &Animation, options: GifOptions, out: &mut dyn Write) -> Result<(), Error> {
    let speed = validate_speed(options.speed)?;
    let mut encoder = GifEncoder::new_with_speed(out, speed);
    encoder.set_repeat(repeat_to_image(animation.repeat())).map_err(gif_encode_error)?;
    for frame in animation.frames() {
        let rgba = rgba_image(&frame.image().as_view())?;
        let delay = Delay::from_numer_denom_ms(frame.delay_ms(), 1);
        encoder.encode_frame(ImageFrame::from_parts(rgba, 0, 0, delay)).map_err(gif_encode_error)?;
    }
    Ok(())
}
