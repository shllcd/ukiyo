use std::io::Write;
use std::num::NonZeroU32;

use jpegxl_rs::decode::{Event, Events, PixelFormat, Pixels, decoder_builder};
use jpegxl_rs::encode::{Animation as JxlAnimation, ColorEncoding, EncoderFrame, EncoderSpeed, ImageInfo as JxlImageInfo, Session};
use jpegxl_rs::{ResizableRunner, encoder_builder};
use ukiyo_image::{Animation, Dtype, Frame, Image, ImageView, Layout, Repeat, Sample};

use crate::{
    AnimationBudget, AnimationDecodeOptions, AnimationInfo, Error, ImageFormat, ImageInfo, Quality, loop_count_from_repeat,
    repeat_from_loop_count,
};

thread_local! {
    static JXL_RUNNER: ResizableRunner<'static> = ResizableRunner::default();
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum JxlSpeed {
    Lightning,
    Thunder,
    Falcon,
    Cheetah,
    Hare,
    Wombat,
    Squirrel,
    Kitten,
    Tortoise,
    Glacier,
}

impl From<JxlSpeed> for EncoderSpeed {
    fn from(value: JxlSpeed) -> Self {
        match value {
            JxlSpeed::Lightning => Self::Lightning,
            JxlSpeed::Thunder => Self::Thunder,
            JxlSpeed::Falcon => Self::Falcon,
            JxlSpeed::Cheetah => Self::Cheetah,
            JxlSpeed::Hare => Self::Hare,
            JxlSpeed::Wombat => Self::Wombat,
            JxlSpeed::Squirrel => Self::Squirrel,
            JxlSpeed::Kitten => Self::Kitten,
            JxlSpeed::Tortoise => Self::Tortoise,
            JxlSpeed::Glacier => Self::Glacier,
        }
    }
}

#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum JxlColorEncoding {
    #[default]
    Auto,
    Srgb,
    LinearSrgb,
}

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct JxlOptions {
    pub speed: JxlSpeed,
    pub quality: Quality,
    pub decoding_speed: u8,
    pub is_container: bool,
    pub is_original_profile_used: bool,
    pub color_encoding: JxlColorEncoding,
    pub target_intensity_nits: Option<f32>,
}

impl Default for JxlOptions {
    fn default() -> Self {
        Self {
            speed: JxlSpeed::Lightning,
            quality: Quality::from_const(100),
            decoding_speed: 0,
            is_container: false,
            is_original_profile_used: false,
            color_encoding: JxlColorEncoding::Auto,
            target_intensity_nits: None,
        }
    }
}

#[inline]
fn sample_count(layout: Layout) -> Result<usize, Error> {
    (layout.height() as usize).checked_mul(layout.row_samples()).ok_or(Error::Image(ukiyo_image::Error::Overflow))
}

fn check_samples<T: Sample>(samples: &[T], width: u32, height: u32, channels: u32) -> Result<(), Error> {
    let layout = Layout::new(width, height, channels, T::DTYPE)?;
    let expected = layout.required_samples();
    if samples.len() != expected {
        return Err(Error::SampleCount { expected, actual: samples.len() });
    }
    Ok(())
}

pub fn probe(bytes: &[u8]) -> Result<ImageInfo, Error> {
    let image = decode(bytes)?;
    Ok(ImageInfo {
        format: ImageFormat::Jxl,
        width: image.width(),
        height: image.height(),
        channels: image.channels(),
        dtype: image.dtype(),
        orientation: crate::Orientation::default(),
    })
}

fn image_from_pixels(pixels: Pixels, width: u32, height: u32, channels: u32) -> Result<Image, Error> {
    match pixels {
        Pixels::Uint8(samples) => {
            check_samples(&samples, width, height, channels)?;
            Ok(Image::from_vec(samples, width, height, channels)?)
        }
        Pixels::Uint16(samples) => {
            check_samples(&samples, width, height, channels)?;
            Ok(Image::from_vec(samples, width, height, channels)?)
        }
        Pixels::Float(samples) => {
            check_samples(&samples, width, height, channels)?;
            Ok(Image::from_vec(samples, width, height, channels)?)
        }
        Pixels::Float16(samples) => {
            let converted: Vec<f32> = samples.into_iter().map(|value| value.to_f32()).collect();
            check_samples(&converted, width, height, channels)?;
            Ok(Image::from_vec(converted, width, height, channels)?)
        }
    }
}

pub fn decode(bytes: &[u8]) -> Result<Image, Error> {
    let (metadata, pixels) = JXL_RUNNER.with(|runner| {
        let decoder = decoder_builder().parallel_runner(runner).build()?;
        decoder.decode(bytes)
    })?;
    let channels = metadata.num_color_channels + u32::from(metadata.has_alpha_channel);
    image_from_pixels(pixels, metadata.width, metadata.height, channels)
}

fn frame_delay_ms(duration: u32, tps_numerator: u32, tps_denominator: u32) -> u32 {
    if tps_numerator == 0 {
        return 0;
    }
    let numerator = u128::from(duration) * u128::from(tps_denominator) * 1000 + u128::from(tps_numerator) / 2;
    u32::try_from(numerator / u128::from(tps_numerator)).unwrap_or(u32::MAX)
}

fn decode_animation_with_runner(
    bytes: &[u8],
    runner: &ResizableRunner<'static>,
    options: AnimationDecodeOptions,
) -> Result<Animation, Error> {
    let mut decoder = decoder_builder().parallel_runner(runner).build()?;
    let mut session = decoder.session(Events::FRAME | Events::FULL_IMAGE)?;
    let mut input = bytes;
    let mut budget = AnimationBudget::new(options);
    let mut frames = Vec::new();
    let mut delay = None;
    let mut repeat = Repeat::Finite(NonZeroU32::MIN);
    let mut tps_numerator = 0;
    let mut tps_denominator = 0;
    loop {
        match session.process(&mut input)? {
            Event::BasicInfo(info) => {
                tps_numerator = info.animation.tps_numerator;
                tps_denominator = info.animation.tps_denominator;
                if info.have_animation as i32 != 0 {
                    repeat = repeat_from_loop_count(info.animation.num_loops);
                }
            }
            Event::Frame(frame) => {
                delay = Some(frame_delay_ms(frame.header.duration, tps_numerator, tps_denominator));
            }
            Event::NeedImageOutBuffer => session.alloc_image_buffer(PixelFormat::default(), None)?,
            Event::FullImage(Some(image)) => {
                let channels = image.format.num_channels;
                let width = image.width;
                let height = image.height;
                let image = image_from_pixels(image.into_pixels(), width, height, channels)?;
                budget.reserve(image.as_bytes().len())?;
                frames.push(Frame::new(image, delay.take().unwrap_or(0)));
            }
            Event::FullImage(None) => {}
            Event::NeedMoreInput => session.close_input(),
            Event::Success => break,
            _ => {}
        }
    }
    Animation::new(frames, repeat).map_err(Error::Image)
}

pub fn probe_animation(bytes: &[u8]) -> Result<AnimationInfo, Error> {
    let animation = decode_animation(bytes)?;
    let frame_count = u32::try_from(animation.frame_count()).map_err(|_| Error::Image(ukiyo_image::Error::Overflow))?;
    Ok(AnimationInfo {
        format: ImageFormat::Jxl,
        width: animation.width(),
        height: animation.height(),
        channels: animation.channels(),
        dtype: animation.dtype(),
        frame_count,
        repeat: animation.repeat(),
        orientation: crate::Orientation::default(),
    })
}

pub fn decode_animation(bytes: &[u8]) -> Result<Animation, Error> {
    decode_animation_with_options(bytes, AnimationDecodeOptions::default())
}

pub fn decode_animation_with_options(bytes: &[u8], options: AnimationDecodeOptions) -> Result<Animation, Error> {
    JXL_RUNNER.with(|runner| decode_animation_with_runner(bytes, runner, options))
}

fn pack_plane<T: Sample>(image: &ImageView<'_>) -> Result<Vec<T>, Error> {
    let plane = image.plane::<T>()?;
    let mut packed = Vec::with_capacity(sample_count(image.layout())?);
    for row in plane.rows() {
        packed.extend_from_slice(row);
    }
    Ok(packed)
}

pub fn encode(image: &ImageView<'_>, options: JxlOptions, out: &mut dyn Write) -> Result<(), Error> {
    let data = encode_to_vec(image, options)?;
    out.write_all(&data)?;
    Ok(())
}

pub fn encode_to_vec(image: &ImageView<'_>, options: JxlOptions) -> Result<Vec<u8>, Error> {
    if options.decoding_speed > 4 {
        return Err(Error::InvalidDecodingSpeed(options.decoding_speed));
    }
    JXL_RUNNER.with(|runner| encode_with_runner(image, options, runner))
}

fn encode_with_runner(image: &ImageView<'_>, options: JxlOptions, runner: &ResizableRunner<'static>) -> Result<Vec<u8>, Error> {
    if image.plane_count() != 1 {
        return Err(Error::UnsupportedPlanes(image.plane_count()));
    }
    let layout = image.layout();
    if layout.channels() > 4 {
        return Err(Error::UnsupportedChannels(layout.channels()));
    }
    let quality = options.quality.value();
    let mut encoder = encoder_builder()
        .parallel_runner(runner)
        .speed(options.speed.into())
        .jpeg_quality(f32::from(quality))
        .lossless(quality == 100)
        .build()?;
    encoder.has_alpha = matches!(layout.channels(), 2 | 4);
    encoder.use_container = options.is_container;
    encoder.uses_original_profile = options.is_original_profile_used;
    encoder.decoding_speed = i64::from(options.decoding_speed);
    encoder.target_intensity = options.target_intensity_nits;
    encoder.color_encoding = color_encoding(options.color_encoding, layout.channels() <= 2);
    let channels = layout.channels();
    let width = layout.width();
    let height = layout.height();
    let data = match layout.dtype() {
        Dtype::U8 => {
            if layout.is_contiguous() {
                let plane = image.plane::<u8>()?;
                encoder.encode_frame(&EncoderFrame::new(plane.as_slice()).num_channels(channels), width, height)?
            } else {
                let pixels = pack_plane::<u8>(image)?;
                encoder.encode_frame(&EncoderFrame::new(&pixels).num_channels(channels), width, height)?
            }
        }
        Dtype::U16 => {
            if layout.is_contiguous() {
                let plane = image.plane::<u16>()?;
                encoder.encode_frame(&EncoderFrame::new(plane.as_slice()).num_channels(channels), width, height)?
            } else {
                let pixels = pack_plane::<u16>(image)?;
                encoder.encode_frame(&EncoderFrame::new(&pixels).num_channels(channels), width, height)?
            }
        }
        Dtype::F32 => {
            if layout.is_contiguous() {
                let plane = image.plane::<f32>()?;
                encoder.encode_frame(&EncoderFrame::new(plane.as_slice()).num_channels(channels), width, height)?
            } else {
                let pixels = pack_plane::<f32>(image)?;
                encoder.encode_frame(&EncoderFrame::new(&pixels).num_channels(channels), width, height)?
            }
        }
        dtype => return Err(Error::UnsupportedDtype(dtype)),
    };
    Ok(data)
}

fn color_encoding(encoding: JxlColorEncoding, is_grayscale: bool) -> Option<ColorEncoding> {
    match (encoding, is_grayscale) {
        (JxlColorEncoding::Auto, true) | (JxlColorEncoding::Srgb, true) => Some(ColorEncoding::SrgbLuma),
        (JxlColorEncoding::Auto, false) => None,
        (JxlColorEncoding::Srgb, false) => Some(ColorEncoding::Srgb),
        (JxlColorEncoding::LinearSrgb, true) => Some(ColorEncoding::LinearSrgbLuma),
        (JxlColorEncoding::LinearSrgb, false) => Some(ColorEncoding::LinearSrgb),
    }
}

fn add_animation_frame(session: &mut Session<'_, '_, '_>, image: &ImageView<'_>, duration: u32) -> Result<(), Error> {
    if image.plane_count() != 1 {
        return Err(Error::UnsupportedPlanes(image.plane_count()));
    }
    let layout = image.layout();
    if layout.channels() > 4 {
        return Err(Error::UnsupportedChannels(layout.channels()));
    }
    let channels = layout.channels();
    match layout.dtype() {
        Dtype::U8 => {
            if layout.is_contiguous() {
                let plane = image.plane::<u8>()?;
                session.add_frame(&EncoderFrame::new(plane.as_slice()).num_channels(channels).duration(duration))?;
            } else {
                let pixels = pack_plane::<u8>(image)?;
                session.add_frame(&EncoderFrame::new(&pixels).num_channels(channels).duration(duration))?;
            }
        }
        Dtype::U16 => {
            if layout.is_contiguous() {
                let plane = image.plane::<u16>()?;
                session.add_frame(&EncoderFrame::new(plane.as_slice()).num_channels(channels).duration(duration))?;
            } else {
                let pixels = pack_plane::<u16>(image)?;
                session.add_frame(&EncoderFrame::new(&pixels).num_channels(channels).duration(duration))?;
            }
        }
        Dtype::F32 => {
            if layout.is_contiguous() {
                let plane = image.plane::<f32>()?;
                session.add_frame(&EncoderFrame::new(plane.as_slice()).num_channels(channels).duration(duration))?;
            } else {
                let pixels = pack_plane::<f32>(image)?;
                session.add_frame(&EncoderFrame::new(&pixels).num_channels(channels).duration(duration))?;
            }
        }
        dtype => return Err(Error::UnsupportedDtype(dtype)),
    }
    Ok(())
}

pub fn encode_animation(animation: &Animation, options: JxlOptions, out: &mut dyn Write) -> Result<(), Error> {
    if options.decoding_speed > 4 {
        return Err(Error::InvalidDecodingSpeed(options.decoding_speed));
    }
    JXL_RUNNER.with(|runner| encode_animation_with_runner(animation, options, runner, out))
}

fn encode_animation_with_runner(
    animation: &Animation,
    options: JxlOptions,
    runner: &ResizableRunner<'static>,
    out: &mut dyn Write,
) -> Result<(), Error> {
    let layout = animation.frames().first().ok_or(Error::Image(ukiyo_image::Error::ZeroFrames))?.image().layout();
    let width = layout.width();
    let height = layout.height();
    let channels = layout.channels();
    if channels > 4 {
        return Err(Error::UnsupportedChannels(channels));
    }
    let (bits_per_sample, exponent_bits_per_sample) = match layout.dtype() {
        Dtype::U8 => (8, 0),
        Dtype::U16 => (16, 0),
        Dtype::F32 => (32, 8),
        dtype => return Err(Error::UnsupportedDtype(dtype)),
    };
    let quality = options.quality.value();
    let mut encoder = encoder_builder()
        .parallel_runner(runner)
        .speed(options.speed.into())
        .jpeg_quality(f32::from(quality))
        .lossless(quality == 100)
        .build()?;
    encoder.use_container = options.is_container;
    encoder.uses_original_profile = options.is_original_profile_used;
    encoder.decoding_speed = i64::from(options.decoding_speed);
    encoder.target_intensity = options.target_intensity_nits;
    encoder.color_encoding = color_encoding(options.color_encoding, channels <= 2);
    let info = JxlImageInfo::builder()
        .width(width)
        .height(height)
        .bits_per_sample(bits_per_sample)
        .exponent_bits_per_sample(exponent_bits_per_sample)
        .has_alpha(matches!(channels, 2 | 4))
        .animation(
            JxlAnimation::builder().tps_numerator(1000).tps_denominator(1).num_loops(loop_count_from_repeat(animation.repeat())).build(),
        )
        .build();
    let mut session = encoder.session(&info)?;
    for frame in animation.frames() {
        let image = frame.image();
        add_animation_frame(&mut session, &image.as_view(), frame.delay_ms())?;
    }
    let data = session.finish()?;
    out.write_all(&data)?;
    Ok(())
}
