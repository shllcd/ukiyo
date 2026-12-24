use crate::{AnimationBudget, AnimationDecodeOptions, AnimationInfo, Error, ImageFormat, ImageInfo};
use ::png::{BitDepth, BlendOp, ColorType, Decoder, DisposeOp, Encoder, Transformations};
use std::io::{Cursor, Write};
use std::num::NonZeroU32;
use ukiyo_image::{Animation, Dtype, Frame, Image, ImageView, Layout, Repeat, Sample};

pub use ::png::{Compression, Filter};

#[derive(Debug, Clone, Copy)]
pub struct PngOptions {
    pub compression: Compression,
    pub filter: Filter,
}

impl Default for PngOptions {
    fn default() -> Self {
        Self { compression: Compression::Fast, filter: Filter::Sub }
    }
}

fn png_dtype(bit_depth: BitDepth) -> Result<Dtype, Error> {
    match bit_depth {
        BitDepth::Eight => Ok(Dtype::U8),
        BitDepth::Sixteen => Ok(Dtype::U16),
        other => Err(Error::UnsupportedBitDepth(other)),
    }
}

fn decoder(bytes: &[u8]) -> Decoder<Cursor<&[u8]>> {
    let mut decoder = Decoder::new(Cursor::new(bytes));
    decoder.set_transformations(Transformations::EXPAND);
    decoder
}

pub fn probe(bytes: &[u8]) -> Result<ImageInfo, Error> {
    let reader = decoder(bytes).read_info()?;
    let (color, bit_depth) = reader.output_color_type();
    let (width, height) = reader.info().size();
    Ok(ImageInfo {
        format: ImageFormat::Png,
        width,
        height,
        channels: color.samples() as u32,
        dtype: png_dtype(bit_depth)?,
        orientation: crate::Orientation::default(),
    })
}

fn swap_be_u16(samples: &mut [u16]) {
    for sample in samples {
        *sample = u16::from_be(*sample);
    }
}

pub fn decode(bytes: &[u8]) -> Result<Image, Error> {
    let mut reader = decoder(bytes).read_info()?;
    let (color, bit_depth) = reader.output_color_type();
    let dtype = png_dtype(bit_depth)?;
    let (width, height) = reader.info().size();
    let channels = color.samples() as u32;
    let layout = Layout::new(width, height, channels, dtype)?;
    let total = layout.required_bytes();
    match dtype {
        Dtype::U8 => {
            // SAFETY: `next_frame` writes every byte of the buffer before returning `Ok`.
            let data = unsafe {
                crate::uninit_vec::<u8>(total, |buf| {
                    reader.next_frame(buf)?;
                    Ok(())
                })
            }?;
            Ok(Image::from_vec(data, width, height, channels)?)
        }
        Dtype::U16 => {
            // SAFETY: `next_frame` writes every byte of the buffer before returning `Ok`.
            let mut data = unsafe {
                crate::uninit_vec::<u16>(total / 2, |buf| {
                    reader.next_frame(buf)?;
                    Ok(())
                })
            }?;
            swap_be_u16(&mut data);
            Ok(Image::from_vec(data, width, height, channels)?)
        }
        other => Err(Error::UnsupportedDtype(other)),
    }
}

fn animation_repeat(animation: &::png::AnimationControl) -> Repeat {
    match NonZeroU32::new(animation.num_plays) {
        Some(count) => Repeat::Finite(count),
        None => Repeat::Infinite,
    }
}

pub fn probe_animation(bytes: &[u8]) -> Result<AnimationInfo, Error> {
    let reader = decoder(bytes).read_info()?;
    let (color, bit_depth) = reader.output_color_type();
    let (width, height) = reader.info().size();
    let dtype = png_dtype(bit_depth)?;
    let channels = u32::try_from(color.samples()).map_err(|_| Error::Image(ukiyo_image::Error::Overflow))?;
    let (frame_count, repeat) = match reader.info().animation_control() {
        Some(animation) => {
            if animation.num_frames == 0 {
                return Err(Error::Image(ukiyo_image::Error::ZeroFrames));
            }
            (animation.num_frames, animation_repeat(animation))
        }
        None => (1, Repeat::Finite(NonZeroU32::MIN)),
    };
    Ok(AnimationInfo {
        format: ImageFormat::Png,
        width,
        height,
        channels,
        dtype,
        frame_count,
        repeat,
        orientation: crate::Orientation::default(),
    })
}

fn frame_delay_ms(numerator: u16, denominator: u16) -> u32 {
    let denominator = if denominator == 0 { 100 } else { denominator };
    let value = (u64::from(numerator) * 1000 + u64::from(denominator) / 2) / u64::from(denominator);
    u32::try_from(value).unwrap_or(u32::MAX)
}

fn gcd(mut a: u64, mut b: u64) -> u64 {
    while b != 0 {
        let remainder = a % b;
        a = b;
        b = remainder;
    }
    a
}

fn delay_fraction(delay_ms: u32) -> (u16, u16) {
    if delay_ms == 0 {
        return (0, 1);
    }
    let delay = u64::from(delay_ms);
    let divisor = gcd(delay, 1000);
    let numerator = delay / divisor;
    let denominator = 1000 / divisor;
    if let (Ok(numerator), Ok(denominator)) = (u16::try_from(numerator), u16::try_from(denominator)) {
        return (numerator, denominator);
    }
    let denominator = (1_000u64.saturating_mul(u64::from(u16::MAX)) / delay).clamp(1, 1000);
    let numerator = (delay.saturating_mul(denominator) + 500) / 1000;
    let numerator = u16::try_from(numerator).unwrap_or(u16::MAX);
    let denominator = u16::try_from(denominator).unwrap_or(u16::MAX);
    (numerator, denominator)
}

fn zeroed<T: Sample>(len: usize) -> Result<Vec<T>, Error> {
    let mut data = Vec::new();
    data.try_reserve_exact(len).map_err(|_| Error::Image(ukiyo_image::Error::AllocationFailed))?;
    data.resize(len, T::from_f64(0.0));
    Ok(data)
}

#[derive(Clone, Copy)]
struct FrameRegion {
    x: u32,
    y: u32,
    width: u32,
    height: u32,
}

fn composite<T: Sample>(canvas: &mut [T], frame: &[T], canvas_width: u32, region: FrameRegion, channels: usize, blend: BlendOp) {
    let max = T::DTYPE.full_scale();
    let alpha_index = match channels {
        2 => Some(1),
        4 => Some(3),
        _ => None,
    };
    for frame_y in 0..region.height {
        let source_row = (frame_y as usize) * (region.width as usize) * channels;
        let canvas_row = ((region.y + frame_y) as usize) * (canvas_width as usize) * channels + (region.x as usize) * channels;
        for frame_x in 0..region.width {
            let source = source_row + (frame_x as usize) * channels;
            let destination = canvas_row + (frame_x as usize) * channels;
            match blend {
                BlendOp::Source => {
                    canvas[destination..destination + channels].copy_from_slice(&frame[source..source + channels]);
                }
                BlendOp::Over => match alpha_index {
                    None => {
                        canvas[destination..destination + channels].copy_from_slice(&frame[source..source + channels]);
                    }
                    Some(alpha) => {
                        let source_alpha = frame[source + alpha].to_f64() / max;
                        if source_alpha >= 1.0 {
                            canvas[destination..destination + channels].copy_from_slice(&frame[source..source + channels]);
                        } else if source_alpha > 0.0 {
                            let destination_alpha = canvas[destination + alpha].to_f64() / max;
                            let output_alpha = source_alpha + destination_alpha * (1.0 - source_alpha);
                            if output_alpha <= 0.0 {
                                for sample in &mut canvas[destination..destination + channels] {
                                    *sample = T::from_f64(0.0);
                                }
                            } else {
                                for channel in 0..channels {
                                    if channel == alpha {
                                        continue;
                                    }
                                    let source_color = frame[source + channel].to_f64() / max;
                                    let destination_color = canvas[destination + channel].to_f64() / max;
                                    let output_color = (source_color * source_alpha
                                        + destination_color * destination_alpha * (1.0 - source_alpha))
                                        / output_alpha;
                                    canvas[destination + channel] = T::from_f64(output_color * max);
                                }
                                canvas[destination + alpha] = T::from_f64(output_alpha * max);
                            }
                        }
                    }
                },
            }
        }
    }
}

fn decode_frames<T: Sample>(
    reader: &mut ::png::Reader<Cursor<&[u8]>>,
    width: u32,
    height: u32,
    channels: u32,
    dtype: Dtype,
    frame_count: u32,
    budget: &mut AnimationBudget,
) -> Result<Vec<(Vec<T>, u32)>, Error> {
    let sample_bytes = dtype.size();
    let full_row_bytes = (width as usize)
        .checked_mul(channels as usize)
        .and_then(|samples| samples.checked_mul(sample_bytes))
        .ok_or(Error::Image(ukiyo_image::Error::Overflow))?;
    let canvas_len = (height as usize).checked_mul(full_row_bytes).ok_or(Error::Image(ukiyo_image::Error::Overflow))?;
    let canvas_samples = canvas_len / sample_bytes;
    let mut canvas = zeroed::<T>(canvas_samples)?;
    let mut buffer = Vec::new();
    let buffer_size = reader.output_buffer_size().ok_or(Error::Image(ukiyo_image::Error::Overflow))?;
    buffer.try_reserve_exact(buffer_size).map_err(|_| Error::Image(ukiyo_image::Error::AllocationFailed))?;
    buffer.resize(buffer_size, 0);
    let mut frames = Vec::new();
    frames.try_reserve_exact(frame_count as usize).map_err(|_| Error::Image(ukiyo_image::Error::AllocationFailed))?;
    for _ in 0..frame_count {
        budget.reserve(canvas_len)?;
        let output = reader.next_frame(&mut buffer)?;
        let control = *reader.info().frame_control().ok_or(Error::InvalidFrameBounds)?;
        let (frame_width, frame_height, x, y, blend, dispose, delay) = (
            control.width,
            control.height,
            control.x_offset,
            control.y_offset,
            control.blend_op,
            control.dispose_op,
            frame_delay_ms(control.delay_num, control.delay_den),
        );
        let frame_width_usize = frame_width as usize;
        let frame_height_usize = frame_height as usize;
        let end_x = x.checked_add(frame_width).ok_or(Error::InvalidFrameBounds)?;
        let end_y = y.checked_add(frame_height).ok_or(Error::InvalidFrameBounds)?;
        if end_x > width || end_y > height || frame_width == 0 || frame_height == 0 {
            return Err(Error::InvalidFrameBounds);
        }
        if output.width != frame_width || output.height != frame_height {
            return Err(Error::InvalidFrameBounds);
        }
        let row_samples = frame_width_usize.checked_mul(channels as usize).ok_or(Error::Image(ukiyo_image::Error::Overflow))?;
        let row_bytes = row_samples.checked_mul(sample_bytes).ok_or(Error::Image(ukiyo_image::Error::Overflow))?;
        let row_stride = if reader.info().interlaced { full_row_bytes } else { row_bytes };
        let samples_len = frame_height_usize.checked_mul(row_samples).ok_or(Error::Image(ukiyo_image::Error::Overflow))?;
        let mut frame_samples = Vec::new();
        frame_samples.try_reserve_exact(samples_len).map_err(|_| Error::Image(ukiyo_image::Error::AllocationFailed))?;
        for row_index in 0..frame_height_usize {
            let start = row_index.checked_mul(row_stride).ok_or(Error::Image(ukiyo_image::Error::Overflow))?;
            let end = start.checked_add(row_bytes).ok_or(Error::Image(ukiyo_image::Error::Overflow))?;
            let row = buffer.get(start..end).ok_or(Error::InvalidFrameBounds)?;
            match T::DTYPE {
                Dtype::U8 => {
                    for &sample in row {
                        frame_samples.push(T::from_f64(f64::from(sample)));
                    }
                }
                Dtype::U16 => {
                    for pair in row.as_chunks::<2>().0 {
                        frame_samples.push(T::from_f64(f64::from(u16::from_be_bytes([pair[0], pair[1]]))));
                    }
                }
                dtype => return Err(Error::UnsupportedDtype(dtype)),
            }
        }
        let previous = if dispose == DisposeOp::Previous { Some(canvas.clone()) } else { None };
        composite(
            &mut canvas,
            &frame_samples,
            width,
            FrameRegion { x, y, width: frame_width, height: frame_height },
            channels as usize,
            blend,
        );
        let mut emitted = Vec::new();
        emitted.try_reserve_exact(canvas.len()).map_err(|_| Error::Image(ukiyo_image::Error::AllocationFailed))?;
        emitted.extend_from_slice(&canvas);
        frames.push((emitted, delay));
        match dispose {
            DisposeOp::None => {}
            DisposeOp::Background => {
                let start_row = (y as usize).checked_mul(full_row_bytes).ok_or(Error::Image(ukiyo_image::Error::Overflow))?;
                let row_len = (frame_width_usize)
                    .checked_mul(channels as usize)
                    .and_then(|samples| samples.checked_mul(sample_bytes))
                    .ok_or(Error::Image(ukiyo_image::Error::Overflow))?;
                for row_index in 0..frame_height_usize {
                    let row_start = start_row
                        .checked_add(row_index.checked_mul(full_row_bytes).ok_or(Error::Image(ukiyo_image::Error::Overflow))?)
                        .ok_or(Error::Image(ukiyo_image::Error::Overflow))?;
                    let pixel_start = (x as usize)
                        .checked_mul(channels as usize)
                        .and_then(|samples| samples.checked_mul(sample_bytes))
                        .ok_or(Error::Image(ukiyo_image::Error::Overflow))?;
                    let start = row_start.checked_add(pixel_start).ok_or(Error::Image(ukiyo_image::Error::Overflow))?;
                    let start_sample = start / sample_bytes;
                    let count = row_len / sample_bytes;
                    let end_sample = start_sample.checked_add(count).ok_or(Error::Image(ukiyo_image::Error::Overflow))?;
                    let region = canvas.get_mut(start_sample..end_sample).ok_or(Error::InvalidFrameBounds)?;
                    for sample in region {
                        *sample = T::from_f64(0.0);
                    }
                }
            }
            DisposeOp::Previous => {
                if let Some(previous) = previous {
                    canvas = previous;
                }
            }
        }
    }
    Ok(frames)
}

pub fn decode_animation(bytes: &[u8]) -> Result<Animation, Error> {
    decode_animation_with_options(bytes, AnimationDecodeOptions::default())
}

pub fn decode_animation_with_options(bytes: &[u8], options: AnimationDecodeOptions) -> Result<Animation, Error> {
    let mut reader = decoder(bytes).read_info()?;
    if reader.info().animation_control().is_none() {
        return crate::single_frame_with_options(decode(bytes)?, options);
    }
    let (color, bit_depth) = reader.output_color_type();
    let dtype = png_dtype(bit_depth)?;
    let (width, height) = reader.info().size();
    let channels = u32::try_from(color.samples()).map_err(|_| Error::Image(ukiyo_image::Error::Overflow))?;
    let animation = *reader.info().animation_control().ok_or(Error::InvalidFrameBounds)?;
    if animation.num_frames == 0 {
        return Err(Error::Image(ukiyo_image::Error::ZeroFrames));
    }
    let frame_count = animation.num_frames;
    let repeat = animation_repeat(&animation);
    if reader.info().frame_control().is_none() {
        reader.next_frame_info()?;
    }
    let canvas_len = (width as usize)
        .checked_mul(height as usize)
        .and_then(|pixels| pixels.checked_mul(channels as usize))
        .and_then(|samples| samples.checked_mul(dtype.size()))
        .ok_or(Error::Image(ukiyo_image::Error::Overflow))?;
    let total_bytes = (frame_count as usize).checked_mul(canvas_len).ok_or(Error::Image(ukiyo_image::Error::Overflow))?;
    options.check_limits(frame_count, total_bytes)?;
    let mut budget = AnimationBudget::new(options);
    let frames = match dtype {
        Dtype::U8 => decode_frames::<u8>(&mut reader, width, height, channels, dtype, frame_count, &mut budget)?
            .into_iter()
            .map(|(data, delay)| {
                let image = Image::from_vec(data, width, height, channels)?;
                Ok(Frame::new(image, delay))
            })
            .collect::<Result<Vec<_>, Error>>()?,
        Dtype::U16 => decode_frames::<u16>(&mut reader, width, height, channels, dtype, frame_count, &mut budget)?
            .into_iter()
            .map(|(data, delay)| {
                let image = Image::from_vec(data, width, height, channels)?;
                Ok(Frame::new(image, delay))
            })
            .collect::<Result<Vec<_>, Error>>()?,
        dtype => return Err(Error::UnsupportedDtype(dtype)),
    };
    Animation::new(frames, repeat).map_err(Error::Image)
}

fn encode_frame_data(writer: &mut ::png::Writer<&mut dyn Write>, image: &ImageView<'_>) -> Result<(), Error> {
    let layout = image.layout();
    match layout.dtype() {
        Dtype::U8 => {
            if let Some(bytes) = image.contiguous_bytes() {
                writer.write_image_data(bytes)?;
            } else {
                let len = (layout.height() as usize).checked_mul(layout.row_bytes()).ok_or(Error::Image(ukiyo_image::Error::Overflow))?;
                let mut data = Vec::new();
                data.try_reserve_exact(len).map_err(|_| Error::Image(ukiyo_image::Error::AllocationFailed))?;
                for row in image.plane_rows(0)? {
                    data.extend_from_slice(row);
                }
                writer.write_image_data(&data)?;
            }
        }
        Dtype::U16 => {
            let plane = image.plane::<u16>()?;
            let len = (layout.height() as usize).checked_mul(layout.row_samples()).ok_or(Error::Image(ukiyo_image::Error::Overflow))?;
            let mut data = Vec::new();
            data.try_reserve_exact(len).map_err(|_| Error::Image(ukiyo_image::Error::AllocationFailed))?;
            for row in plane.rows() {
                data.extend(row.iter().map(|&sample| sample.to_be()));
            }
            writer.write_image_data(bytemuck::cast_slice(&data))?;
        }
        dtype => return Err(Error::UnsupportedDtype(dtype)),
    }
    Ok(())
}

pub fn encode_animation(animation: &Animation, options: PngOptions, out: &mut dyn Write) -> Result<(), Error> {
    let first = animation.frames().first().ok_or(Error::Image(ukiyo_image::Error::ZeroFrames))?;
    let layout = first.image().layout();
    let bit_depth = match layout.dtype() {
        Dtype::U8 => BitDepth::Eight,
        Dtype::U16 => BitDepth::Sixteen,
        dtype => return Err(Error::UnsupportedDtype(dtype)),
    };
    let color_type = match layout.channels() {
        1 => ColorType::Grayscale,
        2 => ColorType::GrayscaleAlpha,
        3 => ColorType::Rgb,
        4 => ColorType::Rgba,
        channels => return Err(Error::UnsupportedChannels(channels)),
    };
    let frame_count = u32::try_from(animation.frame_count()).map_err(|_| Error::Image(ukiyo_image::Error::Overflow))?;
    let num_plays = match animation.repeat() {
        Repeat::Infinite => 0,
        Repeat::Finite(count) => count.get(),
    };
    let mut encoder = Encoder::new(out, layout.width(), layout.height());
    encoder.set_color(color_type);
    encoder.set_depth(bit_depth);
    encoder.set_compression(options.compression);
    encoder.set_filter(options.filter);
    encoder.set_animated(frame_count, num_plays)?;
    encoder.validate_sequence(true);
    let mut writer = encoder.write_header()?;
    for frame in animation.frames() {
        let (numerator, denominator) = delay_fraction(frame.delay_ms());
        writer.set_frame_delay(numerator, denominator)?;
        writer.set_dispose_op(DisposeOp::None)?;
        writer.set_blend_op(BlendOp::Source)?;
        encode_frame_data(&mut writer, &frame.image().as_view())?;
    }
    writer.finish()?;
    Ok(())
}

pub fn encode(image: &ImageView<'_>, options: PngOptions, out: &mut dyn Write) -> Result<(), Error> {
    if image.plane_count() != 1 {
        return Err(Error::UnsupportedPlanes(image.plane_count()));
    }
    let layout = image.layout();
    let bit_depth = match layout.dtype() {
        Dtype::U8 => BitDepth::Eight,
        Dtype::U16 => BitDepth::Sixteen,
        dtype => return Err(Error::UnsupportedDtype(dtype)),
    };
    let color_type = match layout.channels() {
        1 => ColorType::Grayscale,
        2 => ColorType::GrayscaleAlpha,
        3 => ColorType::Rgb,
        4 => ColorType::Rgba,
        channels => return Err(Error::UnsupportedChannels(channels)),
    };
    let mut encoder = Encoder::new(out, layout.width(), layout.height());
    encoder.set_color(color_type);
    encoder.set_depth(bit_depth);
    encoder.set_compression(options.compression);
    encoder.set_filter(options.filter);
    let mut writer = encoder.write_header()?;
    match layout.dtype() {
        Dtype::U8 => {
            if let Some(bytes) = image.contiguous_bytes() {
                writer.write_image_data(bytes)?;
            } else {
                let len = (layout.height() as usize).checked_mul(layout.row_bytes()).ok_or(Error::Image(ukiyo_image::Error::Overflow))?;
                let mut data = Vec::with_capacity(len);
                for row in image.plane_rows(0)? {
                    data.extend_from_slice(row);
                }
                writer.write_image_data(&data)?;
            }
        }
        Dtype::U16 => {
            let plane = image.plane::<u16>()?;
            let len = (layout.height() as usize).checked_mul(layout.row_samples()).ok_or(Error::Image(ukiyo_image::Error::Overflow))?;
            let mut data = Vec::with_capacity(len);
            for row in plane.rows() {
                data.extend(row.iter().map(|&sample| sample.to_be()));
            }
            writer.write_image_data(bytemuck::cast_slice(&data))?;
        }
        dtype => return Err(Error::UnsupportedDtype(dtype)),
    }
    Ok(())
}
