use std::ffi::CStr;
use std::io::Write;
use std::mem::MaybeUninit;
use std::num::NonZeroU32;

use libavif_sys::{
    AVIF_ADD_IMAGE_FLAG_NONE, AVIF_PIXEL_FORMAT_YUV420, AVIF_REPETITION_COUNT_INFINITE, AVIF_RESULT_OK, AVIF_RGB_FORMAT_RGB,
    AVIF_RGB_FORMAT_RGBA, AVIF_TRANSFORM_IMIR, AVIF_TRANSFORM_IROT, AVIF_TRUE, avifBool, avifDecoder, avifDecoderCreate,
    avifDecoderDestroy, avifDecoderNextImage, avifDecoderNthImageTiming, avifDecoderParse, avifDecoderSetIOMemory, avifEncoder,
    avifEncoderAddImage, avifEncoderCreate, avifEncoderDestroy, avifEncoderFinish, avifEncoderWrite, avifImage, avifImageCreate,
    avifImageDestroy, avifImageRGBToYUV, avifImageTiming, avifImageYUVToRGB, avifRGBFormat, avifRGBImage, avifRGBImageSetDefaults,
    avifRWData, avifRWDataFree, avifResult, avifResultToString,
};
use ukiyo_image::{Animation, Dtype, Frame, Image, ImageView, Layout, Repeat, Sample};

use crate::{AnimationDecodeOptions, AnimationInfo, Error, ImageFormat, ImageInfo, MirrorAxis, Orientation, Quality};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AvifOptions {
    pub quality: Quality,
    pub speed: u8,
}

impl Default for AvifOptions {
    fn default() -> Self {
        Self { quality: Quality::default(), speed: 6 }
    }
}

fn result_message(result: avifResult) -> String {
    // SAFETY: libavif returns a static NUL-terminated string for every result code.
    let ptr = unsafe { avifResultToString(result) };
    if ptr.is_null() {
        return format!("result code {result}");
    }
    // SAFETY: `ptr` is non-null and NUL-terminated as guaranteed by libavif.
    unsafe { CStr::from_ptr(ptr) }.to_string_lossy().into_owned()
}

struct Decoder<'a> {
    ptr: *mut avifDecoder,
    _data: &'a [u8],
    width: u32,
    height: u32,
    depth: u32,
    has_alpha: bool,
    image_count: u32,
    repeat: Repeat,
    orientation: Orientation,
}

fn loop_repeat(repetition_count: i32) -> Repeat {
    if repetition_count == AVIF_REPETITION_COUNT_INFINITE {
        return Repeat::Infinite;
    }
    if repetition_count < 0 {
        return Repeat::Finite(NonZeroU32::MIN);
    }
    let plays = u32::try_from(repetition_count).ok().and_then(|count| count.checked_add(1));
    Repeat::Finite(plays.and_then(NonZeroU32::new).unwrap_or(NonZeroU32::MAX))
}

impl<'a> Decoder<'a> {
    fn open(bytes: &'a [u8]) -> Result<Self, Error> {
        // SAFETY: returns either null or a new decoder owned by this value.
        let ptr = unsafe { avifDecoderCreate() };
        if ptr.is_null() {
            return Err(Error::AvifDecode("failed to create decoder".into()));
        }
        let mut decoder = Self {
            ptr,
            _data: bytes,
            width: 0,
            height: 0,
            depth: 0,
            has_alpha: false,
            image_count: 0,
            repeat: Repeat::Finite(NonZeroU32::MIN),
            orientation: Orientation::default(),
        };
        // SAFETY: `ptr` is a valid decoder and `bytes` outlives it.
        let result = unsafe { avifDecoderSetIOMemory(ptr, bytes.as_ptr(), bytes.len()) };
        if result != AVIF_RESULT_OK {
            return Err(Error::AvifDecode(result_message(result)));
        }
        // SAFETY: `ptr` is a valid decoder with memory IO set.
        let result = unsafe { avifDecoderParse(ptr) };
        if result != AVIF_RESULT_OK {
            return Err(Error::AvifDecode(result_message(result)));
        }
        // SAFETY: parsing succeeded, so `image` is initialized and valid until the decoder is destroyed.
        let (width, height, depth, has_alpha, image_count, repetition_count, orientation) = unsafe {
            let image = (*ptr).image;
            if image.is_null() {
                return Err(Error::AvifDecode("decoder returned no image".into()));
            }
            let image_count = (*ptr).imageCount;
            if image_count <= 0 {
                return Err(Error::AvifDecode("decoder returned no images".into()));
            }
            let transform_flags = (*image).transformFlags;
            let orientation = Orientation {
                rotation_ccw_degrees: if transform_flags & AVIF_TRANSFORM_IROT != 0 { u16::from((*image).irot.angle) * 90 } else { 0 },
                mirror: if transform_flags & AVIF_TRANSFORM_IMIR != 0 {
                    Some(if (*image).imir.axis == 0 { MirrorAxis::TopBottom } else { MirrorAxis::LeftRight })
                } else {
                    None
                },
            };
            (
                (*image).width,
                (*image).height,
                (*image).depth,
                (*ptr).alphaPresent == AVIF_TRUE as avifBool,
                u32::try_from(image_count).map_err(|_| Error::Image(ukiyo_image::Error::Overflow))?,
                (*ptr).repetitionCount,
                orientation,
            )
        };
        decoder.width = width;
        decoder.height = height;
        decoder.depth = depth;
        decoder.has_alpha = has_alpha;
        decoder.image_count = image_count;
        decoder.repeat = if image_count <= 1 { Repeat::Finite(NonZeroU32::MIN) } else { loop_repeat(repetition_count) };
        decoder.orientation = orientation;
        Ok(decoder)
    }

    fn read_frame(&self, buf: &mut [u8], channels: u32, row_bytes: u32) -> Result<(), Error> {
        // SAFETY: `self.ptr` is valid and the input bytes stay alive for `self`'s lifetime.
        unsafe {
            (*self.ptr).maxThreads = 0;
            let result = avifDecoderNextImage(self.ptr);
            if result != AVIF_RESULT_OK {
                return Err(Error::AvifDecode(result_message(result)));
            }
            let image = (*self.ptr).image;
            if image.is_null() {
                return Err(Error::AvifDecode("decoder returned no image".into()));
            }
            let mut rgb = avifRGBImage::default();
            avifRGBImageSetDefaults(&mut rgb, image);
            rgb.format = if channels == 4 { AVIF_RGB_FORMAT_RGBA } else { AVIF_RGB_FORMAT_RGB };
            rgb.depth = if self.depth > 8 { 16 } else { 8 };
            rgb.pixels = buf.as_mut_ptr();
            rgb.rowBytes = row_bytes;
            let result = avifImageYUVToRGB(image, &mut rgb);
            if result != AVIF_RESULT_OK {
                return Err(Error::AvifDecode(result_message(result)));
            }
            Ok(())
        }
    }

    fn read_image(&self) -> Result<Image, Error> {
        let channels = if self.has_alpha { 4 } else { 3 };
        let dtype = if self.depth > 8 { Dtype::U16 } else { Dtype::U8 };
        let layout = Layout::new(self.width, self.height, channels, dtype)?;
        let row_bytes = u32::try_from(layout.row_bytes()).map_err(|_| Error::Image(ukiyo_image::Error::Overflow))?;
        match dtype {
            Dtype::U8 => {
                // SAFETY: `read_frame` writes every byte of `buf` before returning `Ok`.
                let data = unsafe { crate::uninit_vec::<u8>(layout.required_samples(), |buf| self.read_frame(buf, channels, row_bytes)) }?;
                Ok(Image::from_vec(data, layout.width(), layout.height(), channels)?)
            }
            Dtype::U16 => {
                // SAFETY: `read_frame` writes every byte of `buf` before returning `Ok`.
                let data = unsafe { crate::uninit_vec::<u16>(layout.required_samples(), |buf| self.read_frame(buf, channels, row_bytes)) }?;
                Ok(Image::from_vec(data, layout.width(), layout.height(), channels)?)
            }
            dtype => Err(Error::UnsupportedDtype(dtype)),
        }
    }

    fn timing_ms(&self, index: u32) -> Result<u32, Error> {
        let mut timing = MaybeUninit::<avifImageTiming>::uninit();
        // SAFETY: decoder was parsed successfully and `timing` points to writable memory.
        let result = unsafe { avifDecoderNthImageTiming(self.ptr, index, timing.as_mut_ptr()) };
        if result != AVIF_RESULT_OK {
            return Err(Error::AvifDecode(result_message(result)));
        }
        // SAFETY: the call succeeded, so `timing` is initialized.
        let timing = unsafe { timing.assume_init() };
        if timing.timescale == 0 {
            return Ok(0);
        }
        let numerator = u128::from(timing.durationInTimescales) * 1000 + u128::from(timing.timescale) / 2;
        let millis = numerator / u128::from(timing.timescale);
        Ok(u32::try_from(millis).unwrap_or(u32::MAX))
    }
}

impl Drop for Decoder<'_> {
    fn drop(&mut self) {
        // SAFETY: `self.ptr` was returned by `avifDecoderCreate` and is destroyed only here.
        unsafe { avifDecoderDestroy(self.ptr) };
    }
}

pub fn probe(bytes: &[u8]) -> Result<ImageInfo, Error> {
    let decoder = Decoder::open(bytes)?;
    Ok(ImageInfo {
        format: ImageFormat::Avif,
        width: decoder.width,
        height: decoder.height,
        channels: if decoder.has_alpha { 4 } else { 3 },
        dtype: if decoder.depth > 8 { Dtype::U16 } else { Dtype::U8 },
        orientation: decoder.orientation,
    })
}

pub fn decode(bytes: &[u8]) -> Result<Image, Error> {
    let decoder = Decoder::open(bytes)?;
    decoder.read_image()
}

pub fn probe_animation(bytes: &[u8]) -> Result<AnimationInfo, Error> {
    let decoder = Decoder::open(bytes)?;
    Ok(AnimationInfo {
        format: ImageFormat::Avif,
        width: decoder.width,
        height: decoder.height,
        channels: if decoder.has_alpha { 4 } else { 3 },
        dtype: if decoder.depth > 8 { Dtype::U16 } else { Dtype::U8 },
        frame_count: decoder.image_count,
        repeat: decoder.repeat,
        orientation: decoder.orientation,
    })
}

pub fn decode_animation(bytes: &[u8]) -> Result<Animation, Error> {
    decode_animation_with_options(bytes, AnimationDecodeOptions::default())
}

pub fn decode_animation_with_options(bytes: &[u8], options: AnimationDecodeOptions) -> Result<Animation, Error> {
    let decoder = Decoder::open(bytes)?;
    if decoder.image_count == 1 {
        return crate::single_frame_with_options(decoder.read_image()?, options);
    }
    let channels = if decoder.has_alpha { 4 } else { 3 };
    let dtype = if decoder.depth > 8 { Dtype::U16 } else { Dtype::U8 };
    let frame_bytes = Layout::new(decoder.width, decoder.height, channels, dtype)?.required_bytes();
    let total_bytes = (decoder.image_count as usize).checked_mul(frame_bytes).ok_or(Error::Image(ukiyo_image::Error::Overflow))?;
    options.check_limits(decoder.image_count, total_bytes)?;
    let mut frames = Vec::new();
    frames.try_reserve_exact(decoder.image_count as usize).map_err(|_| Error::Image(ukiyo_image::Error::AllocationFailed))?;
    for index in 0..decoder.image_count {
        let delay = decoder.timing_ms(index)?;
        let image = decoder.read_image()?;
        frames.push(Frame::new(image, delay));
    }
    Animation::new(frames, decoder.repeat).map_err(Error::Image)
}

struct PixelLayout {
    rgb_format: avifRGBFormat,
    rgb_channels: u32,
    rgb_depth: u32,
    image_depth: u32,
    sample_bytes: usize,
    expand_gray: bool,
}

fn pixel_layout(channels: u32, dtype: Dtype) -> Result<PixelLayout, Error> {
    let (sample_bytes, rgb_depth, image_depth) = match dtype {
        Dtype::U8 => (1, 8, 8),
        Dtype::U16 => (2, 16, 10),
        dtype => return Err(Error::UnsupportedDtype(dtype)),
    };
    let (rgb_format, rgb_channels, expand_gray) = match channels {
        1 => (AVIF_RGB_FORMAT_RGB, 3, true),
        2 => (AVIF_RGB_FORMAT_RGBA, 4, true),
        3 => (AVIF_RGB_FORMAT_RGB, 3, false),
        4 => (AVIF_RGB_FORMAT_RGBA, 4, false),
        channels => return Err(Error::UnsupportedChannels(channels)),
    };
    Ok(PixelLayout { rgb_format, rgb_channels, rgb_depth, image_depth, sample_bytes, expand_gray })
}

fn pack_plane<T: Sample>(image: &ImageView<'_>) -> Result<Vec<T>, Error> {
    let layout = image.layout();
    let plane = image.plane::<T>()?;
    let mut packed = Vec::with_capacity(layout.required_samples());
    for row in plane.rows() {
        packed.extend_from_slice(row);
    }
    Ok(packed)
}

fn expand_gray(bytes: &[u8], sample_bytes: usize, has_alpha: bool) -> Result<Vec<u8>, Error> {
    let src_channels = if has_alpha { 2 } else { 1 };
    let dst_channels = if has_alpha { 4 } else { 3 };
    let pixels = bytes.len() / (src_channels * sample_bytes);
    let len = pixels
        .checked_mul(dst_channels)
        .and_then(|samples| samples.checked_mul(sample_bytes))
        .ok_or(Error::Image(ukiyo_image::Error::Overflow))?;
    let mut expanded = Vec::new();
    expanded.try_reserve_exact(len).map_err(|_| Error::Image(ukiyo_image::Error::AllocationFailed))?;
    for pixel in bytes.chunks_exact(src_channels * sample_bytes) {
        let luma = &pixel[..sample_bytes];
        expanded.extend_from_slice(luma);
        expanded.extend_from_slice(luma);
        expanded.extend_from_slice(luma);
        if has_alpha {
            expanded.extend_from_slice(&pixel[sample_bytes..2 * sample_bytes]);
        }
    }
    Ok(expanded)
}

pub fn encode(image: &ImageView<'_>, options: AvifOptions, out: &mut dyn Write) -> Result<(), Error> {
    if options.speed > 10 {
        return Err(Error::InvalidAvifSpeed(options.speed));
    }
    if image.plane_count() != 1 {
        return Err(Error::UnsupportedPlanes(image.plane_count()));
    }
    let layout = image.layout();
    let pixel_layout = pixel_layout(layout.channels(), layout.dtype())?;
    let width = layout.width();
    let height = layout.height();
    let packed_u8;
    let packed_u16;
    let bytes: &[u8] = match layout.dtype() {
        Dtype::U8 => match image.contiguous_bytes() {
            Some(bytes) => bytes,
            None => {
                packed_u8 = pack_plane::<u8>(image)?;
                bytemuck::cast_slice(&packed_u8)
            }
        },
        Dtype::U16 => match image.contiguous_bytes() {
            Some(bytes) => bytes,
            None => {
                packed_u16 = pack_plane::<u16>(image)?;
                bytemuck::cast_slice(&packed_u16)
            }
        },
        dtype => return Err(Error::UnsupportedDtype(dtype)),
    };
    let expanded;
    let pixels: &[u8] = if pixel_layout.expand_gray {
        expanded = expand_gray(bytes, pixel_layout.sample_bytes, pixel_layout.rgb_channels == 4)?;
        &expanded
    } else {
        bytes
    };
    let row_bytes = (width as usize)
        .checked_mul(pixel_layout.rgb_channels as usize)
        .and_then(|row| row.checked_mul(pixel_layout.sample_bytes))
        .and_then(|row| u32::try_from(row).ok())
        .ok_or(Error::Image(ukiyo_image::Error::Overflow))?;
    let encoded = encode_pixels(width, height, pixels, row_bytes, &pixel_layout, options)?;
    out.write_all(&encoded)?;
    Ok(())
}

fn encode_pixels(
    width: u32,
    height: u32,
    pixels: &[u8],
    row_bytes: u32,
    pixel_layout: &PixelLayout,
    options: AvifOptions,
) -> Result<Vec<u8>, Error> {
    // SAFETY: returns either null or a new image owned by this function.
    let image = unsafe { avifImageCreate(width, height, pixel_layout.image_depth, AVIF_PIXEL_FORMAT_YUV420) };
    if image.is_null() {
        return Err(Error::AvifEncode("failed to create image".into()));
    }
    let result = encode_into(image, pixels, row_bytes, pixel_layout, options);
    // SAFETY: `image` was created above and is not destroyed elsewhere.
    unsafe { avifImageDestroy(image) };
    result
}

fn encode_into(
    image: *mut avifImage,
    pixels: &[u8],
    row_bytes: u32,
    pixel_layout: &PixelLayout,
    options: AvifOptions,
) -> Result<Vec<u8>, Error> {
    // SAFETY: `image` is valid; `pixels` covers the full image and libavif only reads it.
    let result = unsafe {
        let mut rgb = avifRGBImage::default();
        avifRGBImageSetDefaults(&mut rgb, image);
        rgb.format = pixel_layout.rgb_format;
        rgb.depth = pixel_layout.rgb_depth;
        rgb.pixels = pixels.as_ptr().cast_mut();
        rgb.rowBytes = row_bytes;
        avifImageRGBToYUV(image, &rgb)
    };
    if result != AVIF_RESULT_OK {
        return Err(Error::AvifEncode(result_message(result)));
    }
    // SAFETY: returns either null or a new encoder owned by this function.
    let encoder = unsafe { avifEncoderCreate() };
    if encoder.is_null() {
        return Err(Error::AvifEncode("failed to create encoder".into()));
    }
    let mut output = avifRWData::default();
    // SAFETY: `encoder` and `image` are valid, and `output` starts empty.
    let result = unsafe {
        (*encoder).speed = i32::from(options.speed);
        (*encoder).quality = i32::from(options.quality.value());
        (*encoder).qualityAlpha = i32::from(options.quality.value());
        (*encoder).maxThreads = 0;
        (*encoder).autoTiling = AVIF_TRUE as avifBool;
        avifEncoderWrite(encoder, image, &mut output)
    };
    let encoded = if result == AVIF_RESULT_OK {
        if output.data.is_null() || output.size == 0 {
            Ok(Vec::new())
        } else {
            // SAFETY: `output.data` points to `output.size` initialized bytes until freed below.
            Ok(unsafe { std::slice::from_raw_parts(output.data, output.size) }.to_vec())
        }
    } else {
        Err(Error::AvifEncode(result_message(result)))
    };
    // SAFETY: `output` and `encoder` were created above and are freed only here.
    unsafe {
        avifRWDataFree(&mut output);
        avifEncoderDestroy(encoder);
    };
    encoded
}

struct ImageGuard(*mut avifImage);

impl Drop for ImageGuard {
    fn drop(&mut self) {
        // SAFETY: the pointer was created by avifImageCreate and is destroyed once here.
        unsafe { avifImageDestroy(self.0) };
    }
}

struct EncoderGuard(*mut avifEncoder);

impl Drop for EncoderGuard {
    fn drop(&mut self) {
        // SAFETY: the pointer was created by avifEncoderCreate and is destroyed once here.
        unsafe { avifEncoderDestroy(self.0) };
    }
}

struct DataGuard(avifRWData);

impl DataGuard {
    fn new() -> Self {
        Self(avifRWData::default())
    }
}

impl Drop for DataGuard {
    fn drop(&mut self) {
        // SAFETY: `self.0` is initialized by libavif and cleared once here.
        unsafe { avifRWDataFree(&mut self.0) };
    }
}

fn prepared_pixels(image: &ImageView<'_>, pixel_layout: &PixelLayout) -> Result<Vec<u8>, Error> {
    if image.plane_count() != 1 {
        return Err(Error::UnsupportedPlanes(image.plane_count()));
    }
    let layout = image.layout();
    if layout.dtype() != if pixel_layout.sample_bytes == 1 { Dtype::U8 } else { Dtype::U16 } {
        return Err(Error::UnsupportedDtype(layout.dtype()));
    }
    let raw = match layout.dtype() {
        Dtype::U8 => match image.contiguous_bytes() {
            Some(bytes) => bytes.to_vec(),
            None => pack_plane::<u8>(image)?,
        },
        Dtype::U16 => match image.contiguous_bytes() {
            Some(bytes) => bytes.to_vec(),
            None => {
                let packed = pack_plane::<u16>(image)?;
                bytemuck::cast_slice::<u16, u8>(&packed).to_vec()
            }
        },
        dtype => return Err(Error::UnsupportedDtype(dtype)),
    };
    if pixel_layout.expand_gray { expand_gray(&raw, pixel_layout.sample_bytes, pixel_layout.rgb_channels == 4) } else { Ok(raw) }
}

fn encode_animation_pixels(
    encoder: *mut avifEncoder,
    animation: &Animation,
    pixel_layout: &PixelLayout,
    width: u32,
    height: u32,
    row_bytes: u32,
) -> Result<Vec<u8>, Error> {
    let mut output = DataGuard::new();
    for frame in animation.frames() {
        let image = frame.image();
        let view = image.as_view();
        let pixels = prepared_pixels(&view, pixel_layout)?;
        // SAFETY: returns either null or a new image owned by this function.
        let image_ptr = unsafe { avifImageCreate(width, height, pixel_layout.image_depth, AVIF_PIXEL_FORMAT_YUV420) };
        if image_ptr.is_null() {
            return Err(Error::AvifEncode("failed to create image".into()));
        }
        let image = ImageGuard(image_ptr);
        // SAFETY: `image` is valid; `pixels` covers the full image and libavif only reads it.
        let result = unsafe {
            let mut rgb = avifRGBImage::default();
            avifRGBImageSetDefaults(&mut rgb, image.0);
            rgb.format = pixel_layout.rgb_format;
            rgb.depth = pixel_layout.rgb_depth;
            rgb.pixels = pixels.as_ptr().cast_mut();
            rgb.rowBytes = row_bytes;
            avifImageRGBToYUV(image.0, &rgb)
        };
        if result != AVIF_RESULT_OK {
            return Err(Error::AvifEncode(result_message(result)));
        }
        let duration = u64::from(frame.delay_ms());
        // SAFETY: encoder and image are valid; image is borrowed only for this call.
        let result = unsafe { avifEncoderAddImage(encoder, image.0, duration, AVIF_ADD_IMAGE_FLAG_NONE) };
        if result != AVIF_RESULT_OK {
            return Err(Error::AvifEncode(result_message(result)));
        }
    }
    // SAFETY: encoder was created by avifEncoderCreate and `output` points to writable memory.
    let result = unsafe { avifEncoderFinish(encoder, &mut output.0) };
    if result != AVIF_RESULT_OK {
        return Err(Error::AvifEncode(result_message(result)));
    }
    if output.0.data.is_null() || output.0.size == 0 {
        return Ok(Vec::new());
    }
    // SAFETY: `output.data` points to `output.size` initialized bytes valid until DataGuard drops.
    Ok(unsafe { std::slice::from_raw_parts(output.0.data, output.0.size) }.to_vec())
}

pub fn encode_animation(animation: &Animation, options: AvifOptions, out: &mut dyn Write) -> Result<(), Error> {
    if options.speed > 10 {
        return Err(Error::InvalidAvifSpeed(options.speed));
    }
    let first = animation.frames().first().ok_or(Error::Image(ukiyo_image::Error::ZeroFrames))?;
    let layout = first.image().layout();
    if layout.dtype() != Dtype::U8 && layout.dtype() != Dtype::U16 {
        return Err(Error::UnsupportedDtype(layout.dtype()));
    }
    let pixel_layout = pixel_layout(layout.channels(), layout.dtype())?;
    let width = layout.width();
    let height = layout.height();
    let row_bytes = (width as usize)
        .checked_mul(pixel_layout.rgb_channels as usize)
        .and_then(|row| row.checked_mul(pixel_layout.sample_bytes))
        .and_then(|row| u32::try_from(row).ok())
        .ok_or(Error::Image(ukiyo_image::Error::Overflow))?;
    let repetition_count = match animation.repeat() {
        Repeat::Infinite => AVIF_REPETITION_COUNT_INFINITE,
        Repeat::Finite(count) => i32::try_from(count.get() - 1).map_err(|_| Error::Image(ukiyo_image::Error::Overflow))?,
    };
    // SAFETY: returns either null or a new encoder owned by this function.
    let encoder_ptr = unsafe { avifEncoderCreate() };
    if encoder_ptr.is_null() {
        return Err(Error::AvifEncode("failed to create encoder".into()));
    }
    let encoder = EncoderGuard(encoder_ptr);
    // SAFETY: `encoder` is valid and mutable while no libavif call is in progress.
    unsafe {
        (*encoder.0).speed = i32::from(options.speed);
        (*encoder.0).quality = i32::from(options.quality.value());
        (*encoder.0).qualityAlpha = i32::from(options.quality.value());
        (*encoder.0).maxThreads = 0;
        (*encoder.0).autoTiling = AVIF_TRUE as avifBool;
        (*encoder.0).timescale = 1000;
        (*encoder.0).repetitionCount = repetition_count;
    }
    let encoded = encode_animation_pixels(encoder.0, animation, &pixel_layout, width, height, row_bytes)?;
    out.write_all(&encoded)?;
    Ok(())
}
