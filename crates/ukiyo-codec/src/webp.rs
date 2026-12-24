use std::borrow::Cow;
use std::ffi::CStr;
use std::io::Write;
use std::mem::MaybeUninit;
use std::num::NonZeroU32;
use std::ptr;
use std::slice;

use libwebp_sys::{
    WEBP_CSP_MODE, WebPAnimDecoder, WebPAnimDecoderDelete, WebPAnimDecoderGetInfo, WebPAnimDecoderGetNext, WebPAnimDecoderHasMoreFrames,
    WebPAnimDecoderNew, WebPAnimDecoderOptions, WebPAnimDecoderOptionsInit, WebPAnimEncoder, WebPAnimEncoderAdd, WebPAnimEncoderAssemble,
    WebPAnimEncoderDelete, WebPAnimEncoderGetError, WebPAnimEncoderNewInternal, WebPAnimEncoderOptions, WebPAnimEncoderOptionsInitInternal,
    WebPAnimInfo, WebPConfig, WebPData, WebPDataClear, WebPGetMuxABIVersion, WebPPicture, WebPPictureFree, WebPPictureImportRGB,
    WebPPictureImportRGBA,
};
use ukiyo_image::{Animation, Dtype, Frame, Image, ImageView, Repeat};

use crate::{
    AnimationBudget, AnimationDecodeOptions, AnimationInfo, Error, ImageFormat, ImageInfo, Quality, loop_count_from_repeat,
    repeat_from_loop_count,
};

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WebpImageHint {
    Default,
    Picture,
    Photo,
    Graph,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WebpFilterType {
    Simple,
    Strong,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WebpOptions {
    pub quality: Quality,
    pub lossless: bool,
    pub method: u8,
    pub image_hint: WebpImageHint,
    pub target_size: u32,
    pub target_psnr: f32,
    pub segments: u8,
    pub sns_strength: u8,
    pub filter_strength: u8,
    pub filter_sharpness: u8,
    pub filter_type: WebpFilterType,
    pub autofilter: bool,
    pub alpha_compression: bool,
    pub alpha_filtering: u8,
    pub alpha_quality: u8,
    pub pass: u8,
    pub show_compressed: bool,
    pub preprocessing: u8,
    pub partitions: u8,
    pub partition_limit: u8,
    pub emulate_jpeg_size: bool,
    pub thread_level: bool,
    pub low_memory: bool,
    pub near_lossless: u8,
    pub exact: bool,
    pub use_delta_palette: bool,
    pub use_sharp_yuv: bool,
    pub qmin: u8,
    pub qmax: u8,
}

impl Default for WebpOptions {
    fn default() -> Self {
        Self {
            quality: Quality::default(),
            lossless: false,
            method: 4,
            image_hint: WebpImageHint::Default,
            target_size: 0,
            target_psnr: 0.0,
            segments: 4,
            sns_strength: 50,
            filter_strength: 60,
            filter_sharpness: 0,
            filter_type: WebpFilterType::Strong,
            autofilter: false,
            alpha_compression: true,
            alpha_filtering: 1,
            alpha_quality: 100,
            pass: 1,
            show_compressed: false,
            preprocessing: 0,
            partitions: 0,
            partition_limit: 0,
            emulate_jpeg_size: false,
            thread_level: false,
            low_memory: false,
            near_lossless: 100,
            exact: false,
            use_delta_palette: false,
            use_sharp_yuv: false,
            qmin: 0,
            qmax: 100,
        }
    }
}

fn image_hint(value: WebpImageHint) -> libwebp_sys::WebPImageHint {
    match value {
        WebpImageHint::Default => libwebp_sys::WebPImageHint::WEBP_HINT_DEFAULT,
        WebpImageHint::Picture => libwebp_sys::WebPImageHint::WEBP_HINT_PICTURE,
        WebpImageHint::Photo => libwebp_sys::WebPImageHint::WEBP_HINT_PHOTO,
        WebpImageHint::Graph => libwebp_sys::WebPImageHint::WEBP_HINT_GRAPH,
    }
}

fn config(options: WebpOptions) -> Result<WebPConfig, Error> {
    let mut config = WebPConfig::new().map_err(|()| Error::WebpConfig)?;
    config.quality = f32::from(options.quality.value());
    config.lossless = i32::from(options.lossless);
    config.method = i32::from(options.method);
    config.image_hint = image_hint(options.image_hint);
    config.target_size = i32::try_from(options.target_size).map_err(|_| Error::Image(ukiyo_image::Error::Overflow))?;
    config.target_PSNR = options.target_psnr;
    config.segments = i32::from(options.segments);
    config.sns_strength = i32::from(options.sns_strength);
    config.filter_strength = i32::from(options.filter_strength);
    config.filter_sharpness = i32::from(options.filter_sharpness);
    config.filter_type = match options.filter_type {
        WebpFilterType::Simple => 0,
        WebpFilterType::Strong => 1,
    };
    config.autofilter = i32::from(options.autofilter);
    config.alpha_compression = i32::from(options.alpha_compression);
    config.alpha_filtering = i32::from(options.alpha_filtering);
    config.alpha_quality = i32::from(options.alpha_quality);
    config.pass = i32::from(options.pass);
    config.show_compressed = i32::from(options.show_compressed);
    config.preprocessing = i32::from(options.preprocessing);
    config.partitions = i32::from(options.partitions);
    config.partition_limit = i32::from(options.partition_limit);
    config.emulate_jpeg_size = i32::from(options.emulate_jpeg_size);
    config.thread_level = i32::from(options.thread_level);
    config.low_memory = i32::from(options.low_memory);
    config.near_lossless = i32::from(options.near_lossless);
    config.exact = i32::from(options.exact);
    config.use_delta_palette = i32::from(options.use_delta_palette);
    config.use_sharp_yuv = i32::from(options.use_sharp_yuv);
    config.qmin = i32::from(options.qmin);
    config.qmax = i32::from(options.qmax);
    Ok(config)
}

pub fn probe(bytes: &[u8]) -> Result<ImageInfo, Error> {
    let features = webp::BitstreamFeatures::new(bytes).ok_or(Error::WebpDecode)?;
    let channels = if features.has_alpha() { 4 } else { 3 };
    Ok(ImageInfo {
        format: ImageFormat::Webp,
        width: features.width(),
        height: features.height(),
        channels,
        dtype: Dtype::U8,
        orientation: crate::Orientation::default(),
    })
}

pub fn decode(bytes: &[u8]) -> Result<Image, Error> {
    let decoded = webp::Decoder::new(bytes).decode().ok_or(Error::WebpDecode)?;
    let width = decoded.width();
    let height = decoded.height();
    let channels = if decoded.layout().is_alpha() { 4 } else { 3 };
    Ok(Image::from_vec(decoded.to_vec(), width, height, channels)?)
}

fn pack_plane(image: &ImageView<'_>) -> Result<Vec<u8>, Error> {
    let layout = image.layout();
    let len = (layout.height() as usize).checked_mul(layout.row_bytes()).ok_or(Error::Image(ukiyo_image::Error::Overflow))?;
    let mut data = Vec::new();
    data.try_reserve_exact(len).map_err(|_| Error::Image(ukiyo_image::Error::AllocationFailed))?;
    for row in image.plane_rows(0)? {
        data.extend_from_slice(row);
    }
    Ok(data)
}

fn expand_gray(image: &ImageView<'_>, has_alpha: bool) -> Result<Vec<u8>, Error> {
    let layout = image.layout();
    let src_channels = if has_alpha { 2 } else { 1 };
    let dst_channels = if has_alpha { 4 } else { 3 };
    let pixels = (layout.width() as usize).checked_mul(layout.height() as usize).ok_or(Error::Image(ukiyo_image::Error::Overflow))?;
    let len = pixels.checked_mul(dst_channels).ok_or(Error::Image(ukiyo_image::Error::Overflow))?;
    let mut data = Vec::new();
    data.try_reserve_exact(len).map_err(|_| Error::Image(ukiyo_image::Error::AllocationFailed))?;
    for row in image.plane_rows(0)? {
        for pixel in row.chunks_exact(src_channels) {
            data.extend_from_slice(&[pixel[0], pixel[0], pixel[0]]);
            if has_alpha {
                data.push(pixel[1]);
            }
        }
    }
    Ok(data)
}

pub fn encode(image: &ImageView<'_>, options: WebpOptions, out: &mut dyn Write) -> Result<(), Error> {
    if image.plane_count() != 1 {
        return Err(Error::UnsupportedPlanes(image.plane_count()));
    }
    let layout = image.layout();
    if layout.dtype() != Dtype::U8 {
        return Err(Error::UnsupportedDtype(layout.dtype()));
    }
    let channels = layout.channels();
    let pixels: Cow<'_, [u8]> = match channels {
        1 => Cow::Owned(expand_gray(image, false)?),
        2 => Cow::Owned(expand_gray(image, true)?),
        3 | 4 => match image.contiguous_bytes() {
            Some(bytes) => Cow::Borrowed(bytes),
            None => Cow::Owned(pack_plane(image)?),
        },
        channels => return Err(Error::UnsupportedChannels(channels)),
    };
    let config = config(options)?;
    let width = layout.width();
    let height = layout.height();
    let encoder = if matches!(channels, 2 | 4) {
        webp::Encoder::from_rgba(pixels.as_ref(), width, height)
    } else {
        webp::Encoder::from_rgb(pixels.as_ref(), width, height)
    };
    let data = encoder.encode_advanced(&config).map_err(Error::WebpEncode)?;
    out.write_all(&data)?;
    Ok(())
}

fn frame_pixels(image: &ImageView<'_>) -> Result<(Vec<u8>, u32), Error> {
    if image.plane_count() != 1 {
        return Err(Error::UnsupportedPlanes(image.plane_count()));
    }
    let layout = image.layout();
    if layout.dtype() != Dtype::U8 {
        return Err(Error::UnsupportedDtype(layout.dtype()));
    }
    match layout.channels() {
        1 => Ok((expand_gray(image, false)?, 3)),
        2 => Ok((expand_gray(image, true)?, 4)),
        3 | 4 => {
            let channels = layout.channels();
            match image.contiguous_bytes() {
                Some(bytes) => Ok((bytes.to_vec(), channels)),
                None => Ok((pack_plane(image)?, channels)),
            }
        }
        channels => Err(Error::UnsupportedChannels(channels)),
    }
}

fn rgb_from_rgba(data: &[u8]) -> Result<Vec<u8>, Error> {
    let pixels = data.len() / 4;
    let len = pixels.checked_mul(3).ok_or(Error::Image(ukiyo_image::Error::Overflow))?;
    let mut rgb = Vec::new();
    rgb.try_reserve_exact(len).map_err(|_| Error::Image(ukiyo_image::Error::AllocationFailed))?;
    for pixel in data.as_chunks::<4>().0 {
        rgb.extend_from_slice(&pixel[..3]);
    }
    Ok(rgb)
}

fn repeat_to_loop_count(repeat: Repeat) -> Result<i32, Error> {
    i32::try_from(loop_count_from_repeat(repeat)).map_err(|_| Error::Image(ukiyo_image::Error::Overflow))
}

struct AnimationDecoder(*mut WebPAnimDecoder);

impl Drop for AnimationDecoder {
    fn drop(&mut self) {
        // SAFETY: the pointer comes from WebPAnimDecoderNew and is deleted exactly once.
        unsafe { WebPAnimDecoderDelete(self.0) };
    }
}

fn open_animation_decoder(bytes: &[u8]) -> Result<(AnimationDecoder, WebPAnimInfo), Error> {
    let mut options = MaybeUninit::<WebPAnimDecoderOptions>::uninit();
    // SAFETY: `options` points to writable memory and is initialized before use.
    let ok = unsafe { WebPAnimDecoderOptionsInit(options.as_mut_ptr()) };
    if ok == 0 {
        return Err(Error::WebpAnimationDecode("failed to initialize animation decoder options".to_string()));
    }
    // SAFETY: initialization succeeded above.
    let mut options = unsafe { options.assume_init() };
    options.color_mode = WEBP_CSP_MODE::MODE_RGBA;
    options.use_threads = 0;
    let data = WebPData { bytes: bytes.as_ptr(), size: bytes.len() };
    // SAFETY: `data` and `options` are valid for the call and `bytes` outlives the decoder.
    let ptr = unsafe { WebPAnimDecoderNew(&data, &options) };
    if ptr.is_null() {
        return Err(Error::WebpAnimationDecode("failed to create animation decoder".to_string()));
    }
    let decoder = AnimationDecoder(ptr);
    let mut info = WebPAnimInfo::default();
    // SAFETY: `decoder` is valid and `info` points to writable memory.
    let ok = unsafe { WebPAnimDecoderGetInfo(decoder.0, &mut info) };
    if ok == 0 {
        return Err(Error::WebpAnimationDecode("failed to read animation info".to_string()));
    }
    Ok((decoder, info))
}

pub fn probe_animation(bytes: &[u8]) -> Result<AnimationInfo, Error> {
    let features = webp::BitstreamFeatures::new(bytes).ok_or(Error::WebpDecode)?;
    let channels = if features.has_alpha() { 4 } else { 3 };
    if !features.has_animation() {
        return Ok(AnimationInfo {
            format: ImageFormat::Webp,
            width: features.width(),
            height: features.height(),
            channels,
            dtype: Dtype::U8,
            frame_count: 1,
            repeat: Repeat::Finite(NonZeroU32::MIN),
            orientation: crate::Orientation::default(),
        });
    }
    let (_, info) = open_animation_decoder(bytes)?;
    if info.frame_count == 0 {
        return Err(Error::WebpAnimationDecode("animation contains no frames".to_string()));
    }
    Ok(AnimationInfo {
        format: ImageFormat::Webp,
        width: features.width(),
        height: features.height(),
        channels,
        dtype: Dtype::U8,
        frame_count: info.frame_count,
        repeat: repeat_from_loop_count(info.loop_count),
        orientation: crate::Orientation::default(),
    })
}

pub fn decode_animation(bytes: &[u8]) -> Result<Animation, Error> {
    decode_animation_with_options(bytes, AnimationDecodeOptions::default())
}

pub fn decode_animation_with_options(bytes: &[u8], options: AnimationDecodeOptions) -> Result<Animation, Error> {
    let features = webp::BitstreamFeatures::new(bytes).ok_or(Error::WebpDecode)?;
    if !features.has_animation() {
        return crate::single_frame_with_options(decode(bytes)?, options);
    }
    let width = features.width();
    let height = features.height();
    let has_alpha = features.has_alpha();
    let channels = if has_alpha { 4 } else { 3 };
    let pixels = (width as usize).checked_mul(height as usize).ok_or(Error::Image(ukiyo_image::Error::Overflow))?;
    let frame_bytes = pixels.checked_mul(channels as usize).ok_or(Error::Image(ukiyo_image::Error::Overflow))?;
    let decoded_frame_bytes = pixels.checked_mul(4).ok_or(Error::Image(ukiyo_image::Error::Overflow))?;
    let (decoder, info) = open_animation_decoder(bytes)?;
    let total_bytes = (info.frame_count as usize).checked_mul(frame_bytes).ok_or(Error::Image(ukiyo_image::Error::Overflow))?;
    options.check_limits(info.frame_count, total_bytes)?;
    let mut budget = AnimationBudget::new(options);
    let mut frames = Vec::new();
    frames.try_reserve_exact(info.frame_count as usize).map_err(|_| Error::Image(ukiyo_image::Error::AllocationFailed))?;
    let mut previous_timestamp = 0i32;
    // SAFETY: `decoder` is valid and is only read through the libwebp animation decoder API.
    while unsafe { WebPAnimDecoderHasMoreFrames(decoder.0) } > 0 {
        budget.reserve(frame_bytes)?;
        let mut frame_ptr = ptr::null_mut();
        let mut timestamp = 0i32;
        // SAFETY: `decoder` is valid and both output pointers point to writable memory.
        let ok = unsafe { WebPAnimDecoderGetNext(decoder.0, &mut frame_ptr, &mut timestamp) };
        if ok == 0 || frame_ptr.is_null() {
            return Err(Error::WebpAnimationDecode("failed to decode animation frame".to_string()));
        }
        let delta = timestamp
            .checked_sub(previous_timestamp)
            .ok_or_else(|| Error::WebpAnimationDecode("frame timestamps are not monotonic".to_string()))?;
        if delta < 0 {
            return Err(Error::WebpAnimationDecode("frame timestamps are not monotonic".to_string()));
        }
        let delay = u32::try_from(delta).map_err(|_| Error::Image(ukiyo_image::Error::Overflow))?;
        previous_timestamp = timestamp;
        // SAFETY: libwebp guarantees `frame_ptr` points to `decoded_frame_bytes` initialized bytes until the next call.
        let rgba = unsafe { slice::from_raw_parts(frame_ptr, decoded_frame_bytes) };
        let data = if has_alpha { rgba.to_vec() } else { rgb_from_rgba(rgba)? };
        let image = Image::from_vec(data, width, height, channels)?;
        frames.push(Frame::new(image, delay));
    }
    Animation::new(frames, repeat_from_loop_count(info.loop_count)).map_err(Error::Image)
}

struct Picture(WebPPicture);

impl Picture {
    fn new(pixels: &[u8], channels: u32, width: u32, height: u32) -> Result<Self, Error> {
        let expected = (width as usize)
            .checked_mul(height as usize)
            .and_then(|pixels| pixels.checked_mul(channels as usize))
            .ok_or(Error::Image(ukiyo_image::Error::Overflow))?;
        if pixels.len() != expected {
            return Err(Error::Image(ukiyo_image::Error::Overflow));
        }
        let width_i32 = i32::try_from(width).map_err(|_| Error::Image(ukiyo_image::Error::Overflow))?;
        let height_i32 = i32::try_from(height).map_err(|_| Error::Image(ukiyo_image::Error::Overflow))?;
        let stride = width_i32
            .checked_mul(i32::try_from(channels).map_err(|_| Error::Image(ukiyo_image::Error::Overflow))?)
            .ok_or(Error::Image(ukiyo_image::Error::Overflow))?;
        let mut picture =
            WebPPicture::new().map_err(|()| Error::WebpEncode(libwebp_sys::WebPEncodingError::VP8_ENC_ERROR_INVALID_CONFIGURATION))?;
        picture.use_argb = 1;
        picture.width = width_i32;
        picture.height = height_i32;
        // SAFETY: `picture` is initialized by WebPPictureInit, `pixels` holds width * height * channels bytes and stride matches.
        let ok = unsafe {
            match channels {
                4 => WebPPictureImportRGBA(&mut picture, pixels.as_ptr(), stride),
                _ => WebPPictureImportRGB(&mut picture, pixels.as_ptr(), stride),
            }
        };
        if ok == 0 {
            let error = picture.error_code;
            // SAFETY: `picture` was initialized; freeing releases any buffers WebPPictureImport allocated.
            unsafe { WebPPictureFree(&mut picture) };
            return Err(Error::WebpEncode(error));
        }
        Ok(Self(picture))
    }
}

impl Drop for Picture {
    fn drop(&mut self) {
        // SAFETY: `self.0` was initialized and is freed exactly once here.
        unsafe { WebPPictureFree(&mut self.0) };
    }
}

struct AnimEncoder(*mut WebPAnimEncoder);

impl Drop for AnimEncoder {
    fn drop(&mut self) {
        // SAFETY: the pointer comes from WebPAnimEncoderNewInternal and is deleted exactly once.
        unsafe { WebPAnimEncoderDelete(self.0) };
    }
}

fn anim_encoder_error(encoder: *mut WebPAnimEncoder) -> String {
    // SAFETY: `encoder` is a live WebPAnimEncoder; the returned string is copied before the next call.
    let error = unsafe { WebPAnimEncoderGetError(encoder) };
    if error.is_null() {
        return "unknown WebP animation encoder error".to_string();
    }
    // SAFETY: libwebp returns a valid NUL-terminated string owned by the encoder.
    unsafe { CStr::from_ptr(error) }.to_string_lossy().into_owned()
}

pub fn encode_animation(animation: &Animation, options: WebpOptions, out: &mut dyn Write) -> Result<(), Error> {
    let config = config(options)?;
    let first = animation.frames().first().ok_or(Error::Image(ukiyo_image::Error::ZeroFrames))?;
    let layout = first.image().layout();
    let width = i32::try_from(layout.width()).map_err(|_| Error::Image(ukiyo_image::Error::Overflow))?;
    let height = i32::try_from(layout.height()).map_err(|_| Error::Image(ukiyo_image::Error::Overflow))?;
    let loop_count = repeat_to_loop_count(animation.repeat())?;
    let version = WebPGetMuxABIVersion();
    let mut encoder_options = MaybeUninit::<WebPAnimEncoderOptions>::uninit();
    // SAFETY: `encoder_options` points to writable memory for WebPAnimEncoderOptions.
    let ok = unsafe { WebPAnimEncoderOptionsInitInternal(encoder_options.as_mut_ptr(), version) };
    if ok == 0 {
        return Err(Error::WebpAnimationEncode("failed to initialize WebP animation encoder options".to_string()));
    }
    // SAFETY: initialization succeeded above.
    let mut encoder_options = unsafe { encoder_options.assume_init() };
    encoder_options.anim_params.loop_count = loop_count;
    // SAFETY: options are initialized and remain valid for the duration of the call.
    let encoder = unsafe { WebPAnimEncoderNewInternal(width, height, &encoder_options, version) };
    if encoder.is_null() {
        return Err(Error::WebpAnimationEncode("failed to create WebP animation encoder".to_string()));
    }
    let encoder = AnimEncoder(encoder);
    let mut timestamp = 0i32;
    for frame in animation.frames() {
        let image = frame.image();
        let view = image.as_view();
        let (pixels, channels) = frame_pixels(&view)?;
        let mut picture = Picture::new(&pixels, channels, layout.width(), layout.height())?;
        // SAFETY: encoder and picture are valid; picture is only borrowed for this call.
        let ok = unsafe { WebPAnimEncoderAdd(encoder.0, &mut picture.0, timestamp, &config) };
        if ok == 0 {
            return Err(Error::WebpAnimationEncode(anim_encoder_error(encoder.0)));
        }
        let delay = i32::try_from(frame.delay_ms()).map_err(|_| Error::Image(ukiyo_image::Error::Overflow))?;
        timestamp = timestamp.checked_add(delay).ok_or(Error::Image(ukiyo_image::Error::Overflow))?;
    }
    // SAFETY: a null picture marks the end of the animation at the final timestamp.
    let ok = unsafe { WebPAnimEncoderAdd(encoder.0, ptr::null_mut(), timestamp, ptr::null()) };
    if ok == 0 {
        return Err(Error::WebpAnimationEncode(anim_encoder_error(encoder.0)));
    }
    let mut data = MaybeUninit::<WebPData>::uninit();
    // SAFETY: encoder is valid and `data` points to writable memory for WebPData.
    let ok = unsafe { WebPAnimEncoderAssemble(encoder.0, data.as_mut_ptr()) };
    if ok == 0 {
        return Err(Error::WebpAnimationEncode(anim_encoder_error(encoder.0)));
    }
    // SAFETY: assembly succeeded so the WebPData was initialized.
    let mut data = unsafe { data.assume_init() };
    // SAFETY: on success WebPAnimEncoderAssemble sets bytes/size to a valid buffer; handle empty defensively.
    let encoded = if data.size == 0 {
        Vec::new()
    } else if data.bytes.is_null() {
        return Err(Error::WebpAnimationEncode("WebP animation encoder produced a null buffer".to_string()));
    } else {
        // SAFETY: `bytes` is valid for `size` bytes and is copied before WebPDataClear.
        unsafe { slice::from_raw_parts(data.bytes, data.size) }.to_vec()
    };
    // SAFETY: `data` was produced by WebPAnimEncoderAssemble and is cleared exactly once.
    unsafe { WebPDataClear(&mut data) };
    out.write_all(&encoded)?;
    Ok(())
}
