use std::ffi::{CStr, c_char, c_void};
use std::io::Write;
use std::ptr::{null, null_mut};
use std::slice;

use libloading::Library;
use ukiyo_image::{Dtype, Image, ImageView};

use crate::{Error, ImageFormat, ImageInfo, Quality};

const HEIF_COMPRESSION_HEVC: i32 = 1;
const HEIF_COLORSPACE_RGB: i32 = 1;
const HEIF_CHROMA_RGB: i32 = 10;
const HEIF_CHROMA_RGBA: i32 = 11;
const HEIF_CHROMA_RRGGBB_LE: i32 = 14;
const HEIF_CHROMA_RRGGBBAA_LE: i32 = 15;
const HEIF_CHANNEL_INTERLEAVED: i32 = 10;
const HEIF_WRITER_API_VERSION: i32 = 1;
const HEIF_ERROR_MEMORY_ALLOCATION: i32 = 6;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct HeifOptions {
    pub quality: Quality,
    pub lossless: bool,
}

pub type HeicOptions = HeifOptions;

#[repr(C)]
struct HeifContext {
    _private: [u8; 0],
}

#[repr(C)]
struct HeifImageHandle {
    _private: [u8; 0],
}

#[repr(C)]
struct HeifImage {
    _private: [u8; 0],
}

#[repr(C)]
struct HeifEncoder {
    _private: [u8; 0],
}

#[repr(C)]
struct HeifEncodingOptions {
    _private: [u8; 0],
}

#[repr(C)]
#[derive(Clone, Copy)]
struct HeifError {
    code: i32,
    subcode: i32,
    message: *const c_char,
}

type HeifWriteCallback = unsafe extern "C" fn(*mut HeifContext, *const c_void, usize, *mut c_void) -> HeifError;

#[repr(C)]
struct HeifWriter {
    writer_api_version: i32,
    write: HeifWriteCallback,
}

struct HeifLibrary {
    _library: Library,
    heif_context_alloc: unsafe extern "C" fn() -> *mut HeifContext,
    heif_context_free: unsafe extern "C" fn(*mut HeifContext),
    heif_context_read_from_memory_without_copy: unsafe extern "C" fn(*mut HeifContext, *const c_void, usize, *const c_void) -> HeifError,
    heif_context_get_primary_image_handle: unsafe extern "C" fn(*mut HeifContext, *mut *mut HeifImageHandle) -> HeifError,
    heif_image_handle_release: unsafe extern "C" fn(*const HeifImageHandle),
    heif_image_handle_has_alpha_channel: unsafe extern "C" fn(*const HeifImageHandle) -> i32,
    heif_image_handle_get_luma_bits_per_pixel: unsafe extern "C" fn(*const HeifImageHandle) -> i32,
    heif_decode_image: unsafe extern "C" fn(*const HeifImageHandle, *mut *mut HeifImage, i32, i32, *const c_void) -> HeifError,
    heif_image_release: unsafe extern "C" fn(*const HeifImage),
    heif_image_get_width: unsafe extern "C" fn(*const HeifImage, i32) -> i32,
    heif_image_get_height: unsafe extern "C" fn(*const HeifImage, i32) -> i32,
    heif_image_get_plane_readonly2: unsafe extern "C" fn(*const HeifImage, i32, *mut usize) -> *const u8,
    heif_context_get_encoder_for_format: unsafe extern "C" fn(*mut HeifContext, i32, *mut *mut HeifEncoder) -> HeifError,
    heif_encoder_release: unsafe extern "C" fn(*mut HeifEncoder),
    heif_encoder_set_lossy_quality: unsafe extern "C" fn(*mut HeifEncoder, i32) -> HeifError,
    heif_encoder_set_lossless: unsafe extern "C" fn(*mut HeifEncoder, i32) -> HeifError,
    heif_image_create: unsafe extern "C" fn(i32, i32, i32, i32, *mut *mut HeifImage) -> HeifError,
    heif_image_add_plane: unsafe extern "C" fn(*mut HeifImage, i32, i32, i32, i32) -> HeifError,
    heif_image_get_plane2: unsafe extern "C" fn(*mut HeifImage, i32, *mut usize) -> *mut u8,
    heif_encoding_options_alloc: unsafe extern "C" fn() -> *mut HeifEncodingOptions,
    heif_encoding_options_free: unsafe extern "C" fn(*mut HeifEncodingOptions),
    heif_context_encode_image: unsafe extern "C" fn(
        *mut HeifContext,
        *const HeifImage,
        *mut HeifEncoder,
        *const HeifEncodingOptions,
        *mut *mut HeifImageHandle,
    ) -> HeifError,
    heif_context_write: unsafe extern "C" fn(*mut HeifContext, *mut HeifWriter, *mut c_void) -> HeifError,
    heif_context_set_major_brand: unsafe extern "C" fn(*mut HeifContext, u32),
}

const LIBRARY_NAMES: &[&str] = &["libheif.so", "libheif.so.1", "libheif.dylib", "libheif.1.dylib", "heif.dll", "libheif.dll"];

fn symbol<T: Copy>(library: &Library, name: &str) -> Result<T, String> {
    // SAFETY: every call passes the declared libheif C signature for `name`.
    unsafe { crate::library_symbol(library, name) }.map_err(|message| format!("{name}: {message}"))
}

impl HeifLibrary {
    fn load() -> Result<Self, String> {
        let library = crate::load_library(LIBRARY_NAMES)?;
        Ok(Self {
            heif_context_alloc: symbol(&library, "heif_context_alloc")?,
            heif_context_free: symbol(&library, "heif_context_free")?,
            heif_context_read_from_memory_without_copy: symbol(&library, "heif_context_read_from_memory_without_copy")?,
            heif_context_get_primary_image_handle: symbol(&library, "heif_context_get_primary_image_handle")?,
            heif_image_handle_release: symbol(&library, "heif_image_handle_release")?,
            heif_image_handle_has_alpha_channel: symbol(&library, "heif_image_handle_has_alpha_channel")?,
            heif_image_handle_get_luma_bits_per_pixel: symbol(&library, "heif_image_handle_get_luma_bits_per_pixel")?,
            heif_decode_image: symbol(&library, "heif_decode_image")?,
            heif_image_release: symbol(&library, "heif_image_release")?,
            heif_image_get_width: symbol(&library, "heif_image_get_width")?,
            heif_image_get_height: symbol(&library, "heif_image_get_height")?,
            heif_image_get_plane_readonly2: symbol(&library, "heif_image_get_plane_readonly2")?,
            heif_context_get_encoder_for_format: symbol(&library, "heif_context_get_encoder_for_format")?,
            heif_encoder_release: symbol(&library, "heif_encoder_release")?,
            heif_encoder_set_lossy_quality: symbol(&library, "heif_encoder_set_lossy_quality")?,
            heif_encoder_set_lossless: symbol(&library, "heif_encoder_set_lossless")?,
            heif_image_create: symbol(&library, "heif_image_create")?,
            heif_image_add_plane: symbol(&library, "heif_image_add_plane")?,
            heif_image_get_plane2: symbol(&library, "heif_image_get_plane2")?,
            heif_encoding_options_alloc: symbol(&library, "heif_encoding_options_alloc")?,
            heif_encoding_options_free: symbol(&library, "heif_encoding_options_free")?,
            heif_context_encode_image: symbol(&library, "heif_context_encode_image")?,
            heif_context_write: symbol(&library, "heif_context_write")?,
            heif_context_set_major_brand: symbol(&library, "heif_context_set_major_brand")?,
            _library: library,
        })
    }
}

struct Context {
    ptr: *mut HeifContext,
    free: unsafe extern "C" fn(*mut HeifContext),
}

impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: `ptr` was returned by heif_context_alloc and is freed exactly once here.
        unsafe { (self.free)(self.ptr) };
    }
}

struct Handle {
    ptr: *mut HeifImageHandle,
    release: unsafe extern "C" fn(*const HeifImageHandle),
}

impl Drop for Handle {
    fn drop(&mut self) {
        // SAFETY: `ptr` was returned by libheif and is released exactly once here.
        unsafe { (self.release)(self.ptr) };
    }
}

struct DecodedImage {
    ptr: *mut HeifImage,
    release: unsafe extern "C" fn(*const HeifImage),
}

impl Drop for DecodedImage {
    fn drop(&mut self) {
        // SAFETY: `ptr` was returned by libheif and is released exactly once here.
        unsafe { (self.release)(self.ptr) };
    }
}

struct Encoder {
    ptr: *mut HeifEncoder,
    release: unsafe extern "C" fn(*mut HeifEncoder),
}

impl Drop for Encoder {
    fn drop(&mut self) {
        // SAFETY: `ptr` was returned by libheif and is released exactly once here.
        unsafe { (self.release)(self.ptr) };
    }
}

struct EncodingOptions {
    ptr: *mut HeifEncodingOptions,
    free: unsafe extern "C" fn(*mut HeifEncodingOptions),
}

impl Drop for EncodingOptions {
    fn drop(&mut self) {
        // SAFETY: `ptr` was returned by heif_encoding_options_alloc and is freed exactly once here.
        unsafe { (self.free)(self.ptr) };
    }
}

fn error_message(error: HeifError) -> String {
    if error.message.is_null() {
        return format!("error {} (subcode {})", error.code, error.subcode);
    }
    // SAFETY: `message` is non-null and NUL-terminated according to the libheif API.
    unsafe { CStr::from_ptr(error.message) }.to_string_lossy().into_owned()
}

fn check_decode(error: HeifError, action: &str) -> Result<(), Error> {
    if error.code == 0 { Ok(()) } else { Err(Error::HeifDecode(format!("{action}: {}", error_message(error)))) }
}

fn check_encode(error: HeifError, action: &str) -> Result<(), Error> {
    if error.code == 0 { Ok(()) } else { Err(Error::HeifEncode(format!("{action}: {}", error_message(error)))) }
}

pub fn decode(bytes: &[u8]) -> Result<Image, Error> {
    let library = HeifLibrary::load().map_err(|message| Error::HeifDecode(format!("failed to load libheif: {message}")))?;
    // SAFETY: returns either null or a new context owned by the guard.
    let context_ptr = unsafe { (library.heif_context_alloc)() };
    if context_ptr.is_null() {
        return Err(Error::HeifDecode("failed to allocate HEIF context".to_string()));
    }
    let context = Context { ptr: context_ptr, free: library.heif_context_free };
    // SAFETY: `context.ptr` is valid and `bytes` stays alive for the duration of the call.
    check_decode(
        unsafe { (library.heif_context_read_from_memory_without_copy)(context.ptr, bytes.as_ptr().cast(), bytes.len(), null()) },
        "read",
    )?;
    let mut handle_ptr = null_mut();
    // SAFETY: `context.ptr` is valid and `handle_ptr` points to writable memory.
    check_decode(unsafe { (library.heif_context_get_primary_image_handle)(context.ptr, &mut handle_ptr) }, "primary image")?;
    if handle_ptr.is_null() {
        return Err(Error::HeifDecode("no primary image".to_string()));
    }
    let handle = Handle { ptr: handle_ptr, release: library.heif_image_handle_release };
    // SAFETY: `handle.ptr` is valid.
    let has_alpha = unsafe { (library.heif_image_handle_has_alpha_channel)(handle.ptr) != 0 };
    // SAFETY: `handle.ptr` is valid.
    let luma_bits = unsafe { (library.heif_image_handle_get_luma_bits_per_pixel)(handle.ptr) };
    let high_depth = luma_bits > 8;
    let chroma = match (high_depth, has_alpha) {
        (false, false) => HEIF_CHROMA_RGB,
        (false, true) => HEIF_CHROMA_RGBA,
        (true, false) => HEIF_CHROMA_RRGGBB_LE,
        (true, true) => HEIF_CHROMA_RRGGBBAA_LE,
    };
    let mut image_ptr = null_mut();
    // SAFETY: `handle.ptr` is valid and `image_ptr` points to writable memory.
    check_decode(unsafe { (library.heif_decode_image)(handle.ptr, &mut image_ptr, HEIF_COLORSPACE_RGB, chroma, null()) }, "decode image")?;
    if image_ptr.is_null() {
        return Err(Error::HeifDecode("decoder returned no image".to_string()));
    }
    let image = DecodedImage { ptr: image_ptr, release: library.heif_image_release };
    // SAFETY: `image.ptr` is valid.
    let width = unsafe { (library.heif_image_get_width)(image.ptr, HEIF_CHANNEL_INTERLEAVED) };
    // SAFETY: `image.ptr` is valid.
    let height = unsafe { (library.heif_image_get_height)(image.ptr, HEIF_CHANNEL_INTERLEAVED) };
    if width <= 0 || height <= 0 {
        return Err(Error::HeifDecode("decoded image has invalid dimensions".to_string()));
    }
    let width = u32::try_from(width).map_err(|_| Error::Image(ukiyo_image::Error::Overflow))?;
    let height = u32::try_from(height).map_err(|_| Error::Image(ukiyo_image::Error::Overflow))?;
    let channels = if has_alpha { 4u32 } else { 3u32 };
    let sample_bytes = if high_depth { 2usize } else { 1usize };
    let mut stride = 0usize;
    // SAFETY: `image.ptr` is valid and `stride` points to writable memory.
    let plane = unsafe { (library.heif_image_get_plane_readonly2)(image.ptr, HEIF_CHANNEL_INTERLEAVED, &mut stride) };
    if plane.is_null() {
        return Err(Error::HeifDecode("decoder returned no pixel plane".to_string()));
    }
    let row_bytes = (width as usize)
        .checked_mul(channels as usize)
        .and_then(|bytes| bytes.checked_mul(sample_bytes))
        .ok_or(Error::Image(ukiyo_image::Error::Overflow))?;
    if stride < row_bytes {
        return Err(Error::HeifDecode("decoded plane stride is smaller than a row".to_string()));
    }
    let height_usize = height as usize;
    if high_depth {
        let samples = row_bytes / 2 * height_usize;
        let mut data = Vec::<u16>::new();
        data.try_reserve_exact(samples).map_err(|_| Error::Image(ukiyo_image::Error::AllocationFailed))?;
        for row in 0..height_usize {
            let start = row.checked_mul(stride).ok_or(Error::Image(ukiyo_image::Error::Overflow))?;
            // SAFETY: libheif guarantees the plane has height * stride bytes starting at `plane`.
            let row_bytes_slice = unsafe { slice::from_raw_parts(plane.add(start), row_bytes) };
            for pair in row_bytes_slice.as_chunks::<2>().0 {
                data.push(u16::from_le_bytes(*pair));
            }
        }
        Image::from_vec(data, width, height, channels).map_err(Error::Image)
    } else {
        let len = row_bytes.checked_mul(height_usize).ok_or(Error::Image(ukiyo_image::Error::Overflow))?;
        let mut data = Vec::<u8>::new();
        data.try_reserve_exact(len).map_err(|_| Error::Image(ukiyo_image::Error::AllocationFailed))?;
        for row in 0..height_usize {
            let start = row.checked_mul(stride).ok_or(Error::Image(ukiyo_image::Error::Overflow))?;
            // SAFETY: libheif guarantees the plane has height * stride bytes starting at `plane`.
            let row_bytes_slice = unsafe { slice::from_raw_parts(plane.add(start), row_bytes) };
            data.extend_from_slice(row_bytes_slice);
        }
        Image::from_vec(data, width, height, channels).map_err(Error::Image)
    }
}

pub fn probe(bytes: &[u8], format: ImageFormat) -> Result<ImageInfo, Error> {
    let image = decode(bytes)?;
    Ok(ImageInfo {
        format,
        width: image.width(),
        height: image.height(),
        channels: image.channels(),
        dtype: image.dtype(),
        orientation: crate::Orientation::default(),
    })
}

unsafe extern "C" fn write_callback(_context: *mut HeifContext, data: *const c_void, size: usize, userdata: *mut c_void) -> HeifError {
    if size == 0 {
        return HeifError { code: 0, subcode: 0, message: null() };
    }
    if data.is_null() || userdata.is_null() {
        return HeifError { code: HEIF_ERROR_MEMORY_ALLOCATION, subcode: 0, message: null() };
    }
    // SAFETY: `userdata` points to the `Vec<u8>` owned by the caller for the duration of `heif_context_write`.
    let output = unsafe { &mut *userdata.cast::<Vec<u8>>() };
    if output.try_reserve(size).is_err() {
        return HeifError { code: HEIF_ERROR_MEMORY_ALLOCATION, subcode: 0, message: null() };
    }
    // SAFETY: libheif provides `data` as a valid pointer to `size` bytes.
    let bytes = unsafe { slice::from_raw_parts(data.cast::<u8>(), size) };
    output.extend_from_slice(bytes);
    HeifError { code: 0, subcode: 0, message: null() }
}

pub fn encode(image: &ImageView<'_>, options: HeifOptions, out: &mut dyn Write) -> Result<(), Error> {
    encode_with_brand(image, options, None, out)
}

pub fn encode_heif(image: &ImageView<'_>, options: HeifOptions, out: &mut dyn Write) -> Result<(), Error> {
    encode_with_brand(image, options, Some(u32::from_be_bytes(*b"mif1")), out)
}

fn encode_with_brand(image: &ImageView<'_>, options: HeifOptions, major_brand: Option<u32>, out: &mut dyn Write) -> Result<(), Error> {
    let channels = match image.layout().channels() {
        2 | 4 => 4,
        _ => 3,
    };
    let image = crate::convert_image(image, Dtype::U8, channels)?;
    let layout = image.layout();
    let width = i32::try_from(layout.width()).map_err(|_| Error::Image(ukiyo_image::Error::Overflow))?;
    let height = i32::try_from(layout.height()).map_err(|_| Error::Image(ukiyo_image::Error::Overflow))?;
    let library = HeifLibrary::load().map_err(|message| Error::HeifEncode(format!("failed to load libheif: {message}")))?;
    // SAFETY: returns either null or a new context owned by the guard.
    let context_ptr = unsafe { (library.heif_context_alloc)() };
    if context_ptr.is_null() {
        return Err(Error::HeifEncode("failed to allocate HEIF context".to_string()));
    }
    let context = Context { ptr: context_ptr, free: library.heif_context_free };
    if let Some(brand) = major_brand {
        // SAFETY: `context.ptr` is valid and not yet used for encoding.
        unsafe { (library.heif_context_set_major_brand)(context.ptr, brand) };
    }
    let mut encoder_ptr = null_mut();
    // SAFETY: `context.ptr` is valid and `encoder_ptr` points to writable memory.
    check_encode(
        unsafe { (library.heif_context_get_encoder_for_format)(context.ptr, HEIF_COMPRESSION_HEVC, &mut encoder_ptr) },
        "get encoder",
    )?;
    if encoder_ptr.is_null() {
        return Err(Error::HeifEncode("no HEVC encoder available".to_string()));
    }
    let encoder = Encoder { ptr: encoder_ptr, release: library.heif_encoder_release };
    // SAFETY: `encoder.ptr` is valid.
    check_encode(unsafe { (library.heif_encoder_set_lossy_quality)(encoder.ptr, i32::from(options.quality.value())) }, "set quality")?;
    if options.lossless {
        // SAFETY: `encoder.ptr` is valid.
        check_encode(unsafe { (library.heif_encoder_set_lossless)(encoder.ptr, 1) }, "set lossless")?;
    }
    let chroma = if channels == 4 { HEIF_CHROMA_RGBA } else { HEIF_CHROMA_RGB };
    let mut heif_image_ptr = null_mut();
    // SAFETY: `heif_image_ptr` points to writable memory and dimensions were validated.
    check_encode(unsafe { (library.heif_image_create)(width, height, HEIF_COLORSPACE_RGB, chroma, &mut heif_image_ptr) }, "create image")?;
    if heif_image_ptr.is_null() {
        return Err(Error::HeifEncode("failed to create HEIF image".to_string()));
    }
    let heif_image = DecodedImage { ptr: heif_image_ptr, release: library.heif_image_release };
    // SAFETY: `heif_image.ptr` is valid.
    check_encode(unsafe { (library.heif_image_add_plane)(heif_image.ptr, HEIF_CHANNEL_INTERLEAVED, width, height, 8) }, "add plane")?;
    let mut stride = 0usize;
    // SAFETY: `heif_image.ptr` is valid and `stride` points to writable memory.
    let plane = unsafe { (library.heif_image_get_plane2)(heif_image.ptr, HEIF_CHANNEL_INTERLEAVED, &mut stride) };
    if plane.is_null() {
        return Err(Error::HeifEncode("failed to access HEIF pixel plane".to_string()));
    }
    let row_bytes = layout.row_bytes();
    if stride < row_bytes {
        return Err(Error::HeifEncode("HEIF plane stride is smaller than a row".to_string()));
    }
    let source = image.as_bytes();
    for row in 0..height as usize {
        let source_start = row.checked_mul(row_bytes).ok_or(Error::Image(ukiyo_image::Error::Overflow))?;
        let destination_start = row.checked_mul(stride).ok_or(Error::Image(ukiyo_image::Error::Overflow))?;
        // SAFETY: both buffers hold `height` rows of their respective strides; ranges are in bounds and do not overlap.
        unsafe {
            std::ptr::copy_nonoverlapping(source.as_ptr().add(source_start), plane.add(destination_start), row_bytes);
        }
    }
    // SAFETY: returns either null or a new encoding options object owned by the guard.
    let options_ptr = unsafe { (library.heif_encoding_options_alloc)() };
    let encoding_options =
        if options_ptr.is_null() { None } else { Some(EncodingOptions { ptr: options_ptr, free: library.heif_encoding_options_free }) };
    let options_argument = encoding_options.as_ref().map_or(null(), |options| options.ptr.cast_const());
    // SAFETY: context, image and encoder are valid; output handle is not requested.
    check_encode(
        unsafe { (library.heif_context_encode_image)(context.ptr, heif_image.ptr, encoder.ptr, options_argument, null_mut()) },
        "encode image",
    )?;
    let mut output = Vec::new();
    let mut writer = HeifWriter { writer_api_version: HEIF_WRITER_API_VERSION, write: write_callback };
    // SAFETY: `context.ptr` is valid and `writer` has a valid callback and `output` lives for the call.
    check_encode(unsafe { (library.heif_context_write)(context.ptr, &mut writer, (&mut output as *mut Vec<u8>).cast()) }, "write")?;
    out.write_all(&output)?;
    Ok(())
}

pub fn matches_heic(bytes: &[u8]) -> bool {
    crate::matches_heic(bytes)
}

pub fn matches_heif(bytes: &[u8]) -> bool {
    crate::matches_heif(bytes)
}
