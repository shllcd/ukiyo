use std::ffi::{CStr, c_char, c_void};
use std::slice;

use libloading::Library;
use ukiyo_image::Image;

use crate::{Error, ImageInfo};

#[repr(C)]
struct LibRawData {
    _private: [u8; 0],
}

#[repr(C)]
struct LibRawProcessedImage {
    image_type: i32,
    height: u16,
    width: u16,
    colors: u16,
    bits: u16,
    data_size: u32,
    data: [u8; 1],
}

const LIBRARY_NAMES: &[&str] = &[
    "libraw_r.so",
    "libraw_r.so.23",
    "libraw_r.so.24",
    "libraw_r.so.25",
    "libraw_r.dylib",
    "libraw_r.23.dylib",
    "libraw_r.24.dylib",
    "libraw_r.25.dylib",
    "raw_r.dll",
    "libraw_r.dll",
];

struct RawLibrary {
    _library: Library,
    libraw_init: unsafe extern "C" fn(u32) -> *mut LibRawData,
    libraw_open_buffer: unsafe extern "C" fn(*mut LibRawData, *const c_void, usize) -> i32,
    libraw_unpack: unsafe extern "C" fn(*mut LibRawData) -> i32,
    libraw_dcraw_process: unsafe extern "C" fn(*mut LibRawData) -> i32,
    libraw_dcraw_make_mem_image: unsafe extern "C" fn(*mut LibRawData, *mut i32) -> *mut LibRawProcessedImage,
    libraw_dcraw_clear_mem: unsafe extern "C" fn(*mut LibRawProcessedImage),
    libraw_close: unsafe extern "C" fn(*mut LibRawData),
    libraw_strerror: unsafe extern "C" fn(i32) -> *const c_char,
    libraw_set_output_bps: unsafe extern "C" fn(*mut LibRawData, i32),
    libraw_set_output_color: unsafe extern "C" fn(*mut LibRawData, i32),
    libraw_set_no_auto_bright: unsafe extern "C" fn(*mut LibRawData, i32),
}

fn symbol<T: Copy>(library: &Library, name: &str) -> Result<T, Error> {
    // SAFETY: every call passes the declared LibRaw C signature for `name`.
    unsafe { crate::library_symbol(library, name) }
        .map_err(|message| Error::RawDecode(format!("failed to resolve LibRaw symbol {name}: {message}")))
}

impl RawLibrary {
    fn load() -> Result<Self, Error> {
        let library =
            crate::load_library(LIBRARY_NAMES).map_err(|message| Error::RawDecode(format!("failed to load LibRaw: {message}")))?;
        Ok(Self {
            libraw_init: symbol(&library, "libraw_init")?,
            libraw_open_buffer: symbol(&library, "libraw_open_buffer")?,
            libraw_unpack: symbol(&library, "libraw_unpack")?,
            libraw_dcraw_process: symbol(&library, "libraw_dcraw_process")?,
            libraw_dcraw_make_mem_image: symbol(&library, "libraw_dcraw_make_mem_image")?,
            libraw_dcraw_clear_mem: symbol(&library, "libraw_dcraw_clear_mem")?,
            libraw_close: symbol(&library, "libraw_close")?,
            libraw_strerror: symbol(&library, "libraw_strerror")?,
            libraw_set_output_bps: symbol(&library, "libraw_set_output_bps")?,
            libraw_set_output_color: symbol(&library, "libraw_set_output_color")?,
            libraw_set_no_auto_bright: symbol(&library, "libraw_set_no_auto_bright")?,
            _library: library,
        })
    }

    fn error_message(&self, code: i32) -> String {
        // SAFETY: libraw_strerror returns a static NUL-terminated string for any code.
        let message = unsafe { (self.libraw_strerror)(code) };
        if message.is_null() {
            return format!("LibRaw error {code}");
        }
        // SAFETY: `message` is non-null and NUL-terminated.
        unsafe { CStr::from_ptr(message) }.to_string_lossy().into_owned()
    }

    fn check(&self, code: i32) -> Result<(), Error> {
        if code == 0 { Ok(()) } else { Err(Error::RawDecode(self.error_message(code))) }
    }

    fn decode(&self, bytes: &[u8]) -> Result<Image, Error> {
        // SAFETY: returns either null or a new LibRaw instance owned by the guard.
        let ptr = unsafe { (self.libraw_init)(0) };
        if ptr.is_null() {
            return Err(Error::RawDecode("failed to initialize LibRaw".to_string()));
        }
        let raw = LibRaw { ptr, close: self.libraw_close };
        // SAFETY: `raw.ptr` is valid and `bytes` stays alive for the duration of the call.
        self.check(unsafe { (self.libraw_open_buffer)(raw.ptr, bytes.as_ptr().cast(), bytes.len()) })?;
        // SAFETY: `raw.ptr` is valid and opened.
        self.check(unsafe { (self.libraw_unpack)(raw.ptr) })?;
        // SAFETY: `raw.ptr` is valid and unpacked; setters only update output parameters.
        unsafe {
            (self.libraw_set_output_bps)(raw.ptr, 16);
            (self.libraw_set_output_color)(raw.ptr, 1);
            (self.libraw_set_no_auto_bright)(raw.ptr, 0);
        }
        // SAFETY: `raw.ptr` is valid and unpacked.
        self.check(unsafe { (self.libraw_dcraw_process)(raw.ptr) })?;
        let mut error_code = 0i32;
        // SAFETY: `raw.ptr` is valid and processed, and `error_code` points to writable memory.
        let image_ptr = unsafe { (self.libraw_dcraw_make_mem_image)(raw.ptr, &mut error_code) };
        if image_ptr.is_null() {
            return Err(Error::RawDecode(self.error_message(error_code)));
        }
        let processed = ProcessedImage { ptr: image_ptr, clear: self.libraw_dcraw_clear_mem };
        // SAFETY: `processed.ptr` is non-null and valid until the guard drops.
        let info = unsafe { &*processed.ptr };
        if info.image_type != 2 {
            return Err(Error::RawDecode("LibRaw did not produce a bitmap image".to_string()));
        }
        let width = u32::from(info.width);
        let height = u32::from(info.height);
        let channels = u32::from(info.colors);
        if width == 0 || height == 0 || channels == 0 {
            return Err(Error::RawDecode("LibRaw produced an empty image".to_string()));
        }
        let samples = (width as usize)
            .checked_mul(height as usize)
            .and_then(|pixels| pixels.checked_mul(channels as usize))
            .ok_or(Error::Image(ukiyo_image::Error::Overflow))?;
        let byte_len = match info.bits {
            8 => samples,
            16 => samples.checked_mul(2).ok_or(Error::Image(ukiyo_image::Error::Overflow))?,
            bits => return Err(Error::RawDecode(format!("unsupported LibRaw sample size {bits}"))),
        };
        let data_len = usize::try_from(info.data_size).map_err(|_| Error::Image(ukiyo_image::Error::Overflow))?;
        if data_len < byte_len {
            return Err(Error::RawDecode("LibRaw output buffer is too small".to_string()));
        }
        // SAFETY: `info.data` points to at least `data_len` initialized bytes.
        let raw_data = unsafe { slice::from_raw_parts(info.data.as_ptr(), byte_len) };
        match info.bits {
            8 => Ok(Image::from_vec(raw_data.to_vec(), width, height, channels)?),
            16 => {
                let mut data = Vec::new();
                data.try_reserve_exact(samples).map_err(|_| Error::Image(ukiyo_image::Error::AllocationFailed))?;
                for pair in raw_data.as_chunks::<2>().0 {
                    data.push(u16::from_ne_bytes(*pair));
                }
                Ok(Image::from_vec(data, width, height, channels)?)
            }
            _ => Err(Error::RawDecode("unsupported LibRaw sample size".to_string())),
        }
    }
}

struct LibRaw {
    ptr: *mut LibRawData,
    close: unsafe extern "C" fn(*mut LibRawData),
}

impl Drop for LibRaw {
    fn drop(&mut self) {
        // SAFETY: `ptr` was returned by libraw_init and is closed exactly once here.
        unsafe { (self.close)(self.ptr) };
    }
}

struct ProcessedImage {
    ptr: *mut LibRawProcessedImage,
    clear: unsafe extern "C" fn(*mut LibRawProcessedImage),
}

impl Drop for ProcessedImage {
    fn drop(&mut self) {
        // SAFETY: `ptr` was returned by libraw_dcraw_make_mem_image and is freed exactly once here.
        unsafe { (self.clear)(self.ptr) };
    }
}

pub fn decode(bytes: &[u8]) -> Result<Image, Error> {
    RawLibrary::load()?.decode(bytes)
}

pub fn probe(bytes: &[u8], format: crate::ImageFormat) -> Result<ImageInfo, Error> {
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
