#[cfg(feature = "avif")]
pub mod avif;
#[cfg(feature = "bmp")]
pub mod bmp;
#[cfg(feature = "farbfeld")]
pub mod farbfeld;
#[cfg(feature = "gif")]
pub mod gif;
#[cfg(feature = "hdr")]
pub mod hdr;
#[cfg(feature = "heif")]
pub mod heif;
#[cfg(feature = "ico")]
pub mod ico;
#[cfg(feature = "jpeg")]
pub mod jpeg;
#[cfg(feature = "jxl")]
pub mod jxl;
#[cfg(feature = "openexr")]
pub mod openexr;
#[cfg(feature = "png")]
pub mod png;
#[cfg(feature = "pnm")]
pub mod pnm;
#[cfg(feature = "qoi")]
pub mod qoi;
#[cfg(feature = "raw")]
pub mod raw;
#[cfg(feature = "tga")]
pub mod tga;
#[cfg(feature = "tiff")]
pub mod tiff;
#[cfg(feature = "webp")]
pub mod webp;

#[cfg(feature = "avif")]
pub use avif::AvifOptions;
#[cfg(feature = "bmp")]
pub use bmp::BmpOptions;
#[cfg(feature = "farbfeld")]
pub use farbfeld::FarbfeldOptions;
#[cfg(feature = "gif")]
pub use gif::GifOptions;
#[cfg(feature = "hdr")]
pub use hdr::HdrOptions;
#[cfg(feature = "heif")]
pub use heif::{HeicOptions, HeifOptions};
#[cfg(feature = "ico")]
pub use ico::IcoOptions;
#[cfg(feature = "jpeg")]
pub use jpeg::JpegOptions;
#[cfg(feature = "jxl")]
pub use jxl::{JxlColorEncoding, JxlOptions, JxlSpeed};
#[cfg(feature = "openexr")]
pub use openexr::OpenExrOptions;
#[cfg(feature = "png")]
pub use png::{Compression, Filter, PngOptions};
#[cfg(feature = "pnm")]
pub use pnm::PnmOptions;
#[cfg(feature = "qoi")]
pub use qoi::QoiOptions;
#[cfg(feature = "tga")]
pub use tga::TgaOptions;
#[cfg(feature = "tiff")]
pub use tiff::TiffOptions;
#[cfg(feature = "webp")]
pub use webp::{WebpFilterType, WebpImageHint, WebpOptions};

use std::io::Write;
#[cfg(any(feature = "avif", feature = "jpeg", feature = "png"))]
use std::mem::size_of;
use std::num::NonZeroU32;

#[cfg(any(
    feature = "bmp",
    feature = "farbfeld",
    feature = "hdr",
    feature = "heif",
    feature = "ico",
    feature = "openexr",
    feature = "pnm",
    feature = "qoi",
    feature = "tga",
    feature = "tiff"
))]
use ukiyo_image::Sample;
use ukiyo_image::{Animation, Dtype, Frame, Image, ImageView, Repeat};

const AVIF_HEADER: &[u8] = &[0x00, 0x00, 0x00, 0x20, b'f', b't', b'y', b'p', b'a', b'v', b'i', b'f'];
const BMP_HEADER: &[u8] = b"BM";
const GIF_HEADER: &[u8] = b"GIF8";
const ICO_HEADER: &[u8] = &[0x00, 0x00, 0x01, 0x00];
const JPEG_HEADER: &[u8] = &[0xff, 0xd8];
const PNG_HEADER: &[u8] = &[0x89, b'P', b'N', b'G', 0x0d, 0x0a, 0x1a, 0x0a];
const JXL_HEADER: &[u8] = &[0xff, 0x0a];
const JXL_CONTAINER_HEADER: &[u8] = &[0x00, 0x00, 0x00, 0x0c, b'J', b'X', b'L', b' ', 0x0d, 0x0a, 0x87, 0x0a];
const WEBP_HEADER: &[u8] = b"RIFF";
const WEBP_SIGNATURE: &[u8] = b"WEBP";
const TIFF_LE_HEADER: &[u8] = b"II*\0";
const TIFF_BE_HEADER: &[u8] = b"MM\0*";
const FARBFELD_HEADER: &[u8] = b"farbfeld";
const QOI_HEADER: &[u8] = b"qoif";
const PNM_HEADER: &[u8] = b"P6";
const OPENEXR_HEADER: &[u8] = &[0x76, 0x2f, 0x31, 0x01];
const HDR_HEADER: &[u8] = b"#?RADIANCE";
const CRW_HEADER: &[u8] = b"HEAPCCDR";
const RAF_HEADER: &[u8] = b"FUJIFILMCCD-RAW ";
const MRW_HEADER: &[u8] = b"\0MRM";
const ORF_HEADER: &[u8] = b"IIRO";
const RW2_HEADER: &[u8] = b"IIU\0";
const X3F_HEADER: &[u8] = b"FOVb";
const CR3_HEADER: &[u8] = b"ftyp";

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum ImageFormat {
    Arw,
    Avif,
    Bmp,
    Cr2,
    Cr3,
    Crw,
    Dcr,
    Dng,
    Erf,
    Farbfeld,
    Gif,
    Hdr,
    Heic,
    Heif,
    Ico,
    Iiq,
    Jpeg,
    Jxl,
    Kdc,
    Mos,
    Mrw,
    Nef,
    Nrw,
    OpenExr,
    Orf,
    Pef,
    Png,
    Pnm,
    Qoi,
    Raf,
    Rw2,
    Sr2,
    Srf,
    Srw,
    ThreeFr,
    Tga,
    Tiff,
    Webp,
    X3f,
}

impl ImageFormat {
    const ALL: [Self; 39] = [
        Self::Arw,
        Self::Avif,
        Self::Bmp,
        Self::Cr2,
        Self::Cr3,
        Self::Crw,
        Self::Dcr,
        Self::Dng,
        Self::Erf,
        Self::Farbfeld,
        Self::Gif,
        Self::Hdr,
        Self::Heic,
        Self::Heif,
        Self::Ico,
        Self::Iiq,
        Self::Jpeg,
        Self::Jxl,
        Self::Kdc,
        Self::Mos,
        Self::Mrw,
        Self::Nef,
        Self::Nrw,
        Self::OpenExr,
        Self::Orf,
        Self::Pef,
        Self::Png,
        Self::Pnm,
        Self::Qoi,
        Self::Raf,
        Self::Rw2,
        Self::Sr2,
        Self::Srf,
        Self::Srw,
        Self::ThreeFr,
        Self::Tiff,
        Self::Tga,
        Self::Webp,
        Self::X3f,
    ];

    pub fn from_header(bytes: &[u8]) -> Option<Self> {
        Self::ALL.into_iter().find(|format| format.matches(bytes))
    }

    pub fn from_extension(extension: &str) -> Option<Self> {
        Self::ALL.into_iter().find(|format| format.extensions().iter().any(|candidate| candidate.eq_ignore_ascii_case(extension)))
    }

    pub const fn extensions(self) -> &'static [&'static str] {
        match self {
            Self::Arw => &["arw"],
            Self::Avif => &["avif", "avifs"],
            Self::Bmp => &["bmp"],
            Self::Cr2 => &["cr2"],
            Self::Cr3 => &["cr3"],
            Self::Crw => &["crw"],
            Self::Dcr => &["dcr"],
            Self::Dng => &["dng"],
            Self::Erf => &["erf"],
            Self::Farbfeld => &["ff"],
            Self::Gif => &["gif"],
            Self::Hdr => &["hdr"],
            Self::Heic => &["heic"],
            Self::Heif => &["heif"],
            Self::Ico => &["ico"],
            Self::Iiq => &["iiq"],
            Self::Jpeg => &["jpg", "jpeg"],
            Self::Jxl => &["jxl"],
            Self::Kdc => &["kdc"],
            Self::Mos => &["mos"],
            Self::Mrw => &["mrw"],
            Self::Nef => &["nef"],
            Self::Nrw => &["nrw"],
            Self::OpenExr => &["exr"],
            Self::Orf => &["orf"],
            Self::Pef => &["pef"],
            Self::Png => &["png"],
            Self::Pnm => &["pnm", "pbm", "pgm", "ppm", "pam"],
            Self::Qoi => &["qoi"],
            Self::Raf => &["raf"],
            Self::Rw2 => &["rw2"],
            Self::Sr2 => &["sr2"],
            Self::Srf => &["srf"],
            Self::Srw => &["srw"],
            Self::ThreeFr => &["3fr"],
            Self::Tga => &["tga"],
            Self::Tiff => &["tif", "tiff"],
            Self::Webp => &["webp"],
            Self::X3f => &["x3f"],
        }
    }

    pub const fn header(self) -> &'static [u8] {
        match self {
            Self::Arw => TIFF_LE_HEADER,
            Self::Avif => AVIF_HEADER,
            Self::Bmp => BMP_HEADER,
            Self::Cr2 => TIFF_LE_HEADER,
            Self::Cr3 => CR3_HEADER,
            Self::Crw => CRW_HEADER,
            Self::Dcr => TIFF_LE_HEADER,
            Self::Dng => TIFF_LE_HEADER,
            Self::Erf => TIFF_LE_HEADER,
            Self::Farbfeld => FARBFELD_HEADER,
            Self::Gif => GIF_HEADER,
            Self::Hdr => HDR_HEADER,
            Self::Heic => CR3_HEADER,
            Self::Heif => CR3_HEADER,
            Self::Ico => ICO_HEADER,
            Self::Iiq => TIFF_LE_HEADER,
            Self::Jpeg => JPEG_HEADER,
            Self::Jxl => JXL_HEADER,
            Self::Kdc => TIFF_LE_HEADER,
            Self::Mos => TIFF_LE_HEADER,
            Self::Mrw => MRW_HEADER,
            Self::Nef => TIFF_LE_HEADER,
            Self::Nrw => TIFF_LE_HEADER,
            Self::OpenExr => OPENEXR_HEADER,
            Self::Orf => ORF_HEADER,
            Self::Pef => TIFF_LE_HEADER,
            Self::Png => PNG_HEADER,
            Self::Pnm => PNM_HEADER,
            Self::Qoi => QOI_HEADER,
            Self::Raf => RAF_HEADER,
            Self::Rw2 => RW2_HEADER,
            Self::Sr2 => TIFF_LE_HEADER,
            Self::Srf => TIFF_LE_HEADER,
            Self::Srw => TIFF_LE_HEADER,
            Self::ThreeFr => TIFF_LE_HEADER,
            Self::Tga => &[],
            Self::Tiff => TIFF_LE_HEADER,
            Self::Webp => WEBP_HEADER,
            Self::X3f => X3F_HEADER,
        }
    }

    fn matches(self, bytes: &[u8]) -> bool {
        match self {
            Self::Arw => detect_tiff_raw(bytes) == Some(Self::Arw),
            Self::Avif => matches_avif(bytes),
            Self::Bmp => bytes.starts_with(BMP_HEADER),
            Self::Cr2 => matches_cr2(bytes),
            Self::Cr3 => matches_cr3(bytes),
            Self::Crw => matches_crw(bytes),
            Self::Dcr => detect_tiff_raw(bytes) == Some(Self::Dcr),
            Self::Dng => detect_tiff_raw(bytes) == Some(Self::Dng),
            Self::Erf => detect_tiff_raw(bytes) == Some(Self::Erf),
            Self::Farbfeld => bytes.starts_with(FARBFELD_HEADER),
            Self::Gif => bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a"),
            Self::Hdr => bytes.starts_with(b"#?RADIANCE") || bytes.starts_with(b"#?RGBE"),
            Self::Heic => matches_heic(bytes),
            Self::Heif => matches_heif(bytes),
            Self::Ico => bytes.starts_with(ICO_HEADER),
            Self::Iiq => detect_tiff_raw(bytes) == Some(Self::Iiq),
            Self::Jpeg => bytes.starts_with(JPEG_HEADER),
            Self::Jxl => bytes.starts_with(JXL_HEADER) || bytes.starts_with(JXL_CONTAINER_HEADER),
            Self::Kdc => detect_tiff_raw(bytes) == Some(Self::Kdc),
            Self::Mos => detect_tiff_raw(bytes) == Some(Self::Mos),
            Self::Mrw => bytes.starts_with(MRW_HEADER),
            Self::Nef => detect_tiff_raw(bytes) == Some(Self::Nef),
            Self::Nrw => detect_tiff_raw(bytes) == Some(Self::Nrw),
            Self::OpenExr => bytes.starts_with(OPENEXR_HEADER),
            Self::Orf => matches_orf(bytes) || detect_tiff_raw(bytes) == Some(Self::Orf),
            Self::Pef => detect_tiff_raw(bytes) == Some(Self::Pef),
            Self::Png => bytes.starts_with(PNG_HEADER),
            Self::Pnm => matches_pnm(bytes),
            Self::Qoi => bytes.starts_with(QOI_HEADER),
            Self::Raf => bytes.starts_with(RAF_HEADER),
            Self::Rw2 => bytes.starts_with(RW2_HEADER) || detect_tiff_raw(bytes) == Some(Self::Rw2),
            Self::Sr2 => detect_tiff_raw(bytes) == Some(Self::Sr2),
            Self::Srf => detect_tiff_raw(bytes) == Some(Self::Srf),
            Self::Srw => detect_tiff_raw(bytes) == Some(Self::Srw),
            Self::ThreeFr => detect_tiff_raw(bytes) == Some(Self::ThreeFr),
            Self::Tga => matches_tga(bytes),
            Self::Tiff => (bytes.starts_with(TIFF_LE_HEADER) || bytes.starts_with(TIFF_BE_HEADER)) && detect_tiff_raw(bytes).is_none(),
            Self::Webp => bytes.starts_with(WEBP_HEADER) && bytes.get(8..12) == Some(WEBP_SIGNATURE),
            Self::X3f => bytes.starts_with(X3F_HEADER),
        }
    }
}

fn ftyp_major_brand(bytes: &[u8]) -> Option<&[u8]> {
    if bytes.len() < 12 || &bytes[4..8] != b"ftyp" {
        return None;
    }
    bytes.get(8..12)
}

fn matches_heic(bytes: &[u8]) -> bool {
    ftyp_major_brand(bytes)
        .is_some_and(|brand| matches!(brand, b"heic" | b"heix" | b"hevc" | b"hevx" | b"heim" | b"heis" | b"hevm" | b"hevs"))
}

fn matches_heif(bytes: &[u8]) -> bool {
    ftyp_major_brand(bytes).is_some_and(|brand| matches!(brand, b"mif1" | b"mif2" | b"mif3" | b"msf1"))
}

fn matches_avif(bytes: &[u8]) -> bool {
    if bytes.len() < 16 || &bytes[4..8] != b"ftyp" {
        return false;
    }
    let size = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
    let end = size.min(bytes.len());
    if end < 16 {
        return false;
    }
    bytes[8..end].as_chunks::<4>().0.iter().any(|brand| brand == b"avif" || brand == b"avis")
}

fn matches_cr2(bytes: &[u8]) -> bool {
    bytes.get(8..12) == Some(b"CR\x02\x00") || detect_tiff_raw(bytes) == Some(ImageFormat::Cr2)
}

fn matches_cr3(bytes: &[u8]) -> bool {
    if bytes.len() < 16 || &bytes[4..8] != b"ftyp" {
        return false;
    }
    let size = u32::from_be_bytes([bytes[0], bytes[1], bytes[2], bytes[3]]) as usize;
    let end = size.min(bytes.len());
    if end < 16 {
        return false;
    }
    bytes[8..end].as_chunks::<4>().0.iter().any(|brand| brand == b"crx ")
}

fn matches_crw(bytes: &[u8]) -> bool {
    (bytes.starts_with(b"II") || bytes.starts_with(b"MM")) && bytes.get(6..14) == Some(CRW_HEADER)
}

fn matches_orf(bytes: &[u8]) -> bool {
    bytes.starts_with(b"IIRO") || bytes.starts_with(b"IIRS") || bytes.starts_with(b"MMOR") || bytes.starts_with(b"MMSR")
}

fn matches_pnm(bytes: &[u8]) -> bool {
    matches!(bytes.get(..2), Some([b'P', b'1' | b'2' | b'3' | b'4' | b'5' | b'6' | b'7']))
}

fn matches_tga(bytes: &[u8]) -> bool {
    if bytes.ends_with(b"TRUEVISION-XFILE.\0") {
        return true;
    }
    if bytes.len() < 18 {
        return false;
    }
    let id_length = usize::from(bytes[0]);
    let color_map_type = bytes[1];
    let image_type = bytes[2];
    let color_map_length = usize::from(u16::from_le_bytes([bytes[5], bytes[6]]));
    let color_map_entry_size = bytes[7];
    let width = u16::from_le_bytes([bytes[12], bytes[13]]);
    let height = u16::from_le_bytes([bytes[14], bytes[15]]);
    let pixel_depth = bytes[16];
    let descriptor = bytes[17];
    let valid_type = matches!(image_type, 1 | 2 | 3 | 9 | 10 | 11);
    let valid_color_map = match color_map_type {
        0 => color_map_length == 0,
        1 => color_map_length > 0 && matches!(color_map_entry_size, 15 | 16 | 24 | 32),
        _ => false,
    };
    let valid_depth = matches!(pixel_depth, 8 | 15 | 16 | 24 | 32);
    let valid_descriptor = descriptor & 0xc0 == 0;
    let color_map_bytes =
        if color_map_type == 1 { color_map_length.saturating_mul(usize::from(color_map_entry_size).div_ceil(8)) } else { 0 };
    let data_offset = 18usize.saturating_add(id_length).saturating_add(color_map_bytes);
    valid_type && valid_color_map && valid_depth && valid_descriptor && width > 0 && height > 0 && data_offset <= bytes.len()
}

fn read_u16(bytes: &[u8], offset: usize, little: bool) -> Option<u16> {
    let value = bytes.get(offset..offset.checked_add(2)?)?;
    Some(if little { u16::from_le_bytes([value[0], value[1]]) } else { u16::from_be_bytes([value[0], value[1]]) })
}

fn read_u32(bytes: &[u8], offset: usize, little: bool) -> Option<u32> {
    let value = bytes.get(offset..offset.checked_add(4)?)?;
    Some(if little {
        u32::from_le_bytes([value[0], value[1], value[2], value[3]])
    } else {
        u32::from_be_bytes([value[0], value[1], value[2], value[3]])
    })
}

fn tiff_ascii(bytes: &[u8], little: bool, value_type: u16, count: u32, field: &[u8]) -> Option<String> {
    if value_type != 2 {
        return None;
    }
    let count = usize::try_from(count).ok()?;
    let raw = if count <= 4 {
        field.get(..count)?
    } else {
        let offset = usize::try_from(read_u32(field, 0, little)?).ok()?;
        bytes.get(offset..offset.checked_add(count)?)?
    };
    let end = raw.iter().position(|&byte| byte == 0).unwrap_or(raw.len());
    Some(String::from_utf8_lossy(&raw[..end]).trim().to_string())
}

fn detect_tiff_raw(bytes: &[u8]) -> Option<ImageFormat> {
    if bytes.get(8..12) == Some(b"CR\x02\x00") {
        return Some(ImageFormat::Cr2);
    }
    let little = if bytes.starts_with(TIFF_LE_HEADER) {
        true
    } else if bytes.starts_with(TIFF_BE_HEADER) {
        false
    } else {
        return None;
    };
    let ifd_offset = usize::try_from(read_u32(bytes, 4, little)?).ok()?;
    let count = usize::from(read_u16(bytes, ifd_offset, little)?);
    let entries_offset = ifd_offset.checked_add(2)?;
    let mut make = None;
    let mut software = None;
    let mut is_dng = false;
    for index in 0..count {
        let entry = entries_offset.checked_add(index.checked_mul(12)?)?;
        if entry.checked_add(12)? > bytes.len() {
            break;
        }
        let tag = read_u16(bytes, entry, little)?;
        let value_type = read_u16(bytes, entry.checked_add(2)?, little)?;
        let value_count = read_u32(bytes, entry.checked_add(4)?, little)?;
        let field = bytes.get(entry.checked_add(8)?..entry.checked_add(12)?)?;
        match tag {
            0x010f => make = tiff_ascii(bytes, little, value_type, value_count, field),
            0x0131 => software = tiff_ascii(bytes, little, value_type, value_count, field),
            0xc612 => is_dng = true,
            _ => {}
        }
    }
    if is_dng {
        return Some(ImageFormat::Dng);
    }
    if software.as_deref().is_some_and(|value| value.eq_ignore_ascii_case("Camera Library")) {
        return Some(ImageFormat::Mos);
    }
    let make = make?;
    let make = make.trim();
    if make.eq_ignore_ascii_case("Canon") {
        return Some(ImageFormat::Cr2);
    }
    if make == "NIKON" {
        return Some(ImageFormat::Nrw);
    }
    if make.eq_ignore_ascii_case("Nikon") || make.eq_ignore_ascii_case("NIKON CORPORATION") {
        return Some(ImageFormat::Nef);
    }
    if make.eq_ignore_ascii_case("SONY") {
        return Some(ImageFormat::Arw);
    }
    if make.starts_with("OLYMPUS") || make.eq_ignore_ascii_case("OM Digital Solutions") {
        return Some(ImageFormat::Orf);
    }
    if make.eq_ignore_ascii_case("Panasonic") || make.to_ascii_uppercase().starts_with("LEICA") {
        return Some(ImageFormat::Rw2);
    }
    if make.eq_ignore_ascii_case("PENTAX") || make.eq_ignore_ascii_case("PENTAX Corporation") || make.starts_with("RICOH IMAGING") {
        return Some(ImageFormat::Pef);
    }
    if make.to_ascii_uppercase().starts_with("SEIKO EPSON") {
        return Some(ImageFormat::Erf);
    }
    if make.to_ascii_uppercase().starts_with("EASTMAN KODAK") {
        return Some(ImageFormat::Kdc);
    }
    if make.eq_ignore_ascii_case("Kodak") {
        return Some(ImageFormat::Dcr);
    }
    if make.to_ascii_uppercase().starts_with("PHASE ONE") || make.eq_ignore_ascii_case("Leaf") {
        return Some(ImageFormat::Iiq);
    }
    if make.to_ascii_uppercase().starts_with("HASSELBLAD") {
        return Some(ImageFormat::ThreeFr);
    }
    if make.eq_ignore_ascii_case("SAMSUNG") {
        return Some(ImageFormat::Srw);
    }
    None
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct Orientation {
    pub rotation_ccw_degrees: u16,
    pub mirror: Option<MirrorAxis>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum MirrorAxis {
    TopBottom,
    LeftRight,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ImageInfo {
    pub format: ImageFormat,
    pub width: u32,
    pub height: u32,
    pub channels: u32,
    pub dtype: Dtype,
    pub orientation: Orientation,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AnimationInfo {
    pub format: ImageFormat,
    pub width: u32,
    pub height: u32,
    pub channels: u32,
    pub dtype: Dtype,
    pub frame_count: u32,
    pub repeat: Repeat,
    pub orientation: Orientation,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AnimationDecodeOptions {
    pub max_frames: Option<u32>,
    pub max_bytes: Option<usize>,
}

impl AnimationDecodeOptions {
    pub(crate) fn check_limits(self, frames: u32, bytes: usize) -> Result<(), Error> {
        if let Some(limit) = self.max_frames
            && frames > limit
        {
            return Err(Error::AnimationFrameLimit { limit });
        }
        if let Some(limit) = self.max_bytes
            && bytes > limit
        {
            return Err(Error::AnimationByteLimit { limit });
        }
        Ok(())
    }
}

pub(crate) struct AnimationBudget {
    options: AnimationDecodeOptions,
    frames: u32,
    bytes: usize,
}

impl AnimationBudget {
    pub(crate) fn new(options: AnimationDecodeOptions) -> Self {
        Self { options, frames: 0, bytes: 0 }
    }

    pub(crate) fn reserve(&mut self, bytes: usize) -> Result<(), Error> {
        let frames = self.frames.checked_add(1).ok_or(Error::Image(ukiyo_image::Error::Overflow))?;
        let total = self.bytes.checked_add(bytes).ok_or(Error::Image(ukiyo_image::Error::Overflow))?;
        self.options.check_limits(frames, total)?;
        self.frames = frames;
        self.bytes = total;
        Ok(())
    }
}

fn single_frame_info(info: ImageInfo) -> AnimationInfo {
    AnimationInfo {
        format: info.format,
        width: info.width,
        height: info.height,
        channels: info.channels,
        dtype: info.dtype,
        frame_count: 1,
        repeat: Repeat::Finite(NonZeroU32::MIN),
        orientation: info.orientation,
    }
}

fn single_frame(image: Image) -> Result<Animation, Error> {
    Animation::new(vec![Frame::new(image, 0)], Repeat::Finite(NonZeroU32::MIN)).map_err(Error::Image)
}

pub(crate) fn single_frame_with_options(image: Image, options: AnimationDecodeOptions) -> Result<Animation, Error> {
    let mut budget = AnimationBudget::new(options);
    budget.reserve(image.as_bytes().len())?;
    single_frame(image)
}

#[cfg(any(feature = "jxl", feature = "webp"))]
pub(crate) fn repeat_from_loop_count(loop_count: u32) -> Repeat {
    match NonZeroU32::new(loop_count) {
        Some(count) => Repeat::Finite(count),
        None => Repeat::Infinite,
    }
}

#[cfg(any(feature = "jxl", feature = "webp"))]
pub(crate) fn loop_count_from_repeat(repeat: Repeat) -> u32 {
    match repeat {
        Repeat::Infinite => 0,
        Repeat::Finite(count) => count.get(),
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Quality(u8);

impl Quality {
    pub fn new(value: u8) -> Result<Self, Error> {
        if (1..=100).contains(&value) { Ok(Self(value)) } else { Err(Error::InvalidQuality(value)) }
    }

    pub const fn value(self) -> u8 {
        self.0
    }

    #[cfg(feature = "jxl")]
    pub(crate) const fn from_const(value: u8) -> Self {
        Self(value)
    }
}

impl Default for Quality {
    fn default() -> Self {
        Self(80)
    }
}

#[derive(Debug, Clone, Copy)]
pub enum EncodeOptions {
    #[cfg(feature = "avif")]
    Avif(AvifOptions),
    #[cfg(feature = "bmp")]
    Bmp(BmpOptions),
    #[cfg(feature = "farbfeld")]
    Farbfeld(FarbfeldOptions),
    #[cfg(feature = "gif")]
    Gif(GifOptions),
    #[cfg(feature = "hdr")]
    Hdr(HdrOptions),
    #[cfg(feature = "heif")]
    Heic(HeifOptions),
    #[cfg(feature = "heif")]
    Heif(HeifOptions),
    #[cfg(feature = "ico")]
    Ico(IcoOptions),
    #[cfg(feature = "jpeg")]
    Jpeg(JpegOptions),
    #[cfg(feature = "jxl")]
    Jxl(JxlOptions),
    #[cfg(feature = "openexr")]
    OpenExr(OpenExrOptions),
    #[cfg(feature = "png")]
    Png(PngOptions),
    #[cfg(feature = "pnm")]
    Pnm(PnmOptions),
    #[cfg(feature = "qoi")]
    Qoi(QoiOptions),
    #[cfg(feature = "tga")]
    Tga(TgaOptions),
    #[cfg(feature = "tiff")]
    Tiff(TiffOptions),
    #[cfg(feature = "webp")]
    Webp(WebpOptions),
    Unsupported(ImageFormat),
}

impl EncodeOptions {
    pub fn default_for(format: ImageFormat) -> Self {
        match format {
            #[cfg(feature = "avif")]
            ImageFormat::Avif => Self::Avif(AvifOptions::default()),
            #[cfg(feature = "bmp")]
            ImageFormat::Bmp => Self::Bmp(BmpOptions),
            #[cfg(feature = "farbfeld")]
            ImageFormat::Farbfeld => Self::Farbfeld(FarbfeldOptions),
            #[cfg(feature = "gif")]
            ImageFormat::Gif => Self::Gif(GifOptions::default()),
            #[cfg(feature = "hdr")]
            ImageFormat::Hdr => Self::Hdr(HdrOptions),
            #[cfg(feature = "heif")]
            ImageFormat::Heic => Self::Heic(HeifOptions::default()),
            #[cfg(feature = "heif")]
            ImageFormat::Heif => Self::Heif(HeifOptions::default()),
            #[cfg(feature = "ico")]
            ImageFormat::Ico => Self::Ico(IcoOptions),
            #[cfg(feature = "jpeg")]
            ImageFormat::Jpeg => Self::Jpeg(JpegOptions::default()),
            #[cfg(feature = "jxl")]
            ImageFormat::Jxl => Self::Jxl(JxlOptions::default()),
            #[cfg(feature = "openexr")]
            ImageFormat::OpenExr => Self::OpenExr(OpenExrOptions),
            #[cfg(feature = "png")]
            ImageFormat::Png => Self::Png(PngOptions::default()),
            #[cfg(feature = "pnm")]
            ImageFormat::Pnm => Self::Pnm(PnmOptions),
            #[cfg(feature = "qoi")]
            ImageFormat::Qoi => Self::Qoi(QoiOptions),
            #[cfg(feature = "tga")]
            ImageFormat::Tga => Self::Tga(TgaOptions),
            #[cfg(feature = "tiff")]
            ImageFormat::Tiff => Self::Tiff(TiffOptions),
            #[cfg(feature = "webp")]
            ImageFormat::Webp => Self::Webp(WebpOptions::default()),
            format => Self::Unsupported(format),
        }
    }

    pub const fn format(self) -> ImageFormat {
        match self {
            #[cfg(feature = "avif")]
            Self::Avif(_) => ImageFormat::Avif,
            #[cfg(feature = "bmp")]
            Self::Bmp(_) => ImageFormat::Bmp,
            #[cfg(feature = "farbfeld")]
            Self::Farbfeld(_) => ImageFormat::Farbfeld,
            #[cfg(feature = "gif")]
            Self::Gif(_) => ImageFormat::Gif,
            #[cfg(feature = "hdr")]
            Self::Hdr(_) => ImageFormat::Hdr,
            #[cfg(feature = "heif")]
            Self::Heic(_) => ImageFormat::Heic,
            #[cfg(feature = "heif")]
            Self::Heif(_) => ImageFormat::Heif,
            #[cfg(feature = "ico")]
            Self::Ico(_) => ImageFormat::Ico,
            #[cfg(feature = "jpeg")]
            Self::Jpeg(_) => ImageFormat::Jpeg,
            #[cfg(feature = "jxl")]
            Self::Jxl(_) => ImageFormat::Jxl,
            #[cfg(feature = "openexr")]
            Self::OpenExr(_) => ImageFormat::OpenExr,
            #[cfg(feature = "png")]
            Self::Png(_) => ImageFormat::Png,
            #[cfg(feature = "pnm")]
            Self::Pnm(_) => ImageFormat::Pnm,
            #[cfg(feature = "qoi")]
            Self::Qoi(_) => ImageFormat::Qoi,
            #[cfg(feature = "tga")]
            Self::Tga(_) => ImageFormat::Tga,
            #[cfg(feature = "tiff")]
            Self::Tiff(_) => ImageFormat::Tiff,
            #[cfg(feature = "webp")]
            Self::Webp(_) => ImageFormat::Webp,
            Self::Unsupported(format) => format,
        }
    }
}

#[cfg(feature = "avif")]
impl From<AvifOptions> for EncodeOptions {
    fn from(options: AvifOptions) -> Self {
        Self::Avif(options)
    }
}

#[cfg(feature = "bmp")]
impl From<BmpOptions> for EncodeOptions {
    fn from(options: BmpOptions) -> Self {
        Self::Bmp(options)
    }
}

#[cfg(feature = "farbfeld")]
impl From<FarbfeldOptions> for EncodeOptions {
    fn from(options: FarbfeldOptions) -> Self {
        Self::Farbfeld(options)
    }
}

#[cfg(feature = "gif")]
impl From<GifOptions> for EncodeOptions {
    fn from(options: GifOptions) -> Self {
        Self::Gif(options)
    }
}

#[cfg(feature = "hdr")]
impl From<HdrOptions> for EncodeOptions {
    fn from(options: HdrOptions) -> Self {
        Self::Hdr(options)
    }
}

#[cfg(feature = "heif")]
impl From<HeifOptions> for EncodeOptions {
    fn from(options: HeifOptions) -> Self {
        Self::Heif(options)
    }
}

#[cfg(feature = "ico")]
impl From<IcoOptions> for EncodeOptions {
    fn from(options: IcoOptions) -> Self {
        Self::Ico(options)
    }
}

#[cfg(feature = "jpeg")]
impl From<JpegOptions> for EncodeOptions {
    fn from(options: JpegOptions) -> Self {
        Self::Jpeg(options)
    }
}

#[cfg(feature = "jxl")]
impl From<JxlOptions> for EncodeOptions {
    fn from(options: JxlOptions) -> Self {
        Self::Jxl(options)
    }
}

#[cfg(feature = "openexr")]
impl From<OpenExrOptions> for EncodeOptions {
    fn from(options: OpenExrOptions) -> Self {
        Self::OpenExr(options)
    }
}

#[cfg(feature = "png")]
impl From<PngOptions> for EncodeOptions {
    fn from(options: PngOptions) -> Self {
        Self::Png(options)
    }
}

#[cfg(feature = "pnm")]
impl From<PnmOptions> for EncodeOptions {
    fn from(options: PnmOptions) -> Self {
        Self::Pnm(options)
    }
}

#[cfg(feature = "qoi")]
impl From<QoiOptions> for EncodeOptions {
    fn from(options: QoiOptions) -> Self {
        Self::Qoi(options)
    }
}

#[cfg(feature = "tga")]
impl From<TgaOptions> for EncodeOptions {
    fn from(options: TgaOptions) -> Self {
        Self::Tga(options)
    }
}

#[cfg(feature = "tiff")]
impl From<TiffOptions> for EncodeOptions {
    fn from(options: TiffOptions) -> Self {
        Self::Tiff(options)
    }
}

#[cfg(feature = "webp")]
impl From<WebpOptions> for EncodeOptions {
    fn from(options: WebpOptions) -> Self {
        Self::Webp(options)
    }
}

#[derive(Debug, thiserror::Error)]
pub enum Error {
    #[error(transparent)]
    Image(#[from] ukiyo_image::Error),
    #[error(transparent)]
    Io(#[from] std::io::Error),
    #[error("unsupported sample type {0:?}")]
    UnsupportedDtype(Dtype),
    #[error("unsupported channel count {0}")]
    UnsupportedChannels(u32),
    #[error("unsupported plane count {0}")]
    UnsupportedPlanes(usize),
    #[cfg(feature = "png")]
    #[error("unsupported PNG bit depth {0:?}")]
    UnsupportedBitDepth(::png::BitDepth),
    #[error("unknown or unsupported image format")]
    UnknownFormat,
    #[error("unsupported image format {0:?}")]
    UnsupportedFormat(ImageFormat),
    #[error("invalid quality {0}, expected 1..=100")]
    InvalidQuality(u8),
    #[error("invalid JXL decoding speed {0}, expected 0..=4")]
    InvalidDecodingSpeed(u8),
    #[error("invalid AVIF speed {0}, expected 0..=10")]
    InvalidAvifSpeed(u8),
    #[error("invalid GIF speed {0}, expected 1..=30")]
    InvalidGifSpeed(u8),
    #[error("unsupported animation format {0:?}")]
    UnsupportedAnimation(ImageFormat),
    #[error("animation frame is outside the canvas")]
    InvalidFrameBounds,
    #[error("expected {expected} samples, found {actual}")]
    SampleCount { expected: usize, actual: usize },
    #[error("unsupported JPEG colorspace")]
    UnsupportedColorspace,
    #[error("AVIF decode failed: {0}")]
    AvifDecode(String),
    #[error("AVIF encode failed: {0}")]
    AvifEncode(String),
    #[cfg(feature = "jpeg")]
    #[error(transparent)]
    Jpeg(#[from] turbojpeg::Error),
    #[cfg(feature = "png")]
    #[error("PNG decode failed: {0}")]
    PngDecode(#[from] ::png::DecodingError),
    #[cfg(feature = "png")]
    #[error("PNG encode failed: {0}")]
    PngEncode(#[from] ::png::EncodingError),
    #[error("GIF decode failed: {0}")]
    GifDecode(String),
    #[error("GIF encode failed: {0}")]
    GifEncode(String),
    #[cfg(feature = "jxl")]
    #[error("JPEG XL decode failed: {0}")]
    JxlDecode(#[from] jpegxl_rs::DecodeError),
    #[cfg(feature = "jxl")]
    #[error("JPEG XL encode failed: {0}")]
    JxlEncode(#[from] jpegxl_rs::EncodeError),
    #[error("WebP decode failed")]
    WebpDecode,
    #[cfg(feature = "webp")]
    #[error("WebP encode failed: {0:?}")]
    WebpEncode(libwebp_sys::WebPEncodingError),
    #[error("WebP configuration initialization failed")]
    WebpConfig,
    #[error("WebP animation decode failed: {0}")]
    WebpAnimationDecode(String),
    #[error("WebP animation encode failed: {0}")]
    WebpAnimationEncode(String),
    #[error("{format:?} decode failed: {message}")]
    Decode { format: ImageFormat, message: String },
    #[error("{format:?} encode failed: {message}")]
    Encode { format: ImageFormat, message: String },
    #[error("RAW decode failed: {0}")]
    RawDecode(String),
    #[error("HEIF decode failed: {0}")]
    HeifDecode(String),
    #[error("HEIF encode failed: {0}")]
    HeifEncode(String),
    #[error("animation frame count exceeds limit of {limit}")]
    AnimationFrameLimit { limit: u32 },
    #[error("animation decoded size exceeds limit of {limit} bytes")]
    AnimationByteLimit { limit: usize },
}

pub fn decode(bytes: &[u8]) -> Result<Image, Error> {
    let format = ImageFormat::from_header(bytes).ok_or(Error::UnknownFormat)?;
    decode_as(bytes, format)
}

pub fn decode_as(_bytes: &[u8], format: ImageFormat) -> Result<Image, Error> {
    match format {
        #[cfg(feature = "raw")]
        ImageFormat::Arw
        | ImageFormat::Cr2
        | ImageFormat::Cr3
        | ImageFormat::Crw
        | ImageFormat::Dcr
        | ImageFormat::Dng
        | ImageFormat::Erf
        | ImageFormat::Iiq
        | ImageFormat::Kdc
        | ImageFormat::Mos
        | ImageFormat::Mrw
        | ImageFormat::Nef
        | ImageFormat::Nrw
        | ImageFormat::Orf
        | ImageFormat::Pef
        | ImageFormat::Raf
        | ImageFormat::Rw2
        | ImageFormat::Sr2
        | ImageFormat::Srf
        | ImageFormat::Srw
        | ImageFormat::ThreeFr
        | ImageFormat::X3f => raw::decode(_bytes),
        #[cfg(not(feature = "raw"))]
        ImageFormat::Arw
        | ImageFormat::Cr2
        | ImageFormat::Cr3
        | ImageFormat::Crw
        | ImageFormat::Dcr
        | ImageFormat::Dng
        | ImageFormat::Erf
        | ImageFormat::Iiq
        | ImageFormat::Kdc
        | ImageFormat::Mos
        | ImageFormat::Mrw
        | ImageFormat::Nef
        | ImageFormat::Nrw
        | ImageFormat::Orf
        | ImageFormat::Pef
        | ImageFormat::Raf
        | ImageFormat::Rw2
        | ImageFormat::Sr2
        | ImageFormat::Srf
        | ImageFormat::Srw
        | ImageFormat::ThreeFr
        | ImageFormat::X3f => Err(Error::UnsupportedFormat(format)),
        #[cfg(feature = "avif")]
        ImageFormat::Avif => avif::decode(_bytes),
        #[cfg(not(feature = "avif"))]
        ImageFormat::Avif => Err(Error::UnsupportedFormat(format)),
        #[cfg(feature = "bmp")]
        ImageFormat::Bmp => bmp::decode(_bytes),
        #[cfg(not(feature = "bmp"))]
        ImageFormat::Bmp => Err(Error::UnsupportedFormat(format)),
        #[cfg(feature = "farbfeld")]
        ImageFormat::Farbfeld => farbfeld::decode(_bytes),
        #[cfg(not(feature = "farbfeld"))]
        ImageFormat::Farbfeld => Err(Error::UnsupportedFormat(format)),
        #[cfg(feature = "gif")]
        ImageFormat::Gif => gif::decode(_bytes),
        #[cfg(not(feature = "gif"))]
        ImageFormat::Gif => Err(Error::UnsupportedFormat(format)),
        #[cfg(feature = "hdr")]
        ImageFormat::Hdr => hdr::decode(_bytes),
        #[cfg(not(feature = "hdr"))]
        ImageFormat::Hdr => Err(Error::UnsupportedFormat(format)),
        #[cfg(feature = "heif")]
        ImageFormat::Heic | ImageFormat::Heif => heif::decode(_bytes),
        #[cfg(not(feature = "heif"))]
        ImageFormat::Heic | ImageFormat::Heif => Err(Error::UnsupportedFormat(format)),
        #[cfg(feature = "ico")]
        ImageFormat::Ico => ico::decode(_bytes),
        #[cfg(not(feature = "ico"))]
        ImageFormat::Ico => Err(Error::UnsupportedFormat(format)),
        #[cfg(feature = "jpeg")]
        ImageFormat::Jpeg => jpeg::decode(_bytes),
        #[cfg(not(feature = "jpeg"))]
        ImageFormat::Jpeg => Err(Error::UnsupportedFormat(format)),
        #[cfg(feature = "jxl")]
        ImageFormat::Jxl => jxl::decode(_bytes),
        #[cfg(not(feature = "jxl"))]
        ImageFormat::Jxl => Err(Error::UnsupportedFormat(format)),
        #[cfg(feature = "openexr")]
        ImageFormat::OpenExr => openexr::decode(_bytes),
        #[cfg(not(feature = "openexr"))]
        ImageFormat::OpenExr => Err(Error::UnsupportedFormat(format)),
        #[cfg(feature = "png")]
        ImageFormat::Png => png::decode(_bytes),
        #[cfg(not(feature = "png"))]
        ImageFormat::Png => Err(Error::UnsupportedFormat(format)),
        #[cfg(feature = "pnm")]
        ImageFormat::Pnm => pnm::decode(_bytes),
        #[cfg(not(feature = "pnm"))]
        ImageFormat::Pnm => Err(Error::UnsupportedFormat(format)),
        #[cfg(feature = "qoi")]
        ImageFormat::Qoi => qoi::decode(_bytes),
        #[cfg(not(feature = "qoi"))]
        ImageFormat::Qoi => Err(Error::UnsupportedFormat(format)),
        #[cfg(feature = "tga")]
        ImageFormat::Tga => tga::decode(_bytes),
        #[cfg(not(feature = "tga"))]
        ImageFormat::Tga => Err(Error::UnsupportedFormat(format)),
        #[cfg(feature = "tiff")]
        ImageFormat::Tiff => tiff::decode(_bytes),
        #[cfg(not(feature = "tiff"))]
        ImageFormat::Tiff => Err(Error::UnsupportedFormat(format)),
        #[cfg(feature = "webp")]
        ImageFormat::Webp => webp::decode(_bytes),
        #[cfg(not(feature = "webp"))]
        ImageFormat::Webp => Err(Error::UnsupportedFormat(format)),
    }
}

pub fn probe(bytes: &[u8]) -> Result<ImageInfo, Error> {
    let format = ImageFormat::from_header(bytes).ok_or(Error::UnknownFormat)?;
    probe_as(bytes, format)
}

pub fn probe_as(_bytes: &[u8], format: ImageFormat) -> Result<ImageInfo, Error> {
    match format {
        #[cfg(feature = "raw")]
        ImageFormat::Arw
        | ImageFormat::Cr2
        | ImageFormat::Cr3
        | ImageFormat::Crw
        | ImageFormat::Dcr
        | ImageFormat::Dng
        | ImageFormat::Erf
        | ImageFormat::Iiq
        | ImageFormat::Kdc
        | ImageFormat::Mos
        | ImageFormat::Mrw
        | ImageFormat::Nef
        | ImageFormat::Nrw
        | ImageFormat::Orf
        | ImageFormat::Pef
        | ImageFormat::Raf
        | ImageFormat::Rw2
        | ImageFormat::Sr2
        | ImageFormat::Srf
        | ImageFormat::Srw
        | ImageFormat::ThreeFr
        | ImageFormat::X3f => raw::probe(_bytes, format),
        #[cfg(not(feature = "raw"))]
        ImageFormat::Arw
        | ImageFormat::Cr2
        | ImageFormat::Cr3
        | ImageFormat::Crw
        | ImageFormat::Dcr
        | ImageFormat::Dng
        | ImageFormat::Erf
        | ImageFormat::Iiq
        | ImageFormat::Kdc
        | ImageFormat::Mos
        | ImageFormat::Mrw
        | ImageFormat::Nef
        | ImageFormat::Nrw
        | ImageFormat::Orf
        | ImageFormat::Pef
        | ImageFormat::Raf
        | ImageFormat::Rw2
        | ImageFormat::Sr2
        | ImageFormat::Srf
        | ImageFormat::Srw
        | ImageFormat::ThreeFr
        | ImageFormat::X3f => Err(Error::UnsupportedFormat(format)),
        #[cfg(feature = "avif")]
        ImageFormat::Avif => avif::probe(_bytes),
        #[cfg(not(feature = "avif"))]
        ImageFormat::Avif => Err(Error::UnsupportedFormat(format)),
        #[cfg(feature = "bmp")]
        ImageFormat::Bmp => bmp::probe(_bytes),
        #[cfg(not(feature = "bmp"))]
        ImageFormat::Bmp => Err(Error::UnsupportedFormat(format)),
        #[cfg(feature = "farbfeld")]
        ImageFormat::Farbfeld => farbfeld::probe(_bytes),
        #[cfg(not(feature = "farbfeld"))]
        ImageFormat::Farbfeld => Err(Error::UnsupportedFormat(format)),
        #[cfg(feature = "gif")]
        ImageFormat::Gif => gif::probe(_bytes),
        #[cfg(not(feature = "gif"))]
        ImageFormat::Gif => Err(Error::UnsupportedFormat(format)),
        #[cfg(feature = "hdr")]
        ImageFormat::Hdr => hdr::probe(_bytes),
        #[cfg(not(feature = "hdr"))]
        ImageFormat::Hdr => Err(Error::UnsupportedFormat(format)),
        #[cfg(feature = "heif")]
        ImageFormat::Heic | ImageFormat::Heif => heif::probe(_bytes, format),
        #[cfg(not(feature = "heif"))]
        ImageFormat::Heic | ImageFormat::Heif => Err(Error::UnsupportedFormat(format)),
        #[cfg(feature = "ico")]
        ImageFormat::Ico => ico::probe(_bytes),
        #[cfg(not(feature = "ico"))]
        ImageFormat::Ico => Err(Error::UnsupportedFormat(format)),
        #[cfg(feature = "jpeg")]
        ImageFormat::Jpeg => jpeg::probe(_bytes),
        #[cfg(not(feature = "jpeg"))]
        ImageFormat::Jpeg => Err(Error::UnsupportedFormat(format)),
        #[cfg(feature = "jxl")]
        ImageFormat::Jxl => jxl::probe(_bytes),
        #[cfg(not(feature = "jxl"))]
        ImageFormat::Jxl => Err(Error::UnsupportedFormat(format)),
        #[cfg(feature = "openexr")]
        ImageFormat::OpenExr => openexr::probe(_bytes),
        #[cfg(not(feature = "openexr"))]
        ImageFormat::OpenExr => Err(Error::UnsupportedFormat(format)),
        #[cfg(feature = "png")]
        ImageFormat::Png => png::probe(_bytes),
        #[cfg(not(feature = "png"))]
        ImageFormat::Png => Err(Error::UnsupportedFormat(format)),
        #[cfg(feature = "pnm")]
        ImageFormat::Pnm => pnm::probe(_bytes),
        #[cfg(not(feature = "pnm"))]
        ImageFormat::Pnm => Err(Error::UnsupportedFormat(format)),
        #[cfg(feature = "qoi")]
        ImageFormat::Qoi => qoi::probe(_bytes),
        #[cfg(not(feature = "qoi"))]
        ImageFormat::Qoi => Err(Error::UnsupportedFormat(format)),
        #[cfg(feature = "tga")]
        ImageFormat::Tga => tga::probe(_bytes),
        #[cfg(not(feature = "tga"))]
        ImageFormat::Tga => Err(Error::UnsupportedFormat(format)),
        #[cfg(feature = "tiff")]
        ImageFormat::Tiff => tiff::probe(_bytes),
        #[cfg(not(feature = "tiff"))]
        ImageFormat::Tiff => Err(Error::UnsupportedFormat(format)),
        #[cfg(feature = "webp")]
        ImageFormat::Webp => webp::probe(_bytes),
        #[cfg(not(feature = "webp"))]
        ImageFormat::Webp => Err(Error::UnsupportedFormat(format)),
    }
}

pub fn encode(_image: &ImageView<'_>, options: EncodeOptions, _out: &mut dyn Write) -> Result<(), Error> {
    match options {
        #[cfg(feature = "avif")]
        EncodeOptions::Avif(options) => avif::encode(_image, options, _out),
        #[cfg(feature = "bmp")]
        EncodeOptions::Bmp(options) => bmp::encode(_image, options, _out),
        #[cfg(feature = "farbfeld")]
        EncodeOptions::Farbfeld(options) => farbfeld::encode(_image, options, _out),
        #[cfg(feature = "gif")]
        EncodeOptions::Gif(options) => gif::encode(_image, options, _out),
        #[cfg(feature = "hdr")]
        EncodeOptions::Hdr(options) => hdr::encode(_image, options, _out),
        #[cfg(feature = "heif")]
        EncodeOptions::Heic(options) => heif::encode(_image, options, _out),
        #[cfg(feature = "heif")]
        EncodeOptions::Heif(options) => heif::encode_heif(_image, options, _out),
        #[cfg(feature = "ico")]
        EncodeOptions::Ico(options) => ico::encode(_image, options, _out),
        #[cfg(feature = "jpeg")]
        EncodeOptions::Jpeg(options) => jpeg::encode(_image, options, _out),
        #[cfg(feature = "jxl")]
        EncodeOptions::Jxl(options) => jxl::encode(_image, options, _out),
        #[cfg(feature = "openexr")]
        EncodeOptions::OpenExr(options) => openexr::encode(_image, options, _out),
        #[cfg(feature = "png")]
        EncodeOptions::Png(options) => png::encode(_image, options, _out),
        #[cfg(feature = "pnm")]
        EncodeOptions::Pnm(options) => pnm::encode(_image, options, _out),
        #[cfg(feature = "qoi")]
        EncodeOptions::Qoi(options) => qoi::encode(_image, options, _out),
        #[cfg(feature = "tga")]
        EncodeOptions::Tga(options) => tga::encode(_image, options, _out),
        #[cfg(feature = "tiff")]
        EncodeOptions::Tiff(options) => tiff::encode(_image, options, _out),
        #[cfg(feature = "webp")]
        EncodeOptions::Webp(options) => webp::encode(_image, options, _out),
        other => Err(Error::UnsupportedFormat(other.format())),
    }
}

pub fn encode_to_vec(image: &ImageView<'_>, options: EncodeOptions) -> Result<Vec<u8>, Error> {
    #[cfg(feature = "jxl")]
    if let EncodeOptions::Jxl(jxl_options) = options {
        return jxl::encode_to_vec(image, jxl_options);
    }
    let mut out = Vec::new();
    encode(image, options, &mut out)?;
    Ok(out)
}

pub fn probe_animation(bytes: &[u8]) -> Result<AnimationInfo, Error> {
    let format = ImageFormat::from_header(bytes).ok_or(Error::UnknownFormat)?;
    probe_animation_as(bytes, format)
}

pub fn probe_animation_as(bytes: &[u8], format: ImageFormat) -> Result<AnimationInfo, Error> {
    match format {
        #[cfg(feature = "avif")]
        ImageFormat::Avif => avif::probe_animation(bytes),
        #[cfg(feature = "gif")]
        ImageFormat::Gif => gif::probe_animation(bytes),
        #[cfg(feature = "jpeg")]
        ImageFormat::Jpeg => probe_as(bytes, format).map(single_frame_info),
        #[cfg(feature = "png")]
        ImageFormat::Png => png::probe_animation(bytes),
        #[cfg(feature = "jxl")]
        ImageFormat::Jxl => jxl::probe_animation(bytes),
        #[cfg(feature = "webp")]
        ImageFormat::Webp => webp::probe_animation(bytes),
        _ => probe_as(bytes, format).map(single_frame_info),
    }
}

pub fn decode_animation(bytes: &[u8]) -> Result<Animation, Error> {
    decode_animation_with_options(bytes, AnimationDecodeOptions::default())
}

pub fn decode_animation_with_options(bytes: &[u8], options: AnimationDecodeOptions) -> Result<Animation, Error> {
    let format = ImageFormat::from_header(bytes).ok_or(Error::UnknownFormat)?;
    decode_animation_as_with_options(bytes, format, options)
}

pub fn decode_animation_as(bytes: &[u8], format: ImageFormat) -> Result<Animation, Error> {
    decode_animation_as_with_options(bytes, format, AnimationDecodeOptions::default())
}

pub fn decode_animation_as_with_options(bytes: &[u8], format: ImageFormat, options: AnimationDecodeOptions) -> Result<Animation, Error> {
    match format {
        #[cfg(feature = "avif")]
        ImageFormat::Avif => avif::decode_animation_with_options(bytes, options),
        #[cfg(feature = "gif")]
        ImageFormat::Gif => gif::decode_animation_with_options(bytes, options),
        #[cfg(feature = "jpeg")]
        ImageFormat::Jpeg => single_frame_with_options(jpeg::decode(bytes)?, options),
        #[cfg(feature = "png")]
        ImageFormat::Png => png::decode_animation_with_options(bytes, options),
        #[cfg(feature = "jxl")]
        ImageFormat::Jxl => jxl::decode_animation_with_options(bytes, options),
        #[cfg(feature = "webp")]
        ImageFormat::Webp => webp::decode_animation_with_options(bytes, options),
        _ => single_frame_with_options(decode_as(bytes, format)?, options),
    }
}

pub fn encode_animation(_animation: &Animation, options: EncodeOptions, _out: &mut dyn Write) -> Result<(), Error> {
    match options {
        #[cfg(feature = "avif")]
        EncodeOptions::Avif(options) => avif::encode_animation(_animation, options, _out),
        #[cfg(feature = "gif")]
        EncodeOptions::Gif(options) => gif::encode_animation(_animation, options, _out),
        #[cfg(feature = "png")]
        EncodeOptions::Png(options) => png::encode_animation(_animation, options, _out),
        #[cfg(feature = "jxl")]
        EncodeOptions::Jxl(options) => jxl::encode_animation(_animation, options, _out),
        #[cfg(feature = "webp")]
        EncodeOptions::Webp(options) => webp::encode_animation(_animation, options, _out),
        other => Err(Error::UnsupportedAnimation(other.format())),
    }
}

pub fn encode_animation_to_vec(animation: &Animation, options: EncodeOptions) -> Result<Vec<u8>, Error> {
    let mut out = Vec::new();
    encode_animation(animation, options, &mut out)?;
    Ok(out)
}

#[cfg(all(any(feature = "raw", feature = "heif"), unix))]
const LIBRARY_SEARCH_DIRS: &[&str] = &["/usr/local/lib", "/opt/homebrew/lib"];
#[cfg(all(any(feature = "raw", feature = "heif"), not(unix)))]
const LIBRARY_SEARCH_DIRS: &[&str] = &[];

#[cfg(any(feature = "raw", feature = "heif"))]
pub(crate) fn load_library(names: &[&str]) -> Result<libloading::Library, String> {
    let mut candidates: Vec<String> = names.iter().map(|name| (*name).to_string()).collect();
    for dir in LIBRARY_SEARCH_DIRS {
        candidates.extend(names.iter().map(|name| format!("{dir}/{name}")));
    }
    let mut errors = Vec::with_capacity(candidates.len());
    for candidate in candidates {
        // SAFETY: these are system codec libraries and loading them runs their constructors.
        match unsafe { libloading::Library::new(&candidate) } {
            Ok(library) => return Ok(library),
            Err(error) => errors.push(format!("{candidate}: {error}")),
        }
    }
    Err(errors.join("; "))
}

#[cfg(any(feature = "raw", feature = "heif"))]
pub(crate) unsafe fn library_symbol<T: Copy>(library: &libloading::Library, name: &str) -> Result<T, String> {
    // SAFETY: the caller passes the C signature matching the named symbol.
    unsafe { library.get::<T>(name) }.map(|symbol| *symbol).map_err(|error| error.to_string())
}

// SAFETY: `fill` must initialize every byte of the provided slice before returning `Ok`.
#[cfg(any(feature = "avif", feature = "jpeg", feature = "png"))]
pub(crate) unsafe fn uninit_vec<T>(samples: usize, fill: impl FnOnce(&mut [u8]) -> Result<(), Error>) -> Result<Vec<T>, Error> {
    let mut data = Vec::<T>::new();
    data.try_reserve_exact(samples).map_err(|_| Error::Image(ukiyo_image::Error::AllocationFailed))?;
    let byte_len = samples.checked_mul(size_of::<T>()).ok_or(Error::Image(ukiyo_image::Error::Overflow))?;
    // SAFETY: the vector has reserved `samples` elements, so the pointer is valid for `byte_len` bytes.
    let bytes = unsafe { std::slice::from_raw_parts_mut(data.as_mut_ptr().cast::<u8>(), byte_len) };
    fill(bytes)?;
    // SAFETY: the caller guarantees `fill` initialized every byte before returning `Ok`.
    unsafe { data.set_len(samples) };
    Ok(data)
}

#[cfg(any(
    feature = "bmp",
    feature = "farbfeld",
    feature = "hdr",
    feature = "ico",
    feature = "openexr",
    feature = "pnm",
    feature = "qoi",
    feature = "tga",
    feature = "tiff"
))]
pub(crate) fn decode_dynamic(bytes: &[u8], source: image::ImageFormat, format: ImageFormat) -> Result<Image, Error> {
    let dynamic =
        image::load_from_memory_with_format(bytes, source).map_err(|error| Error::Decode { format, message: error.to_string() })?;
    let width = dynamic.width();
    let height = dynamic.height();
    let image = match dynamic {
        image::DynamicImage::ImageLuma8(image) => Image::from_vec(image.into_raw(), width, height, 1),
        image::DynamicImage::ImageLumaA8(image) => Image::from_vec(image.into_raw(), width, height, 2),
        image::DynamicImage::ImageRgb8(image) => Image::from_vec(image.into_raw(), width, height, 3),
        image::DynamicImage::ImageRgba8(image) => Image::from_vec(image.into_raw(), width, height, 4),
        image::DynamicImage::ImageLuma16(image) => Image::from_vec(image.into_raw(), width, height, 1),
        image::DynamicImage::ImageLumaA16(image) => Image::from_vec(image.into_raw(), width, height, 2),
        image::DynamicImage::ImageRgb16(image) => Image::from_vec(image.into_raw(), width, height, 3),
        image::DynamicImage::ImageRgba16(image) => Image::from_vec(image.into_raw(), width, height, 4),
        image::DynamicImage::ImageRgb32F(image) => Image::from_vec(image.into_raw(), width, height, 3),
        image::DynamicImage::ImageRgba32F(image) => Image::from_vec(image.into_raw(), width, height, 4),
        _ => return Err(Error::Decode { format, message: "unsupported image variant".to_string() }),
    };
    image.map_err(Error::Image)
}

#[cfg(any(
    feature = "bmp",
    feature = "farbfeld",
    feature = "hdr",
    feature = "ico",
    feature = "openexr",
    feature = "pnm",
    feature = "qoi",
    feature = "tga",
    feature = "tiff"
))]
pub(crate) fn encode_error(format: ImageFormat, error: image::ImageError) -> Error {
    Error::Encode { format, message: error.to_string() }
}

#[cfg(any(
    feature = "bmp",
    feature = "farbfeld",
    feature = "hdr",
    feature = "ico",
    feature = "openexr",
    feature = "pnm",
    feature = "qoi",
    feature = "tga",
    feature = "tiff"
))]
pub(crate) fn extended_color_type(dtype: Dtype, channels: u32) -> Result<image::ExtendedColorType, Error> {
    match (dtype, channels) {
        (Dtype::U8, 1) => Ok(image::ExtendedColorType::L8),
        (Dtype::U8, 2) => Ok(image::ExtendedColorType::La8),
        (Dtype::U8, 3) => Ok(image::ExtendedColorType::Rgb8),
        (Dtype::U8, 4) => Ok(image::ExtendedColorType::Rgba8),
        (Dtype::U16, 1) => Ok(image::ExtendedColorType::L16),
        (Dtype::U16, 2) => Ok(image::ExtendedColorType::La16),
        (Dtype::U16, 3) => Ok(image::ExtendedColorType::Rgb16),
        (Dtype::U16, 4) => Ok(image::ExtendedColorType::Rgba16),
        (Dtype::F32, 3) => Ok(image::ExtendedColorType::Rgb32F),
        (Dtype::F32, 4) => Ok(image::ExtendedColorType::Rgba32F),
        (Dtype::F64, _) => Err(Error::UnsupportedDtype(Dtype::F64)),
        (_, channels) => Err(Error::UnsupportedChannels(channels)),
    }
}

#[cfg(any(
    feature = "bmp",
    feature = "farbfeld",
    feature = "hdr",
    feature = "heif",
    feature = "ico",
    feature = "openexr",
    feature = "pnm",
    feature = "qoi",
    feature = "tga",
    feature = "tiff"
))]
pub(crate) fn convert_image(image: &ImageView<'_>, dtype: Dtype, channels: u32) -> Result<Image, Error> {
    if image.plane_count() != 1 {
        return Err(Error::UnsupportedPlanes(image.plane_count()));
    }
    if !(1..=4).contains(&channels) {
        return Err(Error::UnsupportedChannels(channels));
    }
    let converted = image.to_dtype(dtype)?;
    if converted.channels() == channels {
        return Ok(converted);
    }
    let layout = converted.layout();
    let mut target = Image::new_dims(layout.width(), layout.height(), channels, dtype)?;
    match dtype {
        Dtype::U8 => convert_channels::<u8>(&converted, &mut target)?,
        Dtype::U16 => convert_channels::<u16>(&converted, &mut target)?,
        Dtype::F32 => convert_channels::<f32>(&converted, &mut target)?,
        Dtype::F64 => convert_channels::<f64>(&converted, &mut target)?,
    }
    Ok(target)
}

#[cfg(any(
    feature = "bmp",
    feature = "farbfeld",
    feature = "hdr",
    feature = "heif",
    feature = "ico",
    feature = "openexr",
    feature = "pnm",
    feature = "qoi",
    feature = "tga",
    feature = "tiff"
))]
fn convert_channels<T: Sample>(source: &Image, target: &mut Image) -> Result<(), Error> {
    let src_channels = source.channels() as usize;
    let dst_channels = target.channels() as usize;
    let max = T::DTYPE.full_scale();
    let src_plane = source.plane::<T>()?;
    let mut dst_plane = target.plane_mut::<T>()?;
    for (src_row, dst_row) in src_plane.rows().zip(dst_plane.rows_mut()) {
        for (src, dst) in src_row.chunks_exact(src_channels).zip(dst_row.chunks_exact_mut(dst_channels)) {
            let (red, green, blue, alpha) = match src_channels {
                1 => {
                    let value = src[0].to_f64();
                    (value, value, value, max)
                }
                2 => {
                    let value = src[0].to_f64();
                    (value, value, value, src[1].to_f64())
                }
                3 => (src[0].to_f64(), src[1].to_f64(), src[2].to_f64(), max),
                _ => (src[0].to_f64(), src[1].to_f64(), src[2].to_f64(), src[3].to_f64()),
            };
            let luma = (2126.0 * red + 7152.0 * green + 722.0 * blue) / 10_000.0;
            match dst_channels {
                1 => dst[0] = T::from_f64(luma),
                2 => {
                    dst[0] = T::from_f64(luma);
                    dst[1] = T::from_f64(alpha);
                }
                3 => {
                    dst[0] = T::from_f64(red);
                    dst[1] = T::from_f64(green);
                    dst[2] = T::from_f64(blue);
                }
                _ => {
                    dst[0] = T::from_f64(red);
                    dst[1] = T::from_f64(green);
                    dst[2] = T::from_f64(blue);
                    dst[3] = T::from_f64(alpha);
                }
            }
        }
    }
    Ok(())
}
