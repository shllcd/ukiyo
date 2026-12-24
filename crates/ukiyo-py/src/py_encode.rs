use pyo3::exceptions::PyTypeError;
use pyo3::prelude::*;
use pyo3::types::PyDict;
use ukiyo::{
    AvifOptions, BmpOptions, Compression, EncodeOptions, FarbfeldOptions, Filter, GifOptions, HdrOptions, HeifOptions, IcoOptions,
    JpegOptions, JxlColorEncoding, JxlOptions, JxlSpeed, OpenExrOptions, PngOptions, PnmOptions, QoiOptions, Quality, TgaOptions,
    TiffOptions, WebpFilterType, WebpImageHint, WebpOptions,
};

use crate::py_image::ukiyo_error;

#[cfg_attr(feature = "stub-gen", pyo3_stub_gen_derive::gen_stub_pyclass_enum)]
#[pyclass(name = "Compression", eq, eq_int, from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PyCompression {
    NoCompression,
    Fastest,
    Fast,
    Balanced,
    High,
}

impl From<PyCompression> for Compression {
    fn from(value: PyCompression) -> Self {
        match value {
            PyCompression::NoCompression => Self::NoCompression,
            PyCompression::Fastest => Self::Fastest,
            PyCompression::Fast => Self::Fast,
            PyCompression::Balanced => Self::Balanced,
            PyCompression::High => Self::High,
        }
    }
}

#[cfg_attr(feature = "stub-gen", pyo3_stub_gen_derive::gen_stub_pyclass_enum)]
#[pyclass(name = "Filter", eq, eq_int, from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PyFilter {
    NoFilter,
    Sub,
    Up,
    Avg,
    Paeth,
    Adaptive,
    MinEntropy,
}

impl From<PyFilter> for Filter {
    fn from(value: PyFilter) -> Self {
        match value {
            PyFilter::NoFilter => Self::NoFilter,
            PyFilter::Sub => Self::Sub,
            PyFilter::Up => Self::Up,
            PyFilter::Avg => Self::Avg,
            PyFilter::Paeth => Self::Paeth,
            PyFilter::Adaptive => Self::Adaptive,
            PyFilter::MinEntropy => Self::MinEntropy,
        }
    }
}

#[cfg_attr(feature = "stub-gen", pyo3_stub_gen_derive::gen_stub_pyclass)]
#[pyclass(name = "PngOptions", from_py_object)]
#[derive(Clone, Copy)]
pub struct PyPngOptions {
    #[pyo3(get, set)]
    pub compression: PyCompression,
    #[pyo3(get, set)]
    pub filter: PyFilter,
}

impl Default for PyPngOptions {
    fn default() -> Self {
        Self { compression: PyCompression::Fast, filter: PyFilter::Sub }
    }
}

#[cfg_attr(feature = "stub-gen", pyo3_stub_gen_derive::gen_stub_pymethods)]
#[cfg_attr(not(feature = "stub-gen"), pyo3_stub_gen_derive::remove_gen_stub)]
#[pymethods]
impl PyPngOptions {
    #[new]
    #[pyo3(signature = (compression = None, filter = None))]
    fn new(compression: Option<PyCompression>, filter: Option<PyFilter>) -> Self {
        let default = Self::default();
        Self { compression: compression.unwrap_or(default.compression), filter: filter.unwrap_or(default.filter) }
    }
}

impl From<PyPngOptions> for PngOptions {
    fn from(value: PyPngOptions) -> Self {
        Self { compression: value.compression.into(), filter: value.filter.into() }
    }
}

#[cfg_attr(feature = "stub-gen", pyo3_stub_gen_derive::gen_stub_pyclass)]
#[pyclass(name = "GifOptions", from_py_object)]
#[derive(Clone, Copy)]
pub struct PyGifOptions {
    #[pyo3(get, set)]
    pub speed: u8,
}

impl Default for PyGifOptions {
    fn default() -> Self {
        Self { speed: GifOptions::default().speed }
    }
}

#[cfg_attr(feature = "stub-gen", pyo3_stub_gen_derive::gen_stub_pymethods)]
#[cfg_attr(not(feature = "stub-gen"), pyo3_stub_gen_derive::remove_gen_stub)]
#[pymethods]
impl PyGifOptions {
    #[new]
    #[pyo3(signature = (speed = None))]
    fn new(speed: Option<u8>) -> PyResult<Self> {
        let speed = speed.unwrap_or_else(|| Self::default().speed);
        if !(1..=30).contains(&speed) {
            return Err(ukiyo_error(ukiyo::Error::InvalidGifSpeed(speed)));
        }
        Ok(Self { speed })
    }
}

impl PyGifOptions {
    fn options(self) -> PyResult<GifOptions> {
        if !(1..=30).contains(&self.speed) {
            return Err(ukiyo_error(ukiyo::Error::InvalidGifSpeed(self.speed)));
        }
        Ok(GifOptions { speed: self.speed })
    }
}

#[cfg_attr(feature = "stub-gen", pyo3_stub_gen_derive::gen_stub_pyclass)]
#[pyclass(name = "AvifOptions", from_py_object)]
#[derive(Clone, Copy)]
pub struct PyAvifOptions {
    #[pyo3(get, set)]
    pub quality: u8,
    #[pyo3(get, set)]
    pub speed: u8,
}

impl Default for PyAvifOptions {
    fn default() -> Self {
        let options = AvifOptions::default();
        Self { quality: options.quality.value(), speed: options.speed }
    }
}

#[cfg_attr(feature = "stub-gen", pyo3_stub_gen_derive::gen_stub_pymethods)]
#[cfg_attr(not(feature = "stub-gen"), pyo3_stub_gen_derive::remove_gen_stub)]
#[pymethods]
impl PyAvifOptions {
    #[new]
    #[pyo3(signature = (quality = None, speed = None))]
    fn new(quality: Option<u8>, speed: Option<u8>) -> PyResult<Self> {
        let default = Self::default();
        let quality = quality.unwrap_or(default.quality);
        let speed = speed.unwrap_or(default.speed);
        Quality::new(quality).map_err(ukiyo_error)?;
        if speed > 10 {
            return Err(ukiyo_error(ukiyo::Error::InvalidAvifSpeed(speed)));
        }
        Ok(Self { quality, speed })
    }
}

impl PyAvifOptions {
    fn options(self) -> PyResult<AvifOptions> {
        if self.speed > 10 {
            return Err(ukiyo_error(ukiyo::Error::InvalidAvifSpeed(self.speed)));
        }
        Ok(AvifOptions { quality: Quality::new(self.quality).map_err(ukiyo_error)?, speed: self.speed })
    }
}

#[cfg_attr(feature = "stub-gen", pyo3_stub_gen_derive::gen_stub_pyclass)]
#[pyclass(name = "JpegOptions", from_py_object)]
#[derive(Clone, Copy)]
pub struct PyJpegOptions {
    #[pyo3(get, set)]
    pub quality: u8,
}

impl Default for PyJpegOptions {
    fn default() -> Self {
        Self { quality: JpegOptions::default().quality().value() }
    }
}

#[cfg_attr(feature = "stub-gen", pyo3_stub_gen_derive::gen_stub_pymethods)]
#[cfg_attr(not(feature = "stub-gen"), pyo3_stub_gen_derive::remove_gen_stub)]
#[pymethods]
impl PyJpegOptions {
    #[new]
    #[pyo3(signature = (quality = None))]
    fn new(quality: Option<u8>) -> PyResult<Self> {
        let quality = quality.unwrap_or_else(|| JpegOptions::default().quality().value());
        Quality::new(quality).map_err(ukiyo_error)?;
        Ok(Self { quality })
    }
}

impl PyJpegOptions {
    fn options(self) -> PyResult<JpegOptions> {
        Ok(JpegOptions::new(Quality::new(self.quality).map_err(ukiyo_error)?))
    }
}

#[cfg_attr(feature = "stub-gen", pyo3_stub_gen_derive::gen_stub_pyclass_enum)]
#[pyclass(name = "JxlSpeed", eq, eq_int, from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PyJxlSpeed {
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

impl From<PyJxlSpeed> for JxlSpeed {
    fn from(value: PyJxlSpeed) -> Self {
        match value {
            PyJxlSpeed::Lightning => Self::Lightning,
            PyJxlSpeed::Thunder => Self::Thunder,
            PyJxlSpeed::Falcon => Self::Falcon,
            PyJxlSpeed::Cheetah => Self::Cheetah,
            PyJxlSpeed::Hare => Self::Hare,
            PyJxlSpeed::Wombat => Self::Wombat,
            PyJxlSpeed::Squirrel => Self::Squirrel,
            PyJxlSpeed::Kitten => Self::Kitten,
            PyJxlSpeed::Tortoise => Self::Tortoise,
            PyJxlSpeed::Glacier => Self::Glacier,
        }
    }
}

#[cfg_attr(feature = "stub-gen", pyo3_stub_gen_derive::gen_stub_pyclass_enum)]
#[pyclass(name = "JxlColorEncoding", eq, eq_int, from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PyJxlColorEncoding {
    Auto,
    Srgb,
    LinearSrgb,
}

impl From<PyJxlColorEncoding> for JxlColorEncoding {
    fn from(value: PyJxlColorEncoding) -> Self {
        match value {
            PyJxlColorEncoding::Auto => Self::Auto,
            PyJxlColorEncoding::Srgb => Self::Srgb,
            PyJxlColorEncoding::LinearSrgb => Self::LinearSrgb,
        }
    }
}

#[cfg_attr(feature = "stub-gen", pyo3_stub_gen_derive::gen_stub_pyclass)]
#[pyclass(name = "JxlOptions", from_py_object)]
#[derive(Clone, Copy)]
pub struct PyJxlOptions {
    #[pyo3(get, set)]
    pub speed: PyJxlSpeed,
    #[pyo3(get, set)]
    pub quality: u8,
    #[pyo3(get, set)]
    pub decoding_speed: u8,
    #[pyo3(get, set)]
    pub is_container: bool,
    #[pyo3(get, set)]
    pub is_original_profile_used: bool,
    #[pyo3(get, set)]
    pub color_encoding: PyJxlColorEncoding,
    #[pyo3(get, set)]
    pub target_intensity_nits: Option<f32>,
}

impl Default for PyJxlOptions {
    fn default() -> Self {
        let options = JxlOptions::default();
        Self {
            speed: PyJxlSpeed::Lightning,
            quality: options.quality.value(),
            decoding_speed: options.decoding_speed,
            is_container: options.is_container,
            is_original_profile_used: options.is_original_profile_used,
            color_encoding: PyJxlColorEncoding::Auto,
            target_intensity_nits: options.target_intensity_nits,
        }
    }
}

#[cfg_attr(feature = "stub-gen", pyo3_stub_gen_derive::gen_stub_pymethods)]
#[cfg_attr(not(feature = "stub-gen"), pyo3_stub_gen_derive::remove_gen_stub)]
#[pymethods]
impl PyJxlOptions {
    #[new]
    #[pyo3(signature = (speed = None, quality = None, decoding_speed = 0, is_container = false, is_original_profile_used = false, color_encoding = None, target_intensity_nits = None))]
    fn new(
        speed: Option<PyJxlSpeed>,
        quality: Option<u8>,
        decoding_speed: u8,
        is_container: bool,
        is_original_profile_used: bool,
        color_encoding: Option<PyJxlColorEncoding>,
        target_intensity_nits: Option<f32>,
    ) -> PyResult<Self> {
        let default = Self::default();
        let quality = quality.unwrap_or(default.quality);
        Quality::new(quality).map_err(ukiyo_error)?;
        Ok(Self {
            speed: speed.unwrap_or(default.speed),
            quality,
            decoding_speed,
            is_container,
            is_original_profile_used,
            color_encoding: color_encoding.unwrap_or(default.color_encoding),
            target_intensity_nits,
        })
    }
}

impl PyJxlOptions {
    fn options(self) -> PyResult<JxlOptions> {
        Ok(JxlOptions {
            speed: self.speed.into(),
            quality: Quality::new(self.quality).map_err(ukiyo_error)?,
            decoding_speed: self.decoding_speed,
            is_container: self.is_container,
            is_original_profile_used: self.is_original_profile_used,
            color_encoding: self.color_encoding.into(),
            target_intensity_nits: self.target_intensity_nits,
        })
    }
}

#[cfg_attr(feature = "stub-gen", pyo3_stub_gen_derive::gen_stub_pyclass_enum)]
#[pyclass(name = "WebpImageHint", eq, eq_int, from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PyWebpImageHint {
    Default,
    Picture,
    Photo,
    Graph,
}

impl From<PyWebpImageHint> for WebpImageHint {
    fn from(value: PyWebpImageHint) -> Self {
        match value {
            PyWebpImageHint::Default => Self::Default,
            PyWebpImageHint::Picture => Self::Picture,
            PyWebpImageHint::Photo => Self::Photo,
            PyWebpImageHint::Graph => Self::Graph,
        }
    }
}

impl From<WebpImageHint> for PyWebpImageHint {
    fn from(value: WebpImageHint) -> Self {
        match value {
            WebpImageHint::Default => Self::Default,
            WebpImageHint::Picture => Self::Picture,
            WebpImageHint::Photo => Self::Photo,
            WebpImageHint::Graph => Self::Graph,
        }
    }
}

#[cfg_attr(feature = "stub-gen", pyo3_stub_gen_derive::gen_stub_pyclass_enum)]
#[pyclass(name = "WebpFilterType", eq, eq_int, from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PyWebpFilterType {
    Simple,
    Strong,
}

impl From<PyWebpFilterType> for WebpFilterType {
    fn from(value: PyWebpFilterType) -> Self {
        match value {
            PyWebpFilterType::Simple => Self::Simple,
            PyWebpFilterType::Strong => Self::Strong,
        }
    }
}

impl From<WebpFilterType> for PyWebpFilterType {
    fn from(value: WebpFilterType) -> Self {
        match value {
            WebpFilterType::Simple => Self::Simple,
            WebpFilterType::Strong => Self::Strong,
        }
    }
}

#[cfg_attr(feature = "stub-gen", pyo3_stub_gen_derive::gen_stub_pyclass)]
#[pyclass(name = "WebpOptions", from_py_object)]
#[derive(Clone, Copy)]
pub struct PyWebpOptions {
    #[pyo3(get, set)]
    pub quality: u8,
    #[pyo3(get, set)]
    pub lossless: bool,
    #[pyo3(get, set)]
    pub method: u8,
    #[pyo3(get, set)]
    pub image_hint: PyWebpImageHint,
    #[pyo3(get, set)]
    pub target_size: u32,
    #[pyo3(get, set)]
    pub target_psnr: f32,
    #[pyo3(get, set)]
    pub segments: u8,
    #[pyo3(get, set)]
    pub sns_strength: u8,
    #[pyo3(get, set)]
    pub filter_strength: u8,
    #[pyo3(get, set)]
    pub filter_sharpness: u8,
    #[pyo3(get, set)]
    pub filter_type: PyWebpFilterType,
    #[pyo3(get, set)]
    pub autofilter: bool,
    #[pyo3(get, set)]
    pub alpha_compression: bool,
    #[pyo3(get, set)]
    pub alpha_filtering: u8,
    #[pyo3(get, set)]
    pub alpha_quality: u8,
    #[pyo3(get, set)]
    pub pass: u8,
    #[pyo3(get, set)]
    pub show_compressed: bool,
    #[pyo3(get, set)]
    pub preprocessing: u8,
    #[pyo3(get, set)]
    pub partitions: u8,
    #[pyo3(get, set)]
    pub partition_limit: u8,
    #[pyo3(get, set)]
    pub emulate_jpeg_size: bool,
    #[pyo3(get, set)]
    pub thread_level: bool,
    #[pyo3(get, set)]
    pub low_memory: bool,
    #[pyo3(get, set)]
    pub near_lossless: u8,
    #[pyo3(get, set)]
    pub exact: bool,
    #[pyo3(get, set)]
    pub use_delta_palette: bool,
    #[pyo3(get, set)]
    pub use_sharp_yuv: bool,
    #[pyo3(get, set)]
    pub qmin: u8,
    #[pyo3(get, set)]
    pub qmax: u8,
}

impl Default for PyWebpOptions {
    fn default() -> Self {
        let options = WebpOptions::default();
        Self {
            quality: options.quality.value(),
            lossless: options.lossless,
            method: options.method,
            image_hint: options.image_hint.into(),
            target_size: options.target_size,
            target_psnr: options.target_psnr,
            segments: options.segments,
            sns_strength: options.sns_strength,
            filter_strength: options.filter_strength,
            filter_sharpness: options.filter_sharpness,
            filter_type: options.filter_type.into(),
            autofilter: options.autofilter,
            alpha_compression: options.alpha_compression,
            alpha_filtering: options.alpha_filtering,
            alpha_quality: options.alpha_quality,
            pass: options.pass,
            show_compressed: options.show_compressed,
            preprocessing: options.preprocessing,
            partitions: options.partitions,
            partition_limit: options.partition_limit,
            emulate_jpeg_size: options.emulate_jpeg_size,
            thread_level: options.thread_level,
            low_memory: options.low_memory,
            near_lossless: options.near_lossless,
            exact: options.exact,
            use_delta_palette: options.use_delta_palette,
            use_sharp_yuv: options.use_sharp_yuv,
            qmin: options.qmin,
            qmax: options.qmax,
        }
    }
}

#[cfg_attr(feature = "stub-gen", pyo3_stub_gen_derive::gen_stub_pymethods)]
#[cfg_attr(not(feature = "stub-gen"), pyo3_stub_gen_derive::remove_gen_stub)]
#[pymethods]
impl PyWebpOptions {
    #[new]
    #[pyo3(signature = (**kwargs))]
    fn new(
        #[gen_stub(override_type(type_repr = "typing.Any", imports = ("typing",)))] kwargs: Option<&Bound<'_, PyDict>>,
    ) -> PyResult<Self> {
        let mut options = Self::default();
        let Some(kwargs) = kwargs else {
            return Ok(options);
        };
        for (key, value) in kwargs.iter() {
            let key = key.extract::<String>()?;
            match key.as_str() {
                "quality" => options.quality = value.extract()?,
                "lossless" => options.lossless = value.extract()?,
                "method" => options.method = value.extract()?,
                "image_hint" => options.image_hint = value.extract()?,
                "target_size" => options.target_size = value.extract()?,
                "target_psnr" => options.target_psnr = value.extract()?,
                "segments" => options.segments = value.extract()?,
                "sns_strength" => options.sns_strength = value.extract()?,
                "filter_strength" => options.filter_strength = value.extract()?,
                "filter_sharpness" => options.filter_sharpness = value.extract()?,
                "filter_type" => options.filter_type = value.extract()?,
                "autofilter" => options.autofilter = value.extract()?,
                "alpha_compression" => options.alpha_compression = value.extract()?,
                "alpha_filtering" => options.alpha_filtering = value.extract()?,
                "alpha_quality" => options.alpha_quality = value.extract()?,
                "pass" => options.pass = value.extract()?,
                "show_compressed" => options.show_compressed = value.extract()?,
                "preprocessing" => options.preprocessing = value.extract()?,
                "partitions" => options.partitions = value.extract()?,
                "partition_limit" => options.partition_limit = value.extract()?,
                "emulate_jpeg_size" => options.emulate_jpeg_size = value.extract()?,
                "thread_level" => options.thread_level = value.extract()?,
                "low_memory" => options.low_memory = value.extract()?,
                "near_lossless" => options.near_lossless = value.extract()?,
                "exact" => options.exact = value.extract()?,
                "use_delta_palette" => options.use_delta_palette = value.extract()?,
                "use_sharp_yuv" => options.use_sharp_yuv = value.extract()?,
                "qmin" => options.qmin = value.extract()?,
                "qmax" => options.qmax = value.extract()?,
                other => return Err(PyTypeError::new_err(format!("unexpected keyword argument '{other}'"))),
            }
        }
        Quality::new(options.quality).map_err(ukiyo_error)?;
        Ok(options)
    }
}

impl PyWebpOptions {
    fn options(self) -> PyResult<WebpOptions> {
        Ok(WebpOptions {
            quality: Quality::new(self.quality).map_err(ukiyo_error)?,
            lossless: self.lossless,
            method: self.method,
            image_hint: self.image_hint.into(),
            target_size: self.target_size,
            target_psnr: self.target_psnr,
            segments: self.segments,
            sns_strength: self.sns_strength,
            filter_strength: self.filter_strength,
            filter_sharpness: self.filter_sharpness,
            filter_type: self.filter_type.into(),
            autofilter: self.autofilter,
            alpha_compression: self.alpha_compression,
            alpha_filtering: self.alpha_filtering,
            alpha_quality: self.alpha_quality,
            pass: self.pass,
            show_compressed: self.show_compressed,
            preprocessing: self.preprocessing,
            partitions: self.partitions,
            partition_limit: self.partition_limit,
            emulate_jpeg_size: self.emulate_jpeg_size,
            thread_level: self.thread_level,
            low_memory: self.low_memory,
            near_lossless: self.near_lossless,
            exact: self.exact,
            use_delta_palette: self.use_delta_palette,
            use_sharp_yuv: self.use_sharp_yuv,
            qmin: self.qmin,
            qmax: self.qmax,
        })
    }
}

#[cfg_attr(feature = "stub-gen", pyo3_stub_gen_derive::gen_stub_pyclass)]
#[pyclass(name = "BmpOptions", from_py_object)]
#[derive(Clone, Copy, Default)]
pub struct PyBmpOptions;

#[cfg_attr(feature = "stub-gen", pyo3_stub_gen_derive::gen_stub_pymethods)]
#[cfg_attr(not(feature = "stub-gen"), pyo3_stub_gen_derive::remove_gen_stub)]
#[pymethods]
impl PyBmpOptions {
    #[new]
    fn new() -> Self {
        Self
    }
}

impl From<PyBmpOptions> for BmpOptions {
    fn from(_: PyBmpOptions) -> Self {
        Self
    }
}

#[cfg_attr(feature = "stub-gen", pyo3_stub_gen_derive::gen_stub_pyclass)]
#[pyclass(name = "IcoOptions", from_py_object)]
#[derive(Clone, Copy, Default)]
pub struct PyIcoOptions;

#[cfg_attr(feature = "stub-gen", pyo3_stub_gen_derive::gen_stub_pymethods)]
#[cfg_attr(not(feature = "stub-gen"), pyo3_stub_gen_derive::remove_gen_stub)]
#[pymethods]
impl PyIcoOptions {
    #[new]
    fn new() -> Self {
        Self
    }
}

impl From<PyIcoOptions> for IcoOptions {
    fn from(_: PyIcoOptions) -> Self {
        Self
    }
}

#[cfg_attr(feature = "stub-gen", pyo3_stub_gen_derive::gen_stub_pyclass)]
#[pyclass(name = "TiffOptions", from_py_object)]
#[derive(Clone, Copy, Default)]
pub struct PyTiffOptions;

#[cfg_attr(feature = "stub-gen", pyo3_stub_gen_derive::gen_stub_pymethods)]
#[cfg_attr(not(feature = "stub-gen"), pyo3_stub_gen_derive::remove_gen_stub)]
#[pymethods]
impl PyTiffOptions {
    #[new]
    fn new() -> Self {
        Self
    }
}

impl From<PyTiffOptions> for TiffOptions {
    fn from(_: PyTiffOptions) -> Self {
        Self
    }
}

#[cfg_attr(feature = "stub-gen", pyo3_stub_gen_derive::gen_stub_pyclass)]
#[pyclass(name = "TgaOptions", from_py_object)]
#[derive(Clone, Copy, Default)]
pub struct PyTgaOptions;

#[cfg_attr(feature = "stub-gen", pyo3_stub_gen_derive::gen_stub_pymethods)]
#[cfg_attr(not(feature = "stub-gen"), pyo3_stub_gen_derive::remove_gen_stub)]
#[pymethods]
impl PyTgaOptions {
    #[new]
    fn new() -> Self {
        Self
    }
}

impl From<PyTgaOptions> for TgaOptions {
    fn from(_: PyTgaOptions) -> Self {
        Self
    }
}

#[cfg_attr(feature = "stub-gen", pyo3_stub_gen_derive::gen_stub_pyclass)]
#[pyclass(name = "FarbfeldOptions", from_py_object)]
#[derive(Clone, Copy, Default)]
pub struct PyFarbfeldOptions;

#[cfg_attr(feature = "stub-gen", pyo3_stub_gen_derive::gen_stub_pymethods)]
#[cfg_attr(not(feature = "stub-gen"), pyo3_stub_gen_derive::remove_gen_stub)]
#[pymethods]
impl PyFarbfeldOptions {
    #[new]
    fn new() -> Self {
        Self
    }
}

impl From<PyFarbfeldOptions> for FarbfeldOptions {
    fn from(_: PyFarbfeldOptions) -> Self {
        Self
    }
}

#[cfg_attr(feature = "stub-gen", pyo3_stub_gen_derive::gen_stub_pyclass)]
#[pyclass(name = "QoiOptions", from_py_object)]
#[derive(Clone, Copy, Default)]
pub struct PyQoiOptions;

#[cfg_attr(feature = "stub-gen", pyo3_stub_gen_derive::gen_stub_pymethods)]
#[cfg_attr(not(feature = "stub-gen"), pyo3_stub_gen_derive::remove_gen_stub)]
#[pymethods]
impl PyQoiOptions {
    #[new]
    fn new() -> Self {
        Self
    }
}

impl From<PyQoiOptions> for QoiOptions {
    fn from(_: PyQoiOptions) -> Self {
        Self
    }
}

#[cfg_attr(feature = "stub-gen", pyo3_stub_gen_derive::gen_stub_pyclass)]
#[pyclass(name = "PnmOptions", from_py_object)]
#[derive(Clone, Copy, Default)]
pub struct PyPnmOptions;

#[cfg_attr(feature = "stub-gen", pyo3_stub_gen_derive::gen_stub_pymethods)]
#[cfg_attr(not(feature = "stub-gen"), pyo3_stub_gen_derive::remove_gen_stub)]
#[pymethods]
impl PyPnmOptions {
    #[new]
    fn new() -> Self {
        Self
    }
}

impl From<PyPnmOptions> for PnmOptions {
    fn from(_: PyPnmOptions) -> Self {
        Self
    }
}

#[cfg_attr(feature = "stub-gen", pyo3_stub_gen_derive::gen_stub_pyclass)]
#[pyclass(name = "OpenExrOptions", from_py_object)]
#[derive(Clone, Copy, Default)]
pub struct PyOpenExrOptions;

#[cfg_attr(feature = "stub-gen", pyo3_stub_gen_derive::gen_stub_pymethods)]
#[cfg_attr(not(feature = "stub-gen"), pyo3_stub_gen_derive::remove_gen_stub)]
#[pymethods]
impl PyOpenExrOptions {
    #[new]
    fn new() -> Self {
        Self
    }
}

impl From<PyOpenExrOptions> for OpenExrOptions {
    fn from(_: PyOpenExrOptions) -> Self {
        Self
    }
}

#[cfg_attr(feature = "stub-gen", pyo3_stub_gen_derive::gen_stub_pyclass)]
#[pyclass(name = "HdrOptions", from_py_object)]
#[derive(Clone, Copy, Default)]
pub struct PyHdrOptions;

#[cfg_attr(feature = "stub-gen", pyo3_stub_gen_derive::gen_stub_pymethods)]
#[cfg_attr(not(feature = "stub-gen"), pyo3_stub_gen_derive::remove_gen_stub)]
#[pymethods]
impl PyHdrOptions {
    #[new]
    fn new() -> Self {
        Self
    }
}

impl From<PyHdrOptions> for HdrOptions {
    fn from(_: PyHdrOptions) -> Self {
        Self
    }
}

#[cfg_attr(feature = "stub-gen", pyo3_stub_gen_derive::gen_stub_pyclass)]
#[pyclass(name = "HeicOptions", from_py_object)]
#[derive(Clone, Copy)]
pub struct PyHeicOptions {
    #[pyo3(get, set)]
    pub quality: u8,
    #[pyo3(get, set)]
    pub lossless: bool,
}

impl Default for PyHeicOptions {
    fn default() -> Self {
        let options = HeifOptions::default();
        Self { quality: options.quality.value(), lossless: options.lossless }
    }
}

#[cfg_attr(feature = "stub-gen", pyo3_stub_gen_derive::gen_stub_pymethods)]
#[cfg_attr(not(feature = "stub-gen"), pyo3_stub_gen_derive::remove_gen_stub)]
#[pymethods]
impl PyHeicOptions {
    #[new]
    #[pyo3(signature = (quality = None, lossless = None))]
    fn new(quality: Option<u8>, lossless: Option<bool>) -> PyResult<Self> {
        let default = Self::default();
        let quality = quality.unwrap_or(default.quality);
        Quality::new(quality).map_err(ukiyo_error)?;
        Ok(Self { quality, lossless: lossless.unwrap_or(default.lossless) })
    }
}

impl PyHeicOptions {
    fn options(self) -> PyResult<HeifOptions> {
        Ok(HeifOptions { quality: Quality::new(self.quality).map_err(ukiyo_error)?, lossless: self.lossless })
    }
}

#[cfg_attr(feature = "stub-gen", pyo3_stub_gen_derive::gen_stub_pyclass)]
#[pyclass(name = "HeifOptions", from_py_object)]
#[derive(Clone, Copy)]
pub struct PyHeifOptions {
    #[pyo3(get, set)]
    pub quality: u8,
    #[pyo3(get, set)]
    pub lossless: bool,
}

impl Default for PyHeifOptions {
    fn default() -> Self {
        let options = HeifOptions::default();
        Self { quality: options.quality.value(), lossless: options.lossless }
    }
}

#[cfg_attr(feature = "stub-gen", pyo3_stub_gen_derive::gen_stub_pymethods)]
#[cfg_attr(not(feature = "stub-gen"), pyo3_stub_gen_derive::remove_gen_stub)]
#[pymethods]
impl PyHeifOptions {
    #[new]
    #[pyo3(signature = (quality = None, lossless = None))]
    fn new(quality: Option<u8>, lossless: Option<bool>) -> PyResult<Self> {
        let default = Self::default();
        let quality = quality.unwrap_or(default.quality);
        Quality::new(quality).map_err(ukiyo_error)?;
        Ok(Self { quality, lossless: lossless.unwrap_or(default.lossless) })
    }
}

impl PyHeifOptions {
    fn options(self) -> PyResult<HeifOptions> {
        Ok(HeifOptions { quality: Quality::new(self.quality).map_err(ukiyo_error)?, lossless: self.lossless })
    }
}

#[cfg_attr(feature = "stub-gen", pyo3_stub_gen_derive::gen_stub_pyclass_complex_enum)]
#[pyclass(name = "Encode")]
pub enum PyEncode {
    Png(PyPngOptions),
    Gif(PyGifOptions),
    Avif(PyAvifOptions),
    Jpeg(PyJpegOptions),
    Jxl(PyJxlOptions),
    Webp(PyWebpOptions),
    Bmp(PyBmpOptions),
    Ico(PyIcoOptions),
    Tiff(PyTiffOptions),
    Tga(PyTgaOptions),
    Farbfeld(PyFarbfeldOptions),
    Qoi(PyQoiOptions),
    Pnm(PyPnmOptions),
    OpenExr(PyOpenExrOptions),
    Hdr(PyHdrOptions),
    Heic(PyHeicOptions),
    Heif(PyHeifOptions),
}

impl PyEncode {
    pub(crate) fn options(&self) -> PyResult<EncodeOptions> {
        match self {
            Self::Png(options) => Ok(EncodeOptions::Png((*options).into())),
            Self::Gif(options) => Ok(EncodeOptions::Gif(options.options()?)),
            Self::Avif(options) => Ok(EncodeOptions::Avif(options.options()?)),
            Self::Jpeg(options) => Ok(EncodeOptions::Jpeg(options.options()?)),
            Self::Jxl(options) => Ok(EncodeOptions::Jxl(options.options()?)),
            Self::Webp(options) => Ok(EncodeOptions::Webp(options.options()?)),
            Self::Bmp(options) => Ok(EncodeOptions::Bmp((*options).into())),
            Self::Ico(options) => Ok(EncodeOptions::Ico((*options).into())),
            Self::Tiff(options) => Ok(EncodeOptions::Tiff((*options).into())),
            Self::Tga(options) => Ok(EncodeOptions::Tga((*options).into())),
            Self::Farbfeld(options) => Ok(EncodeOptions::Farbfeld((*options).into())),
            Self::Qoi(options) => Ok(EncodeOptions::Qoi((*options).into())),
            Self::Pnm(options) => Ok(EncodeOptions::Pnm((*options).into())),
            Self::OpenExr(options) => Ok(EncodeOptions::OpenExr((*options).into())),
            Self::Hdr(options) => Ok(EncodeOptions::Hdr((*options).into())),
            Self::Heic(options) => Ok(EncodeOptions::Heic(options.options()?)),
            Self::Heif(options) => Ok(EncodeOptions::Heif(options.options()?)),
        }
    }
}
