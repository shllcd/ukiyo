use std::mem::size_of;
use std::sync::Mutex;

use numpy::ndarray::{Array2, Array3, ArrayView, Ix2, Ix3, ShapeBuilder};
use numpy::{
    Element, IntoPyArray, PyArray, PyArrayDescrMethods, PyArrayDyn, PyArrayMethods, PyReadonlyArrayDyn, PyUntypedArray,
    PyUntypedArrayMethods, dtype,
};
use pyo3::exceptions::{PyMemoryError, PyOSError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::PyDict;
use ukiyo::image::{Dtype, Error as ImageError, Image as CoreImage, ImageView, Layout, Sample};
use ukiyo::{EncodeOptions, Error as UkiyoError, Flip, ImageFormat, Rect, Resizer, Rotation};

use crate::py_dtype::PyDtype;
use crate::py_encode::PyEncode;
use crate::py_encoded::PyEncoded;

#[cfg_attr(feature = "stub-gen", pyo3_stub_gen_derive::gen_stub_pyclass_enum)]
#[pyclass(name = "ImageColor", eq, eq_int, from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PyImageColor {
    Gray,
    Rgb,
    RgbA,
    GrayA,
    Dynamic,
}

impl PyImageColor {
    fn channels(self) -> Option<u32> {
        match self {
            Self::Gray => Some(1),
            Self::GrayA => Some(2),
            Self::Rgb => Some(3),
            Self::RgbA => Some(4),
            Self::Dynamic => None,
        }
    }
}

struct BorrowedArray {
    _owner: Py<PyAny>,
    data_addr: usize,
    layout: Layout,
}

enum Storage {
    Owned(CoreImage),
    Borrowed(BorrowedArray),
}

impl Storage {
    fn layout(&self) -> Layout {
        match self {
            Self::Owned(image) => image.layout(),
            Self::Borrowed(borrowed) => borrowed.layout,
        }
    }

    fn view_ptr(&self) -> (*const u8, Layout) {
        match self {
            Self::Owned(image) => (image.as_bytes().as_ptr(), image.layout()),
            Self::Borrowed(borrowed) => (borrowed.data_addr as *const u8, borrowed.layout),
        }
    }

    fn with_view<R>(&self, f: impl FnOnce(ImageView<'_>) -> PyResult<R>) -> PyResult<R> {
        match self {
            Self::Owned(image) => f(image.as_view()),
            Self::Borrowed(borrowed) => {
                // SAFETY: `_owner` keeps the NumPy allocation alive and `layout` was validated against its strides.
                let bytes = unsafe { std::slice::from_raw_parts(borrowed.data_addr as *const u8, borrowed.layout.required_bytes()) };
                let view = ImageView::from_bytes(bytes, borrowed.layout).map_err(image_error)?;
                f(view)
            }
        }
    }
}

#[cfg_attr(feature = "stub-gen", pyo3_stub_gen_derive::gen_stub_pyclass)]
#[pyclass(name = "Image")]
pub struct PyImage {
    storage: Storage,
    resizer: Mutex<Resizer>,
}

#[derive(Clone, Copy)]
enum Transform {
    Flip(Flip),
    Rotate(Rotation),
}

impl Transform {
    fn apply(self, view: ImageView<'_>) -> Result<CoreImage, ImageError> {
        match self {
            Self::Flip(flip) => ukiyo::flip(&view, flip),
            Self::Rotate(rotation) => ukiyo::rotate(&view, rotation),
        }
    }
}

impl PyImage {
    pub(crate) fn from_owned(image: CoreImage) -> Self {
        Self { storage: Storage::Owned(image), resizer: Mutex::new(Resizer::new()) }
    }

    pub(crate) fn to_owned_image(&self) -> PyResult<CoreImage> {
        match &self.storage {
            Storage::Owned(image) => Ok(image.clone()),
            Storage::Borrowed(_) => self.storage.with_view(|view| view.to_dtype(view.layout().dtype()).map_err(image_error)),
        }
    }

    fn encode_bytes(&self, py: Python<'_>, options: EncodeOptions) -> PyResult<Vec<u8>> {
        match &self.storage {
            Storage::Owned(image) => py
                .detach(|| {
                    let view = image.as_view();
                    ukiyo::encode_to_vec(&view, options)
                })
                .map_err(ukiyo_error),
            Storage::Borrowed(_) => self.storage.with_view(|view| ukiyo::encode_to_vec(&view, options).map_err(ukiyo_error)),
        }
    }

    fn write_with(&self, py: Python<'_>, path: &str, options: EncodeOptions) -> PyResult<()> {
        match &self.storage {
            Storage::Owned(image) => py
                .detach(|| {
                    let view = image.as_view();
                    ukiyo::write_to_file_with(path, &view, options)
                })
                .map_err(ukiyo_error),
            Storage::Borrowed(_) => self.storage.with_view(|view| ukiyo::write_to_file_with(path, &view, options).map_err(ukiyo_error)),
        }
    }

    fn transform_image(&self, py: Python<'_>, transform: Transform) -> PyResult<Self> {
        let image = match &self.storage {
            Storage::Owned(image) => py.detach(|| transform.apply(image.as_view())).map_err(image_error)?,
            Storage::Borrowed(_) => self.storage.with_view(|view| transform.apply(view).map_err(image_error))?,
        };
        Ok(Self::from_owned(image))
    }

    pub(crate) fn resize_with(
        &self,
        py: Python<'_>,
        resizer: &mut ukiyo::Resizer,
        width: u32,
        height: u32,
        options: ukiyo::ResizeOptions,
    ) -> PyResult<Self> {
        let image = match &self.storage {
            Storage::Owned(image) => py.detach(|| resizer.resize(&image.as_view(), width, height, options)).map_err(resize_error)?,
            Storage::Borrowed(_) => self.storage.with_view(|view| resizer.resize(&view, width, height, options).map_err(resize_error))?,
        };
        Ok(Self::from_owned(image))
    }

    fn convert_in_place(&mut self, py: Python<'_>, dtype: Dtype) -> PyResult<()> {
        if let Storage::Owned(image) = &mut self.storage {
            return py.detach(|| image.convert_dtype(dtype)).map_err(image_error);
        }
        if self.storage.layout().dtype() == dtype {
            return Ok(());
        }
        let converted = self.storage.with_view(|view| view.to_dtype(dtype).map_err(image_error))?;
        self.storage = Storage::Owned(converted);
        Ok(())
    }
}

#[cfg_attr(feature = "stub-gen", pyo3_stub_gen_derive::gen_stub_pymethods)]
#[cfg_attr(not(feature = "stub-gen"), pyo3_stub_gen_derive::remove_gen_stub)]
#[pymethods]
impl PyImage {
    #[new]
    #[pyo3(signature = (width, height, channels = 3, dtype = None))]
    fn new(width: u32, height: u32, channels: u32, dtype: Option<PyDtype>) -> PyResult<Self> {
        let dtype = dtype.map(Dtype::from).unwrap_or(Dtype::U8);
        let image = CoreImage::new_dims(width, height, channels, dtype).map_err(image_error)?;
        Ok(Self::from_owned(image))
    }

    #[staticmethod]
    #[pyo3(signature = (path, color = None))]
    fn from_file(py: Python<'_>, path: &str, color: Option<PyImageColor>) -> PyResult<Self> {
        let path = path.to_owned();
        let color = color.unwrap_or(PyImageColor::Dynamic);
        let image = py
            .detach(move || {
                let image = ukiyo::read_from_file(&path)?;
                apply_color(image, color).map_err(UkiyoError::Image)
            })
            .map_err(ukiyo_error)?;
        Ok(Self::from_owned(image))
    }

    #[staticmethod]
    fn decode(py: Python<'_>, #[gen_stub(override_type(type_repr = "bytes"))] data: &[u8]) -> PyResult<Self> {
        let image = py.detach(|| ukiyo::decode(data)).map_err(ukiyo_error)?;
        Ok(Self::from_owned(image))
    }

    #[staticmethod]
    #[pyo3(name = "from_numpy", signature = (array, copy = false))]
    fn from_numpy_named(
        py: Python<'_>,
        #[gen_stub(override_type(type_repr = "numpy.typing.NDArray[typing.Any]", imports = ("numpy.typing", "typing")))] array: &Bound<
            '_,
            PyAny,
        >,
        copy: bool,
    ) -> PyResult<Self> {
        Self::from_numpy(py, array, copy)
    }

    #[pyo3(signature = (copy = false))]
    #[gen_stub(override_return_type(type_repr = "numpy.typing.NDArray[typing.Any]", imports = ("numpy.typing", "typing")))]
    fn to_numpy<'py>(this: Bound<'py, Self>, copy: bool) -> PyResult<Bound<'py, PyAny>> {
        if copy {
            let py = this.py();
            let layout = this.borrow().storage.layout();
            match layout.dtype() {
                Dtype::U8 => copy_to_numpy::<u8>(py, &this, layout),
                Dtype::U16 => copy_to_numpy::<u16>(py, &this, layout),
                Dtype::F32 => copy_to_numpy::<f32>(py, &this, layout),
                Dtype::F64 => copy_to_numpy::<f64>(py, &this, layout),
            }
        } else {
            let (data, layout) = {
                let borrowed = this.borrow();
                borrowed.storage.view_ptr()
            };
            match layout.dtype() {
                Dtype::U8 => numpy_view_at::<u8>(data, 0, layout, this.into_any()),
                Dtype::U16 => numpy_view_at::<u16>(data, 0, layout, this.into_any()),
                Dtype::F32 => numpy_view_at::<f32>(data, 0, layout, this.into_any()),
                Dtype::F64 => numpy_view_at::<f64>(data, 0, layout, this.into_any()),
            }
        }
    }

    #[pyo3(signature = (path, encoder = None))]
    fn write_to_file(&self, py: Python<'_>, path: &str, encoder: Option<&PyEncode>) -> PyResult<()> {
        let options = match encoder {
            Some(encoder) => encoder.options()?,
            None => options_for_path(path)?,
        };
        self.write_with(py, path, options)
    }

    #[pyo3(signature = (encoder))]
    fn encode(&self, py: Python<'_>, encoder: &PyEncode) -> PyResult<PyEncoded> {
        let options = encoder.options()?;
        let bytes = self.encode_bytes(py, options)?;
        Ok(PyEncoded::new(bytes))
    }

    #[pyo3(signature = (encoder))]
    fn compress(&self, py: Python<'_>, encoder: &PyEncode) -> PyResult<Self> {
        let options = encoder.options()?;
        let bytes = self.encode_bytes(py, options)?;
        let image = py.detach(|| ukiyo::decode(&bytes)).map_err(ukiyo_error)?;
        Ok(Self::from_owned(image))
    }

    fn as_u8(&mut self, py: Python<'_>) -> PyResult<()> {
        self.convert_in_place(py, Dtype::U8)
    }

    fn as_u16(&mut self, py: Python<'_>) -> PyResult<()> {
        self.convert_in_place(py, Dtype::U16)
    }

    fn as_f32(&mut self, py: Python<'_>) -> PyResult<()> {
        self.convert_in_place(py, Dtype::F32)
    }

    fn as_f64(&mut self, py: Python<'_>) -> PyResult<()> {
        self.convert_in_place(py, Dtype::F64)
    }

    #[pyo3(signature = (width, height, algorithm = crate::py_resize::PyResizeAlg::Convolution, filter = crate::py_resize::PyResizeFilter::Lanczos3, use_alpha = true))]
    fn resize(
        &self,
        py: Python<'_>,
        width: u32,
        height: u32,
        algorithm: crate::py_resize::PyResizeAlg,
        filter: crate::py_resize::PyResizeFilter,
        use_alpha: bool,
    ) -> PyResult<Self> {
        let options = ukiyo::ResizeOptions { algorithm: algorithm.into_alg(filter.into()), is_alpha_used: use_alpha };
        match self.resizer.try_lock() {
            Ok(mut resizer) => self.resize_with(py, &mut resizer, width, height, options),
            Err(_) => {
                let mut resizer = Resizer::new();
                self.resize_with(py, &mut resizer, width, height, options)
            }
        }
    }

    fn crop(&self, py: Python<'_>, left: u32, top: u32, width: u32, height: u32) -> PyResult<Self> {
        let right = left.checked_add(width).ok_or(ImageError::Overflow).map_err(image_error)?;
        let bottom = top.checked_add(height).ok_or(ImageError::Overflow).map_err(image_error)?;
        let rect = Rect::new(left, top, right, bottom).map_err(image_error)?;
        let image = match &self.storage {
            Storage::Owned(image) => py.detach(|| ukiyo::crop(&image.as_view(), rect)).map_err(image_error)?,
            Storage::Borrowed(_) => self.storage.with_view(|view| ukiyo::crop(&view, rect).map_err(image_error))?,
        };
        Ok(Self::from_owned(image))
    }

    fn hflip(&self, py: Python<'_>) -> PyResult<Self> {
        self.transform_image(py, Transform::Flip(Flip::Horizontal))
    }

    fn vflip(&self, py: Python<'_>) -> PyResult<Self> {
        self.transform_image(py, Transform::Flip(Flip::Vertical))
    }

    fn rot90(&self, py: Python<'_>) -> PyResult<Self> {
        self.transform_image(py, Transform::Rotate(Rotation::Cw90))
    }

    fn rot180(&self, py: Python<'_>) -> PyResult<Self> {
        self.transform_image(py, Transform::Rotate(Rotation::Cw180))
    }

    fn rot270(&self, py: Python<'_>) -> PyResult<Self> {
        self.transform_image(py, Transform::Rotate(Rotation::Cw270))
    }

    #[getter]
    fn width(&self) -> u32 {
        self.storage.layout().width()
    }

    #[getter]
    fn height(&self) -> u32 {
        self.storage.layout().height()
    }

    #[getter]
    fn channels(&self) -> u32 {
        self.storage.layout().channels()
    }

    #[getter]
    fn dtype(&self) -> PyDtype {
        self.storage.layout().dtype().into()
    }

    #[getter]
    fn shape(&self) -> (u32, u32, u32) {
        let layout = self.storage.layout();
        (layout.height(), layout.width(), layout.channels())
    }

    #[getter]
    fn pixel_type(&self) -> &'static str {
        match self.storage.layout().dtype() {
            Dtype::U8 => "u8",
            Dtype::U16 => "u16",
            Dtype::F32 => "f32",
            Dtype::F64 => "f64",
        }
    }

    fn __repr__(&self) -> String {
        let layout = self.storage.layout();
        format!("Image(shape=({}, {}, {}))", layout.height(), layout.width(), layout.channels())
    }
}

impl PyImage {
    pub(crate) fn from_numpy(py: Python<'_>, array: &Bound<'_, PyAny>, copy: bool) -> PyResult<Self> {
        let untyped = array.cast::<PyUntypedArray>().map_err(|_| PyTypeError::new_err("expected a numpy array"))?;
        let (width, height, channels) = array_shape(untyped)?;
        let dtype = numpy_dtype(py, untyped)?;
        if copy {
            let source = if untyped.is_c_contiguous() && untyped.is_aligned() {
                array.clone()
            } else {
                let kwargs = PyDict::new(py);
                kwargs.set_item("copy", true)?;
                kwargs.set_item("order", "C")?;
                py.import("numpy")?.call_method("array", (array,), Some(&kwargs))?
            };
            return Ok(Self::from_owned(copy_from_numpy(&source, dtype, width, height, channels)?));
        }
        let borrowed = borrow_numpy(array, untyped, width, height, channels, dtype)?;
        Ok(Self { storage: Storage::Borrowed(borrowed), resizer: Mutex::new(Resizer::new()) })
    }
}

pub(crate) fn options_for_path(path: &str) -> PyResult<EncodeOptions> {
    let format = std::path::Path::new(path)
        .extension()
        .and_then(|extension| extension.to_str())
        .and_then(ImageFormat::from_extension)
        .ok_or_else(|| PyValueError::new_err(format!("cannot infer image format from {path}")))?;
    Ok(EncodeOptions::default_for(format))
}

fn apply_color(image: CoreImage, color: PyImageColor) -> Result<CoreImage, ImageError> {
    let Some(target_channels) = color.channels() else {
        return Ok(image);
    };
    if image.channels() == target_channels {
        return Ok(image);
    }
    let layout = image.layout();
    let mut target = CoreImage::new_dims(layout.width(), layout.height(), target_channels, layout.dtype())?;
    match layout.dtype() {
        Dtype::U8 => convert_channels::<u8>(&image, &mut target)?,
        Dtype::U16 => convert_channels::<u16>(&image, &mut target)?,
        Dtype::F32 => convert_channels::<f32>(&image, &mut target)?,
        Dtype::F64 => convert_channels::<f64>(&image, &mut target)?,
    }
    Ok(target)
}

fn convert_channels<T: Sample>(source: &CoreImage, target: &mut CoreImage) -> Result<(), ImageError> {
    let src_channels = source.channels() as usize;
    let target_channels = target.channels() as usize;
    let max = T::DTYPE.full_scale();
    let src_plane = source.plane::<T>()?;
    let mut dst_plane = target.plane_mut::<T>()?;
    for (src_row, dst_row) in src_plane.rows().zip(dst_plane.rows_mut()) {
        for (src, dst) in src_row.chunks_exact(src_channels).zip(dst_row.chunks_exact_mut(target_channels)) {
            let (red, green, blue, alpha) = match src_channels {
                1 => {
                    let gray = src[0].to_f64();
                    (gray, gray, gray, max)
                }
                2 => {
                    let gray = src[0].to_f64();
                    (gray, gray, gray, src[1].to_f64())
                }
                3 => (src[0].to_f64(), src[1].to_f64(), src[2].to_f64(), max),
                _ => (src[0].to_f64(), src[1].to_f64(), src[2].to_f64(), src[3].to_f64()),
            };
            let luma = (2126.0 * red + 7152.0 * green + 722.0 * blue) / 10_000.0;
            match target_channels {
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

fn array_shape(untyped: &Bound<'_, PyUntypedArray>) -> PyResult<(u32, u32, u32)> {
    let (height, width, channels) = match untyped.shape() {
        [height, width] => (*height, *width, 1usize),
        [height, width, channels] => (*height, *width, *channels),
        _ => return Err(PyValueError::new_err("expected a 2D or 3D array")),
    };
    let width = u32::try_from(width).map_err(|_| PyValueError::new_err("array width does not fit u32"))?;
    let height = u32::try_from(height).map_err(|_| PyValueError::new_err("array height does not fit u32"))?;
    let channels = u32::try_from(channels).map_err(|_| PyValueError::new_err("channel count does not fit u32"))?;
    Ok((width, height, channels))
}

fn borrow_numpy(
    array: &Bound<'_, PyAny>,
    untyped: &Bound<'_, PyUntypedArray>,
    width: u32,
    height: u32,
    channels: u32,
    dtype: Dtype,
) -> PyResult<BorrowedArray> {
    let itemsize = dtype.size();
    let row_len = (width as usize).checked_mul(channels as usize).ok_or_else(|| PyValueError::new_err("array shape overflows"))?;
    let row_bytes = row_len.checked_mul(itemsize).ok_or_else(|| PyValueError::new_err("array shape overflows"))?;
    let pixel_bytes = (channels as usize).checked_mul(itemsize).ok_or_else(|| PyValueError::new_err("array shape overflows"))?;
    let strides = untyped.strides();

    if channels > 1 && strides.get(2).copied() != Some(itemsize as isize) {
        return Err(PyValueError::new_err("array must have contiguous channels"));
    }
    if width > 1 && strides.get(1).copied() != Some(pixel_bytes as isize) {
        return Err(PyValueError::new_err("array rows must be contiguous"));
    }
    if !untyped.is_aligned() {
        return Err(PyValueError::new_err("array must be aligned"));
    }

    let stride = if height == 1 {
        row_bytes
    } else {
        let row_stride = strides[0];
        if row_stride <= 0 || row_stride % itemsize as isize != 0 {
            return Err(PyValueError::new_err("array must have a positive aligned row stride"));
        }
        let stride = usize::try_from(row_stride).map_err(|_| PyValueError::new_err("array stride overflows"))?;
        if stride < row_bytes {
            return Err(PyValueError::new_err("array rows must not overlap"));
        }
        stride
    };

    let layout = Layout::with_stride(width, height, channels, stride, dtype).map_err(image_error)?;
    if layout.required_bytes() > isize::MAX as usize {
        return Err(PyValueError::new_err("array span exceeds addressable memory"));
    }
    Ok(BorrowedArray { _owner: array.clone().unbind(), data_addr: array_data_addr(array, dtype)?, layout })
}

fn array_data_addr(array: &Bound<'_, PyAny>, dtype: Dtype) -> PyResult<usize> {
    match dtype {
        Dtype::U8 => Ok(array.cast::<PyArrayDyn<u8>>()?.data() as usize),
        Dtype::U16 => Ok(array.cast::<PyArrayDyn<u16>>()?.data() as usize),
        Dtype::F32 => Ok(array.cast::<PyArrayDyn<f32>>()?.data() as usize),
        Dtype::F64 => Ok(array.cast::<PyArrayDyn<f64>>()?.data() as usize),
    }
}

fn copy_from_numpy(array: &Bound<'_, PyAny>, dtype: Dtype, width: u32, height: u32, channels: u32) -> PyResult<CoreImage> {
    match dtype {
        Dtype::U8 => {
            let readonly = array.extract::<PyReadonlyArrayDyn<'_, u8>>()?;
            let samples = readonly.as_slice().map_err(|_| PyValueError::new_err("array must be aligned and C-contiguous"))?;
            CoreImage::from_vec(samples.to_vec(), width, height, channels).map_err(image_error)
        }
        Dtype::U16 => {
            let readonly = array.extract::<PyReadonlyArrayDyn<'_, u16>>()?;
            let samples = readonly.as_slice().map_err(|_| PyValueError::new_err("array must be aligned and C-contiguous"))?;
            CoreImage::from_vec(samples.to_vec(), width, height, channels).map_err(image_error)
        }
        Dtype::F32 => {
            let readonly = array.extract::<PyReadonlyArrayDyn<'_, f32>>()?;
            let samples = readonly.as_slice().map_err(|_| PyValueError::new_err("array must be aligned and C-contiguous"))?;
            CoreImage::from_vec(samples.to_vec(), width, height, channels).map_err(image_error)
        }
        Dtype::F64 => {
            let readonly = array.extract::<PyReadonlyArrayDyn<'_, f64>>()?;
            let samples = readonly.as_slice().map_err(|_| PyValueError::new_err("array must be aligned and C-contiguous"))?;
            CoreImage::from_vec(samples.to_vec(), width, height, channels).map_err(image_error)
        }
    }
}

fn copy_to_numpy<'py, T: Sample + Element>(py: Python<'py>, image: &Bound<'py, PyImage>, layout: Layout) -> PyResult<Bound<'py, PyAny>> {
    let height = layout.height() as usize;
    let width = layout.width() as usize;
    let channels = layout.channels() as usize;
    let capacity = height
        .checked_mul(width)
        .and_then(|samples| samples.checked_mul(channels))
        .ok_or_else(|| PyValueError::new_err("image size overflows"))?;
    let flat = {
        let py_image = image.borrow();
        py_image.storage.with_view(|view| {
            let plane = view.plane::<T>().map_err(image_error)?;
            if layout.is_contiguous() {
                Ok(plane.as_slice().to_vec())
            } else {
                let mut flat = Vec::with_capacity(capacity);
                for row in plane.rows() {
                    flat.extend_from_slice(row);
                }
                Ok(flat)
            }
        })?
    };
    if channels == 1 {
        let array = Array2::from_shape_vec((height, width), flat).map_err(|_| PyValueError::new_err("invalid image shape"))?;
        Ok(array.into_pyarray(py).into_any())
    } else {
        let array = Array3::from_shape_vec((height, width, channels), flat).map_err(|_| PyValueError::new_err("invalid image shape"))?;
        Ok(array.into_pyarray(py).into_any())
    }
}

fn numpy_dtype(py: Python<'_>, array: &Bound<'_, PyUntypedArray>) -> PyResult<Dtype> {
    let descr = array.dtype();
    if descr.is_equiv_to(&dtype::<u8>(py)) {
        Ok(Dtype::U8)
    } else if descr.is_equiv_to(&dtype::<u16>(py)) {
        Ok(Dtype::U16)
    } else if descr.is_equiv_to(&dtype::<f32>(py)) {
        Ok(Dtype::F32)
    } else if descr.is_equiv_to(&dtype::<f64>(py)) {
        Ok(Dtype::F64)
    } else {
        Err(PyTypeError::new_err(format!("unsupported numpy dtype: {descr}")))
    }
}

fn numpy_view_at<'py, T: Sample + Element>(
    data: *const u8,
    offset: usize,
    layout: Layout,
    container: Bound<'py, PyAny>,
) -> PyResult<Bound<'py, PyAny>> {
    let height = layout.height() as usize;
    let width = layout.width() as usize;
    let channels = layout.channels() as usize;
    let row_stride = layout.stride_bytes() / size_of::<T>();
    let data = data.wrapping_add(offset).cast::<T>();
    if channels == 1 {
        // SAFETY: `layout` describes `height` rows with `row_stride` elements and `container` keeps the buffer alive.
        let view = unsafe { ArrayView::<T, Ix2>::from_shape_ptr((height, width).strides((row_stride, 1)), data) };
        // SAFETY: the array borrows memory owned by the `PyImage` container.
        let array = unsafe { PyArray::<T, Ix2>::borrow_from_array(&view, container) };
        set_readonly(&array)?;
        Ok(array.into_any())
    } else {
        // SAFETY: `layout` describes `height` rows with `row_stride` elements and `container` keeps the buffer alive.
        let shape = (height, width, channels).strides((row_stride, channels, 1));
        let view = unsafe { ArrayView::<T, Ix3>::from_shape_ptr(shape, data) };
        // SAFETY: the array borrows memory owned by the `PyImage` container.
        let array = unsafe { PyArray::<T, Ix3>::borrow_from_array(&view, container) };
        set_readonly(&array)?;
        Ok(array.into_any())
    }
}

fn set_readonly<T: Element, D: numpy::ndarray::Dimension>(array: &Bound<'_, PyArray<T, D>>) -> PyResult<()> {
    array.call_method1("setflags", (false,))?;
    Ok(())
}

pub(crate) fn resize_error(error: ukiyo::ResizeError) -> PyErr {
    match error {
        ukiyo::ResizeError::Image(ImageError::AllocationFailed) => PyMemoryError::new_err(error.to_string()),
        _ => PyValueError::new_err(error.to_string()),
    }
}

pub(crate) fn image_error(error: ImageError) -> PyErr {
    match error {
        ImageError::AllocationFailed => PyMemoryError::new_err(error.to_string()),
        _ => PyValueError::new_err(error.to_string()),
    }
}

pub(crate) fn ukiyo_error(error: UkiyoError) -> PyErr {
    match error {
        UkiyoError::Io(_) => PyOSError::new_err(error.to_string()),
        UkiyoError::Image(ImageError::AllocationFailed) => PyMemoryError::new_err(error.to_string()),
        _ => PyValueError::new_err(error.to_string()),
    }
}
