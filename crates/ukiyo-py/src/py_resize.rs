use pyo3::prelude::*;
use ukiyo::{ResizeAlg, ResizeFilter, ResizeOptions, Resizer};

use crate::py_image::PyImage;

#[cfg_attr(feature = "stub-gen", pyo3_stub_gen_derive::gen_stub_pyclass_enum)]
#[pyclass(name = "ResizeAlg", eq, eq_int, from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PyResizeAlg {
    Nearest,
    Convolution,
    Interpolation,
}

impl PyResizeAlg {
    pub(crate) fn into_alg(self, filter: ResizeFilter) -> ResizeAlg {
        match self {
            Self::Nearest => ResizeAlg::Nearest,
            Self::Convolution => ResizeAlg::Convolution(filter),
            Self::Interpolation => ResizeAlg::Interpolation(filter),
        }
    }
}

#[cfg_attr(feature = "stub-gen", pyo3_stub_gen_derive::gen_stub_pyclass_enum)]
#[pyclass(name = "ResizeFilter", eq, eq_int, from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PyResizeFilter {
    Box,
    Bilinear,
    Hamming,
    CatmullRom,
    Mitchell,
    Gaussian,
    Spline16,
    Lanczos3,
}

impl From<PyResizeFilter> for ResizeFilter {
    fn from(filter: PyResizeFilter) -> Self {
        match filter {
            PyResizeFilter::Box => Self::Box,
            PyResizeFilter::Bilinear => Self::Bilinear,
            PyResizeFilter::Hamming => Self::Hamming,
            PyResizeFilter::CatmullRom => Self::CatmullRom,
            PyResizeFilter::Mitchell => Self::Mitchell,
            PyResizeFilter::Gaussian => Self::Gaussian,
            PyResizeFilter::Spline16 => Self::Spline16,
            PyResizeFilter::Lanczos3 => Self::Lanczos3,
        }
    }
}

#[cfg_attr(feature = "stub-gen", pyo3_stub_gen_derive::gen_stub_pyclass)]
#[pyclass(name = "Resizer")]
pub struct PyResizer {
    inner: Resizer,
}

#[cfg_attr(feature = "stub-gen", pyo3_stub_gen_derive::gen_stub_pymethods)]
#[cfg_attr(not(feature = "stub-gen"), pyo3_stub_gen_derive::remove_gen_stub)]
#[pymethods]
impl PyResizer {
    #[new]
    fn new() -> Self {
        Self { inner: Resizer::new() }
    }

    #[pyo3(signature = (image, width, height, algorithm = PyResizeAlg::Convolution, filter = PyResizeFilter::Lanczos3, use_alpha = true))]
    #[expect(clippy::too_many_arguments, reason = "pyo3 method mirrors the Python resize signature")]
    fn resize(
        &mut self,
        py: Python<'_>,
        image: &PyImage,
        width: u32,
        height: u32,
        algorithm: PyResizeAlg,
        filter: PyResizeFilter,
        use_alpha: bool,
    ) -> PyResult<PyImage> {
        let options = ResizeOptions { algorithm: algorithm.into_alg(filter.into()), is_alpha_used: use_alpha };
        image.resize_with(py, &mut self.inner, width, height, options)
    }

    fn clear_cache(&mut self) {
        self.inner.reset_internal_buffers();
    }
}
