use numpy::PyArray1;
use pyo3::exceptions::PyOSError;
use pyo3::prelude::*;

use crate::py_animation::PyAnimation;
use crate::py_image::{PyImage, ukiyo_error};

#[cfg_attr(feature = "stub-gen", pyo3_stub_gen_derive::gen_stub_pyclass)]
#[pyclass(name = "Encoded")]
pub struct PyEncoded {
    bytes: Vec<u8>,
}

impl PyEncoded {
    pub(crate) fn new(bytes: Vec<u8>) -> Self {
        Self { bytes }
    }
}

#[cfg_attr(feature = "stub-gen", pyo3_stub_gen_derive::gen_stub_pymethods)]
#[cfg_attr(not(feature = "stub-gen"), pyo3_stub_gen_derive::remove_gen_stub)]
#[pymethods]
impl PyEncoded {
    fn decode(&self, py: Python<'_>) -> PyResult<PyImage> {
        let image = py.detach(|| ukiyo::decode(&self.bytes)).map_err(ukiyo_error)?;
        Ok(PyImage::from_owned(image))
    }

    fn decode_animation(&self, py: Python<'_>) -> PyResult<PyAnimation> {
        let animation = py.detach(|| ukiyo::decode_animation(&self.bytes)).map_err(ukiyo_error)?;
        Ok(PyAnimation::from_owned(animation))
    }

    #[gen_stub(override_return_type(type_repr = "numpy.typing.NDArray[numpy.uint8]", imports = ("numpy", "numpy.typing")))]
    fn to_numpy<'py>(&self, py: Python<'py>) -> Bound<'py, PyAny> {
        PyArray1::from_slice(py, &self.bytes).into_any()
    }

    fn write_to_file(&self, py: Python<'_>, path: &str) -> PyResult<()> {
        py.detach(|| std::fs::write(path, &self.bytes)).map_err(|error| PyOSError::new_err(format!("failed to write {path}: {error}")))
    }
}
