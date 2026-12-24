use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use ukiyo::{Animation, Frame, Repeat};

use crate::py_dtype::PyDtype;
use crate::py_encode::PyEncode;
use crate::py_encoded::PyEncoded;
use crate::py_image::{PyImage, options_for_path, ukiyo_error};

#[cfg_attr(feature = "stub-gen", pyo3_stub_gen_derive::gen_stub_pyclass)]
#[pyclass(name = "Animation")]
pub struct PyAnimation {
    animation: Animation,
}

impl PyAnimation {
    pub(crate) fn from_owned(animation: Animation) -> Self {
        Self { animation }
    }
}

#[cfg_attr(feature = "stub-gen", pyo3_stub_gen_derive::gen_stub_pymethods)]
#[cfg_attr(not(feature = "stub-gen"), pyo3_stub_gen_derive::remove_gen_stub)]
#[pymethods]
impl PyAnimation {
    #[new]
    #[pyo3(signature = (frames, delays_ms, repeat = None))]
    fn new(frames: Vec<PyRef<'_, PyImage>>, delays_ms: Vec<u32>, repeat: Option<u32>) -> PyResult<Self> {
        if frames.len() != delays_ms.len() {
            return Err(PyValueError::new_err("frames and delays_ms must have the same length"));
        }
        let repeat = match repeat {
            None => Repeat::Infinite,
            Some(count) => {
                let count = std::num::NonZeroU32::new(count).ok_or_else(|| PyValueError::new_err("repeat must be positive"))?;
                Repeat::Finite(count)
            }
        };
        let mut owned_frames = Vec::with_capacity(frames.len());
        for (frame, delay_ms) in frames.iter().zip(delays_ms) {
            let image = frame.to_owned_image()?;
            owned_frames.push(Frame::new(image, delay_ms));
        }
        let animation = Animation::new(owned_frames, repeat).map_err(|error| ukiyo_error(error.into()))?;
        Ok(Self::from_owned(animation))
    }

    #[staticmethod]
    fn from_file(py: Python<'_>, path: &str) -> PyResult<Self> {
        let path = path.to_owned();
        let animation = py.detach(move || ukiyo::read_animation_from_file(path)).map_err(ukiyo_error)?;
        Ok(Self::from_owned(animation))
    }

    #[staticmethod]
    fn decode(py: Python<'_>, #[gen_stub(override_type(type_repr = "bytes"))] data: &[u8]) -> PyResult<Self> {
        let animation = py.detach(|| ukiyo::decode_animation(data)).map_err(ukiyo_error)?;
        Ok(Self::from_owned(animation))
    }

    #[pyo3(signature = (path, encoder = None))]
    fn write_to_file(&self, py: Python<'_>, path: &str, encoder: Option<&PyEncode>) -> PyResult<()> {
        let options = match encoder {
            Some(encoder) => encoder.options()?,
            None => options_for_path(path)?,
        };
        let animation = self.animation.clone();
        py.detach(move || ukiyo::write_animation_to_file_with(path, &animation, options)).map_err(ukiyo_error)
    }

    #[pyo3(signature = (encoder))]
    fn encode(&self, py: Python<'_>, encoder: &PyEncode) -> PyResult<PyEncoded> {
        let options = encoder.options()?;
        let animation = self.animation.clone();
        let bytes = py.detach(move || ukiyo::encode_animation_to_vec(&animation, options)).map_err(ukiyo_error)?;
        Ok(PyEncoded::new(bytes))
    }

    #[getter]
    fn frames(&self) -> Vec<PyImage> {
        self.animation.frames().iter().map(|frame| PyImage::from_owned(frame.image().clone())).collect()
    }

    #[getter]
    fn delays_ms(&self) -> Vec<u32> {
        self.animation.frames().iter().map(Frame::delay_ms).collect()
    }

    #[getter]
    fn repeat(&self) -> Option<u32> {
        match self.animation.repeat() {
            Repeat::Infinite => None,
            Repeat::Finite(count) => Some(count.get()),
        }
    }

    #[getter]
    fn frame_count(&self) -> usize {
        self.animation.frame_count()
    }

    #[getter]
    fn width(&self) -> u32 {
        self.animation.width()
    }

    #[getter]
    fn height(&self) -> u32 {
        self.animation.height()
    }

    #[getter]
    fn channels(&self) -> u32 {
        self.animation.channels()
    }

    #[getter]
    fn dtype(&self) -> PyDtype {
        self.animation.dtype().into()
    }

    #[getter]
    fn shape(&self) -> (u32, u32, u32) {
        (self.animation.height(), self.animation.width(), self.animation.channels())
    }

    fn __repr__(&self) -> String {
        let repeat = match self.animation.repeat() {
            Repeat::Infinite => "Infinite".to_string(),
            Repeat::Finite(count) => format!("Finite({})", count.get()),
        };
        format!(
            "Animation(frame_count={}, shape=({}, {}, {}), repeat={})",
            self.animation.frame_count(),
            self.animation.height(),
            self.animation.width(),
            self.animation.channels(),
            repeat
        )
    }
}
