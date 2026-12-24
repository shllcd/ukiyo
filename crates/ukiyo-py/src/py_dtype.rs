use pyo3::prelude::*;
use ukiyo::image::Dtype;

#[cfg_attr(feature = "stub-gen", pyo3_stub_gen_derive::gen_stub_pyclass_enum)]
#[pyclass(name = "Dtype", eq, eq_int, from_py_object)]
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum PyDtype {
    U8,
    U16,
    F32,
    F64,
}

impl From<Dtype> for PyDtype {
    fn from(dtype: Dtype) -> Self {
        match dtype {
            Dtype::U8 => Self::U8,
            Dtype::U16 => Self::U16,
            Dtype::F32 => Self::F32,
            Dtype::F64 => Self::F64,
        }
    }
}

impl From<PyDtype> for Dtype {
    fn from(dtype: PyDtype) -> Self {
        match dtype {
            PyDtype::U8 => Self::U8,
            PyDtype::U16 => Self::U16,
            PyDtype::F32 => Self::F32,
            PyDtype::F64 => Self::F64,
        }
    }
}
