mod py_animation;
mod py_dtype;
mod py_encode;
mod py_encoded;
mod py_image;
mod py_resize;

use pyo3::{
    Bound, PyResult, pymodule,
    types::{PyAnyMethods, PyModule, PyModuleMethods},
};

#[cfg(feature = "stub-gen")]
pub fn stub_info() -> pyo3_stub_gen::Result<pyo3_stub_gen::StubInfo> {
    let manifest_dir: &std::path::Path = env!("CARGO_MANIFEST_DIR").as_ref();
    pyo3_stub_gen::StubInfo::from_pyproject_toml(manifest_dir.join("pyproject.toml"))
}

#[pymodule]
fn ukiyo(module: &Bound<'_, PyModule>) -> PyResult<()> {
    module.add_class::<py_image::PyImageColor>()?;
    module.add_class::<py_dtype::PyDtype>()?;
    module.add_class::<py_encode::PyCompression>()?;
    module.add_class::<py_encode::PyFilter>()?;
    module.add_class::<py_encode::PyPngOptions>()?;
    module.add_class::<py_encode::PyGifOptions>()?;
    module.add_class::<py_encode::PyAvifOptions>()?;
    module.add_class::<py_encode::PyJpegOptions>()?;
    module.add_class::<py_encode::PyJxlSpeed>()?;
    module.add_class::<py_encode::PyJxlColorEncoding>()?;
    module.add_class::<py_encode::PyJxlOptions>()?;
    module.add_class::<py_encode::PyWebpImageHint>()?;
    module.add_class::<py_encode::PyWebpFilterType>()?;
    module.add_class::<py_encode::PyWebpOptions>()?;
    module.add_class::<py_encode::PyBmpOptions>()?;
    module.add_class::<py_encode::PyIcoOptions>()?;
    module.add_class::<py_encode::PyTiffOptions>()?;
    module.add_class::<py_encode::PyTgaOptions>()?;
    module.add_class::<py_encode::PyFarbfeldOptions>()?;
    module.add_class::<py_encode::PyQoiOptions>()?;
    module.add_class::<py_encode::PyPnmOptions>()?;
    module.add_class::<py_encode::PyOpenExrOptions>()?;
    module.add_class::<py_encode::PyHdrOptions>()?;
    module.add_class::<py_encode::PyHeicOptions>()?;
    module.add_class::<py_encode::PyHeifOptions>()?;
    module.add_class::<py_encode::PyEncode>()?;
    module.add_class::<py_encoded::PyEncoded>()?;
    module.add_class::<py_image::PyImage>()?;
    module.add_class::<py_resize::PyResizeAlg>()?;
    module.add_class::<py_resize::PyResizeFilter>()?;
    module.add_class::<py_resize::PyResizer>()?;
    module.add_class::<py_animation::PyAnimation>()?;
    module.add("CompressionType", module.getattr("Compression")?)?;
    module.add("FilterType", module.getattr("Filter")?)?;
    Ok(())
}

#[cfg(feature = "stub-gen")]
pyo3_stub_gen::inventory::submit! {
    pyo3_stub_gen::type_info::TypeAliasInfo {
        name: "CompressionType",
        module: "ukiyo",
        r#type: <py_encode::PyCompression as pyo3_stub_gen::PyStubType>::type_output,
        doc: "",
    }
}

#[cfg(feature = "stub-gen")]
pyo3_stub_gen::inventory::submit! {
    pyo3_stub_gen::type_info::TypeAliasInfo {
        name: "FilterType",
        module: "ukiyo",
        r#type: <py_encode::PyFilter as pyo3_stub_gen::PyStubType>::type_output,
        doc: "",
    }
}
