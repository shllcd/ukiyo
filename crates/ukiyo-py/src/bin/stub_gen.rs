use pyo3_stub_gen::Result;

fn main() -> Result<()> {
    ukiyo_py::stub_info()?.generate()
}
