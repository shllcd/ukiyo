mod animation;
mod convert;
mod dtype;
mod image;
mod layout;
mod plane;

pub use animation::{Animation, Frame, Repeat};
pub use convert::{f32_from_bytes, f32_to_bytes};
pub use dtype::{Dtype, Sample};
pub use image::{Image, ImageData, ImageView, ImageViewMut};
pub use layout::{Layout, Layouts};
pub use plane::{Plane, PlaneMut, PlaneRef};

pub const MAX_PLANES: usize = 4;

#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum Error {
    #[error("zero width or height")]
    ZeroDimensions,
    #[error("zero channels")]
    ZeroChannels,
    #[error("image must have at least one plane")]
    ZeroPlanes,
    #[error("{found} planes exceed the maximum of {max}")]
    TooManyPlanes { found: usize, max: usize },
    #[error("plane index {index} is out of range for {planes} planes")]
    PlaneIndex { index: usize, planes: usize },
    #[error("row stride {stride} bytes is smaller than required {required} bytes")]
    StrideTooSmall { stride: usize, required: usize },
    #[error("row stride {stride} bytes is not a multiple of sample size {sample_size} bytes")]
    StrideMisaligned { stride: usize, sample_size: usize },
    #[error("buffer is too small: need {required} bytes, have {available} bytes")]
    BufferTooSmall { required: usize, available: usize },
    #[error("shape does not match buffer length: expected {expected} bytes, found {actual} bytes")]
    ShapeMismatch { expected: usize, actual: usize },
    #[error("expected {expected:?} samples, found {found:?}")]
    WrongDtype { expected: Dtype, found: Dtype },
    #[error("buffer cannot be viewed as {dtype:?}")]
    InvalidCast { dtype: Dtype },
    #[error("buffer is not aligned for {dtype:?}")]
    Misaligned { dtype: Dtype },
    #[error("size overflow")]
    Overflow,
    #[error("allocation failed")]
    AllocationFailed,
    #[error("animation has no frames")]
    ZeroFrames,
    #[error("frame {index} layout does not match the first frame")]
    FrameLayoutMismatch { index: usize },
    #[error("crop window ({left}, {top}, {right}, {bottom}) is empty or inverted")]
    InvalidRegion { left: u32, top: u32, right: u32, bottom: u32 },
    #[error("crop window ({left}, {top}, {right}, {bottom}) does not fit inside {width}x{height}")]
    RegionOutOfBounds { left: u32, top: u32, right: u32, bottom: u32, width: u32, height: u32 },
    #[error("expected {expected} planes, found {found} planes")]
    PlaneCountMismatch { expected: usize, found: usize },
    #[error("plane {index} layout does not match the destination")]
    PlaneLayoutMismatch { index: usize },
}
