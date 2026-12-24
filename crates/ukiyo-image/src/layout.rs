use std::ops::Range;

use super::dtype::Dtype;
use super::{Error, MAX_PLANES};

fn validate_dims(width: u32, height: u32, channels: u32) -> Result<(), Error> {
    if width == 0 || height == 0 {
        return Err(Error::ZeroDimensions);
    }
    if channels == 0 {
        return Err(Error::ZeroChannels);
    }
    Ok(())
}

fn checked_row_bytes(width: u32, channels: u32, dtype: Dtype) -> Result<usize, Error> {
    (width as usize).checked_mul(channels as usize).and_then(|samples| samples.checked_mul(dtype.size())).ok_or(Error::Overflow)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct Layout {
    width: u32,
    height: u32,
    channels: u32,
    stride: usize,
    dtype: Dtype,
}

impl Layout {
    pub fn new(width: u32, height: u32, channels: u32, dtype: Dtype) -> Result<Self, Error> {
        Self::build(width, height, channels, None, dtype)
    }

    pub fn with_stride(width: u32, height: u32, channels: u32, stride: usize, dtype: Dtype) -> Result<Self, Error> {
        Self::build(width, height, channels, Some(stride), dtype)
    }

    fn build(width: u32, height: u32, channels: u32, stride: Option<usize>, dtype: Dtype) -> Result<Self, Error> {
        validate_dims(width, height, channels)?;
        let row_bytes = checked_row_bytes(width, channels, dtype)?;
        let stride = match stride {
            Some(stride) => {
                if stride < row_bytes {
                    return Err(Error::StrideTooSmall { stride, required: row_bytes });
                }
                if !stride.is_multiple_of(dtype.size()) {
                    return Err(Error::StrideMisaligned { stride, sample_size: dtype.size() });
                }
                stride
            }
            None => row_bytes,
        };
        (height as usize - 1).checked_mul(stride).and_then(|bytes| bytes.checked_add(row_bytes)).ok_or(Error::Overflow)?;
        Ok(Self { width, height, channels, stride, dtype })
    }

    #[inline]
    pub const fn width(&self) -> u32 {
        self.width
    }

    #[inline]
    pub const fn height(&self) -> u32 {
        self.height
    }

    #[inline]
    pub const fn channels(&self) -> u32 {
        self.channels
    }

    #[inline]
    pub const fn stride_bytes(&self) -> usize {
        self.stride
    }

    #[inline]
    pub const fn dtype(&self) -> Dtype {
        self.dtype
    }

    #[inline]
    pub const fn row_samples(&self) -> usize {
        self.width as usize * self.channels as usize
    }

    #[inline]
    pub const fn row_bytes(&self) -> usize {
        self.row_samples() * self.dtype.size()
    }

    #[inline]
    pub const fn required_bytes(&self) -> usize {
        (self.height as usize - 1) * self.stride + self.row_bytes()
    }

    #[inline]
    pub const fn required_samples(&self) -> usize {
        self.required_bytes() / self.dtype.size()
    }

    #[inline]
    pub const fn is_contiguous(&self) -> bool {
        self.stride == self.row_bytes()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Layouts {
    layouts: [Layout; MAX_PLANES],
    offsets: [usize; MAX_PLANES],
    plane_count: usize,
    byte_len: usize,
}

impl Layouts {
    pub fn new(layouts: &[Layout]) -> Result<Self, Error> {
        let first = layouts.first().copied().ok_or(Error::ZeroPlanes)?;
        if layouts.len() > MAX_PLANES {
            return Err(Error::TooManyPlanes { found: layouts.len(), max: MAX_PLANES });
        }
        let dtype = first.dtype();
        let mut stored = [first; MAX_PLANES];
        let mut offsets = [0usize; MAX_PLANES];
        let mut byte_len = 0usize;
        for (index, layout) in layouts.iter().enumerate() {
            if layout.dtype() != dtype {
                return Err(Error::WrongDtype { expected: dtype, found: layout.dtype() });
            }
            stored[index] = *layout;
            offsets[index] = byte_len;
            byte_len = byte_len.checked_add(layout.required_bytes()).ok_or(Error::Overflow)?;
        }
        Ok(Self { layouts: stored, offsets, plane_count: layouts.len(), byte_len })
    }

    pub fn single(layout: Layout) -> Self {
        Self { layouts: [layout; MAX_PLANES], offsets: [0; MAX_PLANES], plane_count: 1, byte_len: layout.required_bytes() }
    }

    #[inline]
    pub const fn plane_count(&self) -> usize {
        self.plane_count
    }

    #[inline]
    pub const fn byte_len(&self) -> usize {
        self.byte_len
    }

    #[inline]
    pub const fn dtype(&self) -> Dtype {
        self.layouts[0].dtype()
    }

    #[inline]
    pub const fn width(&self) -> u32 {
        self.layouts[0].width()
    }

    #[inline]
    pub const fn height(&self) -> u32 {
        self.layouts[0].height()
    }

    #[inline]
    pub const fn channels(&self) -> u32 {
        self.layouts[0].channels()
    }

    #[inline]
    pub const fn layout(&self) -> Layout {
        self.layouts[0]
    }

    pub fn layout_at(&self, index: usize) -> Result<Layout, Error> {
        if index >= self.plane_count {
            return Err(Error::PlaneIndex { index, planes: self.plane_count });
        }
        Ok(self.layouts[index])
    }

    pub fn offset_bytes(&self, index: usize) -> Result<usize, Error> {
        if index >= self.plane_count {
            return Err(Error::PlaneIndex { index, planes: self.plane_count });
        }
        Ok(self.offsets[index])
    }

    pub fn byte_range(&self, index: usize) -> Result<Range<usize>, Error> {
        let layout = self.layout_at(index)?;
        let start = self.offset_bytes(index)?;
        let end = start.checked_add(layout.required_bytes()).ok_or(Error::Overflow)?;
        Ok(start..end)
    }

    #[inline]
    pub fn layouts(&self) -> &[Layout] {
        &self.layouts[..self.plane_count]
    }
}
