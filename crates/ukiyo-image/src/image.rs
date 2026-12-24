use std::mem::size_of;

use bytemuck::PodCastError;

use super::convert;
use super::dtype::{Dtype, Sample};
use super::layout::{Layout, Layouts};
use super::plane::{Plane, PlaneMut, PlaneRef};
use super::{Error, MAX_PLANES};

fn zeroed_vec<T: Sample>(len: usize) -> Result<Vec<T>, Error> {
    let mut data = Vec::new();
    data.try_reserve_exact(len).map_err(|_| Error::AllocationFailed)?;
    data.resize(len, T::from_f64(0.0));
    Ok(data)
}

#[derive(Debug, Clone)]
enum ImageDataStorage {
    U8(Vec<u8>),
    U16(Vec<u16>),
    F32(Vec<f32>),
    F64(Vec<f64>),
}

#[derive(Debug, Clone)]
pub struct ImageData {
    data: ImageDataStorage,
}

impl ImageData {
    fn wrap(data: ImageDataStorage) -> Self {
        Self { data }
    }

    fn zeroed(dtype: Dtype, byte_len: usize) -> Result<Self, Error> {
        let data = match dtype {
            Dtype::U8 => ImageDataStorage::U8(zeroed_vec(byte_len)?),
            Dtype::U16 => ImageDataStorage::U16(zeroed_vec(byte_len / size_of::<u16>())?),
            Dtype::F32 => ImageDataStorage::F32(zeroed_vec(byte_len / size_of::<f32>())?),
            Dtype::F64 => ImageDataStorage::F64(zeroed_vec(byte_len / size_of::<f64>())?),
        };
        Ok(Self { data })
    }

    #[inline]
    pub fn dtype(&self) -> Dtype {
        match &self.data {
            ImageDataStorage::U8(_) => Dtype::U8,
            ImageDataStorage::U16(_) => Dtype::U16,
            ImageDataStorage::F32(_) => Dtype::F32,
            ImageDataStorage::F64(_) => Dtype::F64,
        }
    }

    #[inline]
    pub fn byte_len(&self) -> usize {
        match &self.data {
            ImageDataStorage::U8(data) => data.len(),
            ImageDataStorage::U16(data) => data.len().saturating_mul(size_of::<u16>()),
            ImageDataStorage::F32(data) => data.len().saturating_mul(size_of::<f32>()),
            ImageDataStorage::F64(data) => data.len().saturating_mul(size_of::<f64>()),
        }
    }

    #[inline]
    pub fn is_empty(&self) -> bool {
        self.byte_len() == 0
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        match &self.data {
            ImageDataStorage::U8(data) => data.as_slice(),
            ImageDataStorage::U16(data) => bytemuck::cast_slice(data.as_slice()),
            ImageDataStorage::F32(data) => bytemuck::cast_slice(data.as_slice()),
            ImageDataStorage::F64(data) => bytemuck::cast_slice(data.as_slice()),
        }
    }

    #[inline]
    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        match &mut self.data {
            ImageDataStorage::U8(data) => data.as_mut_slice(),
            ImageDataStorage::U16(data) => bytemuck::cast_slice_mut(data.as_mut_slice()),
            ImageDataStorage::F32(data) => bytemuck::cast_slice_mut(data.as_mut_slice()),
            ImageDataStorage::F64(data) => bytemuck::cast_slice_mut(data.as_mut_slice()),
        }
    }

    fn into_bytes(self) -> Option<Vec<u8>> {
        match self.data {
            ImageDataStorage::U8(data) => Some(data),
            _ => None,
        }
    }
}

impl From<Vec<u8>> for ImageData {
    fn from(data: Vec<u8>) -> Self {
        Self::wrap(ImageDataStorage::U8(data))
    }
}

impl From<Vec<u16>> for ImageData {
    fn from(data: Vec<u16>) -> Self {
        Self::wrap(ImageDataStorage::U16(data))
    }
}

impl From<Vec<f32>> for ImageData {
    fn from(data: Vec<f32>) -> Self {
        Self::wrap(ImageDataStorage::F32(data))
    }
}

impl From<Vec<f64>> for ImageData {
    fn from(data: Vec<f64>) -> Self {
        Self::wrap(ImageDataStorage::F64(data))
    }
}

fn cast_error<T: Sample>(error: PodCastError) -> Error {
    match error {
        PodCastError::TargetAlignmentGreaterAndInputNotAligned | PodCastError::AlignmentMismatch => Error::Misaligned { dtype: T::DTYPE },
        _ => Error::InvalidCast { dtype: T::DTYPE },
    }
}

fn cast_slice<T: Sample>(bytes: &[u8], dtype: Dtype) -> Result<&[T], Error> {
    if dtype != T::DTYPE {
        return Err(Error::WrongDtype { expected: T::DTYPE, found: dtype });
    }
    bytemuck::try_cast_slice(bytes).map_err(cast_error::<T>)
}

fn cast_slice_mut<T: Sample>(bytes: &mut [u8], dtype: Dtype) -> Result<&mut [T], Error> {
    if dtype != T::DTYPE {
        return Err(Error::WrongDtype { expected: T::DTYPE, found: dtype });
    }
    bytemuck::try_cast_slice_mut(bytes).map_err(cast_error::<T>)
}

fn typed_plane<'a, T: Sample>(bytes: &'a [u8], layout: Layout) -> Result<PlaneRef<'a, T>, Error> {
    let data = cast_slice::<T>(bytes, layout.dtype())?;
    Plane::from_layout(data, layout)
}

fn typed_plane_mut<'a, T: Sample>(bytes: &'a mut [u8], layout: Layout) -> Result<PlaneMut<'a, T>, Error> {
    let data = cast_slice_mut::<T>(bytes, layout.dtype())?;
    Plane::from_layout(data, layout)
}

fn build_view(data: &[u8], layouts: Layouts) -> ImageView<'_> {
    let mut planes: [&[u8]; MAX_PLANES] = [&[]; MAX_PLANES];
    if layouts.plane_count() == 1 {
        planes[0] = data;
    } else {
        for (index, plane) in planes.iter_mut().enumerate().take(layouts.plane_count()) {
            if let Ok(range) = layouts.byte_range(index)
                && let Some(slice) = data.get(range.start..range.end)
            {
                *plane = slice;
            }
        }
    }
    ImageView { planes, layouts }
}

fn row_chunks(bytes: &[u8], layout: Layout) -> impl ExactSizeIterator<Item = &[u8]> + DoubleEndedIterator {
    let row_bytes = layout.row_bytes();
    let stride = layout.stride_bytes();
    bytes.chunks(stride).map(move |row| &row[..row_bytes])
}

fn row_chunks_mut(bytes: &mut [u8], layout: Layout) -> impl ExactSizeIterator<Item = &mut [u8]> + DoubleEndedIterator {
    let row_bytes = layout.row_bytes();
    let stride = layout.stride_bytes();
    bytes.chunks_mut(stride).map(move |row| &mut row[..row_bytes])
}

#[derive(Debug, Clone)]
pub struct Image {
    data: ImageData,
    layouts: Layouts,
}

impl Image {
    pub(crate) fn from_parts(data: ImageData, layouts: Layouts) -> Self {
        Self { data, layouts }
    }

    pub fn from_layouts(layouts: &[Layout]) -> Result<Self, Error> {
        let layouts = Layouts::new(layouts)?;
        let data = ImageData::zeroed(layouts.dtype(), layouts.byte_len())?;
        Ok(Self { data, layouts })
    }

    pub fn from_layouts_with_data(data: impl Into<ImageData>, layouts: &[Layout]) -> Result<Self, Error> {
        let layouts = Layouts::new(layouts)?;
        let data = data.into();
        if layouts.dtype() != data.dtype() {
            return Err(Error::WrongDtype { expected: data.dtype(), found: layouts.dtype() });
        }
        let expected = layouts.byte_len();
        let actual = data.byte_len();
        if actual != expected {
            return Err(Error::ShapeMismatch { expected, actual });
        }
        Ok(Self::from_parts(data, layouts))
    }

    pub fn new(layout: Layout) -> Result<Self, Error> {
        let data = ImageData::zeroed(layout.dtype(), layout.required_bytes())?;
        Ok(Self { data, layouts: Layouts::single(layout) })
    }

    pub fn new_dims(width: u32, height: u32, channels: u32, dtype: Dtype) -> Result<Self, Error> {
        Self::new(Layout::new(width, height, channels, dtype)?)
    }

    pub fn from_vec(data: impl Into<ImageData>, width: u32, height: u32, channels: u32) -> Result<Self, Error> {
        let data = data.into();
        let layout = Layout::new(width, height, channels, data.dtype())?;
        if data.byte_len() != layout.required_bytes() {
            return Err(Error::ShapeMismatch { expected: layout.required_bytes(), actual: data.byte_len() });
        }
        Ok(Self { data, layouts: Layouts::single(layout) })
    }

    #[inline]
    pub fn layouts(&self) -> &[Layout] {
        self.layouts.layouts()
    }

    #[inline]
    pub const fn plane_count(&self) -> usize {
        self.layouts.plane_count()
    }

    #[inline]
    pub const fn layout(&self) -> Layout {
        self.layouts.layout()
    }

    pub fn layout_at(&self, index: usize) -> Result<Layout, Error> {
        self.layouts.layout_at(index)
    }

    #[inline]
    pub const fn width(&self) -> u32 {
        self.layouts.width()
    }

    #[inline]
    pub const fn height(&self) -> u32 {
        self.layouts.height()
    }

    #[inline]
    pub const fn channels(&self) -> u32 {
        self.layouts.channels()
    }

    #[inline]
    pub const fn dtype(&self) -> Dtype {
        self.layouts.dtype()
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        self.data.as_bytes()
    }

    #[inline]
    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        self.data.as_bytes_mut()
    }

    pub fn into_contiguous_bytes(self) -> Option<Vec<u8>> {
        if self.plane_count() != 1 || !self.layout().is_contiguous() {
            return None;
        }
        self.data.into_bytes()
    }

    pub fn plane_offset_bytes(&self, index: usize) -> Result<usize, Error> {
        self.layouts.offset_bytes(index)
    }

    pub fn plane_at<T: Sample>(&self, index: usize) -> Result<PlaneRef<'_, T>, Error> {
        let layout = self.layouts.layout_at(index)?;
        let range = self.layouts.byte_range(index)?;
        let available = self.data.byte_len();
        let bytes = self.data.as_bytes().get(range.start..range.end).ok_or(Error::BufferTooSmall { required: range.end, available })?;
        typed_plane(bytes, layout)
    }

    pub fn plane_at_mut<T: Sample>(&mut self, index: usize) -> Result<PlaneMut<'_, T>, Error> {
        let layout = self.layouts.layout_at(index)?;
        let range = self.layouts.byte_range(index)?;
        let available = self.data.byte_len();
        let bytes =
            self.data.as_bytes_mut().get_mut(range.start..range.end).ok_or(Error::BufferTooSmall { required: range.end, available })?;
        typed_plane_mut(bytes, layout)
    }

    pub fn plane<T: Sample>(&self) -> Result<PlaneRef<'_, T>, Error> {
        self.plane_at(0)
    }

    pub fn plane_mut<T: Sample>(&mut self) -> Result<PlaneMut<'_, T>, Error> {
        self.plane_at_mut(0)
    }

    pub fn as_view(&self) -> ImageView<'_> {
        build_view(self.as_bytes(), self.layouts)
    }

    pub fn as_view_mut(&mut self) -> ImageViewMut<'_> {
        let layouts = self.layouts;
        ImageViewMut { data: self.data.as_bytes_mut(), layouts }
    }

    pub fn to_dtype(&self, dtype: Dtype) -> Result<Self, Error> {
        if dtype == self.dtype() {
            return Ok(self.clone());
        }
        self.as_view().to_dtype(dtype)
    }

    pub fn convert_dtype(&mut self, dtype: Dtype) -> Result<(), Error> {
        if dtype == self.dtype() {
            return Ok(());
        }
        *self = self.as_view().to_dtype(dtype)?;
        Ok(())
    }
}

#[derive(Debug, Clone, Copy)]
pub struct ImageView<'a> {
    planes: [&'a [u8]; MAX_PLANES],
    layouts: Layouts,
}

impl<'a> ImageView<'a> {
    pub fn from_planes(planes: &[(&'a [u8], Layout)]) -> Result<Self, Error> {
        let first = planes.first().copied().ok_or(Error::ZeroPlanes)?;
        if planes.len() > MAX_PLANES {
            return Err(Error::TooManyPlanes { found: planes.len(), max: MAX_PLANES });
        }
        let mut layout_array = [first.1; MAX_PLANES];
        for (index, &(_, layout)) in planes.iter().enumerate() {
            layout_array[index] = layout;
        }
        let layouts = Layouts::new(&layout_array[..planes.len()])?;
        let mut stored_planes: [&'a [u8]; MAX_PLANES] = [&[]; MAX_PLANES];
        for (index, &(data, layout)) in planes.iter().enumerate() {
            let required = layout.required_bytes();
            let slice = data.get(..required).ok_or(Error::BufferTooSmall { required, available: data.len() })?;
            stored_planes[index] = slice;
        }
        Ok(Self { planes: stored_planes, layouts })
    }

    pub fn from_layouts(data: &'a [u8], layouts: &[Layout]) -> Result<Self, Error> {
        let layouts = Layouts::new(layouts)?;
        let required = layouts.byte_len();
        if data.len() < required {
            return Err(Error::BufferTooSmall { required, available: data.len() });
        }
        let mut planes: [&'a [u8]; MAX_PLANES] = [&[]; MAX_PLANES];
        for (index, plane) in planes.iter_mut().enumerate().take(layouts.plane_count()) {
            let range = layouts.byte_range(index)?;
            *plane = data.get(range.start..range.end).ok_or(Error::BufferTooSmall { required: range.end, available: data.len() })?;
        }
        Ok(Self { planes, layouts })
    }

    pub fn from_bytes(data: &'a [u8], layout: Layout) -> Result<Self, Error> {
        Self::from_layouts(data, &[layout])
    }

    #[inline]
    pub fn layouts(&self) -> &[Layout] {
        self.layouts.layouts()
    }

    #[inline]
    pub const fn plane_count(&self) -> usize {
        self.layouts.plane_count()
    }

    #[inline]
    pub const fn layout(&self) -> Layout {
        self.layouts.layout()
    }

    pub fn layout_at(&self, index: usize) -> Result<Layout, Error> {
        self.layouts.layout_at(index)
    }

    #[inline]
    pub const fn width(&self) -> u32 {
        self.layouts.width()
    }

    #[inline]
    pub const fn height(&self) -> u32 {
        self.layouts.height()
    }

    #[inline]
    pub const fn channels(&self) -> u32 {
        self.layouts.channels()
    }

    #[inline]
    pub const fn dtype(&self) -> Dtype {
        self.layouts.dtype()
    }

    pub fn plane_bytes(&self, index: usize) -> Result<&'a [u8], Error> {
        if index >= self.layouts.plane_count() {
            return Err(Error::PlaneIndex { index, planes: self.layouts.plane_count() });
        }
        self.planes.get(index).copied().ok_or(Error::PlaneIndex { index, planes: self.layouts.plane_count() })
    }

    pub fn plane_rows(&self, index: usize) -> Result<impl ExactSizeIterator<Item = &'a [u8]> + DoubleEndedIterator, Error> {
        let layout = self.layouts.layout_at(index)?;
        let bytes = self.plane_bytes(index)?;
        Ok(row_chunks(bytes, layout))
    }

    pub fn contiguous_bytes(&self) -> Option<&'a [u8]> {
        if self.layouts.plane_count() == 1 && self.layouts.layout().is_contiguous() { self.planes.first().copied() } else { None }
    }

    pub fn plane_at<T: Sample>(&self, index: usize) -> Result<PlaneRef<'a, T>, Error> {
        let layout = self.layouts.layout_at(index)?;
        let bytes = self.plane_bytes(index)?;
        typed_plane(bytes, layout)
    }

    pub fn plane<T: Sample>(&self) -> Result<PlaneRef<'a, T>, Error> {
        self.plane_at(0)
    }

    pub fn to_dtype(&self, dtype: Dtype) -> Result<Image, Error> {
        convert::convert_view(self, dtype)
    }
}

#[derive(Debug)]
pub struct ImageViewMut<'a> {
    data: &'a mut [u8],
    layouts: Layouts,
}

impl<'a> ImageViewMut<'a> {
    pub fn from_layouts(data: &'a mut [u8], layouts: &[Layout]) -> Result<Self, Error> {
        let layouts = Layouts::new(layouts)?;
        let required = layouts.byte_len();
        let available = data.len();
        if available < required {
            return Err(Error::BufferTooSmall { required, available });
        }
        let data = data.get_mut(..required).ok_or(Error::BufferTooSmall { required, available })?;
        Ok(Self { data, layouts })
    }

    pub fn from_bytes(data: &'a mut [u8], layout: Layout) -> Result<Self, Error> {
        Self::from_layouts(data, &[layout])
    }

    #[inline]
    pub fn layouts(&self) -> &[Layout] {
        self.layouts.layouts()
    }

    #[inline]
    pub const fn plane_count(&self) -> usize {
        self.layouts.plane_count()
    }

    #[inline]
    pub const fn layout(&self) -> Layout {
        self.layouts.layout()
    }

    pub fn layout_at(&self, index: usize) -> Result<Layout, Error> {
        self.layouts.layout_at(index)
    }

    #[inline]
    pub const fn width(&self) -> u32 {
        self.layouts.width()
    }

    #[inline]
    pub const fn height(&self) -> u32 {
        self.layouts.height()
    }

    #[inline]
    pub const fn channels(&self) -> u32 {
        self.layouts.channels()
    }

    #[inline]
    pub const fn dtype(&self) -> Dtype {
        self.layouts.dtype()
    }

    #[inline]
    pub fn as_bytes(&self) -> &[u8] {
        self.data
    }

    #[inline]
    pub fn as_bytes_mut(&mut self) -> &mut [u8] {
        self.data
    }

    pub fn plane_offset_bytes(&self, index: usize) -> Result<usize, Error> {
        self.layouts.offset_bytes(index)
    }

    pub fn plane_bytes(&self, index: usize) -> Result<&[u8], Error> {
        let range = self.layouts.byte_range(index)?;
        let available = self.data.len();
        self.data.get(range.start..range.end).ok_or(Error::BufferTooSmall { required: range.end, available })
    }

    pub fn plane_bytes_mut(&mut self, index: usize) -> Result<&mut [u8], Error> {
        let range = self.layouts.byte_range(index)?;
        let available = self.data.len();
        self.data.get_mut(range.start..range.end).ok_or(Error::BufferTooSmall { required: range.end, available })
    }

    pub fn plane_rows(&self, index: usize) -> Result<impl ExactSizeIterator<Item = &[u8]> + DoubleEndedIterator + '_, Error> {
        let layout = self.layouts.layout_at(index)?;
        let bytes = self.plane_bytes(index)?;
        Ok(row_chunks(bytes, layout))
    }

    pub fn plane_rows_mut(&mut self, index: usize) -> Result<impl ExactSizeIterator<Item = &mut [u8]> + DoubleEndedIterator + '_, Error> {
        let layout = self.layouts.layout_at(index)?;
        let bytes = self.plane_bytes_mut(index)?;
        Ok(row_chunks_mut(bytes, layout))
    }

    pub fn plane_at<T: Sample>(&self, index: usize) -> Result<PlaneRef<'_, T>, Error> {
        let layout = self.layouts.layout_at(index)?;
        let range = self.layouts.byte_range(index)?;
        let available = self.data.len();
        let bytes = self.data.get(range.start..range.end).ok_or(Error::BufferTooSmall { required: range.end, available })?;
        typed_plane(bytes, layout)
    }

    pub fn plane_at_mut<T: Sample>(&mut self, index: usize) -> Result<PlaneMut<'_, T>, Error> {
        let layout = self.layouts.layout_at(index)?;
        let range = self.layouts.byte_range(index)?;
        let available = self.data.len();
        let bytes = self.data.get_mut(range.start..range.end).ok_or(Error::BufferTooSmall { required: range.end, available })?;
        typed_plane_mut(bytes, layout)
    }

    pub fn plane<T: Sample>(&self) -> Result<PlaneRef<'_, T>, Error> {
        self.plane_at(0)
    }

    pub fn plane_mut<T: Sample>(&mut self) -> Result<PlaneMut<'_, T>, Error> {
        self.plane_at_mut(0)
    }

    pub fn as_view(&self) -> ImageView<'_> {
        build_view(self.data, self.layouts)
    }
}
