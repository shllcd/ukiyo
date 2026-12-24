use std::mem::size_of;
use std::ops::{Deref, DerefMut};

use rayon::iter::{IndexedParallelIterator, ParallelIterator};
use rayon::slice::{ParallelSlice, ParallelSliceMut};

use super::Error;
use super::dtype::{Dtype, Sample};
use super::layout::Layout;

#[derive(Debug, Clone, Copy)]
pub struct Plane<S> {
    data: S,
    layout: Layout,
}

pub type PlaneRef<'a, T> = Plane<&'a [T]>;
pub type PlaneMut<'a, T> = Plane<&'a mut [T]>;

impl<S> Plane<S> {
    #[inline]
    pub const fn layout(&self) -> Layout {
        self.layout
    }

    #[inline]
    pub const fn width(&self) -> u32 {
        self.layout.width()
    }

    #[inline]
    pub const fn height(&self) -> u32 {
        self.layout.height()
    }

    #[inline]
    pub const fn channels(&self) -> u32 {
        self.layout.channels()
    }

    #[inline]
    pub const fn dtype(&self) -> Dtype {
        self.layout.dtype()
    }
}

impl<S, T> Plane<S>
where
    S: Deref<Target = [T]>,
    T: Sample,
{
    pub fn new(data: S, width: u32, height: u32, channels: u32) -> Result<Self, Error> {
        Self::from_layout(data, Layout::new(width, height, channels, T::DTYPE)?)
    }

    pub fn from_layout(data: S, layout: Layout) -> Result<Self, Error> {
        if layout.dtype() != T::DTYPE {
            return Err(Error::WrongDtype { expected: T::DTYPE, found: layout.dtype() });
        }
        if data.len() < layout.required_samples() {
            return Err(Error::BufferTooSmall { required: layout.required_bytes(), available: data.len().saturating_mul(size_of::<T>()) });
        }
        Ok(Self { data, layout })
    }

    #[inline]
    pub fn as_slice(&self) -> &[T] {
        &self.data[..self.layout.required_samples()]
    }

    #[inline]
    pub fn rows(&self) -> impl ExactSizeIterator<Item = &[T]> + DoubleEndedIterator {
        let row_len = self.layout.row_samples();
        let stride = self.stride_samples();
        self.as_slice().chunks(stride).map(move |row| &row[..row_len])
    }

    #[inline]
    pub fn par_rows(&self) -> impl IndexedParallelIterator<Item = &[T]> {
        let row_len = self.layout.row_samples();
        let stride = self.stride_samples();
        self.as_slice().par_chunks(stride).map(move |row| &row[..row_len])
    }

    #[inline]
    fn stride_samples(&self) -> usize {
        self.layout.stride_bytes() / size_of::<T>()
    }
}

impl<S, T> Plane<S>
where
    S: Deref<Target = [T]> + DerefMut,
    T: Sample,
{
    #[inline]
    pub fn as_mut_slice(&mut self) -> &mut [T] {
        &mut self.data[..self.layout.required_samples()]
    }

    #[inline]
    pub fn rows_mut(&mut self) -> impl ExactSizeIterator<Item = &mut [T]> + DoubleEndedIterator {
        let row_len = self.layout.row_samples();
        let stride = self.stride_samples();
        self.as_mut_slice().chunks_mut(stride).map(move |row| &mut row[..row_len])
    }

    #[inline]
    pub fn par_rows_mut(&mut self) -> impl IndexedParallelIterator<Item = &mut [T]> {
        let row_len = self.layout.row_samples();
        let stride = self.stride_samples();
        self.as_mut_slice().par_chunks_mut(stride).map(move |row| &mut row[..row_len])
    }
}
