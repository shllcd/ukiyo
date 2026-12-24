#[repr(u8)]
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Dtype {
    U8,
    U16,
    F32,
    F64,
}

impl Dtype {
    #[inline]
    pub const fn size(self) -> usize {
        match self {
            Self::U8 => 1,
            Self::U16 => 2,
            Self::F32 => 4,
            Self::F64 => 8,
        }
    }

    #[inline]
    pub const fn full_scale(self) -> f64 {
        match self {
            Self::U8 => 255.0,
            Self::U16 => 65_535.0,
            Self::F32 | Self::F64 => 1.0,
        }
    }
}

pub trait Sample: bytemuck::Pod + Copy + Send + Sync + 'static {
    const DTYPE: Dtype;

    fn to_f64(self) -> f64;
    fn from_f64(value: f64) -> Self;

    #[inline]
    fn to_unit(self) -> f64 {
        self.to_f64() / Self::DTYPE.full_scale()
    }

    #[inline]
    fn from_unit(value: f64) -> Self {
        Self::from_f64(value * Self::DTYPE.full_scale())
    }
}

macro_rules! integer_sample {
    ($ty:ty, $dtype:ident, $full_scale:expr) => {
        impl Sample for $ty {
            const DTYPE: Dtype = Dtype::$dtype;

            #[inline]
            fn to_f64(self) -> f64 {
                self as f64
            }

            #[inline]
            fn from_f64(value: f64) -> Self {
                value.clamp(0.0, $full_scale).round() as Self
            }
        }
    };
}

integer_sample!(u8, U8, 255.0);
integer_sample!(u16, U16, 65_535.0);

impl Sample for f32 {
    const DTYPE: Dtype = Dtype::F32;

    #[inline]
    fn to_f64(self) -> f64 {
        self as f64
    }

    #[inline]
    fn from_f64(value: f64) -> Self {
        value as Self
    }
}

impl Sample for f64 {
    const DTYPE: Dtype = Dtype::F64;

    #[inline]
    fn to_f64(self) -> f64 {
        self
    }

    #[inline]
    fn from_f64(value: f64) -> Self {
        value
    }
}
