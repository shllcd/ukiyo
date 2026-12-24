use std::mem::MaybeUninit;

use crate::dtype::Dtype;

use super::Cast;

const U16_PER_U8: u32 = (Dtype::U16.full_scale() / Dtype::U8.full_scale()) as u32;

macro_rules! impl_scalar {
    ($name:ident, $src:ty, $dst:ty, |$value:ident| $expr:expr) => {
        #[inline(always)]
        pub(super) fn $name(src: &[$src], dst: &mut [MaybeUninit<$dst>]) {
            debug_assert_eq!(src.len(), dst.len());
            for (source, slot) in src.iter().zip(dst) {
                let $value = *source;
                slot.write($expr);
            }
        }
    };
}

impl_scalar!(u8_to_u8, u8, u8, |value| value);
impl_scalar!(u8_to_u16, u8, u16, |value| u16::from(value) * U16_PER_U8 as u16);

const fn u8_to_f64_table() -> [f64; 256] {
    let mut table = [0.0; 256];
    let mut index = 0usize;
    while index < 256 {
        table[index] = index as f64 / Dtype::U8.full_scale();
        index += 1;
    }
    table
}

const U8_TO_F64: [f64; 256] = u8_to_f64_table();

#[inline(always)]
pub(super) fn u8_to_f64(src: &[u8], dst: &mut [MaybeUninit<f64>]) {
    debug_assert_eq!(src.len(), dst.len());
    for (source, slot) in src.iter().zip(dst) {
        slot.write(U8_TO_F64[usize::from(*source)]);
    }
}

impl_scalar!(u16_to_u8, u16, u8, |value| ((u32::from(value) + U16_PER_U8 / 2) / U16_PER_U8) as u8);
impl_scalar!(u16_to_u16, u16, u16, |value| value);
impl_scalar!(u16_to_f64, u16, f64, |value| value as f64 / Dtype::U16.full_scale());

impl_scalar!(f32_to_f32, f32, f32, |value| value);

impl_scalar!(f64_to_u8, f64, u8, |value| { (value * Dtype::U8.full_scale()).round().clamp(0.0, Dtype::U8.full_scale()) as u64 as u8 });
impl_scalar!(f64_to_u16, f64, u16, |value| { (value * Dtype::U16.full_scale()).round().clamp(0.0, Dtype::U16.full_scale()) as u64 as u16 });
impl_scalar!(f64_to_f64, f64, f64, |value| value);

macro_rules! impl_scalar_cast {
    ($src:ty, $dst:ty, $name:ident) => {
        impl Cast<$dst> for $src {
            #[inline(always)]
            fn convert_slice(src: &[Self], dst: &mut [MaybeUninit<$dst>]) {
                $name(src, dst);
            }
        }
    };
}

impl_scalar_cast!(u8, u8, u8_to_u8);
impl_scalar_cast!(u8, f64, u8_to_f64);
impl_scalar_cast!(u16, u16, u16_to_u16);
impl_scalar_cast!(u16, f64, u16_to_f64);
impl_scalar_cast!(f32, f32, f32_to_f32);
impl_scalar_cast!(f64, u8, f64_to_u8);
impl_scalar_cast!(f64, u16, f64_to_u16);
impl_scalar_cast!(f64, f64, f64_to_f64);

#[inline(always)]
pub(super) unsafe fn u8_to_f32(src: *const u8, dst: *mut f32, len: usize) {
    for index in 0..len {
        // SAFETY: the caller guarantees `src` and `dst` are valid for `len` samples.
        let value = unsafe { *src.add(index) };
        let scale = (1.0 / Dtype::U8.full_scale()) as f32;
        // SAFETY: `index < len`.
        unsafe { *dst.add(index) = f32::from(value) * scale };
    }
}

#[inline(always)]
pub(super) unsafe fn u16_to_f32(src: *const u8, dst: *mut f32, len: usize) {
    for index in 0..len {
        // SAFETY: the caller guarantees `src` is valid for `len` u16 samples and `read_unaligned` accepts any alignment.
        let value = unsafe { src.add(index * 2).cast::<u16>().read_unaligned() };
        let scale = 1.0 / Dtype::U16.full_scale() as f32;
        // SAFETY: `index < len`.
        unsafe { *dst.add(index) = f32::from(value) * scale };
    }
}

#[inline(always)]
pub(super) unsafe fn f64_to_f32(src: *const u8, dst: *mut f32, len: usize) {
    for index in 0..len {
        // SAFETY: the caller guarantees `src` is valid for `len` f64 samples and `read_unaligned` accepts any alignment.
        let value = unsafe { src.add(index * 8).cast::<f64>().read_unaligned() };
        // SAFETY: `index < len`.
        unsafe { *dst.add(index) = value as f32 };
    }
}

#[inline(always)]
pub(super) unsafe fn f32_to_u8(src: *const f32, dst: *mut u8, len: usize) {
    for index in 0..len {
        // SAFETY: the caller guarantees `src` and `dst` are valid for `len` samples.
        let value = unsafe { *src.add(index) };
        let encoded = (value * Dtype::U8.full_scale() as f32).round().clamp(0.0, Dtype::U8.full_scale() as f32) as u8;
        // SAFETY: `index < len`.
        unsafe { *dst.add(index) = encoded };
    }
}

#[inline(always)]
pub(super) unsafe fn f32_to_u16(src: *const f32, dst: *mut u8, len: usize) {
    for index in 0..len {
        // SAFETY: the caller guarantees `src` and `dst` are valid for `len` samples.
        let value = unsafe { *src.add(index) };
        let encoded = (value * Dtype::U16.full_scale() as f32).round().clamp(0.0, Dtype::U16.full_scale() as f32) as u16;
        // SAFETY: `index < len`.
        unsafe { dst.add(index * 2).cast::<u16>().write_unaligned(encoded) };
    }
}

#[inline(always)]
pub(super) unsafe fn f32_to_f64(src: *const f32, dst: *mut u8, len: usize) {
    for index in 0..len {
        // SAFETY: the caller guarantees `src` and `dst` are valid for `len` samples.
        let value = unsafe { *src.add(index) };
        // SAFETY: `index < len`.
        unsafe { dst.add(index * 8).cast::<f64>().write_unaligned(f64::from(value)) };
    }
}
