use std::arch::aarch64::*;
use std::mem::MaybeUninit;

use crate::dtype::Dtype;

#[target_feature(enable = "neon")]
pub(super) unsafe fn u8_to_u16(src: &[u8], dst: &mut [MaybeUninit<u16>]) -> usize {
    let len = src.len().min(dst.len());
    let mut index = 0usize;
    let source = src.as_ptr();
    let target = dst.as_mut_ptr().cast::<u16>();
    while index + 16 <= len {
        // SAFETY: loop bounds keep `index` within both slices.
        let values = unsafe { vld1q_u8(source.add(index)) };
        let low = vmovl_u8(vget_low_u8(values));
        let high = vmovl_u8(vget_high_u8(values));
        let low = vorrq_u16(low, vshlq_n_u16::<8>(low));
        let high = vorrq_u16(high, vshlq_n_u16::<8>(high));
        // SAFETY: loop bounds keep `index` within both slices.
        unsafe { vst1q_u16(target.add(index), low) };
        // SAFETY: loop bounds keep `index` within both slices.
        unsafe { vst1q_u16(target.add(index + 8), high) };
        index += 16;
    }
    index
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn u16_to_u8(src: &[u16], dst: &mut [MaybeUninit<u8>]) -> usize {
    let len = src.len().min(dst.len());
    let mut index = 0usize;
    let source = src.as_ptr();
    let target = dst.as_mut_ptr().cast::<u8>();
    let bias = vdupq_n_u32(32_895);
    while index + 8 <= len {
        // SAFETY: loop bounds keep `index` within both slices.
        let values = unsafe { vld1q_u16(source.add(index)) };
        let low = vmovl_u16(vget_low_u16(values));
        let high = vmovl_u16(vget_high_u16(values));
        let low = vshrq_n_u32::<16>(vaddq_u32(vmulq_n_u32(low, 255), bias));
        let high = vshrq_n_u32::<16>(vaddq_u32(vmulq_n_u32(high, 255), bias));
        let narrowed = vmovn_u16(vcombine_u16(vmovn_u32(low), vmovn_u32(high)));
        // SAFETY: loop bounds keep `index` within both slices.
        unsafe { vst1_u8(target.add(index), narrowed) };
        index += 8;
    }
    index
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn u8_to_f32(src: *const u8, dst: *mut f32, len: usize) -> usize {
    let scale = vdupq_n_f32(1.0 / Dtype::U8.full_scale() as f32);
    let mut index = 0usize;
    while index + 16 <= len {
        // SAFETY: `index + 16 <= len`, so the loads and stores stay within both buffers.
        unsafe {
            let values = vld1q_u8(src.add(index));
            let low = vmovl_u16(vget_low_u16(vmovl_u8(vget_low_u8(values))));
            let high = vmovl_u16(vget_high_u16(vmovl_u8(vget_low_u8(values))));
            let upper_low = vmovl_u16(vget_low_u16(vmovl_u8(vget_high_u8(values))));
            let upper_high = vmovl_u16(vget_high_u16(vmovl_u8(vget_high_u8(values))));
            vst1q_f32(dst.add(index), vmulq_f32(vcvtq_f32_u32(low), scale));
            vst1q_f32(dst.add(index + 4), vmulq_f32(vcvtq_f32_u32(high), scale));
            vst1q_f32(dst.add(index + 8), vmulq_f32(vcvtq_f32_u32(upper_low), scale));
            vst1q_f32(dst.add(index + 12), vmulq_f32(vcvtq_f32_u32(upper_high), scale));
        }
        index += 16;
    }
    while index + 8 <= len {
        // SAFETY: `index + 8 <= len`, so the loads and stores stay within both buffers.
        unsafe {
            let values = vld1_u8(src.add(index));
            let wide = vmovl_u8(values);
            let low = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(wide))), scale);
            let high = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(wide))), scale);
            vst1q_f32(dst.add(index), low);
            vst1q_f32(dst.add(index + 4), high);
        }
        index += 8;
    }
    index
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn u16_to_f32(src: *const u8, dst: *mut f32, len: usize) -> usize {
    let scale = vdupq_n_f32(1.0 / Dtype::U16.full_scale() as f32);
    let mut index = 0usize;
    while index + 8 <= len {
        // SAFETY: `index + 8 <= len`, so the loads and stores stay within both buffers.
        unsafe {
            let bytes = vld1q_u8(src.add(index * 2));
            let samples = vreinterpretq_u16_u8(bytes);
            let low = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_low_u16(samples))), scale);
            let high = vmulq_f32(vcvtq_f32_u32(vmovl_u16(vget_high_u16(samples))), scale);
            vst1q_f32(dst.add(index), low);
            vst1q_f32(dst.add(index + 4), high);
        }
        index += 8;
    }
    index
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn f64_to_f32(src: *const u8, dst: *mut f32, len: usize) -> usize {
    let mut index = 0usize;
    while index + 2 <= len {
        // SAFETY: `index + 2 <= len`, so the unaligned 16-byte load and 8-byte store stay within both buffers.
        unsafe {
            let input = vreinterpretq_f64_u8(vld1q_u8(src.add(index * 8)));
            let floats = vcvt_f32_f64(input);
            vst1_u8(dst.cast::<u8>().add(index * 4), vreinterpret_u8_f32(floats));
        }
        index += 2;
    }
    index
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn f32_to_u8(src: *const f32, dst: *mut u8, len: usize) -> usize {
    let scale = vdupq_n_f32(Dtype::U8.full_scale() as f32);
    let mut index = 0usize;
    while index + 8 <= len {
        // SAFETY: `index + 8 <= len`, so the loads and stores stay within both buffers.
        unsafe {
            let low = vld1q_f32(src.add(index));
            let high = vld1q_f32(src.add(index + 4));
            let low = vcvtq_s32_f32(vrndaq_f32(vmulq_f32(low, scale)));
            let high = vcvtq_s32_f32(vrndaq_f32(vmulq_f32(high, scale)));
            let bytes = vqmovun_s16(vcombine_s16(vqmovn_s32(low), vqmovn_s32(high)));
            vst1_u8(dst.add(index), bytes);
        }
        index += 8;
    }
    index
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn f32_to_u16(src: *const f32, dst: *mut u8, len: usize) -> usize {
    let scale = vdupq_n_f32(Dtype::U16.full_scale() as f32);
    let mut index = 0usize;
    while index + 8 <= len {
        // SAFETY: `index + 8 <= len`, so the loads and stores stay within both buffers.
        unsafe {
            let low = vld1q_f32(src.add(index));
            let high = vld1q_f32(src.add(index + 4));
            let low = vcvtq_s32_f32(vrndaq_f32(vmulq_f32(low, scale)));
            let high = vcvtq_s32_f32(vrndaq_f32(vmulq_f32(high, scale)));
            let samples = vcombine_u16(vqmovun_s32(low), vqmovun_s32(high));
            vst1q_u8(dst.add(index * 2), vreinterpretq_u8_u16(samples));
        }
        index += 8;
    }
    index
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn f32_to_f64(src: *const f32, dst: *mut u8, len: usize) -> usize {
    let mut index = 0usize;
    while index + 2 <= len {
        // SAFETY: `index + 2 <= len`, so the loads and stores stay within both buffers.
        unsafe {
            let values_f32 = vld1_f32(src.add(index));
            let values_f64 = vcvt_f64_f32(values_f32);
            vst1q_u8(dst.add(index * 8), vreinterpretq_u8_f64(values_f64));
        }
        index += 2;
    }
    index
}
