use std::arch::x86_64::*;
use std::mem::MaybeUninit;
use std::sync::OnceLock;

pub(super) fn available() -> bool {
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    *AVAILABLE.get_or_init(|| std::arch::is_x86_feature_detected!("avx2"))
}

pub(super) fn copy_row(src: &[u8], dst: &mut [MaybeUninit<u8>]) {
    debug_assert_eq!(src.len(), dst.len());
    // SAFETY: AVX2 was detected before calling and both slices have equal length without aliasing.
    unsafe { copy_bytes(src.as_ptr(), dst.as_mut_ptr().cast::<u8>(), src.len()) };
}

#[target_feature(enable = "avx2")]
unsafe fn copy_bytes(src: *const u8, dst: *mut u8, len: usize) {
    if len < 32 {
        // SAFETY: both buffers hold `len` bytes and do not overlap.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
        return;
    }
    let mut offset = 0usize;
    while offset + 128 <= len {
        // SAFETY: the four 32-byte blocks at `offset` are inside both buffers.
        unsafe {
            let a = _mm256_loadu_si256(src.add(offset).cast());
            let b = _mm256_loadu_si256(src.add(offset + 32).cast());
            let c = _mm256_loadu_si256(src.add(offset + 64).cast());
            let d = _mm256_loadu_si256(src.add(offset + 96).cast());
            _mm256_storeu_si256(dst.add(offset).cast(), a);
            _mm256_storeu_si256(dst.add(offset + 32).cast(), b);
            _mm256_storeu_si256(dst.add(offset + 64).cast(), c);
            _mm256_storeu_si256(dst.add(offset + 96).cast(), d);
        }
        offset += 128;
    }
    while offset + 32 <= len {
        // SAFETY: the 32-byte blocks at `offset` are inside both buffers.
        unsafe {
            let value = _mm256_loadu_si256(src.add(offset).cast());
            _mm256_storeu_si256(dst.add(offset).cast(), value);
        }
        offset += 32;
    }
    if offset < len {
        let tail = len - 32;
        // SAFETY: the final 32-byte block is inside both buffers and may overlap the copied prefix.
        unsafe {
            let value = _mm256_loadu_si256(src.add(tail).cast());
            _mm256_storeu_si256(dst.add(tail).cast(), value);
        }
    }
}
