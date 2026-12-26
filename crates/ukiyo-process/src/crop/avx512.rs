use std::arch::x86_64::*;
use std::mem::MaybeUninit;
use std::sync::OnceLock;

pub(super) fn available() -> bool {
    static AVAILABLE: OnceLock<bool> = OnceLock::new();
    *AVAILABLE.get_or_init(|| {
        std::arch::is_x86_feature_detected!("avx512f")
            && std::arch::is_x86_feature_detected!("avx512bw")
            && std::arch::is_x86_feature_detected!("avx512vl")
            && std::arch::is_x86_feature_detected!("avx2")
    })
}

pub(super) fn copy_row(src: &[u8], dst: &mut [MaybeUninit<u8>]) {
    debug_assert_eq!(src.len(), dst.len());
    // SAFETY: AVX-512 was detected before calling and both slices have equal length without aliasing.
    unsafe { copy_bytes(src.as_ptr(), dst.as_mut_ptr().cast::<u8>(), src.len()) };
}

#[target_feature(enable = "avx512f,avx512bw,avx512vl")]
unsafe fn copy_bytes(src: *const u8, dst: *mut u8, len: usize) {
    if len < 64 {
        // SAFETY: both buffers hold `len` bytes and do not overlap.
        unsafe { std::ptr::copy_nonoverlapping(src, dst, len) };
        return;
    }
    let mut offset = 0usize;
    while offset + 256 <= len {
        // SAFETY: the four 64-byte blocks at `offset` are inside both buffers.
        unsafe {
            let a = _mm512_loadu_si512(src.add(offset).cast());
            let b = _mm512_loadu_si512(src.add(offset + 64).cast());
            let c = _mm512_loadu_si512(src.add(offset + 128).cast());
            let d = _mm512_loadu_si512(src.add(offset + 192).cast());
            _mm512_storeu_si512(dst.add(offset).cast(), a);
            _mm512_storeu_si512(dst.add(offset + 64).cast(), b);
            _mm512_storeu_si512(dst.add(offset + 128).cast(), c);
            _mm512_storeu_si512(dst.add(offset + 192).cast(), d);
        }
        offset += 256;
    }
    while offset + 64 <= len {
        // SAFETY: the 64-byte blocks at `offset` are inside both buffers.
        unsafe {
            let value = _mm512_loadu_si512(src.add(offset).cast());
            _mm512_storeu_si512(dst.add(offset).cast(), value);
        }
        offset += 64;
    }
    if offset < len {
        let tail = len - 64;
        // SAFETY: the final 64-byte block is inside both buffers and may overlap the copied prefix.
        unsafe {
            let value = _mm512_loadu_si512(src.add(tail).cast());
            _mm512_storeu_si512(dst.add(tail).cast(), value);
        }
    }
}
