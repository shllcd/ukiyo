use std::arch::aarch64::*;

use super::kernel::AxisKernel;

macro_rules! load_rgb {
    ($row:expr, $index:expr, $row_len:expr) => {{
        let row = $row;
        let index = $index;
        if index + 4 <= $row_len {
            // SAFETY: `index + 4 <= row_len` keeps the vector load inside the source row.
            unsafe { vld1q_f32(row.add(index)) }
        } else {
            let mut pixel = [0.0f32; 4];
            // SAFETY: a complete RGB pixel ends at `row_len` and the remaining lane is zero.
            unsafe {
                pixel[0] = *row.add(index);
                pixel[1] = *row.add(index + 1);
                pixel[2] = *row.add(index + 2);
                vld1q_f32(pixel.as_ptr())
            }
        }
    }};
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn horizontal_f32<const C: usize>(
    src: &[f32],
    src_stride: usize,
    dst: &mut [f32],
    rows: usize,
    dst_width: usize,
    kernel: &AxisKernel,
) -> usize {
    let groups = rows / 4;
    let taps = kernel.taps;
    let full = taps / 4;
    let dst_stride = dst_width * C;
    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    let starts_ptr = kernel.starts.as_ptr();
    let weights_ptr = kernel.weights.as_ptr();
    let zero = vdupq_n_f32(0.0);
    let two = vdup_n_f32(0.0);
    for group in 0..groups {
        let y = group * 4;
        let sp = [
            // SAFETY: `group` is inside the checked row groups and each row has at least `src_stride` samples.
            unsafe { src_ptr.add(y * src_stride) },
            unsafe { src_ptr.add((y + 1) * src_stride) },
            unsafe { src_ptr.add((y + 2) * src_stride) },
            unsafe { src_ptr.add((y + 3) * src_stride) },
        ];
        let dp = [
            // SAFETY: `group` is inside the checked output rows and each row has `dst_stride` samples.
            unsafe { dst_ptr.add(y * dst_stride) },
            unsafe { dst_ptr.add((y + 1) * dst_stride) },
            unsafe { dst_ptr.add((y + 2) * dst_stride) },
            unsafe { dst_ptr.add((y + 3) * dst_stride) },
        ];
        match C {
            1 => {
                for x in 0..dst_width {
                    // SAFETY: `x` is inside `kernel.starts` and the coefficient table.
                    let start = unsafe { *starts_ptr.add(x) };
                    let wbase = x * taps;
                    let mut acc = [zero; 4];
                    for block in 0..full {
                        let k = block * 4;
                        // SAFETY: `wbase + k + 4` is inside the coefficient row.
                        let weights = unsafe { vld1q_f32(weights_ptr.add(wbase + k)) };
                        let base = start + k;
                        for r in 0..4 {
                            // SAFETY: `base + 4` is inside the source row for a complete tap block.
                            let values = unsafe { vld1q_f32(sp[r].add(base)) };
                            acc[r] = vfmaq_f32(acc[r], values, weights);
                        }
                    }
                    let mut remainder = [0.0f32; 4];
                    for k in full * 4..taps {
                        // SAFETY: `wbase + k` and `start + k` are inside their tables and source row.
                        let weight = unsafe { *weights_ptr.add(wbase + k) };
                        let index = start + k;
                        for r in 0..4 {
                            // SAFETY: `index` is inside the source row.
                            remainder[r] += unsafe { *sp[r].add(index) } * weight;
                        }
                    }
                    for r in 0..4 {
                        let value = vaddvq_f32(acc[r]) + remainder[r];
                        // SAFETY: `x` is inside the destination row.
                        unsafe { *dp[r].add(x) = value };
                    }
                }
            }
            2 => {
                for x in 0..dst_width {
                    // SAFETY: `x` is inside `kernel.starts` and the coefficient table.
                    let start = unsafe { *starts_ptr.add(x) };
                    let wbase = x * taps;
                    let mut acc = [two; 4];
                    for block in 0..full {
                        let k = block * 4;
                        // SAFETY: `wbase + k + 4` is inside the coefficient row.
                        let weights = unsafe { vld1q_f32(weights_ptr.add(wbase + k)) };
                        let base = (start + k) * 2;
                        for r in 0..4 {
                            // SAFETY: the four tap pixels stay inside the source row for a complete block.
                            let p = unsafe { sp[r].add(base) };
                            let v0 = unsafe { vld1_f32(p) };
                            let v1 = unsafe { vld1_f32(p.add(2)) };
                            let v2 = unsafe { vld1_f32(p.add(4)) };
                            let v3 = unsafe { vld1_f32(p.add(6)) };
                            acc[r] = vfma_laneq_f32::<0>(acc[r], v0, weights);
                            acc[r] = vfma_laneq_f32::<1>(acc[r], v1, weights);
                            acc[r] = vfma_laneq_f32::<2>(acc[r], v2, weights);
                            acc[r] = vfma_laneq_f32::<3>(acc[r], v3, weights);
                        }
                    }
                    for k in full * 4..taps {
                        // SAFETY: `wbase + k` is inside the coefficient row.
                        let weight = unsafe { *weights_ptr.add(wbase + k) };
                        let index = (start + k) * 2;
                        for r in 0..4 {
                            // SAFETY: `index + 2` is inside the source row.
                            let values = unsafe { vld1_f32(sp[r].add(index)) };
                            acc[r] = vfma_n_f32(acc[r], values, weight);
                        }
                    }
                    for r in 0..4 {
                        let output = unsafe { dp[r].add(x * 2) };
                        // SAFETY: `x * 2 + 2` is inside the destination row.
                        unsafe {
                            *output = vget_lane_f32::<0>(acc[r]);
                            *output.add(1) = vget_lane_f32::<1>(acc[r]);
                        }
                    }
                }
            }
            3 => {
                let src_row_len = src_stride;
                for x in 0..dst_width {
                    // SAFETY: `x` is inside `kernel.starts` and the coefficient table.
                    let start = unsafe { *starts_ptr.add(x) };
                    let wbase = x * taps;
                    let mut acc = [zero; 4];
                    for block in 0..full {
                        let k = block * 4;
                        // SAFETY: `wbase + k + 4` is inside the coefficient row.
                        let weights = unsafe { vld1q_f32(weights_ptr.add(wbase + k)) };
                        let base = (start + k) * 3;
                        if base + 16 <= src_row_len {
                            for r in 0..4 {
                                // SAFETY: the block ends at `base + 16 <= src_row_len`, inside the source row.
                                let p = unsafe { sp[r].add(base) };
                                // SAFETY: all four vector loads stay inside the source row.
                                let (v0, v1, v2, v3) =
                                    unsafe { (vld1q_f32(p), vld1q_f32(p.add(3)), vld1q_f32(p.add(6)), vld1q_f32(p.add(9))) };
                                acc[r] = vfmaq_laneq_f32::<0>(acc[r], v0, weights);
                                acc[r] = vfmaq_laneq_f32::<1>(acc[r], v1, weights);
                                acc[r] = vfmaq_laneq_f32::<2>(acc[r], v2, weights);
                                acc[r] = vfmaq_laneq_f32::<3>(acc[r], v3, weights);
                            }
                        } else {
                            for r in 0..4 {
                                let row = sp[r];
                                let v0 = load_rgb!(row, base, src_row_len);
                                let v1 = load_rgb!(row, base + 3, src_row_len);
                                let v2 = load_rgb!(row, base + 6, src_row_len);
                                let v3 = load_rgb!(row, base + 9, src_row_len);
                                acc[r] = vfmaq_laneq_f32::<0>(acc[r], v0, weights);
                                acc[r] = vfmaq_laneq_f32::<1>(acc[r], v1, weights);
                                acc[r] = vfmaq_laneq_f32::<2>(acc[r], v2, weights);
                                acc[r] = vfmaq_laneq_f32::<3>(acc[r], v3, weights);
                            }
                        }
                    }
                    for k in full * 4..taps {
                        // SAFETY: `wbase + k` is inside the coefficient row.
                        let weight = unsafe { *weights_ptr.add(wbase + k) };
                        let index = (start + k) * 3;
                        for r in 0..4 {
                            let values = load_rgb!(sp[r], index, src_row_len);
                            acc[r] = vfmaq_n_f32(acc[r], values, weight);
                        }
                    }
                    for r in 0..4 {
                        let output = unsafe { dp[r].add(x * 3) };
                        // SAFETY: `x * 3 + 3 <= row_len` is inside the destination row.
                        unsafe {
                            *output = vgetq_lane_f32::<0>(acc[r]);
                            *output.add(1) = vgetq_lane_f32::<1>(acc[r]);
                            *output.add(2) = vgetq_lane_f32::<2>(acc[r]);
                        }
                    }
                }
            }
            _ => {
                for x in 0..dst_width {
                    // SAFETY: `x` is inside `kernel.starts` and the coefficient table.
                    let start = unsafe { *starts_ptr.add(x) };
                    let wbase = x * taps;
                    let mut acc = [zero; 4];
                    for block in 0..full {
                        let k = block * 4;
                        // SAFETY: `wbase + k + 4` is inside the coefficient row.
                        let weights = unsafe { vld1q_f32(weights_ptr.add(wbase + k)) };
                        let base = (start + k) * 4;
                        for r in 0..4 {
                            // SAFETY: the four tap pixels stay inside the source row for a complete block.
                            let p = unsafe { sp[r].add(base) };
                            let v0 = unsafe { vld1q_f32(p) };
                            let v1 = unsafe { vld1q_f32(p.add(4)) };
                            let v2 = unsafe { vld1q_f32(p.add(8)) };
                            let v3 = unsafe { vld1q_f32(p.add(12)) };
                            acc[r] = vfmaq_laneq_f32::<0>(acc[r], v0, weights);
                            acc[r] = vfmaq_laneq_f32::<1>(acc[r], v1, weights);
                            acc[r] = vfmaq_laneq_f32::<2>(acc[r], v2, weights);
                            acc[r] = vfmaq_laneq_f32::<3>(acc[r], v3, weights);
                        }
                    }
                    for k in full * 4..taps {
                        // SAFETY: `wbase + k` is inside the coefficient row.
                        let weight = unsafe { *weights_ptr.add(wbase + k) };
                        let index = (start + k) * 4;
                        for r in 0..4 {
                            // SAFETY: `index + 4` is inside the source row.
                            let values = unsafe { vld1q_f32(sp[r].add(index)) };
                            acc[r] = vfmaq_n_f32(acc[r], values, weight);
                        }
                    }
                    for r in 0..4 {
                        // SAFETY: `x * 4 + 4` is inside the destination row.
                        unsafe { vst1q_f32(dp[r].add(x * 4), acc[r]) };
                    }
                }
            }
        }
    }
    let tail_start = groups * 4;
    if tail_start < rows {
        // SAFETY: the tail contains complete source and destination rows inside the slices.
        unsafe { horizontal_tail::<C>(src, src_stride, dst, tail_start, rows, dst_width, kernel) };
    }
    rows
}

#[target_feature(enable = "neon")]
unsafe fn horizontal_tail<const C: usize>(
    src: &[f32],
    src_stride: usize,
    dst: &mut [f32],
    start_row: usize,
    rows: usize,
    dst_width: usize,
    kernel: &AxisKernel,
) {
    let taps = kernel.taps;
    let full = taps / 4;
    let dst_stride = dst_width * C;
    let src_ptr = src.as_ptr();
    let dst_ptr = dst.as_mut_ptr();
    let starts_ptr = kernel.starts.as_ptr();
    let weights_ptr = kernel.weights.as_ptr();
    let zero = vdupq_n_f32(0.0);
    let two = vdup_n_f32(0.0);
    for y in start_row..rows {
        let sp = unsafe { src_ptr.add(y * src_stride) };
        let dp = unsafe { dst_ptr.add(y * dst_stride) };
        match C {
            1 => {
                for x in 0..dst_width {
                    // SAFETY: `x` is inside `kernel.starts`.
                    let start = unsafe { *starts_ptr.add(x) };
                    let wbase = x * taps;
                    let mut acc = zero;
                    for block in 0..full {
                        let k = block * 4;
                        // SAFETY: `wbase + k + 4` is inside the coefficient row.
                        let weights = unsafe { vld1q_f32(weights_ptr.add(wbase + k)) };
                        // SAFETY: `start + k + 4` is inside the source row for a complete block.
                        let values = unsafe { vld1q_f32(sp.add(start + k)) };
                        acc = vfmaq_f32(acc, values, weights);
                    }
                    let mut remainder = 0.0f32;
                    for k in full * 4..taps {
                        // SAFETY: `wbase + k` and `start + k` are inside their tables and source row.
                        unsafe {
                            remainder += *sp.add(start + k) * *weights_ptr.add(wbase + k);
                        }
                    }
                    // SAFETY: `x` is inside the destination row.
                    unsafe { *dp.add(x) = vaddvq_f32(acc) + remainder };
                }
            }
            2 => {
                for x in 0..dst_width {
                    // SAFETY: `x` is inside `kernel.starts`.
                    let start = unsafe { *starts_ptr.add(x) };
                    let wbase = x * taps;
                    let mut acc = two;
                    for block in 0..full {
                        let k = block * 4;
                        // SAFETY: `wbase + k + 4` is inside the coefficient row.
                        let weights = unsafe { vld1q_f32(weights_ptr.add(wbase + k)) };
                        // SAFETY: the four tap pixels stay inside the source row for a complete block.
                        let p = unsafe { sp.add((start + k) * 2) };
                        let v0 = unsafe { vld1_f32(p) };
                        let v1 = unsafe { vld1_f32(p.add(2)) };
                        let v2 = unsafe { vld1_f32(p.add(4)) };
                        let v3 = unsafe { vld1_f32(p.add(6)) };
                        acc = vfma_laneq_f32::<0>(acc, v0, weights);
                        acc = vfma_laneq_f32::<1>(acc, v1, weights);
                        acc = vfma_laneq_f32::<2>(acc, v2, weights);
                        acc = vfma_laneq_f32::<3>(acc, v3, weights);
                    }
                    for k in full * 4..taps {
                        // SAFETY: `wbase + k` is inside the coefficient row.
                        let weight = unsafe { *weights_ptr.add(wbase + k) };
                        // SAFETY: `(start + k) * 2 + 2` is inside the source row.
                        let values = unsafe { vld1_f32(sp.add((start + k) * 2)) };
                        acc = vfma_n_f32(acc, values, weight);
                    }
                    let output = unsafe { dp.add(x * 2) };
                    // SAFETY: `x * 2 + 2` is inside the destination row.
                    unsafe {
                        *output = vget_lane_f32::<0>(acc);
                        *output.add(1) = vget_lane_f32::<1>(acc);
                    }
                }
            }
            3 => {
                let src_row_len = src_stride;
                for x in 0..dst_width {
                    // SAFETY: `x` is inside `kernel.starts`.
                    let start = unsafe { *starts_ptr.add(x) };
                    let wbase = x * taps;
                    let mut acc = zero;
                    for block in 0..full {
                        let k = block * 4;
                        // SAFETY: `wbase + k + 4` is inside the coefficient row.
                        let weights = unsafe { vld1q_f32(weights_ptr.add(wbase + k)) };
                        let base = (start + k) * 3;
                        if base + 16 <= src_row_len {
                            // SAFETY: the block ends at `base + 16 <= src_row_len`, inside the source row.
                            let p = unsafe { sp.add(base) };
                            // SAFETY: all four vector loads stay inside the source row.
                            let (v0, v1, v2, v3) = unsafe { (vld1q_f32(p), vld1q_f32(p.add(3)), vld1q_f32(p.add(6)), vld1q_f32(p.add(9))) };
                            acc = vfmaq_laneq_f32::<0>(acc, v0, weights);
                            acc = vfmaq_laneq_f32::<1>(acc, v1, weights);
                            acc = vfmaq_laneq_f32::<2>(acc, v2, weights);
                            acc = vfmaq_laneq_f32::<3>(acc, v3, weights);
                        } else {
                            let v0 = load_rgb!(sp, base, src_row_len);
                            let v1 = load_rgb!(sp, base + 3, src_row_len);
                            let v2 = load_rgb!(sp, base + 6, src_row_len);
                            let v3 = load_rgb!(sp, base + 9, src_row_len);
                            acc = vfmaq_laneq_f32::<0>(acc, v0, weights);
                            acc = vfmaq_laneq_f32::<1>(acc, v1, weights);
                            acc = vfmaq_laneq_f32::<2>(acc, v2, weights);
                            acc = vfmaq_laneq_f32::<3>(acc, v3, weights);
                        }
                    }
                    for k in full * 4..taps {
                        // SAFETY: `wbase + k` is inside the coefficient row.
                        let weight = unsafe { *weights_ptr.add(wbase + k) };
                        let index = (start + k) * 3;
                        let values = load_rgb!(sp, index, src_row_len);
                        acc = vfmaq_n_f32(acc, values, weight);
                    }
                    let output = unsafe { dp.add(x * 3) };
                    // SAFETY: `x * 3 + 3 <= row_len` is inside the destination row.
                    unsafe {
                        *output = vgetq_lane_f32::<0>(acc);
                        *output.add(1) = vgetq_lane_f32::<1>(acc);
                        *output.add(2) = vgetq_lane_f32::<2>(acc);
                    }
                }
            }
            _ => {
                for x in 0..dst_width {
                    // SAFETY: `x` is inside `kernel.starts`.
                    let start = unsafe { *starts_ptr.add(x) };
                    let wbase = x * taps;
                    let mut acc = zero;
                    for block in 0..full {
                        let k = block * 4;
                        // SAFETY: `wbase + k + 4` is inside the coefficient row.
                        let weights = unsafe { vld1q_f32(weights_ptr.add(wbase + k)) };
                        // SAFETY: the four tap pixels stay inside the source row for a complete block.
                        let p = unsafe { sp.add((start + k) * 4) };
                        let v0 = unsafe { vld1q_f32(p) };
                        let v1 = unsafe { vld1q_f32(p.add(4)) };
                        let v2 = unsafe { vld1q_f32(p.add(8)) };
                        let v3 = unsafe { vld1q_f32(p.add(12)) };
                        acc = vfmaq_laneq_f32::<0>(acc, v0, weights);
                        acc = vfmaq_laneq_f32::<1>(acc, v1, weights);
                        acc = vfmaq_laneq_f32::<2>(acc, v2, weights);
                        acc = vfmaq_laneq_f32::<3>(acc, v3, weights);
                    }
                    for k in full * 4..taps {
                        // SAFETY: `wbase + k` is inside the coefficient row.
                        let weight = unsafe { *weights_ptr.add(wbase + k) };
                        // SAFETY: the tap pixel stays inside the source row.
                        let values = unsafe { vld1q_f32(sp.add((start + k) * 4)) };
                        acc = vfmaq_n_f32(acc, values, weight);
                    }
                    // SAFETY: `x * 4 + 4` is inside the destination row.
                    unsafe { vst1q_f32(dp.add(x * 4), acc) };
                }
            }
        }
    }
}

#[inline(always)]
fn encode_u8(value: f32) -> u8 {
    (value * 255.0).round().clamp(0.0, 255.0) as u8
}

#[expect(clippy::too_many_arguments, reason = "resize strip kernel shares tap and layout parameters")]
#[target_feature(enable = "neon")]
pub(super) unsafe fn horizontal_store_u8<const C: usize>(
    src: &[f32],
    src_stride: usize,
    dst: *mut u8,
    dst_stride: usize,
    rows: usize,
    dst_width: usize,
    kernel: &AxisKernel,
    need_alpha: bool,
) {
    if rows == 0 {
        return;
    }
    let taps = kernel.taps;
    let full = taps / 4;
    let src_ptr = src.as_ptr();
    let starts_ptr = kernel.starts.as_ptr();
    let weights_ptr = kernel.weights.as_ptr();
    let zero = vdupq_n_f32(0.0);
    let two = vdup_n_f32(0.0);
    let scale = vdupq_n_f32(255.0);
    let one = vdupq_n_f32(1.0);
    let mut sp = [src_ptr; 4];
    let mut dp = [dst; 4];
    for row in 0..rows {
        // SAFETY: `rows` is at most four and the source rows are inside the slice.
        sp[row] = unsafe { src_ptr.add(row * src_stride) };
        // SAFETY: `rows` is at most four and each row stays inside the destination plane.
        dp[row] = unsafe { dst.add(row * dst_stride) };
    }
    for row in rows..4 {
        sp[row] = sp[0];
    }
    match C {
        1 => {
            for x in 0..dst_width {
                // SAFETY: `x` is inside `kernel.starts` and the coefficient table.
                let start = unsafe { *starts_ptr.add(x) };
                let wbase = x * taps;
                let mut acc = [zero; 4];
                for block in 0..full {
                    let k = block * 4;
                    // SAFETY: `wbase + k + 4` is inside the coefficient row.
                    let weights = unsafe { vld1q_f32(weights_ptr.add(wbase + k)) };
                    let base = start + k;
                    for row in 0..4 {
                        // SAFETY: the four-tap block stays inside the padded source row.
                        let values = unsafe { vld1q_f32(sp[row].add(base)) };
                        acc[row] = vfmaq_f32(acc[row], values, weights);
                    }
                }
                let mut remainder = [0.0f32; 4];
                for k in full * 4..taps {
                    // SAFETY: `wbase + k` and `start + k` are inside their tables and source row.
                    let weight = unsafe { *weights_ptr.add(wbase + k) };
                    let index = start + k;
                    for row in 0..4 {
                        // SAFETY: `index` is inside the padded source row.
                        remainder[row] += unsafe { *sp[row].add(index) } * weight;
                    }
                }
                for row in 0..4 {
                    if row < rows {
                        let value = vaddvq_f32(acc[row]) + remainder[row];
                        // SAFETY: `x` is inside the destination row.
                        unsafe { *dp[row].add(x) = encode_u8(value) };
                    }
                }
            }
        }
        2 => {
            for x in 0..dst_width {
                // SAFETY: `x` is inside `kernel.starts` and the coefficient table.
                let start = unsafe { *starts_ptr.add(x) };
                let wbase = x * taps;
                let mut acc = [two; 4];
                for block in 0..full {
                    let k = block * 4;
                    // SAFETY: `wbase + k + 4` is inside the coefficient row.
                    let weights = unsafe { vld1q_f32(weights_ptr.add(wbase + k)) };
                    let base = (start + k) * 2;
                    for row in 0..4 {
                        // SAFETY: the four-tap block stays inside the padded source row.
                        let p = unsafe { sp[row].add(base) };
                        // SAFETY: all four vector loads stay inside the padded source row.
                        let (v0, v1, v2, v3) = unsafe { (vld1_f32(p), vld1_f32(p.add(2)), vld1_f32(p.add(4)), vld1_f32(p.add(6))) };
                        acc[row] = vfma_laneq_f32::<0>(acc[row], v0, weights);
                        acc[row] = vfma_laneq_f32::<1>(acc[row], v1, weights);
                        acc[row] = vfma_laneq_f32::<2>(acc[row], v2, weights);
                        acc[row] = vfma_laneq_f32::<3>(acc[row], v3, weights);
                    }
                }
                for k in full * 4..taps {
                    // SAFETY: `wbase + k` is inside the coefficient row.
                    let weight = unsafe { *weights_ptr.add(wbase + k) };
                    let index = (start + k) * 2;
                    for row in 0..4 {
                        // SAFETY: `index + 2` is inside the padded source row.
                        let values = unsafe { vld1_f32(sp[row].add(index)) };
                        acc[row] = vfma_n_f32(acc[row], values, weight);
                    }
                }
                for row in 0..4 {
                    if row < rows {
                        let mut color = vget_lane_f32::<0>(acc[row]);
                        let alpha = vget_lane_f32::<1>(acc[row]);
                        if need_alpha {
                            if alpha == 0.0 {
                                color = 0.0;
                            } else {
                                color /= alpha;
                            }
                        }
                        // SAFETY: `x * 2 + 2` is inside the destination row.
                        unsafe {
                            *dp[row].add(x * 2) = encode_u8(color);
                            *dp[row].add(x * 2 + 1) = encode_u8(alpha);
                        }
                    }
                }
            }
        }
        3 => {
            for x in 0..dst_width {
                // SAFETY: `x` is inside `kernel.starts` and the coefficient table.
                let start = unsafe { *starts_ptr.add(x) };
                let wbase = x * taps;
                let mut acc = [zero; 4];
                for block in 0..full {
                    let k = block * 4;
                    // SAFETY: `wbase + k + 4` is inside the coefficient row.
                    let weights = unsafe { vld1q_f32(weights_ptr.add(wbase + k)) };
                    let base = (start + k) * 3;
                    for row in 0..4 {
                        // SAFETY: the four tap pixels and trailing padding stay inside the source row.
                        let p = unsafe { sp[row].add(base) };
                        // SAFETY: the padded row covers all four overlapping vector loads.
                        let (v0, v1, v2, v3) = unsafe { (vld1q_f32(p), vld1q_f32(p.add(3)), vld1q_f32(p.add(6)), vld1q_f32(p.add(9))) };
                        acc[row] = vfmaq_laneq_f32::<0>(acc[row], v0, weights);
                        acc[row] = vfmaq_laneq_f32::<1>(acc[row], v1, weights);
                        acc[row] = vfmaq_laneq_f32::<2>(acc[row], v2, weights);
                        acc[row] = vfmaq_laneq_f32::<3>(acc[row], v3, weights);
                    }
                }
                for k in full * 4..taps {
                    // SAFETY: `wbase + k` is inside the coefficient row.
                    let weight = unsafe { *weights_ptr.add(wbase + k) };
                    let index = (start + k) * 3;
                    for row in 0..4 {
                        // SAFETY: the padded source row covers the four-float load.
                        let values = unsafe { vld1q_f32(sp[row].add(index)) };
                        acc[row] = vfmaq_n_f32(acc[row], values, weight);
                    }
                }
                for row in 0..4 {
                    if row < rows {
                        let scaled = vmulq_f32(acc[row], scale);
                        let rounded = vrndaq_f32(scaled);
                        let converted = vcvtq_s32_f32(rounded);
                        let narrowed = vqmovn_s32(converted);
                        let bytes = vqmovun_s16(vcombine_s16(narrowed, narrowed));
                        let out = unsafe { dp[row].add(x * 3) };
                        // SAFETY: `x * 3 + 3` is inside the destination row.
                        unsafe {
                            vst1_lane_u16::<0>(out.cast::<u16>(), vreinterpret_u16_u8(bytes));
                            *out.add(2) = vget_lane_u8::<2>(bytes);
                        }
                    }
                }
            }
        }
        _ => {
            for x in 0..dst_width {
                // SAFETY: `x` is inside `kernel.starts` and the coefficient table.
                let start = unsafe { *starts_ptr.add(x) };
                let wbase = x * taps;
                let mut acc = [zero; 4];
                for block in 0..full {
                    let k = block * 4;
                    // SAFETY: `wbase + k + 4` is inside the coefficient row.
                    let weights = unsafe { vld1q_f32(weights_ptr.add(wbase + k)) };
                    let base = (start + k) * 4;
                    for row in 0..4 {
                        // SAFETY: the four tap pixels stay inside the padded source row.
                        let p = unsafe { sp[row].add(base) };
                        // SAFETY: all four vector loads stay inside the padded source row.
                        let (v0, v1, v2, v3) = unsafe { (vld1q_f32(p), vld1q_f32(p.add(4)), vld1q_f32(p.add(8)), vld1q_f32(p.add(12))) };
                        acc[row] = vfmaq_laneq_f32::<0>(acc[row], v0, weights);
                        acc[row] = vfmaq_laneq_f32::<1>(acc[row], v1, weights);
                        acc[row] = vfmaq_laneq_f32::<2>(acc[row], v2, weights);
                        acc[row] = vfmaq_laneq_f32::<3>(acc[row], v3, weights);
                    }
                }
                for k in full * 4..taps {
                    // SAFETY: `wbase + k` is inside the coefficient row.
                    let weight = unsafe { *weights_ptr.add(wbase + k) };
                    let index = (start + k) * 4;
                    for row in 0..4 {
                        // SAFETY: `index + 4` is inside the source row.
                        let values = unsafe { vld1q_f32(sp[row].add(index)) };
                        acc[row] = vfmaq_n_f32(acc[row], values, weight);
                    }
                }
                for row in 0..4 {
                    if row < rows {
                        let mut value = acc[row];
                        if need_alpha {
                            let alpha = vgetq_lane_f32::<3>(value);
                            let alpha_vector = vdupq_laneq_f32::<3>(value);
                            let is_zero = vceqq_f32(alpha_vector, zero);
                            let safe = vbslq_f32(is_zero, one, alpha_vector);
                            value = vbslq_f32(is_zero, zero, vdivq_f32(value, safe));
                            value = vsetq_lane_f32::<3>(alpha, value);
                        }
                        let scaled = vmulq_f32(value, scale);
                        let rounded = vrndaq_f32(scaled);
                        let converted = vcvtq_s32_f32(rounded);
                        let narrowed = vqmovn_s32(converted);
                        let bytes = vqmovun_s16(vcombine_s16(narrowed, narrowed));
                        // SAFETY: `x * 4 + 4` is inside the destination row.
                        unsafe {
                            vst1_lane_u32::<0>(dp[row].add(x * 4).cast::<u32>(), vreinterpret_u32_u8(bytes));
                        }
                    }
                }
            }
        }
    }
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn vertical_f32<const C: usize>(
    src: &[f32],
    src_stride: usize,
    dst: &mut [f32],
    y_start: usize,
    y_count: usize,
    kernel: &AxisKernel,
    source_start: usize,
) {
    let row_len = src_stride;
    let taps = kernel.taps;
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let starts_ptr = kernel.starts.as_ptr();
    let weights_ptr = kernel.weights.as_ptr();
    let zero = vdupq_n_f32(0.0);
    let _ = C;
    for local_y in 0..y_count {
        let y = y_start + local_y;
        // SAFETY: `y` is inside `kernel.starts` and `source_start` is within the source slice.
        let start = unsafe { *starts_ptr.add(y) } - source_start;
        let wbase = y * taps;
        let out = unsafe { dp.add(local_y * row_len) };
        let mut x = 0usize;
        while x + 16 <= row_len {
            let mut a0 = zero;
            let mut a1 = zero;
            let mut a2 = zero;
            let mut a3 = zero;
            let mut p = unsafe { sp.add(start * row_len + x) };
            for k in 0..taps {
                // SAFETY: `wbase + k` is inside the coefficient row.
                let weight = unsafe { *weights_ptr.add(wbase + k) };
                // SAFETY: the tap rows and vector columns stay inside the source buffer.
                unsafe {
                    a0 = vfmaq_n_f32(a0, vld1q_f32(p), weight);
                    a1 = vfmaq_n_f32(a1, vld1q_f32(p.add(4)), weight);
                    a2 = vfmaq_n_f32(a2, vld1q_f32(p.add(8)), weight);
                    a3 = vfmaq_n_f32(a3, vld1q_f32(p.add(12)), weight);
                    p = p.add(row_len);
                }
            }
            // SAFETY: `x + 16 <= row_len` stays inside the output row.
            unsafe {
                vst1q_f32(out.add(x), a0);
                vst1q_f32(out.add(x + 4), a1);
                vst1q_f32(out.add(x + 8), a2);
                vst1q_f32(out.add(x + 12), a3);
            }
            x += 16;
        }
        while x + 4 <= row_len {
            let mut a = zero;
            let mut p = unsafe { sp.add(start * row_len + x) };
            for k in 0..taps {
                // SAFETY: `wbase + k` is inside the coefficient row.
                let weight = unsafe { *weights_ptr.add(wbase + k) };
                // SAFETY: the tap rows and vector columns stay inside the source buffer.
                unsafe {
                    a = vfmaq_n_f32(a, vld1q_f32(p), weight);
                    p = p.add(row_len);
                }
            }
            // SAFETY: `x + 4 <= row_len` stays inside the output row.
            unsafe { vst1q_f32(out.add(x), a) };
            x += 4;
        }
        while x < row_len {
            let mut value = 0.0f32;
            for k in 0..taps {
                // SAFETY: `wbase + k` and the tap row are inside their buffers.
                unsafe {
                    value += *sp.add((start + k) * row_len + x) * *weights_ptr.add(wbase + k);
                }
            }
            // SAFETY: `x < row_len` stays inside the output row.
            unsafe { *out.add(x) = value };
            x += 1;
        }
    }
}

#[target_feature(enable = "neon")]
#[expect(clippy::too_many_arguments, reason = "u8 vertical kernel carries source and padded destination parameters")]
pub(super) unsafe fn vertical_u8_to_f32(
    src: &[u8],
    src_stride: usize,
    row_len: usize,
    dst: &mut [f32],
    dst_stride: usize,
    y_start: usize,
    y_count: usize,
    kernel: &AxisKernel,
    source_start: usize,
) {
    let taps = kernel.taps;
    let scale = 1.0 / ((1u32 << kernel.precision) as f32 * 255.0);
    let scale_vec = vdupq_n_f32(scale);
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    let starts_ptr = kernel.starts.as_ptr();
    let coeffs_ptr = kernel.quantized.as_ptr();
    macro_rules! accumulate_32 {
        ($acc:expr, $row:expr, $coeff:expr) => {{
            // SAFETY: `x + 32 <= row_len` keeps both sixteen-byte loads inside the source row.
            let (low, high) = unsafe { (vld1q_u8($row), vld1q_u8($row.add(16))) };
            let a0 = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(low)));
            let a1 = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(low)));
            let a2 = vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(high)));
            let a3 = vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(high)));
            $acc[0] = vmlal_s16($acc[0], vget_low_s16(a0), $coeff);
            $acc[1] = vmlal_s16($acc[1], vget_high_s16(a0), $coeff);
            $acc[2] = vmlal_s16($acc[2], vget_low_s16(a1), $coeff);
            $acc[3] = vmlal_s16($acc[3], vget_high_s16(a1), $coeff);
            $acc[4] = vmlal_s16($acc[4], vget_low_s16(a2), $coeff);
            $acc[5] = vmlal_s16($acc[5], vget_high_s16(a2), $coeff);
            $acc[6] = vmlal_s16($acc[6], vget_low_s16(a3), $coeff);
            $acc[7] = vmlal_s16($acc[7], vget_high_s16(a3), $coeff);
        }};
    }
    macro_rules! accumulate_pair_32 {
        ($acc:expr, $first:expr, $second:expr, $coeff:expr) => {{
            // SAFETY: `x + 32 <= row_len` keeps all four sixteen-byte loads inside their source rows.
            let (first_low, first_high, second_low, second_high) =
                unsafe { (vld1q_u8($first), vld1q_u8($first.add(16)), vld1q_u8($second), vld1q_u8($second.add(16))) };
            let a0 = vreinterpretq_s16_u16(vaddq_u16(vmovl_u8(vget_low_u8(first_low)), vmovl_u8(vget_low_u8(second_low))));
            let a1 = vreinterpretq_s16_u16(vaddq_u16(vmovl_u8(vget_high_u8(first_low)), vmovl_u8(vget_high_u8(second_low))));
            let a2 = vreinterpretq_s16_u16(vaddq_u16(vmovl_u8(vget_low_u8(first_high)), vmovl_u8(vget_low_u8(second_high))));
            let a3 = vreinterpretq_s16_u16(vaddq_u16(vmovl_u8(vget_high_u8(first_high)), vmovl_u8(vget_high_u8(second_high))));
            $acc[0] = vmlal_s16($acc[0], vget_low_s16(a0), $coeff);
            $acc[1] = vmlal_s16($acc[1], vget_high_s16(a0), $coeff);
            $acc[2] = vmlal_s16($acc[2], vget_low_s16(a1), $coeff);
            $acc[3] = vmlal_s16($acc[3], vget_high_s16(a1), $coeff);
            $acc[4] = vmlal_s16($acc[4], vget_low_s16(a2), $coeff);
            $acc[5] = vmlal_s16($acc[5], vget_high_s16(a2), $coeff);
            $acc[6] = vmlal_s16($acc[6], vget_low_s16(a3), $coeff);
            $acc[7] = vmlal_s16($acc[7], vget_high_s16(a3), $coeff);
        }};
    }
    for local_y in 0..y_count {
        let y = y_start + local_y;
        // SAFETY: `y` is inside `kernel.starts`.
        let start = unsafe { *starts_ptr.add(y) } - source_start;
        let coeff_base = y * taps;
        let out = unsafe { dp.add(local_y * dst_stride) };
        let pairs = taps / 2;
        let symmetric = kernel.symmetric[y];
        let mut x = 0usize;
        while x + 32 <= row_len {
            let mut acc = [vdupq_n_s32(0); 8];
            if symmetric {
                for k in 0..pairs {
                    // SAFETY: the tap index is inside the coefficient row.
                    let coeff = vdup_n_s16(unsafe { *coeffs_ptr.add(coeff_base + k) });
                    // SAFETY: both tap rows and the 32-sample span stay inside the source buffer.
                    let first = unsafe { sp.add((start + k) * src_stride + x) };
                    // SAFETY: the mirrored tap row stays inside the source buffer.
                    let second = unsafe { sp.add((start + taps - 1 - k) * src_stride + x) };
                    accumulate_pair_32!(acc, first, second, coeff);
                }
                if taps % 2 == 1 {
                    // SAFETY: the middle tap index is inside the coefficient row.
                    let coeff = vdup_n_s16(unsafe { *coeffs_ptr.add(coeff_base + pairs) });
                    // SAFETY: the middle tap row and the 32-sample span stay inside the source buffer.
                    let row = unsafe { sp.add((start + pairs) * src_stride + x) };
                    accumulate_32!(acc, row, coeff);
                }
            } else {
                for k in 0..taps {
                    // SAFETY: the tap index is inside the coefficient row.
                    let coeff = vdup_n_s16(unsafe { *coeffs_ptr.add(coeff_base + k) });
                    // SAFETY: the tap row and the 32-sample span stay inside the source buffer.
                    let row = unsafe { sp.add((start + k) * src_stride + x) };
                    accumulate_32!(acc, row, coeff);
                }
            }
            let slice0 = vmulq_f32(vcvtq_f32_s32(acc[0]), scale_vec);
            let slice1 = vmulq_f32(vcvtq_f32_s32(acc[1]), scale_vec);
            let slice2 = vmulq_f32(vcvtq_f32_s32(acc[2]), scale_vec);
            let slice3 = vmulq_f32(vcvtq_f32_s32(acc[3]), scale_vec);
            let slice4 = vmulq_f32(vcvtq_f32_s32(acc[4]), scale_vec);
            let slice5 = vmulq_f32(vcvtq_f32_s32(acc[5]), scale_vec);
            let slice6 = vmulq_f32(vcvtq_f32_s32(acc[6]), scale_vec);
            let slice7 = vmulq_f32(vcvtq_f32_s32(acc[7]), scale_vec);
            // SAFETY: `x + 32 <= row_len` keeps all eight stores inside the output row.
            unsafe {
                vst1q_f32(out.add(x), slice0);
                vst1q_f32(out.add(x + 4), slice1);
                vst1q_f32(out.add(x + 8), slice2);
                vst1q_f32(out.add(x + 12), slice3);
                vst1q_f32(out.add(x + 16), slice4);
                vst1q_f32(out.add(x + 20), slice5);
                vst1q_f32(out.add(x + 24), slice6);
                vst1q_f32(out.add(x + 28), slice7);
            }
            x += 32;
        }
        while x + 8 <= row_len {
            let mut acc0 = vdupq_n_s32(0);
            let mut acc1 = vdupq_n_s32(0);
            for k in 0..taps {
                // SAFETY: the tap index is inside the coefficient row.
                let coeff = unsafe { *coeffs_ptr.add(coeff_base + k) };
                let coeffs = vdupq_n_s16(coeff);
                // SAFETY: the tap row and eight-sample span stay inside the source buffer.
                let row = unsafe { sp.add((start + k) * src_stride + x) };
                // SAFETY: eight samples stay inside the source row.
                let bytes = unsafe { vld1_u8(row) };
                let wide = vmovl_u8(bytes);
                let signed = vreinterpretq_s16_u16(wide);
                acc0 = vmlal_s16(acc0, vget_low_s16(signed), vget_low_s16(coeffs));
                acc1 = vmlal_s16(acc1, vget_high_s16(signed), vget_high_s16(coeffs));
            }
            let f0 = vmulq_f32(vcvtq_f32_s32(acc0), scale_vec);
            let f1 = vmulq_f32(vcvtq_f32_s32(acc1), scale_vec);
            // SAFETY: `x + 8 <= row_len` stays inside the output row.
            unsafe {
                vst1q_f32(out.add(x), f0);
                vst1q_f32(out.add(x + 4), f1);
            }
            x += 8;
        }
        while x < row_len {
            let mut acc = 0i32;
            for k in 0..taps {
                // SAFETY: the tap row and coefficient are inside their buffers.
                unsafe {
                    acc += i32::from(*sp.add((start + k) * src_stride + x)) * i32::from(*coeffs_ptr.add(coeff_base + k));
                }
            }
            // SAFETY: `x < row_len` stays inside the output row.
            unsafe { *out.add(x) = acc as f32 * scale };
            x += 1;
        }
    }
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn multiply_alpha_f32(values: &mut [f32], channels: usize) {
    let pointer = values.as_mut_ptr();
    if channels == 4 {
        let pixels = values.len() / 4;
        let mut i = 0usize;
        while i + 4 <= pixels {
            // SAFETY: sixteen floats stay inside the slice for four RGBA pixels.
            unsafe {
                let values = vld4q_f32(pointer.add(i * 4));
                let r = vmulq_f32(values.0, values.3);
                let g = vmulq_f32(values.1, values.3);
                let b = vmulq_f32(values.2, values.3);
                vst4q_f32(pointer.add(i * 4), float32x4x4_t(r, g, b, values.3));
            }
            i += 4;
        }
        while i < pixels {
            // SAFETY: one complete four-channel pixel stays inside the slice.
            unsafe {
                let offset = i * 4;
                let alpha = *pointer.add(offset + 3);
                *pointer.add(offset) *= alpha;
                *pointer.add(offset + 1) *= alpha;
                *pointer.add(offset + 2) *= alpha;
            }
            i += 1;
        }
    } else if channels == 2 {
        let pixels = values.len() / 2;
        let mut i = 0usize;
        while i + 4 <= pixels {
            // SAFETY: eight floats stay inside the slice for four two-channel pixels.
            unsafe {
                let values = vld2q_f32(pointer.add(i * 2));
                let color = vmulq_f32(values.0, values.1);
                vst2q_f32(pointer.add(i * 2), float32x4x2_t(color, values.1));
            }
            i += 4;
        }
        while i < pixels {
            // SAFETY: one complete two-channel pixel stays inside the slice.
            unsafe {
                let offset = i * 2;
                let alpha = *pointer.add(offset + 1);
                *pointer.add(offset) *= alpha;
            }
            i += 1;
        }
    }
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn divide_alpha_f32(values: &mut [f32], channels: usize) {
    let pointer = values.as_mut_ptr();
    let zero = vdupq_n_f32(0.0);
    let one = vdupq_n_f32(1.0);
    if channels == 4 {
        let pixels = values.len() / 4;
        let mut i = 0usize;
        while i + 4 <= pixels {
            // SAFETY: sixteen floats stay inside the slice for four RGBA pixels.
            unsafe {
                let values = vld4q_f32(pointer.add(i * 4));
                let is_zero = vceqq_f32(values.3, zero);
                let safe = vbslq_f32(is_zero, one, values.3);
                let r = vbslq_f32(is_zero, zero, vdivq_f32(values.0, safe));
                let g = vbslq_f32(is_zero, zero, vdivq_f32(values.1, safe));
                let b = vbslq_f32(is_zero, zero, vdivq_f32(values.2, safe));
                vst4q_f32(pointer.add(i * 4), float32x4x4_t(r, g, b, values.3));
            }
            i += 4;
        }
        while i < pixels {
            // SAFETY: one complete four-channel pixel stays inside the slice.
            unsafe {
                let offset = i * 4;
                let alpha = *pointer.add(offset + 3);
                if alpha == 0.0 {
                    *pointer.add(offset) = 0.0;
                    *pointer.add(offset + 1) = 0.0;
                    *pointer.add(offset + 2) = 0.0;
                } else {
                    *pointer.add(offset) /= alpha;
                    *pointer.add(offset + 1) /= alpha;
                    *pointer.add(offset + 2) /= alpha;
                }
            }
            i += 1;
        }
    } else if channels == 2 {
        let pixels = values.len() / 2;
        let mut i = 0usize;
        while i + 4 <= pixels {
            // SAFETY: eight floats stay inside the slice for four two-channel pixels.
            unsafe {
                let values = vld2q_f32(pointer.add(i * 2));
                let is_zero = vceqq_f32(values.1, zero);
                let safe = vbslq_f32(is_zero, one, values.1);
                let color = vbslq_f32(is_zero, zero, vdivq_f32(values.0, safe));
                vst2q_f32(pointer.add(i * 2), float32x4x2_t(color, values.1));
            }
            i += 4;
        }
        while i < pixels {
            // SAFETY: one complete two-channel pixel stays inside the slice.
            unsafe {
                let offset = i * 2;
                let alpha = *pointer.add(offset + 1);
                if alpha == 0.0 {
                    *pointer.add(offset) = 0.0;
                } else {
                    *pointer.add(offset) /= alpha;
                }
            }
            i += 1;
        }
    }
}

macro_rules! alpha_mul_u16 {
    ($color:expr, $alpha:expr) => {{
        let product = vmulq_u16($color, $alpha);
        let biased = vaddq_u16(product, vdupq_n_u16(128));
        vshrq_n_u16::<8>(vaddq_u16(biased, vshrq_n_u16::<8>(biased)))
    }};
}

#[target_feature(enable = "neon")]
pub(super) unsafe fn multiply_alpha_u8_rows(src: &[u8], src_stride: usize, dst: &mut [u8], row_len: usize, height: usize, channels: usize) {
    let sp = src.as_ptr();
    let dp = dst.as_mut_ptr();
    if channels == 4 {
        let pixels = row_len / 4;
        for y in 0..height {
            let source_row = unsafe { sp.add(y * src_stride) };
            let target_row = unsafe { dp.add(y * row_len) };
            let mut i = 0usize;
            while i + 16 <= pixels {
                // SAFETY: sixteen RGBA pixels stay inside both rows.
                unsafe {
                    let v = vld4q_u8(source_row.add(i * 4));
                    let a_lo = vmovl_u8(vget_low_u8(v.3));
                    let a_hi = vmovl_u8(vget_high_u8(v.3));
                    let r = vcombine_u8(
                        vqmovn_u16(alpha_mul_u16!(vmovl_u8(vget_low_u8(v.0)), a_lo)),
                        vqmovn_u16(alpha_mul_u16!(vmovl_u8(vget_high_u8(v.0)), a_hi)),
                    );
                    let g = vcombine_u8(
                        vqmovn_u16(alpha_mul_u16!(vmovl_u8(vget_low_u8(v.1)), a_lo)),
                        vqmovn_u16(alpha_mul_u16!(vmovl_u8(vget_high_u8(v.1)), a_hi)),
                    );
                    let b = vcombine_u8(
                        vqmovn_u16(alpha_mul_u16!(vmovl_u8(vget_low_u8(v.2)), a_lo)),
                        vqmovn_u16(alpha_mul_u16!(vmovl_u8(vget_high_u8(v.2)), a_hi)),
                    );
                    vst4q_u8(target_row.add(i * 4), uint8x16x4_t(r, g, b, v.3));
                }
                i += 16;
            }
            while i < pixels {
                let offset = i * 4;
                let alpha = u32::from(unsafe { *source_row.add(offset + 3) });
                // SAFETY: one RGBA pixel stays inside both rows.
                unsafe {
                    *target_row.add(offset) = ((u32::from(*source_row.add(offset)) * alpha + 127) / 255) as u8;
                    *target_row.add(offset + 1) = ((u32::from(*source_row.add(offset + 1)) * alpha + 127) / 255) as u8;
                    *target_row.add(offset + 2) = ((u32::from(*source_row.add(offset + 2)) * alpha + 127) / 255) as u8;
                    *target_row.add(offset + 3) = *source_row.add(offset + 3);
                }
                i += 1;
            }
        }
    } else if channels == 2 {
        let pixels = row_len / 2;
        for y in 0..height {
            let source_row = unsafe { sp.add(y * src_stride) };
            let target_row = unsafe { dp.add(y * row_len) };
            let mut i = 0usize;
            while i + 16 <= pixels {
                // SAFETY: sixteen two-channel pixels stay inside both rows.
                unsafe {
                    let v = vld2q_u8(source_row.add(i * 2));
                    let a_lo = vmovl_u8(vget_low_u8(v.1));
                    let a_hi = vmovl_u8(vget_high_u8(v.1));
                    let color = vcombine_u8(
                        vqmovn_u16(alpha_mul_u16!(vmovl_u8(vget_low_u8(v.0)), a_lo)),
                        vqmovn_u16(alpha_mul_u16!(vmovl_u8(vget_high_u8(v.0)), a_hi)),
                    );
                    vst2q_u8(target_row.add(i * 2), uint8x16x2_t(color, v.1));
                }
                i += 16;
            }
            while i < pixels {
                let offset = i * 2;
                let alpha = u32::from(unsafe { *source_row.add(offset + 1) });
                // SAFETY: one two-channel pixel stays inside both rows.
                unsafe {
                    *target_row.add(offset) = ((u32::from(*source_row.add(offset)) * alpha + 127) / 255) as u8;
                    *target_row.add(offset + 1) = *source_row.add(offset + 1);
                }
                i += 1;
            }
        }
    }
}
