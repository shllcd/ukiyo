use std::mem::size_of;

use crate::filter::Filter;

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
pub(super) struct KernelKey {
    pub(super) in_len: usize,
    pub(super) out_len: usize,
    pub(super) filter: Filter,
    pub(super) adaptive: bool,
}

pub(super) struct AxisKernel {
    pub(super) taps: usize,
    pub(super) starts: Vec<usize>,
    pub(super) weights: Vec<f32>,
    pub(super) quantized: Vec<i16>,
    pub(super) symmetric: Vec<bool>,
    pub(super) precision: u32,
}

impl AxisKernel {
    pub(super) fn build(in_len: usize, out_len: usize, filter: Filter, adaptive: bool) -> Self {
        let support = filter.support();
        let scale = in_len as f64 / out_len as f64;
        let filter_scale = if adaptive { scale.max(1.0) } else { 1.0 };
        let radius = support * filter_scale;
        let window = (radius.ceil() as usize) * 2 + 1;
        let window_taps = window.min(in_len);
        let recip = 1.0 / filter_scale;
        let mut starts = vec![0usize; out_len];
        let mut values = vec![0.0f32; out_len * window_taps];
        for (out, start_slot) in starts.iter_mut().enumerate() {
            let in_center = (out as f64 + 0.5) * scale;
            let center = in_center - 0.5;
            let x_min = (in_center - radius).floor().max(0.0) as usize;
            let x_max = (in_center + radius).ceil().min(in_len as f64).max(0.0) as usize;
            let start = x_min.min(in_len - window_taps);
            *start_slot = start;
            let base = out * window_taps;
            let mut sum = 0.0f64;
            if x_max > x_min {
                for x in x_min..x_max {
                    let weight = filter.weight((x as f64 - center) * recip);
                    values[base + (x - start)] = weight as f32;
                    sum += weight;
                }
            } else {
                let offset = x_min.min(in_len - 1).saturating_sub(start).min(window_taps - 1);
                values[base + offset] = 1.0;
                sum = 1.0;
            }
            if sum != 0.0 {
                for value in &mut values[base..base + window_taps] {
                    *value = (*value as f64 / sum) as f32;
                }
            }
        }
        let mut min_lead = window_taps;
        let mut max_end = 0usize;
        for out in 0..out_len {
            let base = out * window_taps;
            let mut first = window_taps;
            let mut last = 0usize;
            for k in 0..window_taps {
                if values[base + k] != 0.0 {
                    if first == window_taps {
                        first = k;
                    }
                    last = k + 1;
                }
            }
            if first == window_taps {
                first = 0;
                last = window_taps;
            }
            min_lead = min_lead.min(first);
            max_end = max_end.max(last);
        }
        let taps = max_end.saturating_sub(min_lead).max(1);
        if taps != window_taps || min_lead != 0 {
            for (out, start_slot) in starts.iter_mut().enumerate() {
                *start_slot += min_lead;
                let source = out * window_taps + min_lead;
                let target = out * taps;
                if source != target {
                    values.copy_within(source..source + taps, target);
                }
            }
            values.truncate(out_len * taps);
        }
        let mut max_abs = 0.0f32;
        let mut max_sum_abs = 0.0f32;
        for out in 0..out_len {
            let mut sum_abs = 0.0f32;
            for &value in &values[out * taps..(out + 1) * taps] {
                let abs = value.abs();
                sum_abs += abs;
                if abs > max_abs {
                    max_abs = abs;
                }
            }
            if sum_abs > max_sum_abs {
                max_sum_abs = sum_abs;
            }
        }
        let mut precision = 14u32;
        loop {
            let scale = (1u32 << precision) as f32;
            let fits_coeff = max_abs * scale <= 32767.0;
            let fits_acc = max_sum_abs * 255.0 * scale <= i32::MAX as f32 / 2.0;
            if precision <= 4 || (fits_coeff && fits_acc) {
                break;
            }
            precision -= 1;
        }
        let scale = (1u32 << precision) as f32;
        let quantized = values.iter().map(|&value| (value * scale).round().clamp(-32768.0, 32767.0) as i16).collect::<Vec<_>>();
        let symmetric = (0..out_len)
            .map(|out| {
                let row = &quantized[out * taps..(out + 1) * taps];
                (0..taps / 2).all(|k| row[k] == row[taps - 1 - k])
            })
            .collect::<Vec<_>>();
        Self { taps, starts, weights: values, quantized, symmetric, precision }
    }

    pub(super) fn size_bytes(&self) -> usize {
        self.starts.capacity() * size_of::<usize>()
            + self.weights.capacity() * size_of::<f32>()
            + self.quantized.capacity() * size_of::<i16>()
            + self.symmetric.capacity()
    }
}
