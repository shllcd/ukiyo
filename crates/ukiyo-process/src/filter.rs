use core::f64::consts::PI;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Filter {
    Box,
    Bilinear,
    Hamming,
    CatmullRom,
    Mitchell,
    Gaussian,
    Spline16,
    Lanczos3,
}

impl Filter {
    pub const fn support(self) -> f64 {
        match self {
            Self::Box => 0.5,
            Self::Bilinear => 1.0,
            Self::Hamming => 1.0,
            Self::CatmullRom => 2.0,
            Self::Mitchell => 2.0,
            Self::Gaussian => 3.0,
            Self::Spline16 => 2.0,
            Self::Lanczos3 => 3.0,
        }
    }

    pub fn weight(self, x: f64) -> f64 {
        match self {
            Self::Box => box_filter(x),
            Self::Bilinear => bilinear_filter(x),
            Self::Hamming => hamming_filter(x),
            Self::CatmullRom => catmull_rom_filter(x),
            Self::Mitchell => mitchell_filter(x),
            Self::Gaussian => gaussian_filter(x),
            Self::Spline16 => spline16_filter(x),
            Self::Lanczos3 => lanczos3_filter(x),
        }
    }
}

fn box_filter(x: f64) -> f64 {
    if x > -0.5 && x <= 0.5 { 1.0 } else { 0.0 }
}

fn bilinear_filter(x: f64) -> f64 {
    let x = x.abs();
    if x < 1.0 { 1.0 - x } else { 0.0 }
}

fn hamming_filter(x: f64) -> f64 {
    let x = x.abs();
    if x == 0.0 {
        1.0
    } else if x >= 1.0 {
        0.0
    } else {
        let value = x * PI;
        (0.54 + 0.46 * value.cos()) * value.sin() / value
    }
}

fn catmull_rom_filter(x: f64) -> f64 {
    const A: f64 = -0.5;
    let x = x.abs();
    if x < 1.0 {
        ((A + 2.0) * x - (A + 3.0)) * x * x + 1.0
    } else if x < 2.0 {
        (((x - 5.0) * x + 8.0) * x - 4.0) * A
    } else {
        0.0
    }
}

fn mitchell_filter(x: f64) -> f64 {
    let x = x.abs();
    if x < 1.0 {
        (7.0 * x / 6.0 - 2.0) * x * x + 16.0 / 18.0
    } else if x < 2.0 {
        ((2.0 - 7.0 * x / 18.0) * x - 10.0 / 3.0) * x + 16.0 / 9.0
    } else {
        0.0
    }
}

fn gaussian_filter(x: f64) -> f64 {
    if (-3.0..3.0).contains(&x) {
        let r = 0.5;
        ((2.0 * PI).sqrt() * r).recip() * (-x * x / (2.0 * r * r)).exp()
    } else {
        0.0
    }
}

fn sinc_filter(x: f64) -> f64 {
    if x == 0.0 {
        1.0
    } else {
        let value = x * PI;
        value.sin() / value
    }
}

fn spline16_filter(x: f64) -> f64 {
    let x = x.abs();
    if x < 1.0 {
        ((x - 9.0 / 5.0) * x - 1.0 / 5.0) * x + 1.0
    } else if x < 2.0 {
        ((-1.0 / 3.0 * (x - 1.0) + 4.0 / 5.0) * (x - 1.0) - 7.0 / 15.0) * (x - 1.0)
    } else {
        0.0
    }
}

fn lanczos3_filter(x: f64) -> f64 {
    if (-3.0..3.0).contains(&x) { sinc_filter(x) * sinc_filter(x / 3.0) } else { 0.0 }
}
