use std::num::NonZeroU32;

use super::{Dtype, Error, Image};

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum Repeat {
    Infinite,
    Finite(NonZeroU32),
}

#[derive(Debug, Clone)]
pub struct Frame {
    image: Image,
    delay_ms: u32,
}

impl Frame {
    pub fn new(image: Image, delay_ms: u32) -> Self {
        Self { image, delay_ms }
    }

    pub fn image(&self) -> &Image {
        &self.image
    }

    pub fn delay_ms(&self) -> u32 {
        self.delay_ms
    }
}

#[derive(Debug, Clone)]
pub struct Animation {
    frames: Vec<Frame>,
    repeat: Repeat,
}

impl Animation {
    pub fn new(frames: Vec<Frame>, repeat: Repeat) -> Result<Self, Error> {
        let first = frames.first().ok_or(Error::ZeroFrames)?.image();
        let width = first.width();
        let height = first.height();
        let channels = first.channels();
        let dtype = first.dtype();
        for (index, frame) in frames.iter().enumerate().skip(1) {
            let image = frame.image();
            if image.width() != width || image.height() != height || image.channels() != channels || image.dtype() != dtype {
                return Err(Error::FrameLayoutMismatch { index });
            }
        }
        Ok(Self { frames, repeat })
    }

    pub fn frames(&self) -> &[Frame] {
        &self.frames
    }

    pub fn frame_count(&self) -> usize {
        self.frames.len()
    }

    pub fn width(&self) -> u32 {
        self.frames[0].image().width()
    }

    pub fn height(&self) -> u32 {
        self.frames[0].image().height()
    }

    pub fn channels(&self) -> u32 {
        self.frames[0].image().channels()
    }

    pub fn dtype(&self) -> Dtype {
        self.frames[0].image().dtype()
    }

    pub fn repeat(&self) -> Repeat {
        self.repeat
    }
}
