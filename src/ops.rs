use crate::{
    device::Device,
    weights::{Attention, Layer, Projection},
};
use anyhow::{Result, bail};
use std::{
    ffi::{CStr, c_char},
    ptr,
};

// Generate layout checks and function signatures from the public C ABI.
mod ffi {
    include!(concat!(env!("OUT_DIR"), "/operators.rs"));
}

pub use ffi::QwenModel;

impl From<&Projection> for ffi::QwenProjection {
    fn from(proj: &Projection) -> Self {
        Self {
            weight: proj.weight.addr(),
            scales: proj.scales.addr(),
            #[cfg(feature = "deep-gemm")]
            scales_fp32: proj.scales_fp32.addr(),
            #[cfg(not(feature = "deep-gemm"))]
            scales_fp32: 0,
            input: proj.input as u32,
            output: proj.output as u32,
        }
    }
}

impl From<&Layer> for ffi::QwenLayer {
    fn from(layer: &Layer) -> Self {
        let mut view = Self {
            pre: layer.pre.addr(),
            post: layer.post.addr(),
            input: (&layer.input).into(),
            output: (&layer.output).into(),
            up: (&layer.up).into(),
            down: (&layer.down).into(),
            ba: 0,
            conv: 0,
            decay: 0,
            bias: 0,
            norm: 0,
            query: 0,
            key: 0,
        };
        match &layer.attention {
            Attention::Delta {
                ba,
                conv,
                decay,
                bias,
                norm,
            } => {
                view.ba = ba.addr();
                view.conv = conv.addr();
                view.decay = decay.addr();
                view.bias = bias.addr();
                view.norm = norm.addr();
            }
            Attention::Full { query, key } => {
                view.query = query.addr();
                view.key = key.addr();
            }
        }
        view
    }
}

pub struct Operators(*mut ffi::QwenOps);

fn check(error: *const c_char) -> Result<()> {
    if !error.is_null() {
        // The next C++ call may overwrite the thread-local error message.
        bail!("{}", unsafe { CStr::from_ptr(error) }.to_string_lossy());
    }
    Ok(())
}

impl Operators {
    pub fn new(device: &Device) -> Result<Self> {
        let mut handle = ptr::null_mut();
        check(unsafe { ffi::qwen_create(&mut handle, device.stream()) })?;
        Ok(Self(handle))
    }

    // The caller owns the device buffers and must keep them valid until
    // stream completion, including any subsequent captured graph replays.
    pub unsafe fn forward(
        &self,
        model: &QwenModel,
        rows: usize,
        batch: usize,
        decode: bool,
    ) -> Result<()> {
        check(unsafe { ffi::qwen_forward(self.0, model, rows as u32, batch as u32, decode.into()) })
    }
}

impl Drop for Operators {
    fn drop(&mut self) {
        unsafe { ffi::qwen_destroy(self.0) }
    }
}
