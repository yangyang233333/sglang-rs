use anyhow::{Context, Result, bail, ensure};
use cuda_bindings as cu;
use std::{
    ffi::{CStr, c_void},
    ptr,
    rc::Rc,
};

fn check(status: cu::CUresult) -> Result<()> {
    if status != cu::cudaError_enum_CUDA_SUCCESS {
        let mut name = ptr::null();
        unsafe { cu::cuGetErrorName(status, &mut name) };
        if name.is_null() {
            bail!("CUDA driver error {status}")
        }
        bail!(
            "{} ({status})",
            unsafe { CStr::from_ptr(name) }.to_string_lossy()
        )
    }
    Ok(())
}

// All allocations, modules and graphs belong to the scheduler thread. An Rc
// keeps the primary context alive even for snapshots owned by the radix tree.
struct Session(cu::CUstream);

impl Drop for Session {
    fn drop(&mut self) {
        unsafe {
            cu::cuStreamDestroy_v2(self.0);
            cu::cuDevicePrimaryCtxRelease_v2(0);
        }
    }
}

pub struct Buffer {
    ptr: u64,
    size: usize,
    host: bool,
    session: Rc<Session>,
}

impl Buffer {
    pub fn addr(&self) -> u64 {
        assert!(!self.host);
        self.ptr
    }

    pub fn size(&self) -> usize {
        self.size
    }

    pub fn upload(&self, offset: usize, bytes: &[u8]) -> Result<()> {
        ensure!(!self.host && offset <= self.size && bytes.len() <= self.size - offset);
        check(unsafe {
            cu::cuMemcpyHtoD_v2(self.ptr + offset as u64, bytes.as_ptr().cast(), bytes.len())
        })
    }

    pub fn tokens(&self, count: usize) -> Result<Vec<u32>> {
        ensure!(!self.host && count <= self.size / 4);
        let mut ids = vec![0u32; count];
        check(unsafe { cu::cuMemcpyDtoH_v2(ids.as_mut_ptr().cast(), self.ptr, count * 4) })?;
        Ok(ids)
    }

    pub fn zero(&self, offset: usize, bytes: usize) -> Result<()> {
        ensure!(!self.host && offset <= self.size && bytes <= self.size - offset);
        check(unsafe { cu::cuMemsetD8Async(self.ptr + offset as u64, 0, bytes, self.session.0) })
    }

    pub fn copy(&self, dest: usize, other: &Buffer, src: usize, bytes: usize) -> Result<()> {
        ensure!(
            dest <= self.size
                && bytes <= self.size - dest
                && src <= other.size
                && bytes <= other.size - src
        );
        ensure!(Rc::ptr_eq(&self.session, &other.session));
        let dst = self.ptr + dest as u64;
        let from = other.ptr + src as u64;
        let stream = self.session.0;
        check(unsafe {
            match (self.host, other.host) {
                (false, false) => cu::cuMemcpyDtoDAsync_v2(dst, from, bytes, stream),
                (false, true) => {
                    cu::cuMemcpyHtoDAsync_v2(dst, from as *const c_void, bytes, stream)
                }
                (true, false) => cu::cuMemcpyDtoHAsync_v2(dst as *mut c_void, from, bytes, stream),
                (true, true) => bail!("unexpected host-to-host snapshot"),
            }
        })
    }
}

impl Drop for Buffer {
    fn drop(&mut self) {
        unsafe {
            if self.host {
                cu::cuMemFreeHost(self.ptr as *mut c_void);
            } else {
                cu::cuMemFree_v2(self.ptr);
            }
        }
    }
}

pub struct Graph {
    exec: cu::CUgraphExec,
    session: Rc<Session>,
}

impl Graph {
    pub fn replay(&self, steps: usize) -> Result<()> {
        for _ in 0..steps {
            check(unsafe { cu::cuGraphLaunch(self.exec, self.session.0) })?;
        }
        Ok(())
    }
}

impl Drop for Graph {
    fn drop(&mut self) {
        unsafe {
            cu::cuGraphExecDestroy(self.exec);
        }
    }
}

pub struct Device {
    session: Rc<Session>,
}

impl Device {
    pub fn new() -> Result<Self> {
        unsafe {
            check(cu::cuInit(0))?;
            let mut version = 0;
            check(cu::cuDriverGetVersion(&mut version))?;
            ensure!(
                version >= 13000,
                "cuTile requires a CUDA 13 driver library, found {version}"
            );
            let (mut major, mut minor) = (0, 0);
            check(cu::cuDeviceGetAttribute(
                &mut major,
                cu::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MAJOR,
                0,
            ))?;
            check(cu::cuDeviceGetAttribute(
                &mut minor,
                cu::CUdevice_attribute_enum_CU_DEVICE_ATTRIBUTE_COMPUTE_CAPABILITY_MINOR,
                0,
            ))?;
            ensure!((major, minor) == (9, 0), "these cuTile kernels target SM90");
            let mut context = ptr::null_mut();
            check(cu::cuDevicePrimaryCtxRetain(&mut context, 0))?;
            check(cu::cuCtxSetCurrent(context))?;
            // A blocking stream orders pageable uploads and downloads on the
            // legacy default stream with the explicit graph/copy stream.
            let mut stream = ptr::null_mut();
            check(cu::cuStreamCreate(&mut stream, 0))?;
            Ok(Self {
                session: Rc::new(Session(stream)),
            })
        }
    }

    pub fn allocate(&self, size: usize, host: bool) -> Result<Buffer> {
        let mut address = 0u64;
        if host {
            let mut memory = ptr::null_mut();
            check(unsafe { cu::cuMemHostAlloc(&mut memory, size, 0) })?;
            address = memory as u64;
        } else {
            check(unsafe { cu::cuMemAlloc_v2(&mut address, size) })
                .with_context(|| format!("allocating {size} bytes on GPU"))?;
        }
        Ok(Buffer {
            ptr: address,
            size,
            host,
            session: self.session.clone(),
        })
    }

    pub fn buffer(&self, size: usize) -> Result<Buffer> {
        self.allocate(size, false)
    }
    pub fn sync(&self) -> Result<()> {
        check(unsafe { cu::cuStreamSynchronize(self.session.0) })
    }

    pub fn capture(&self, forward: impl FnOnce() -> Result<()>) -> Result<Graph> {
        let mut graph = ptr::null_mut();
        let mut exec = ptr::null_mut();
        unsafe {
            check(cu::cuStreamBeginCapture_v2(
                self.session.0,
                cu::CUstreamCaptureMode_enum_CU_STREAM_CAPTURE_MODE_THREAD_LOCAL,
            ))?;
            let result = forward();
            let ended = check(cu::cuStreamEndCapture(self.session.0, &mut graph));
            let built = result
                .and(ended)
                .and_then(|()| check(cu::cuGraphInstantiateWithFlags(&mut exec, graph, 0)));
            if !graph.is_null() {
                cu::cuGraphDestroy(graph);
            }
            built?;
        }
        Ok(Graph {
            exec,
            session: self.session.clone(),
        })
    }

    pub fn stream(&self) -> *mut c_void {
        self.session.0.cast()
    }
}
