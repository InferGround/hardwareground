//! Shared deterministic input generators and device execution helpers for all
//! Phase 0 (`RT-01..05`) and Phase 1 (`OP-A1..A5`, `OP-B1..B5`) operations.

use anyhow::{bail, Result};
use hg_abi_sys::*;
use std::ffi::CString;
use std::ptr;

use crate::math::{
    bf16_bytes_to_f32, bf16_to_f32, bytes_to_i32_vec, e4m3_to_f32, f32_bytes_to_f32,
    f32_slice_to_bytes, f32_to_bf16, fp8_e4m3_bytes_to_f32, i32_slice_to_bytes, sha256_bytes,
    u16_slice_to_bytes, ue8m0_to_f32, Rng,
};

#[derive(Clone, Debug, PartialEq, Eq)]
pub enum OpId {
    Rt01,
    Rt02,
    Rt03,
    Rt04,
    Rt05,
    OpA1,
    OpA2,
    OpA3,
    OpA4,
    OpA5,
    OpB1,
    OpB2,
    OpB3,
    OpB4,
    OpB5,
    OpC1,
    OpC2,
    OpC3,
    OpC4,
    OpC5,
    OpC6,
    OpC7,
    OpC8,
    OpC9,
}

impl OpId {
    pub fn all() -> Vec<OpId> {
        vec![
            Self::Rt01,
            Self::Rt02,
            Self::Rt03,
            Self::Rt04,
            Self::Rt05,
            Self::OpA1,
            Self::OpA2,
            Self::OpA3,
            Self::OpA4,
            Self::OpA5,
            Self::OpB1,
            Self::OpB2,
            Self::OpB3,
            Self::OpB4,
            Self::OpB5,
            Self::OpC1,
            Self::OpC2,
            Self::OpC3,
            Self::OpC4,
            Self::OpC5,
            Self::OpC6,
            Self::OpC7,
            Self::OpC8,
            Self::OpC9,
        ]
    }

    pub fn code(&self) -> &'static str {
        match self {
            Self::Rt01 => "RT-01",
            Self::Rt02 => "RT-02",
            Self::Rt03 => "RT-03",
            Self::Rt04 => "RT-04",
            Self::Rt05 => "RT-05",
            Self::OpA1 => "OP-A1",
            Self::OpA2 => "OP-A2",
            Self::OpA3 => "OP-A3",
            Self::OpA4 => "OP-A4",
            Self::OpA5 => "OP-A5",
            Self::OpB1 => "OP-B1",
            Self::OpB2 => "OP-B2",
            Self::OpB3 => "OP-B3",
            Self::OpB4 => "OP-B4",
            Self::OpB5 => "OP-B5",
            Self::OpC1 => "OP-C1",
            Self::OpC2 => "OP-C2",
            Self::OpC3 => "OP-C3",
            Self::OpC4 => "OP-C4",
            Self::OpC5 => "OP-C5",
            Self::OpC6 => "OP-C6",
            Self::OpC7 => "OP-C7",
            Self::OpC8 => "OP-C8",
            Self::OpC9 => "OP-C9",
        }
    }

    pub fn parse(s: &str) -> Result<Self> {
        let norm = s.trim().to_ascii_lowercase().replace(['-', '_'], "");
        match norm.as_str() {
            "rt01" => Ok(Self::Rt01),
            "rt02" => Ok(Self::Rt02),
            "rt03" => Ok(Self::Rt03),
            "rt04" => Ok(Self::Rt04),
            "rt05" => Ok(Self::Rt05),
            "opa1" => Ok(Self::OpA1),
            "opa2" => Ok(Self::OpA2),
            "opa3" => Ok(Self::OpA3),
            "opa4" => Ok(Self::OpA4),
            "opa5" => Ok(Self::OpA5),
            "opb1" => Ok(Self::OpB1),
            "opb2" => Ok(Self::OpB2),
            "opb3" => Ok(Self::OpB3),
            "opb4" => Ok(Self::OpB4),
            "opb5" => Ok(Self::OpB5),
            "opc1" => Ok(Self::OpC1),
            "opc2" => Ok(Self::OpC2),
            "opc3" => Ok(Self::OpC3),
            "opc4" => Ok(Self::OpC4),
            "opc5" => Ok(Self::OpC5),
            "opc6" => Ok(Self::OpC6),
            "opc7" => Ok(Self::OpC7),
            "opc8" => Ok(Self::OpC8),
            "opc9" => Ok(Self::OpC9),
            _ => bail!("unknown op selector: {}", s),
        }
    }
}

pub fn dtype_bytes(dtype: i32) -> usize {
    match dtype {
        HG_F32 | HG_I32 | HG_U32 => 4,
        HG_BF16 | HG_FP16 => 2,
        HG_I64 | HG_U64 => 8,
        _ => 1,
    }
}

/// Optional repacked weight holder keeping RAII buffers alive for the duration of a call.
pub struct RepackedWeight<'a> {
    pub tensor: HgTensor,
    pub _data_buf: DeviceBuffer<'a>,
    pub _scale_buf: Option<DeviceBuffer<'a>>,
}

pub fn maybe_repack_weight<'a>(
    backend: &'a LoadedBackend,
    src: &HgTensor,
    op_kind: i32,
    stream: &Stream<'a>,
) -> Result<Option<RepackedWeight<'a>>> {
    let Some(qfn) = backend.vt().weight_repack_query else {
        return Ok(None);
    };
    let Some(rfn) = backend.vt().weight_repack else {
        return Ok(None);
    };
    let mut data_bytes = 0usize;
    let mut scale_bytes = 0usize;
    let mut layout_tag = 0i32;
    let mut scale_layout_tag = 0i32;
    let mut tmpl = HgTensor::default();
    let rc = unsafe {
        qfn(
            src,
            op_kind,
            &mut data_bytes,
            &mut scale_bytes,
            &mut layout_tag,
            &mut scale_layout_tag,
            &mut tmpl,
        )
    };
    backend.check(rc, "weight_repack_query")?;
    if layout_tag == src.layout_tag && scale_layout_tag == src.scale_layout_tag {
        return Ok(None);
    }
    let dbuf = backend.malloc(data_bytes.max(16))?;
    let sbuf = if scale_bytes > 0 {
        Some(backend.malloc(scale_bytes)?)
    } else {
        None
    };
    let mut dst = tmpl;
    dst.data = dbuf.ptr;
    dst.scale_data = sbuf.as_ref().map_or(ptr::null_mut(), |b| b.ptr);
    let rc = unsafe { rfn(src, &mut dst, op_kind, stream.ptr) };
    backend.check(rc, "weight_repack")?;
    stream.sync()?;
    Ok(Some(RepackedWeight {
        tensor: dst,
        _data_buf: dbuf,
        _scale_buf: sbuf,
    }))
}

pub struct GemmNtFixture {
    pub m: i64,
    pub n: i64,
    pub k: i64,
    pub is_fp8: bool,
    pub a_bytes: Vec<u8>,
    pub sfa_bytes: Vec<u8>,
    pub b_bytes: Vec<u8>,
    pub sfb_bytes: Vec<u8>,
}

impl GemmNtFixture {
    pub fn generate(m: i64, n: i64, k: i64, is_fp8: bool, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let a_len = (m * k) as usize;
        let b_len = (n * k) as usize;
        if is_fp8 {
            let a_bytes: Vec<u8> = (0..a_len).map(|_| rng.next_e4m3_bounded(-1.5, 1.5)).collect();
            let b_bytes: Vec<u8> = (0..b_len).map(|_| rng.next_e4m3_bounded(-1.5, 1.5)).collect();
            let kb = (k / 32) as usize;
            let nb = ((n + 31) / 32) as usize;
            let sfa_bytes: Vec<u8> = (0..(m as usize) * kb).map(|_| rng.next_ue8m0(-3, 2)).collect();
            let sfb_bytes: Vec<u8> = (0..nb * kb).map(|_| rng.next_ue8m0(-3, 2)).collect();
            Self {
                m,
                n,
                k,
                is_fp8,
                a_bytes,
                sfa_bytes,
                b_bytes,
                sfb_bytes,
            }
        } else {
            let a_vals: Vec<u16> = (0..a_len).map(|_| rng.next_bf16(-1.0, 1.0)).collect();
            let b_vals: Vec<u16> = (0..b_len).map(|_| rng.next_bf16(-1.0, 1.0)).collect();
            Self {
                m,
                n,
                k,
                is_fp8,
                a_bytes: u16_slice_to_bytes(&a_vals),
                sfa_bytes: Vec::new(),
                b_bytes: u16_slice_to_bytes(&b_vals),
                sfb_bytes: Vec::new(),
            }
        }
    }

    pub fn run_on_backend(&self, backend: &LoadedBackend, use_repack: bool) -> Result<(Vec<u8>, String)> {
        let stream = backend.stream_create()?;
        let a_buf = backend.malloc(self.a_bytes.len())?;
        let b_buf = backend.malloc(self.b_bytes.len())?;
        let d_elems = (self.m * self.n) as usize;
        let d_buf = backend.malloc(d_elems * 2)?;
        backend.memcpy_h2d_sync(&a_buf, &self.a_bytes, &stream)?;
        backend.memcpy_h2d_sync(&b_buf, &self.b_bytes, &stream)?;
        backend.fill_device_buf(&d_buf, 0xA5, &stream)?;

        let sfa_buf = if self.is_fp8 {
            let buf = backend.malloc(self.sfa_bytes.len())?;
            backend.memcpy_h2d_sync(&buf, &self.sfa_bytes, &stream)?;
            Some(buf)
        } else {
            None
        };
        let sfb_buf = if self.is_fp8 {
            let buf = backend.malloc(self.sfb_bytes.len())?;
            backend.memcpy_h2d_sync(&buf, &self.sfb_bytes, &stream)?;
            Some(buf)
        } else {
            None
        };

        let dtype = if self.is_fp8 { HG_FP8_E4M3 } else { HG_BF16 };
        let mut ta = HgTensor::row_major_2d(a_buf.ptr, self.m, self.k, dtype);
        let mut tb = HgTensor::row_major_2d(b_buf.ptr, self.n, self.k, dtype);
        if self.is_fp8 {
            ta.scale_data = sfa_buf.as_ref().unwrap().ptr;
            ta.scale_ndim = 2;
            ta.scale_dtype = HG_UE8M0;
            ta.scale_shape[0] = self.m;
            ta.scale_shape[1] = self.k / 32;
            ta.scale_stride[0] = self.k / 32;
            ta.scale_stride[1] = 1;

            tb.scale_data = sfb_buf.as_ref().unwrap().ptr;
            tb.scale_ndim = 2;
            tb.scale_dtype = HG_UE8M0;
            tb.scale_shape[0] = (self.n + 31) / 32;
            tb.scale_shape[1] = self.k / 32;
            tb.scale_stride[0] = self.k / 32;
            tb.scale_stride[1] = 1;
        }
        let mut td = HgTensor::row_major_2d(d_buf.ptr, self.m, self.n, HG_BF16);

        let repacked = if use_repack {
            maybe_repack_weight(backend, &tb, HG_OP_GEMM_NT, &stream)?
        } else {
            None
        };
        let b_arg = repacked.as_ref().map_or(&tb, |r| &r.tensor);

        let ws_fn = backend
            .vt()
            .gemm_nt_workspace
            .ok_or_else(|| anyhow::anyhow!("gemm_nt_workspace is NULL"))?;
        let run_fn = backend
            .vt()
            .gemm_nt
            .ok_or_else(|| anyhow::anyhow!("gemm_nt is NULL"))?;
        let mut ws_bytes = 0usize;
        backend.check(
            unsafe { ws_fn(&ta, b_arg, &td, &mut ws_bytes) },
            "gemm_nt_workspace",
        )?;
        let ws = backend.malloc(ws_bytes)?;
        backend.check(
            unsafe { run_fn(&ta, b_arg, &mut td, ws.ptr, ws.bytes, stream.ptr) },
            "gemm_nt",
        )?;
        stream.sync()?;

        let mut out = vec![0u8; d_elems * 2];
        backend.memcpy_d2h_sync(&mut out, &d_buf, &stream)?;
        let hash = sha256_bytes(&out);
        Ok((out, hash))
    }
}

pub struct RmsNormFixture {
    pub m: i64,
    pub d: i64,
    pub group_size: i32,
    pub do_quant: bool,
    pub has_residual: bool,
    pub eps: f32,
    pub x_u16: Vec<u16>,
    pub w_u16: Vec<u16>,
    pub res_u16: Vec<u16>,
}

impl RmsNormFixture {
    pub fn generate(m: i64, d: i64, group_size: i32, do_quant: bool, has_residual: bool, eps: f32, seed: u64) -> Self {
        let mut rng = Rng::new(seed);
        let len = (m * d) as usize;
        let x_u16: Vec<u16> = (0..len).map(|_| rng.next_bf16(-2.0, 2.0)).collect();
        let w_u16: Vec<u16> = (0..d as usize).map(|_| rng.next_bf16(0.5, 1.5)).collect();
        let res_u16 = if has_residual {
            (0..len).map(|_| rng.next_bf16(-1.0, 1.0)).collect()
        } else {
            Vec::new()
        };
        Self {
            m,
            d,
            group_size,
            do_quant,
            has_residual,
            eps,
            x_u16,
            w_u16,
            res_u16,
        }
    }

    pub fn run_on_backend(&self, backend: &LoadedBackend) -> Result<(Vec<u8>, Vec<u8>, Vec<u8>, String)> {
        let stream = backend.stream_create()?;
        let x_bytes = u16_slice_to_bytes(&self.x_u16);
        let w_bytes = u16_slice_to_bytes(&self.w_u16);
        let x_buf = backend.malloc(x_bytes.len())?;
        let w_buf = backend.malloc(w_bytes.len())?;
        backend.memcpy_h2d_sync(&x_buf, &x_bytes, &stream)?;
        backend.memcpy_h2d_sync(&w_buf, &w_bytes, &stream)?;

        let res_buf = if self.has_residual {
            let rb = u16_slice_to_bytes(&self.res_u16);
            let b = backend.malloc(rb.len())?;
            backend.memcpy_h2d_sync(&b, &rb, &stream)?;
            Some(b)
        } else {
            None
        };
        let res_out_buf = if self.has_residual {
            let b = backend.malloc(x_bytes.len())?;
            backend.fill_device_buf(&b, 0xA5, &stream)?;
            Some(b)
        } else {
            None
        };
        let y_origin_buf = if self.do_quant {
            let b = backend.malloc(x_bytes.len())?;
            backend.fill_device_buf(&b, 0xA5, &stream)?;
            Some(b)
        } else {
            None
        };

        let y_bytes_len = if self.do_quant {
            (self.m * self.d) as usize
        } else {
            (self.m * self.d * 2) as usize
        };
        let y_buf = backend.malloc(y_bytes_len)?;
        backend.fill_device_buf(&y_buf, 0xA5, &stream)?;

        let groups = if self.do_quant && self.group_size > 0 {
            (self.d / (self.group_size as i64)) as usize
        } else {
            0
        };
        let sf_len = if self.do_quant {
            (self.m as usize) * groups
        } else {
            0
        };
        let sf_buf = if self.do_quant {
            let b = backend.malloc(sf_len)?;
            backend.fill_device_buf(&b, 0xA5, &stream)?;
            Some(b)
        } else {
            None
        };

        let tx = HgTensor::row_major_2d(x_buf.ptr, self.m, self.d, HG_BF16);
        let tw = HgTensor::row_major_1d(w_buf.ptr, self.d, HG_BF16);
        let tres = res_buf
            .as_ref()
            .map(|b| HgTensor::row_major_2d(b.ptr, self.m, self.d, HG_BF16));
        let mut tres_out = res_out_buf
            .as_ref()
            .map(|b| HgTensor::row_major_2d(b.ptr, self.m, self.d, HG_BF16));
        let mut ty_orig = y_origin_buf
            .as_ref()
            .map(|b| HgTensor::row_major_2d(b.ptr, self.m, self.d, HG_BF16));

        let mut ty = HgTensor::row_major_2d(
            y_buf.ptr,
            self.m,
            self.d,
            if self.do_quant { HG_FP8_E4M3 } else { HG_BF16 },
        );
        if self.do_quant {
            ty.scale_data = sf_buf.as_ref().unwrap().ptr;
            ty.scale_ndim = 2;
            ty.scale_dtype = HG_UE8M0;
            ty.scale_shape[0] = self.m;
            ty.scale_shape[1] = groups as i64;
            ty.scale_stride[0] = groups as i64;
            ty.scale_stride[1] = 1;
            ty.scale_layout_tag = HG_LAYOUT_ROW_MAJOR;
        }

        let args = HgRmsnormQuantArgs {
            x: &tx,
            w: &tw,
            residual: tres.as_ref().map_or(ptr::null(), |t| t as *const HgTensor),
            y: &mut ty,
            residual_out: tres_out
                .as_mut()
                .map_or(ptr::null_mut(), |t| t as *mut HgTensor),
            y_origin: ty_orig
                .as_mut()
                .map_or(ptr::null_mut(), |t| t as *mut HgTensor),
            eps: self.eps,
            out_scale: 1.0,
            group_size: if self.do_quant { self.group_size } else { 0 },
            round_sf_ue8m0: 1,
        };

        let ws_fn = backend
            .vt()
            .rmsnorm_quant_workspace
            .ok_or_else(|| anyhow::anyhow!("rmsnorm_quant_workspace is NULL"))?;
        let run_fn = backend
            .vt()
            .rmsnorm_quant
            .ok_or_else(|| anyhow::anyhow!("rmsnorm_quant is NULL"))?;
        let mut ws_bytes = 0usize;
        backend.check(unsafe { ws_fn(&args, &mut ws_bytes) }, "rmsnorm_quant_workspace")?;
        let ws = backend.malloc(ws_bytes)?;
        backend.check(
            unsafe { run_fn(&args, ws.ptr, ws.bytes, stream.ptr) },
            "rmsnorm_quant",
        )?;
        stream.sync()?;

        let mut y_out = vec![0u8; y_bytes_len];
        backend.memcpy_d2h_sync(&mut y_out, &y_buf, &stream)?;
        let mut sf_out = vec![0u8; sf_len];
        if let Some(ref sb) = sf_buf {
            backend.memcpy_d2h_sync(&mut sf_out, sb, &stream)?;
        }
        let mut orig_out = if self.do_quant {
            vec![0u8; x_bytes.len()]
        } else {
            Vec::new()
        };
        if let Some(ref ob) = y_origin_buf {
            backend.memcpy_d2h_sync(&mut orig_out, ob, &stream)?;
        }

        let mut all_bytes = y_out.clone();
        all_bytes.extend_from_slice(&sf_out);
        let hash = sha256_bytes(&all_bytes);
        Ok((y_out, sf_out, orig_out, hash))
    }

    /// Reconstructs FP32 values from either BF16 or FP8+UE8M0 output.
    pub fn dequant_output(&self, y_bytes: &[u8], sf_bytes: &[u8]) -> Vec<f32> {
        if !self.do_quant {
            return bf16_bytes_to_f32(y_bytes);
        }
        let raw = fp8_e4m3_bytes_to_f32(y_bytes);
        let gs = self.group_size as usize;
        let groups = (self.d as usize) / gs;
        let mut out = vec![0.0f32; raw.len()];
        for row in 0..(self.m as usize) {
            for g in 0..groups {
                let s = ue8m0_to_f32(sf_bytes[row * groups + g]);
                for c in 0..gs {
                    let idx = row * (self.d as usize) + g * gs + c;
                    out[idx] = raw[idx] * s;
                }
            }
        }
        out
    }
}

pub fn make_moe_fixture(
    num_experts: i64,
    total_tokens: i64,
    hidden: i64,
    intermediate: i64,
    seed: u64,
) -> (Vec<u16>, Vec<u16>, Vec<u16>, Vec<i32>) {
    let mut rng = Rng::new(seed);
    let x: Vec<u16> = (0..(total_tokens * hidden) as usize)
        .map(|_| rng.next_bf16(-0.8, 0.8))
        .collect();
    let w1: Vec<u16> = (0..(num_experts * 2 * intermediate * hidden) as usize)
        .map(|_| rng.next_bf16(-0.5, 0.5))
        .collect();
    let w2: Vec<u16> = (0..(num_experts * hidden * intermediate) as usize)
        .map(|_| rng.next_bf16(-0.5, 0.5))
        .collect();
    let mut offsets = vec![0i32; (num_experts + 1) as usize];
    let base = total_tokens / num_experts;
    let rem = total_tokens % num_experts;
    let mut cur = 0i32;
    for e in 0..(num_experts as usize) {
        offsets[e] = cur;
        cur += (base + if (e as i64) < rem { 1 } else { 0 }) as i32;
    }
    offsets[num_experts as usize] = cur;
    (x, w1, w2, offsets)
}

pub fn run_moe_on_backend(
    backend: &LoadedBackend,
    num_experts: i64,
    total_tokens: i64,
    hidden: i64,
    intermediate: i64,
    x: &[u16],
    w1: &[u16],
    w2: &[u16],
    offsets: &[i32],
) -> Result<(Vec<u8>, String)> {
    let stream = backend.stream_create()?;
    let xb = u16_slice_to_bytes(x);
    let w1b = u16_slice_to_bytes(w1);
    let w2b = u16_slice_to_bytes(w2);
    let ob = i32_slice_to_bytes(offsets);

    let x_buf = backend.malloc(xb.len())?;
    let w1_buf = backend.malloc(w1b.len())?;
    let w2_buf = backend.malloc(w2b.len())?;
    let off_buf = backend.malloc(ob.len())?;
    let out_buf = backend.malloc(xb.len())?;
    backend.memcpy_h2d_sync(&x_buf, &xb, &stream)?;
    backend.memcpy_h2d_sync(&w1_buf, &w1b, &stream)?;
    backend.memcpy_h2d_sync(&w2_buf, &w2b, &stream)?;
    backend.memcpy_h2d_sync(&off_buf, &ob, &stream)?;
    backend.fill_device_buf(&out_buf, 0xA5, &stream)?;

    let tx = HgTensor::row_major_2d(x_buf.ptr, total_tokens, hidden, HG_BF16);
    let tw1 = HgTensor::row_major_3d(w1_buf.ptr, num_experts, 2 * intermediate, hidden, HG_BF16);
    let tw2 = HgTensor::row_major_3d(w2_buf.ptr, num_experts, hidden, intermediate, HG_BF16);
    let toff = HgTensor::row_major_1d(off_buf.ptr, num_experts + 1, HG_I32);
    let mut tout = HgTensor::row_major_2d(out_buf.ptr, total_tokens, hidden, HG_BF16);

    let ws_fn = backend
        .vt()
        .moe_grouped_gemm_workspace
        .ok_or_else(|| anyhow::anyhow!("moe_grouped_gemm_workspace is NULL"))?;
    let run_fn = backend
        .vt()
        .moe_grouped_gemm
        .ok_or_else(|| anyhow::anyhow!("moe_grouped_gemm is NULL"))?;
    let mut ws_bytes = 0usize;
    backend.check(
        unsafe { ws_fn(&tx, &tw1, &tw2, &toff, &tout, &mut ws_bytes) },
        "moe_grouped_gemm_workspace",
    )?;
    let ws = backend.malloc(ws_bytes)?;
    backend.check(
        unsafe { run_fn(&tx, &tw1, &tw2, &toff, &mut tout, 10.0, ws.ptr, ws.bytes, stream.ptr) },
        "moe_grouped_gemm",
    )?;
    stream.sync()?;

    let mut out = vec![0u8; xb.len()];
    backend.memcpy_d2h_sync(&mut out, &out_buf, &stream)?;
    let hash = sha256_bytes(&out);
    Ok((out, hash))
}

pub struct MoeQuantFixture {
    pub num_experts: i64,
    pub total_tokens: i64,
    pub hidden: i64,
    pub intermediate: i64,
    pub is_mxfp4: bool,
    pub x_bytes: Vec<u8>,
    pub sfx_bytes: Vec<u8>,
    pub w1_bytes: Vec<u8>,
    pub sfw1_bytes: Vec<u8>,
    pub w2_bytes: Vec<u8>,
    pub sfw2_bytes: Vec<u8>,
    pub offsets: Vec<i32>,
}

impl MoeQuantFixture {
    pub fn generate(
        num_experts: i64,
        total_tokens: i64,
        hidden: i64,
        intermediate: i64,
        is_mxfp4: bool,
        seed: u64,
    ) -> Self {
        let mut rng = Rng::new(seed);
        /* 16 valid finite FP8 E4M3 codes in [-1.5, 1.5] for fast deterministic generation. */
        let e4m3_lut: [u8; 16] = [
            0xbc, 0xb8, 0xb4, 0xb0, 0xa8, 0xa0, 0x98, 0x00,
            0x18, 0x20, 0x28, 0x2c, 0x30, 0x34, 0x38, 0x3c,
        ];
        /* UE8M0 scale exponents in {-5, -4, -3, -2} -> bytes {122, 123, 124, 125}. */
        let sf_lut: [u8; 4] = [122, 123, 124, 125];

        let fill_lut = |rng: &mut Rng, len: usize, lut: &[u8]| -> Vec<u8> {
            let mask = lut.len() - 1;
            let mut out = vec![0u8; len];
            let mut i = 0usize;
            while i < len {
                let mut w = rng.next_u64();
                let take = (len - i).min(8);
                for j in 0..take {
                    out[i + j] = lut[(w as usize) & mask];
                    w >>= 8;
                }
                i += take;
            }
            out
        };

        let fill_fp4_packed = |rng: &mut Rng, len: usize| -> Vec<u8> {
            let mut out = vec![0u8; len];
            let mut i = 0usize;
            while i < len {
                let b = rng.next_u64().to_le_bytes();
                let take = (len - i).min(8);
                out[i..i + take].copy_from_slice(&b[..take]);
                i += take;
            }
            out
        };

        let kb_h = (hidden / 32) as usize;
        let kb_i = (intermediate / 32) as usize;
        let x_bytes = fill_lut(&mut rng, (total_tokens * hidden) as usize, &e4m3_lut);
        let sfx_bytes = fill_lut(&mut rng, (total_tokens as usize) * kb_h, &sf_lut);

        let w1_cols = if is_mxfp4 { hidden / 2 } else { hidden };
        let w2_cols = if is_mxfp4 { intermediate / 2 } else { intermediate };
        let w1_len = (num_experts * 2 * intermediate * w1_cols) as usize;
        let w2_len = (num_experts * hidden * w2_cols) as usize;

        let w1_bytes = if is_mxfp4 {
            fill_fp4_packed(&mut rng, w1_len)
        } else {
            fill_lut(&mut rng, w1_len, &e4m3_lut)
        };
        let w2_bytes = if is_mxfp4 {
            fill_fp4_packed(&mut rng, w2_len)
        } else {
            fill_lut(&mut rng, w2_len, &e4m3_lut)
        };
        let sfw1_bytes = fill_lut(
            &mut rng,
            (num_experts * 2 * intermediate) as usize * kb_h,
            &sf_lut,
        );
        let sfw2_bytes = fill_lut(
            &mut rng,
            (num_experts * hidden) as usize * kb_i,
            &sf_lut,
        );

        let mut offsets = vec![0i32; (num_experts + 1) as usize];
        let base = total_tokens / num_experts;
        let rem = total_tokens % num_experts;
        let mut cur = 0i32;
        for e in 0..(num_experts as usize) {
            offsets[e] = cur;
            cur += (base + if (e as i64) < rem { 1 } else { 0 }) as i32;
        }
        offsets[num_experts as usize] = cur;

        Self {
            num_experts,
            total_tokens,
            hidden,
            intermediate,
            is_mxfp4,
            x_bytes,
            sfx_bytes,
            w1_bytes,
            sfw1_bytes,
            w2_bytes,
            sfw2_bytes,
            offsets,
        }
    }

    pub fn run_on_backend(&self, backend: &LoadedBackend, use_repack: bool) -> Result<(Vec<u8>, String)> {
        let stream = backend.stream_create()?;
        let ob = i32_slice_to_bytes(&self.offsets);
        let x_buf = backend.malloc(self.x_bytes.len())?;
        let sfx_buf = backend.malloc(self.sfx_bytes.len())?;
        let w1_buf = backend.malloc(self.w1_bytes.len())?;
        let sfw1_buf = backend.malloc(self.sfw1_bytes.len())?;
        let w2_buf = backend.malloc(self.w2_bytes.len())?;
        let sfw2_buf = backend.malloc(self.sfw2_bytes.len())?;
        let off_buf = backend.malloc(ob.len())?;
        let out_bytes_len = (self.total_tokens * self.hidden * 2) as usize;
        let out_buf = backend.malloc(out_bytes_len)?;

        backend.memcpy_h2d_sync(&x_buf, &self.x_bytes, &stream)?;
        backend.memcpy_h2d_sync(&sfx_buf, &self.sfx_bytes, &stream)?;
        backend.memcpy_h2d_sync(&w1_buf, &self.w1_bytes, &stream)?;
        backend.memcpy_h2d_sync(&sfw1_buf, &self.sfw1_bytes, &stream)?;
        backend.memcpy_h2d_sync(&w2_buf, &self.w2_bytes, &stream)?;
        backend.memcpy_h2d_sync(&sfw2_buf, &self.sfw2_bytes, &stream)?;
        backend.memcpy_h2d_sync(&off_buf, &ob, &stream)?;
        backend.fill_device_buf(&out_buf, 0xA5, &stream)?;

        let kb_h = self.hidden / 32;
        let kb_i = self.intermediate / 32;
        let w_dtype = if self.is_mxfp4 { HG_MXFP4 } else { HG_FP8_E4M3 };
        let w1_cols = if self.is_mxfp4 { self.hidden / 2 } else { self.hidden };
        let w2_cols = if self.is_mxfp4 { self.intermediate / 2 } else { self.intermediate };

        let mut tx = HgTensor::row_major_2d(x_buf.ptr, self.total_tokens, self.hidden, HG_FP8_E4M3);
        tx.scale_data = sfx_buf.ptr;
        tx.scale_ndim = 2;
        tx.scale_dtype = HG_UE8M0;
        tx.scale_shape[0] = self.total_tokens;
        tx.scale_shape[1] = kb_h;
        tx.scale_stride[0] = kb_h;
        tx.scale_stride[1] = 1;

        let mut tw1 = HgTensor::row_major_3d(
            w1_buf.ptr,
            self.num_experts,
            2 * self.intermediate,
            w1_cols,
            w_dtype,
        );
        tw1.scale_data = sfw1_buf.ptr;
        tw1.scale_ndim = 3;
        tw1.scale_dtype = HG_UE8M0;
        tw1.scale_shape[0] = self.num_experts;
        tw1.scale_shape[1] = 2 * self.intermediate;
        tw1.scale_shape[2] = kb_h;
        tw1.scale_stride[0] = 2 * self.intermediate * kb_h;
        tw1.scale_stride[1] = kb_h;
        tw1.scale_stride[2] = 1;

        let mut tw2 = HgTensor::row_major_3d(
            w2_buf.ptr,
            self.num_experts,
            self.hidden,
            w2_cols,
            w_dtype,
        );
        tw2.scale_data = sfw2_buf.ptr;
        tw2.scale_ndim = 3;
        tw2.scale_dtype = HG_UE8M0;
        tw2.scale_shape[0] = self.num_experts;
        tw2.scale_shape[1] = self.hidden;
        tw2.scale_shape[2] = kb_i;
        tw2.scale_stride[0] = self.hidden * kb_i;
        tw2.scale_stride[1] = kb_i;
        tw2.scale_stride[2] = 1;

        let repacked1 = if use_repack {
            maybe_repack_weight(backend, &tw1, HG_OP_MOE_GROUPED_GEMM, &stream)?
        } else {
            None
        };
        let repacked2 = if use_repack {
            maybe_repack_weight(backend, &tw2, HG_OP_MOE_GROUPED_GEMM, &stream)?
        } else {
            None
        };
        let w1_arg = repacked1.as_ref().map_or(&tw1, |r| &r.tensor);
        let w2_arg = repacked2.as_ref().map_or(&tw2, |r| &r.tensor);

        let toff = HgTensor::row_major_1d(off_buf.ptr, self.num_experts + 1, HG_I32);
        let mut tout = HgTensor::row_major_2d(out_buf.ptr, self.total_tokens, self.hidden, HG_BF16);

        let ws_fn = backend
            .vt()
            .moe_grouped_gemm_workspace
            .ok_or_else(|| anyhow::anyhow!("moe_grouped_gemm_workspace is NULL"))?;
        let run_fn = backend
            .vt()
            .moe_grouped_gemm
            .ok_or_else(|| anyhow::anyhow!("moe_grouped_gemm is NULL"))?;
        let mut ws_bytes = 0usize;
        backend.check(
            unsafe { ws_fn(&tx, w1_arg, w2_arg, &toff, &tout, &mut ws_bytes) },
            "moe_grouped_gemm_workspace",
        )?;
        let ws = backend.malloc(ws_bytes)?;
        backend.check(
            unsafe { run_fn(&tx, w1_arg, w2_arg, &toff, &mut tout, 10.0, ws.ptr, ws.bytes, stream.ptr) },
            "moe_grouped_gemm",
        )?;
        stream.sync()?;

        let mut out_bytes = vec![0u8; out_bytes_len];
        backend.memcpy_d2h_sync(&mut out_bytes, &out_buf, &stream)?;
        let hash = sha256_bytes(&out_bytes);
        Ok((out_bytes, hash))
    }
}

pub fn run_mla_on_backend(
    backend: &LoadedBackend,
    is_decode: bool,
    batch: i64,
    seq_q: i64,
    seq_kv: i64,
    n_heads: i64,
    head_dim: i64,
    rope_dim: i64,
    topk: i64,
    seed: u64,
) -> Result<(Vec<u8>, String)> {
    let mut rng = Rng::new(seed);
    let total_q = batch * seq_q;
    let q_vals: Vec<u16> = (0..(total_q * n_heads * head_dim) as usize)
        .map(|_| rng.next_bf16(-0.7, 0.7))
        .collect();
    let kv_vals: Vec<u16> = (0..(seq_kv * head_dim) as usize)
        .map(|_| rng.next_bf16(-0.7, 0.7))
        .collect();
    let eff_topk = topk.min(seq_kv);
    let mut indices = vec![-1i32; (total_q * eff_topk) as usize];
    for q in 0..(total_q as usize) {
        for k in 0..(eff_topk as usize) {
            indices[q * (eff_topk as usize) + k] = ((q * 7 + k) % (seq_kv as usize)) as i32;
        }
    }
    let positions: Vec<i32> = (0..total_q).map(|i| (i % seq_kv) as i32).collect();
    let max_pos = seq_kv.max(64);
    let mut cos_sin = vec![0.0f32; (max_pos * rope_dim) as usize];
    for p in 0..(max_pos as usize) {
        let half = (rope_dim / 2) as usize;
        for j in 0..half {
            let theta = (p as f32) / 10000.0f32.powf((2 * j) as f32 / (rope_dim as f32));
            cos_sin[p * (rope_dim as usize) + j] = theta.cos();
            cos_sin[p * (rope_dim as usize) + half + j] = theta.sin();
        }
    }

    let stream = backend.stream_create()?;
    let qb = u16_slice_to_bytes(&q_vals);
    let kvb = u16_slice_to_bytes(&kv_vals);
    let idxb = i32_slice_to_bytes(&indices);
    let posb = i32_slice_to_bytes(&positions);
    let csb = f32_slice_to_bytes(&cos_sin);

    let q_buf = backend.malloc(qb.len())?;
    let kv_buf = backend.malloc(kvb.len())?;
    let idx_buf = backend.malloc(idxb.len())?;
    let pos_buf = backend.malloc(posb.len())?;
    let cs_buf = backend.malloc(csb.len())?;
    let out_buf = backend.malloc(qb.len())?;

    backend.memcpy_h2d_sync(&q_buf, &qb, &stream)?;
    backend.memcpy_h2d_sync(&kv_buf, &kvb, &stream)?;
    backend.memcpy_h2d_sync(&idx_buf, &idxb, &stream)?;
    backend.memcpy_h2d_sync(&pos_buf, &posb, &stream)?;
    backend.memcpy_h2d_sync(&cs_buf, &csb, &stream)?;
    backend.fill_device_buf(&out_buf, 0xA5, &stream)?;

    let tq = HgTensor::row_major_3d(q_buf.ptr, total_q, n_heads, head_dim, HG_BF16);
    let tkv = HgTensor::row_major_3d(kv_buf.ptr, seq_kv, 1, head_dim, HG_BF16);
    let tidx = HgTensor::row_major_3d(idx_buf.ptr, total_q, 1, eff_topk, HG_I32);
    let tpos = HgTensor::row_major_1d(pos_buf.ptr, total_q, HG_I32);
    let tcs = HgTensor::row_major_2d(cs_buf.ptr, max_pos, rope_dim, HG_F32);
    let mut tout = HgTensor::row_major_3d(out_buf.ptr, total_q, n_heads, head_dim, HG_BF16);

    let args = HgMlaArgs {
        q: &tq,
        kv: &tkv,
        indices: &tidx,
        topk_length: ptr::null(),
        page_table: ptr::null(),
        seq_lens: ptr::null(),
        cu_seqlens_q: ptr::null(),
        token_positions: &tpos,
        cos_sin_cache: &tcs,
        attn_sink: ptr::null(),
        out: &mut tout,
        softmax_lse: ptr::null_mut(),
        sm_scale: 1.0f32 / (head_dim as f32).sqrt(),
        rms_norm_eps: 1.0e-20,
        enable_q_norm: 1,
        sliding_window: 128,
        rope_dim: rope_dim as i32,
        is_causal: 1,
        is_decode: if is_decode { 1 } else { 0 },
        reserved: 0,
    };

    let (ws_fn, run_fn, name) = if is_decode {
        (
            backend
                .vt()
                .mla_decode_workspace
                .ok_or_else(|| anyhow::anyhow!("mla_decode_workspace is NULL"))?,
            backend
                .vt()
                .mla_decode
                .ok_or_else(|| anyhow::anyhow!("mla_decode is NULL"))?,
            "mla_decode",
        )
    } else {
        (
            backend
                .vt()
                .mla_prefill_workspace
                .ok_or_else(|| anyhow::anyhow!("mla_prefill_workspace is NULL"))?,
            backend
                .vt()
                .mla_prefill
                .ok_or_else(|| anyhow::anyhow!("mla_prefill is NULL"))?,
            "mla_prefill",
        )
    };
    let mut ws_bytes = 0usize;
    backend.check(unsafe { ws_fn(&args, &mut ws_bytes) }, name)?;
    let ws = backend.malloc(ws_bytes)?;
    backend.check(unsafe { run_fn(&args, ws.ptr, ws.bytes, stream.ptr) }, name)?;
    stream.sync()?;

    let mut out = vec![0u8; qb.len()];
    backend.memcpy_d2h_sync(&mut out, &out_buf, &stream)?;
    let hash = sha256_bytes(&out);
    Ok((out, hash))
}

pub fn run_indexer_on_backend(
    backend: &LoadedBackend,
    seq_q: i64,
    seq_kv: i64,
    n_heads: i64,
    head_dim: i64,
    topk: i64,
    seed: u64,
) -> Result<(Vec<i32>, Vec<u8>, String)> {
    let mut rng = Rng::new(seed);
    let q_vals: Vec<u16> = (0..(seq_q * n_heads * head_dim) as usize)
        .map(|_| rng.next_bf16(-1.0, 1.0))
        .collect();
    let k_vals: Vec<u16> = (0..(seq_kv * head_dim) as usize)
        .map(|_| rng.next_bf16(-1.0, 1.0))
        .collect();
    let w_vals: Vec<u16> = (0..(seq_q * n_heads) as usize)
        .map(|_| rng.next_bf16(0.2, 1.2))
        .collect();
    let starts = vec![0i32; seq_q as usize];
    let ends = vec![seq_kv as i32; seq_q as usize];

    let stream = backend.stream_create()?;
    let qb = u16_slice_to_bytes(&q_vals);
    let kb = u16_slice_to_bytes(&k_vals);
    let wb = u16_slice_to_bytes(&w_vals);
    let sb = i32_slice_to_bytes(&starts);
    let eb = i32_slice_to_bytes(&ends);

    let q_buf = backend.malloc(qb.len())?;
    let k_buf = backend.malloc(kb.len())?;
    let w_buf = backend.malloc(wb.len())?;
    let s_buf = backend.malloc(sb.len())?;
    let e_buf = backend.malloc(eb.len())?;
    let scores_buf = backend.malloc((seq_q * seq_kv * 2) as usize)?;
    let topk_buf = backend.malloc((seq_q * topk * 4) as usize)?;

    backend.memcpy_h2d_sync(&q_buf, &qb, &stream)?;
    backend.memcpy_h2d_sync(&k_buf, &kb, &stream)?;
    backend.memcpy_h2d_sync(&w_buf, &wb, &stream)?;
    backend.memcpy_h2d_sync(&s_buf, &sb, &stream)?;
    backend.memcpy_h2d_sync(&e_buf, &eb, &stream)?;
    backend.fill_device_buf(&scores_buf, 0xA5, &stream)?;
    backend.fill_device_buf(&topk_buf, 0xA5, &stream)?;

    let tq = HgTensor::row_major_3d(q_buf.ptr, seq_q, n_heads, head_dim, HG_BF16);
    let tk = HgTensor::row_major_2d(k_buf.ptr, seq_kv, head_dim, HG_BF16);
    let tw = HgTensor::row_major_2d(w_buf.ptr, seq_q, n_heads, HG_BF16);
    let ts = HgTensor::row_major_1d(s_buf.ptr, seq_q, HG_I32);
    let te = HgTensor::row_major_1d(e_buf.ptr, seq_q, HG_I32);
    let mut tscores = HgTensor::row_major_2d(scores_buf.ptr, seq_q, seq_kv, HG_BF16);
    let mut ttopk = HgTensor::row_major_2d(topk_buf.ptr, seq_q, topk, HG_I32);

    let args = HgIndexerArgs {
        q: &tq,
        k: &tk,
        weights: &tw,
        cu_seq_len_k_start: &ts,
        cu_seq_len_k_end: &te,
        scores: &mut tscores,
        topk_indices: &mut ttopk,
        top_k: topk as i32,
        reserved: 0,
        softmax_scale: 1.0f32 / (head_dim as f32).sqrt(),
        head_scale: 1.0f32 / (n_heads as f32).sqrt(),
    };

    let ws_fn = backend
        .vt()
        .indexer_topk_workspace
        .ok_or_else(|| anyhow::anyhow!("indexer_topk_workspace is NULL"))?;
    let run_fn = backend
        .vt()
        .indexer_topk
        .ok_or_else(|| anyhow::anyhow!("indexer_topk is NULL"))?;
    let mut ws_bytes = 0usize;
    backend.check(unsafe { ws_fn(&args, &mut ws_bytes) }, "indexer_topk_workspace")?;
    let ws = backend.malloc(ws_bytes)?;
    backend.check(unsafe { run_fn(&args, ws.ptr, ws.bytes, stream.ptr) }, "indexer_topk")?;
    stream.sync()?;

    let mut topk_raw = vec![0u8; (seq_q * topk * 4) as usize];
    let mut scores_raw = vec![0u8; (seq_q * seq_kv * 2) as usize];
    backend.memcpy_d2h_sync(&mut topk_raw, &topk_buf, &stream)?;
    backend.memcpy_d2h_sync(&mut scores_raw, &scores_buf, &stream)?;
    let hash = sha256_bytes(&topk_raw);
    Ok((bytes_to_i32_vec(&topk_raw), scores_raw, hash))
}

pub fn run_ep_single_rank_on_backend(
    backend: &LoadedBackend,
    tag: &str,
    ranks: i32,
    rank: i32,
    tokens_per_rank: i64,
    hidden: i64,
    num_experts: i64,
    topk: i64,
    rendezvous_dir: &str,
    seed: u64,
) -> Result<(Vec<f32>, String)> {
    let ep_create = backend
        .vt()
        .ep_create
        .ok_or_else(|| anyhow::anyhow!("ep_create is NULL"))?;
    let ep_destroy = backend
        .vt()
        .ep_destroy
        .ok_or_else(|| anyhow::anyhow!("ep_destroy is NULL"))?;
    let ep_selftest = backend
        .vt()
        .ep_selftest
        .ok_or_else(|| anyhow::anyhow!("ep_selftest is NULL"))?;
    let disp_ws_fn = backend
        .vt()
        .ep_dispatch_workspace
        .ok_or_else(|| anyhow::anyhow!("ep_dispatch_workspace is NULL"))?;
    let disp_fn = backend
        .vt()
        .ep_dispatch
        .ok_or_else(|| anyhow::anyhow!("ep_dispatch is NULL"))?;
    let comb_ws_fn = backend
        .vt()
        .ep_combine_workspace
        .ok_or_else(|| anyhow::anyhow!("ep_combine_workspace is NULL"))?;
    let comb_fn = backend
        .vt()
        .ep_combine
        .ok_or_else(|| anyhow::anyhow!("ep_combine is NULL"))?;

    let c_dir = CString::new(rendezvous_dir)?;
    let c_tag = CString::new(tag)?;
    let cfg = HgEpConfig {
        rendezvous_dir: c_dir.as_ptr(),
        session_tag: c_tag.as_ptr(),
        num_ranks: ranks,
        rank,
        device_id: if backend.caps.num_devices > 0 {
            rank % backend.caps.num_devices
        } else {
            0
        },
        num_experts: num_experts as i32,
        num_topk: topk as i32,
        hidden: hidden as i32,
        max_tokens_per_rank: tokens_per_rank as i32,
        expert_alignment: 128,
        timeout_ms: 30000,
        reserved: 0,
    };
    let mut handle: HgEpHandle = ptr::null_mut();
    backend.check(unsafe { ep_create(&cfg, &mut handle) }, "ep_create")?;

    let res = (|| -> Result<(Vec<f32>, String)> {
        backend.check(unsafe { ep_selftest(handle, 1) }, "ep_selftest")?;
        let mut rng = Rng::new(seed ^ (rank as u64).wrapping_mul(131));
        let x_f32: Vec<f32> = (0..(tokens_per_rank * hidden) as usize)
            .map(|_| rng.next_f32(-1.0, 1.0))
            .collect();
        let mut topk_idx = vec![0i32; (tokens_per_rank * topk) as usize];
        let mut topk_w = vec![0.0f32; (tokens_per_rank * topk) as usize];
        for t in 0..(tokens_per_rank as usize) {
            for s in 0..(topk as usize) {
                topk_idx[t * (topk as usize) + s] =
                    ((t * (topk as usize) + s + (rank as usize) * 7) % (num_experts as usize)) as i32;
                topk_w[t * (topk as usize) + s] = 1.0 / (topk as f32);
            }
        }

        let stream = backend.stream_create()?;
        let xb = f32_slice_to_bytes(&x_f32);
        let idxb = i32_slice_to_bytes(&topk_idx);
        let wb = f32_slice_to_bytes(&topk_w);

        let local_experts = (num_experts / (ranks as i64)) as usize;
        let max_recv_rows = (ranks as usize) * (tokens_per_rank as usize) * (topk as usize)
            + local_experts * 128;

        let x_buf = backend.malloc(xb.len())?;
        let idx_buf = backend.malloc(idxb.len())?;
        let w_buf = backend.malloc(wb.len())?;
        let recv_x_buf = backend.malloc(max_recv_rows * (hidden as usize) * 4)?;
        let recv_idx_buf = backend.malloc(max_recv_rows * (topk as usize) * 4)?;
        let counts_buf = backend.malloc(local_experts * 4)?;
        let offs_buf = backend.malloc((local_experts + 1) * 4)?;
        let out_buf = backend.malloc(xb.len())?;

        backend.memcpy_h2d_sync(&x_buf, &xb, &stream)?;
        backend.memcpy_h2d_sync(&idx_buf, &idxb, &stream)?;
        backend.memcpy_h2d_sync(&w_buf, &wb, &stream)?;
        backend.fill_device_buf(&out_buf, 0xA5, &stream)?;

        let tx = HgTensor::row_major_2d(x_buf.ptr, tokens_per_rank, hidden, HG_F32);
        let tidx = HgTensor::row_major_2d(idx_buf.ptr, tokens_per_rank, topk, HG_I32);
        let tw = HgTensor::row_major_2d(w_buf.ptr, tokens_per_rank, topk, HG_F32);
        let mut trecv_x = HgTensor::row_major_2d(recv_x_buf.ptr, max_recv_rows as i64, hidden, HG_F32);
        let mut trecv_idx = HgTensor::row_major_2d(recv_idx_buf.ptr, max_recv_rows as i64, topk, HG_I32);
        let mut tcounts = HgTensor::row_major_1d(counts_buf.ptr, local_experts as i64, HG_I32);
        let mut toffs = HgTensor::row_major_1d(offs_buf.ptr, (local_experts + 1) as i64, HG_I32);
        let mut tout = HgTensor::row_major_2d(out_buf.ptr, tokens_per_rank, hidden, HG_F32);

        let mut ws_disp_bytes = 0usize;
        backend.check(
            unsafe { disp_ws_fn(handle, &tx, &tidx, &mut ws_disp_bytes) },
            "ep_dispatch_workspace",
        )?;
        let ws_disp = backend.malloc(ws_disp_bytes)?;
        backend.check(
            unsafe {
                disp_fn(
                    handle,
                    &tx,
                    &tidx,
                    &mut trecv_x,
                    &mut trecv_idx,
                    &mut tcounts,
                    &mut toffs,
                    ws_disp.ptr,
                    ws_disp.bytes,
                    stream.ptr,
                )
            },
            "ep_dispatch",
        )?;

        let mut ws_comb_bytes = 0usize;
        backend.check(
            unsafe { comb_ws_fn(handle, &trecv_x, &tidx, &mut ws_comb_bytes) },
            "ep_combine_workspace",
        )?;
        let ws_comb = backend.malloc(ws_comb_bytes)?;
        backend.check(
            unsafe {
                comb_fn(
                    handle,
                    &trecv_x,
                    &tidx,
                    &tw,
                    ptr::null(),
                    &mut tout,
                    ws_comb.ptr,
                    ws_comb.bytes,
                    stream.ptr,
                )
            },
            "ep_combine",
        )?;
        stream.sync()?;

        let mut out_raw = vec![0u8; xb.len()];
        backend.memcpy_d2h_sync(&mut out_raw, &out_buf, &stream)?;
        let hash = sha256_bytes(&out_raw);
        let out_f32 = f32_bytes_to_f32(&out_raw);
        // Identity check for weighted sum of replicated rows with weights summing to 1.0:
        // combine(dispatch(x)) should closely match x!
        let mut max_err = 0.0f32;
        for (g, w) in out_f32.iter().zip(x_f32.iter()) {
            let e = (g - w).abs();
            if e > max_err {
                max_err = e;
            }
        }
        if max_err > 1e-4 {
            bail!(
                "EP round-trip identity check failed on rank {}: max_err={:.3e}",
                rank,
                max_err
            );
        }
        Ok((out_f32, hash))
    })();

    unsafe {
        let _ = ep_destroy(handle);
    }
    res
}

pub fn run_kv_norm_rope_on_backend(
    backend: &LoadedBackend,
    n: i64,
    d: i64,
    rope_dim: i32,
    cast_back: i32,
    seed: u64,
) -> Result<(Vec<u8>, String)> {
    let mut rng = Rng::new(seed);
    let kv: Vec<u16> = (0..(n * d) as usize).map(|_| rng.next_bf16(-1.5, 1.5)).collect();
    let w: Vec<u16> = (0..d as usize).map(|_| rng.next_bf16(0.5, 1.5)).collect();
    let positions: Vec<i32> = (0..n).map(|i| (i * 3) as i32).collect();
    let max_pos = (n * 3 + 16).max(64);
    let mut cos_sin = vec![0.0f32; (max_pos * (rope_dim as i64)) as usize];
    for p in 0..(max_pos as usize) {
        let half = (rope_dim / 2) as usize;
        for j in 0..half {
            let theta = (p as f32) / 160000.0f32.powf((2 * j) as f32 / (rope_dim as f32));
            cos_sin[p * (rope_dim as usize) + j] = theta.cos();
            cos_sin[p * (rope_dim as usize) + half + j] = theta.sin();
        }
    }

    let stream = backend.stream_create()?;
    let kvb = u16_slice_to_bytes(&kv);
    let wb = u16_slice_to_bytes(&w);
    let posb = i32_slice_to_bytes(&positions);
    let csb = f32_slice_to_bytes(&cos_sin);

    let kv_buf = backend.malloc(kvb.len())?;
    let w_buf = backend.malloc(wb.len())?;
    let pos_buf = backend.malloc(posb.len())?;
    let cs_buf = backend.malloc(csb.len())?;
    let out_buf = backend.malloc(kvb.len())?;
    let cache_buf = backend.malloc((n * 528) as usize)?;
    let slots: Vec<i32> = (0..n).map(|i| i as i32).collect();
    let slotb = i32_slice_to_bytes(&slots);
    let slot_buf = backend.malloc(slotb.len())?;

    backend.memcpy_h2d_sync(&kv_buf, &kvb, &stream)?;
    backend.memcpy_h2d_sync(&w_buf, &wb, &stream)?;
    backend.memcpy_h2d_sync(&pos_buf, &posb, &stream)?;
    backend.memcpy_h2d_sync(&cs_buf, &csb, &stream)?;
    backend.memcpy_h2d_sync(&slot_buf, &slotb, &stream)?;
    backend.fill_device_buf(&out_buf, 0xA5, &stream)?;
    backend.zero_device_buf(&cache_buf, &stream)?;

    let tkv = HgTensor::row_major_3d(kv_buf.ptr, n, 1, d, HG_BF16);
    let tw = HgTensor::row_major_1d(w_buf.ptr, d, HG_BF16);
    let tpos = HgTensor::row_major_1d(pos_buf.ptr, n, HG_I32);
    let tcs = HgTensor::row_major_2d(cs_buf.ptr, max_pos, rope_dim as i64, HG_F32);
    let mut tout = HgTensor::row_major_3d(out_buf.ptr, n, 1, d, HG_BF16);
    let mut tcache = HgTensor::row_major_3d(cache_buf.ptr, n, 1, 528, HG_U8);
    let tslots = HgTensor::row_major_1d(slot_buf.ptr, n, HG_I32);

    let args = HgKvNormRopeArgs {
        kv: &tkv,
        weight: &tw,
        positions: &tpos,
        cos_sin_cache: &tcs,
        out: &mut tout,
        kv_cache: &mut tcache,
        slot_mapping: &tslots,
        norm_eps: 1.0e-20,
        rope_dim,
        rope_offset: (d as i32) - rope_dim,
        cast_back,
        group_size: 32,
        reserved: 0,
    };

    let ws_fn = backend
        .vt()
        .kv_norm_rope_write_workspace
        .ok_or_else(|| anyhow::anyhow!("kv_norm_rope_write_workspace is NULL"))?;
    let run_fn = backend
        .vt()
        .kv_norm_rope_write
        .ok_or_else(|| anyhow::anyhow!("kv_norm_rope_write is NULL"))?;
    let mut ws_bytes = 0usize;
    backend.check(
        unsafe { ws_fn(&args, &mut ws_bytes) },
        "kv_norm_rope_write_workspace",
    )?;
    let ws = backend.malloc(ws_bytes)?;
    backend.check(
        unsafe { run_fn(&args, ws.ptr, ws.bytes, stream.ptr) },
        "kv_norm_rope_write",
    )?;
    stream.sync()?;

    let mut out = vec![0u8; kvb.len()];
    backend.memcpy_d2h_sync(&mut out, &out_buf, &stream)?;
    let hash = sha256_bytes(&out);
    Ok((out, hash))
}

pub fn run_router_gate_on_backend(
    backend: &LoadedBackend,
    tokens: i64,
    num_experts: i64,
    hidden: i64,
    num_topk: i32,
    seed: u64,
) -> Result<(Vec<i32>, Vec<f32>, Vec<u16>, Vec<u16>, Vec<f32>, String)> {
    let mut rng = Rng::new(seed);
    let x: Vec<u16> = (0..(tokens * hidden) as usize)
        .map(|_| rng.next_bf16(-0.5, 0.5))
        .collect();
    let w: Vec<u16> = (0..(num_experts * hidden) as usize)
        .map(|_| rng.next_bf16(-0.5, 0.5))
        .collect();
    let bias: Vec<f32> = (0..num_experts as usize)
        .map(|_| rng.next_f32(-0.1, 0.1))
        .collect();

    let stream = backend.stream_create()?;
    let xb = u16_slice_to_bytes(&x);
    let wb = u16_slice_to_bytes(&w);
    let bb = f32_slice_to_bytes(&bias);

    let x_buf = backend.malloc(xb.len())?;
    let w_buf = backend.malloc(wb.len())?;
    let b_buf = backend.malloc(bb.len())?;
    let out_idx_buf = backend.malloc((tokens * (num_topk as i64) * 4) as usize)?;
    let out_w_buf = backend.malloc((tokens * (num_topk as i64) * 4) as usize)?;

    backend.memcpy_h2d_sync(&x_buf, &xb, &stream)?;
    backend.memcpy_h2d_sync(&w_buf, &wb, &stream)?;
    backend.memcpy_h2d_sync(&b_buf, &bb, &stream)?;
    backend.fill_device_buf(&out_idx_buf, 0xA5, &stream)?;
    backend.fill_device_buf(&out_w_buf, 0xA5, &stream)?;

    let tx = HgTensor::row_major_2d(x_buf.ptr, tokens, hidden, HG_BF16);
    let tw = HgTensor::row_major_2d(w_buf.ptr, num_experts, hidden, HG_BF16);
    let tb = HgTensor::row_major_1d(b_buf.ptr, num_experts, HG_F32);
    let mut tidx = HgTensor::row_major_2d(out_idx_buf.ptr, tokens, num_topk as i64, HG_I32);
    let mut tout_w = HgTensor::row_major_2d(out_w_buf.ptr, tokens, num_topk as i64, HG_F32);

    let args = HgMoeGateArgs {
        x: &tx,
        weight: &tw,
        bias: &tb,
        mask: ptr::null(),
        topk_idx: &mut tidx,
        topk_weights: &mut tout_w,
        expert_counts: ptr::null_mut(),
        permute_indices: ptr::null_mut(),
        num_topk,
        routed_scaling_factor: 1.5,
    };

    let ws_fn = backend
        .vt()
        .moe_router_gate_workspace
        .ok_or_else(|| anyhow::anyhow!("moe_router_gate_workspace is NULL"))?;
    let run_fn = backend
        .vt()
        .moe_router_gate
        .ok_or_else(|| anyhow::anyhow!("moe_router_gate is NULL"))?;
    let mut ws_bytes = 0usize;
    backend.check(
        unsafe { ws_fn(&args, &mut ws_bytes) },
        "moe_router_gate_workspace",
    )?;
    let ws = backend.malloc(ws_bytes)?;
    backend.check(
        unsafe { run_fn(&args, ws.ptr, ws.bytes, stream.ptr) },
        "moe_router_gate",
    )?;
    stream.sync()?;

    let mut idx_raw = vec![0u8; (tokens * (num_topk as i64) * 4) as usize];
    let mut w_raw = vec![0u8; (tokens * (num_topk as i64) * 4) as usize];
    backend.memcpy_d2h_sync(&mut idx_raw, &out_idx_buf, &stream)?;
    backend.memcpy_d2h_sync(&mut w_raw, &out_w_buf, &stream)?;
    let mut all = idx_raw.clone();
    all.extend_from_slice(&w_raw);
    let hash = sha256_bytes(&all);
    Ok((
        bytes_to_i32_vec(&idx_raw),
        f32_bytes_to_f32(&w_raw),
        x,
        w,
        bias,
        hash,
    ))
}

pub fn run_mhc_on_backend(
    backend: &LoadedBackend,
    tokens: i64,
    hidden: i64,
    hc_mult: i64,
    sinkhorn_iters: i32,
    seed: u64,
) -> Result<(Vec<u8>, String)> {
    let mut rng = Rng::new(seed);
    let trunk: Vec<u16> = (0..(tokens * hc_mult * hidden) as usize)
        .map(|_| rng.next_bf16(-1.0, 1.0))
        .collect();
    let mixes: Vec<f32> = (0..(tokens * 24) as usize)
        .map(|_| rng.next_f32(-1.0, 1.0))
        .collect();
    let scale = [0.01f32, 0.01f32, 0.01f32];
    let base: Vec<f32> = (0..24).map(|i| (i as f32) * 0.02 - 0.2).collect();
    let layer_out: Vec<u16> = (0..(tokens * hidden) as usize)
        .map(|_| rng.next_bf16(-1.0, 1.0))
        .collect();

    let stream = backend.stream_create()?;
    let trunk_b = u16_slice_to_bytes(&trunk);
    let mix_b = f32_slice_to_bytes(&mixes);
    let scale_b = f32_slice_to_bytes(&scale);
    let base_b = f32_slice_to_bytes(&base);
    let lout_b = u16_slice_to_bytes(&layer_out);

    let trunk_buf = backend.malloc(trunk_b.len())?;
    let mix_buf = backend.malloc(mix_b.len())?;
    let scale_buf = backend.malloc(scale_b.len())?;
    let base_buf = backend.malloc(base_b.len())?;
    let lout_buf = backend.malloc(lout_b.len())?;

    let pre_buf = backend.malloc((tokens * 4 * 4) as usize)?;
    let post_buf = backend.malloc((tokens * 4 * 4) as usize)?;
    let comb_buf = backend.malloc((tokens * 16 * 4) as usize)?;
    let mixed_buf = backend.malloc(lout_b.len())?;
    let out_trunk_buf = backend.malloc(trunk_b.len())?;

    backend.memcpy_h2d_sync(&trunk_buf, &trunk_b, &stream)?;
    backend.memcpy_h2d_sync(&mix_buf, &mix_b, &stream)?;
    backend.memcpy_h2d_sync(&scale_buf, &scale_b, &stream)?;
    backend.memcpy_h2d_sync(&base_buf, &base_b, &stream)?;
    backend.memcpy_h2d_sync(&lout_buf, &lout_b, &stream)?;

    let ttrunk = HgTensor::row_major_3d(trunk_buf.ptr, tokens, hc_mult, hidden, HG_BF16);
    let tmix = HgTensor::row_major_2d(mix_buf.ptr, tokens, 24, HG_F32);
    let tscale = HgTensor::row_major_1d(scale_buf.ptr, 3, HG_F32);
    let tbase = HgTensor::row_major_1d(base_buf.ptr, 24, HG_F32);
    let tlout = HgTensor::row_major_2d(lout_buf.ptr, tokens, hidden, HG_BF16);

    let mut tpre = HgTensor::row_major_2d(pre_buf.ptr, tokens, 4, HG_F32);
    let mut tpost = HgTensor::row_major_2d(post_buf.ptr, tokens, 4, HG_F32);
    let mut tcomb = HgTensor::row_major_3d(comb_buf.ptr, tokens, 4, 4, HG_F32);
    let mut tmixed = HgTensor::row_major_2d(mixed_buf.ptr, tokens, hidden, HG_BF16);
    let mut tout_trunk = HgTensor::row_major_3d(out_trunk_buf.ptr, tokens, hc_mult, hidden, HG_BF16);

    let pre_args = HgMhcPreArgs {
        x_trunk: &ttrunk,
        input_mixes: &tmix,
        mhc_scale: &tscale,
        mhc_base: &tbase,
        pre_mix: &mut tpre,
        post_mix: &mut tpost,
        comb_sinkhorn: &mut tcomb,
        out_mixed: &mut tmixed,
        sinkhorn_eps: 1.0e-6,
        sinkhorn_iters,
    };

    let pre_ws_fn = backend
        .vt()
        .mhc_pre_mix_workspace
        .ok_or_else(|| anyhow::anyhow!("mhc_pre_mix_workspace is NULL"))?;
    let pre_fn = backend
        .vt()
        .mhc_pre_mix
        .ok_or_else(|| anyhow::anyhow!("mhc_pre_mix is NULL"))?;
    let mut ws1_bytes = 0usize;
    backend.check(unsafe { pre_ws_fn(&pre_args, &mut ws1_bytes) }, "mhc_pre_mix_workspace")?;
    let ws1 = backend.malloc(ws1_bytes)?;
    backend.check(
        unsafe { pre_fn(&pre_args, ws1.ptr, ws1.bytes, stream.ptr) },
        "mhc_pre_mix",
    )?;

    let post_args = HgMhcPostArgs {
        comb_sinkhorn: &tcomb,
        residual: &ttrunk,
        post_mix: &tpost,
        layer_out: &tlout,
        out_trunk: &mut tout_trunk,
    };
    let post_ws_fn = backend
        .vt()
        .mhc_post_mix_workspace
        .ok_or_else(|| anyhow::anyhow!("mhc_post_mix_workspace is NULL"))?;
    let post_fn = backend
        .vt()
        .mhc_post_mix
        .ok_or_else(|| anyhow::anyhow!("mhc_post_mix is NULL"))?;
    let mut ws2_bytes = 0usize;
    backend.check(
        unsafe { post_ws_fn(&post_args, &mut ws2_bytes) },
        "mhc_post_mix_workspace",
    )?;
    let ws2 = backend.malloc(ws2_bytes)?;
    backend.check(
        unsafe { post_fn(&post_args, ws2.ptr, ws2.bytes, stream.ptr) },
        "mhc_post_mix",
    )?;
    stream.sync()?;

    let mut out = vec![0u8; trunk_b.len()];
    backend.memcpy_d2h_sync(&mut out, &out_trunk_buf, &stream)?;
    let hash = sha256_bytes(&out);
    Ok((out, hash))
}

pub fn run_sampling_on_backend(
    backend: &LoadedBackend,
    batch: i64,
    vocab: i64,
    seed: u64,
) -> Result<(Vec<i32>, Vec<i32>, Vec<f32>, Vec<f32>, Vec<i32>, Vec<i32>, Vec<u16>, String)> {
    let mut rng = Rng::new(seed);
    let logits: Vec<u16> = (0..(batch * vocab) as usize)
        .map(|_| rng.next_bf16(-8.0, 8.0))
        .collect();
    let temps = vec![1.0f32; batch as usize];
    let top_ks = vec![50i32; batch as usize];
    let top_ps = vec![0.95f32; batch as usize];
    let draws: Vec<f32> = (0..batch as usize).map(|_| rng.next_f32(0.05, 0.95)).collect();

    let stream = backend.stream_create()?;
    let lb = u16_slice_to_bytes(&logits);
    let tb = f32_slice_to_bytes(&temps);
    let tkb = i32_slice_to_bytes(&top_ks);
    let tpb = f32_slice_to_bytes(&top_ps);
    let db = f32_slice_to_bytes(&draws);

    let l_buf = backend.malloc(lb.len())?;
    let t_buf = backend.malloc(tb.len())?;
    let tk_buf = backend.malloc(tkb.len())?;
    let tp_buf = backend.malloc(tpb.len())?;
    let d_buf = backend.malloc(db.len())?;

    let b4 = (batch * 4) as usize;
    let t1i_buf = backend.malloc(b4)?;
    let t2i_buf = backend.malloc(b4)?;
    let t1v_buf = backend.malloc(b4)?;
    let t2v_buf = backend.malloc(b4)?;
    let nf_buf = backend.malloc(b4)?;
    let tok_buf = backend.malloc(b4)?;

    backend.memcpy_h2d_sync(&l_buf, &lb, &stream)?;
    backend.memcpy_h2d_sync(&t_buf, &tb, &stream)?;
    backend.memcpy_h2d_sync(&tk_buf, &tkb, &stream)?;
    backend.memcpy_h2d_sync(&tp_buf, &tpb, &stream)?;
    backend.memcpy_h2d_sync(&d_buf, &db, &stream)?;

    let tl = HgTensor::row_major_2d(l_buf.ptr, batch, vocab, HG_BF16);
    let mut tt1i = HgTensor::row_major_1d(t1i_buf.ptr, batch, HG_I32);
    let mut tt2i = HgTensor::row_major_1d(t2i_buf.ptr, batch, HG_I32);
    let mut tt1v = HgTensor::row_major_1d(t1v_buf.ptr, batch, HG_F32);
    let mut tt2v = HgTensor::row_major_1d(t2v_buf.ptr, batch, HG_F32);
    let mut tnf = HgTensor::row_major_1d(nf_buf.ptr, batch, HG_I32);

    let top2_args = HgSamplingTop2Args {
        logits: &tl,
        top1_index: &mut tt1i,
        top2_index: &mut tt2i,
        top1_value: &mut tt1v,
        top2_value: &mut tt2v,
        nonfinite: &mut tnf,
    };

    let ws_top2 = backend
        .vt()
        .sampling_top2_workspace
        .ok_or_else(|| anyhow::anyhow!("sampling_top2_workspace is NULL"))?;
    let run_top2 = backend
        .vt()
        .sampling_top2
        .ok_or_else(|| anyhow::anyhow!("sampling_top2 is NULL"))?;
    let mut ws1 = 0usize;
    backend.check(unsafe { ws_top2(&top2_args, &mut ws1) }, "sampling_top2_workspace")?;
    let ws1_buf = backend.malloc(ws1)?;
    backend.check(
        unsafe { run_top2(&top2_args, ws1_buf.ptr, ws1_buf.bytes, stream.ptr) },
        "sampling_top2",
    )?;

    let tt = HgTensor::row_major_1d(t_buf.ptr, batch, HG_F32);
    let ttk = HgTensor::row_major_1d(tk_buf.ptr, batch, HG_I32);
    let ttp = HgTensor::row_major_1d(tp_buf.ptr, batch, HG_F32);
    let td = HgTensor::row_major_1d(d_buf.ptr, batch, HG_F32);
    let mut ttok = HgTensor::row_major_1d(tok_buf.ptr, batch, HG_I32);
    let samp_args = HgSamplingSampleArgs {
        logits: &tl,
        temperatures: &tt,
        top_k: &ttk,
        top_p: &ttp,
        min_p: ptr::null(),
        bitmask: ptr::null(),
        rng_seeds: ptr::null(),
        uniform_draws: &td,
        out_token_ids: &mut ttok,
    };
    let ws_s = backend
        .vt()
        .sampling_sample_workspace
        .ok_or_else(|| anyhow::anyhow!("sampling_sample_workspace is NULL"))?;
    let run_s = backend
        .vt()
        .sampling_sample
        .ok_or_else(|| anyhow::anyhow!("sampling_sample is NULL"))?;
    let mut ws2 = 0usize;
    backend.check(unsafe { ws_s(&samp_args, &mut ws2) }, "sampling_sample_workspace")?;
    let ws2_buf = backend.malloc(ws2)?;
    backend.check(
        unsafe { run_s(&samp_args, ws2_buf.ptr, ws2_buf.bytes, stream.ptr) },
        "sampling_sample",
    )?;
    stream.sync()?;

    let mut r1i = vec![0u8; b4];
    let mut r2i = vec![0u8; b4];
    let mut r1v = vec![0u8; b4];
    let mut r2v = vec![0u8; b4];
    let mut rnf = vec![0u8; b4];
    let mut rtok = vec![0u8; b4];
    backend.memcpy_d2h_sync(&mut r1i, &t1i_buf, &stream)?;
    backend.memcpy_d2h_sync(&mut r2i, &t2i_buf, &stream)?;
    backend.memcpy_d2h_sync(&mut r1v, &t1v_buf, &stream)?;
    backend.memcpy_d2h_sync(&mut r2v, &t2v_buf, &stream)?;
    backend.memcpy_d2h_sync(&mut rnf, &nf_buf, &stream)?;
    backend.memcpy_d2h_sync(&mut rtok, &tok_buf, &stream)?;

    let mut all = Vec::new();
    all.extend_from_slice(&r1i);
    all.extend_from_slice(&r2i);
    all.extend_from_slice(&rtok);
    let hash = sha256_bytes(&all);

    Ok((
        bytes_to_i32_vec(&r1i),
        bytes_to_i32_vec(&r2i),
        f32_bytes_to_f32(&r1v),
        f32_bytes_to_f32(&r2v),
        bytes_to_i32_vec(&rnf),
        bytes_to_i32_vec(&rtok),
        logits,
        hash,
    ))
}

pub fn decode_a1_f32(is_fp8: bool, out_bytes: &[u8]) -> Vec<f32> {
    let _ = is_fp8;
    bf16_bytes_to_f32(out_bytes)
}

pub fn fp8_dequant_matrix(data: &[u8], sf: &[u8], rows: usize, cols: usize, gran_mn: usize) -> Vec<f32> {
    let kb = cols / 32;
    let mut out = vec![0.0f32; rows * cols];
    for r in 0..rows {
        for c in 0..cols {
            let s = ue8m0_to_f32(sf[(r / gran_mn) * kb + (c / 32)]);
            out[r * cols + c] = e4m3_to_f32(data[r * cols + c]) * s;
        }
    }
    out
}

pub fn max_bf16_diff(a: &[u16], b: &[u16]) -> f32 {
    a.iter()
        .zip(b.iter())
        .map(|(&x, &y)| (bf16_to_f32(x) - bf16_to_f32(y)).abs())
        .fold(0.0f32, f32::max)
}

pub fn bf16_from_le_bytes(bytes: &[u8]) -> Vec<u16> {
    bytes
        .chunks_exact(2)
        .map(|c| u16::from_le_bytes([c[0], c[1]]))
        .collect()
}

pub fn vec_to_bf16_bytes(vals: &[f32]) -> Vec<u8> {
    let u: Vec<u16> = vals.iter().map(|&v| f32_to_bf16(v)).collect();
    u16_slice_to_bytes(&u)
}

/* ========================================================================= *
 * Phase 2 Extension Helpers (OP-C1 Engram, OP-C2 Draft, OP-C3 Vision)
 * ========================================================================= */

pub fn run_engram_gate_on_backend(
    backend: &LoadedBackend,
    tokens: i64,
    hc_mult: i64,
    hidden: i64,
    with_image_mask: bool,
    seed: u64,
) -> Result<(Vec<f32>, String)> {
    let mut rng = Rng::new(seed);
    let xb = u16_slice_to_bytes(
        &(0..(tokens * hc_mult * hidden) as usize)
            .map(|_| rng.next_bf16(-1.0, 1.0))
            .collect::<Vec<_>>(),
    );
    let kvb = u16_slice_to_bytes(
        &(0..(tokens * (hc_mult + 1) * hidden) as usize)
            .map(|_| rng.next_bf16(-1.0, 1.0))
            .collect::<Vec<_>>(),
    );
    let wf: Vec<f32> = (0..(hc_mult * hidden) as usize)
        .map(|_| rng.next_f32(0.5, 1.5))
        .collect();
    let wfb = f32_slice_to_bytes(&wf);
    let mask: Vec<u8> = (0..tokens as usize)
        .map(|i| if with_image_mask && (i % 5 == 0) { 1u8 } else { 0u8 })
        .collect();

    let stream = backend.stream_create()?;
    let x_buf = backend.malloc(xb.len())?;
    let kv_buf = backend.malloc(kvb.len())?;
    let wf_buf = backend.malloc(wfb.len())?;
    let mask_buf = if with_image_mask {
        let b = backend.malloc(mask.len())?;
        backend.memcpy_h2d_sync(&b, &mask, &stream)?;
        Some(b)
    } else {
        None
    };
    let out_buf = backend.malloc(xb.len())?;
    backend.memcpy_h2d_sync(&x_buf, &xb, &stream)?;
    backend.memcpy_h2d_sync(&kv_buf, &kvb, &stream)?;
    backend.memcpy_h2d_sync(&wf_buf, &wfb, &stream)?;
    backend.fill_device_buf(&out_buf, 0xA5, &stream)?;

    let tx = HgTensor::row_major_3d(x_buf.ptr, tokens, hc_mult, hidden, HG_BF16);
    let tkv = HgTensor::row_major_3d(kv_buf.ptr, tokens, hc_mult + 1, hidden, HG_BF16);
    let twf = HgTensor::row_major_2d(wf_buf.ptr, hc_mult, hidden, HG_F32);
    let tmask = mask_buf
        .as_ref()
        .map(|b| HgTensor::row_major_1d(b.ptr, tokens, HG_U8));
    let mut tout = HgTensor::row_major_3d(out_buf.ptr, tokens, hc_mult, hidden, HG_BF16);

    let args = HgEngramGateArgs {
        hidden: &tx,
        kv: &tkv,
        weight_fused: &twf,
        image_mask: tmask.as_ref().map_or(ptr::null(), |t| t as *const HgTensor),
        out: &mut tout,
        eps: 1e-20,
        clamp_value: 1e-6,
    };

    let ws_fn = backend
        .vt()
        .engram_gate_workspace
        .ok_or_else(|| anyhow::anyhow!("engram_gate_workspace is NULL"))?;
    let run_fn = backend
        .vt()
        .engram_gate
        .ok_or_else(|| anyhow::anyhow!("engram_gate is NULL"))?;
    let mut ws_bytes = 0usize;
    backend.check(unsafe { ws_fn(&args, &mut ws_bytes) }, "engram_gate_workspace")?;
    let ws = backend.malloc(ws_bytes)?;
    backend.check(
        unsafe { run_fn(&args, ws.ptr, ws.bytes, stream.ptr) },
        "engram_gate",
    )?;
    stream.sync()?;

    let mut out_bytes = vec![0u8; xb.len()];
    backend.memcpy_d2h_sync(&mut out_bytes, &out_buf, &stream)?;
    let hash = sha256_bytes(&out_bytes);
    Ok((bf16_bytes_to_f32(&out_bytes), hash))
}

pub fn run_draft_confidence_on_backend(
    backend: &LoadedBackend,
    rows: i64,
    n_embed: i64,
    markov_rank: i64,
    has_markov_emb: bool,
    seed: u64,
) -> Result<(Vec<f32>, String)> {
    let mut rng = Rng::new(seed);
    let x0b = u16_slice_to_bytes(
        &(0..(rows * n_embed) as usize)
            .map(|_| rng.next_bf16(-0.5, 0.5))
            .collect::<Vec<_>>(),
    );
    let x1b = if has_markov_emb && markov_rank > 0 {
        u16_slice_to_bytes(
            &(0..(rows * markov_rank) as usize)
                .map(|_| rng.next_bf16(-0.5, 0.5))
                .collect::<Vec<_>>(),
        )
    } else {
        Vec::new()
    };
    let wb = u16_slice_to_bytes(
        &(0..(n_embed + markov_rank) as usize)
            .map(|_| rng.next_bf16(-0.2, 0.2))
            .collect::<Vec<_>>(),
    );

    let stream = backend.stream_create()?;
    let x0_buf = backend.malloc(x0b.len())?;
    let x1_buf = if !x1b.is_empty() {
        let b = backend.malloc(x1b.len())?;
        backend.memcpy_h2d_sync(&b, &x1b, &stream)?;
        Some(b)
    } else {
        None
    };
    let w_buf = backend.malloc(wb.len())?;
    let out_buf = backend.malloc((rows * 4) as usize)?;
    backend.memcpy_h2d_sync(&x0_buf, &x0b, &stream)?;
    backend.memcpy_h2d_sync(&w_buf, &wb, &stream)?;
    backend.fill_device_buf(&out_buf, 0xA5, &stream)?;

    let tx0 = HgTensor::row_major_2d(x0_buf.ptr, rows, n_embed, HG_BF16);
    let tx1 = x1_buf
        .as_ref()
        .map(|b| HgTensor::row_major_2d(b.ptr, rows, markov_rank, HG_BF16));
    let tw = HgTensor::row_major_1d(w_buf.ptr, n_embed + markov_rank, HG_BF16);
    let mut tout = HgTensor::row_major_1d(out_buf.ptr, rows, HG_F32);

    let args = HgDraftConfidenceArgs {
        x0: &tx0,
        x1: tx1.as_ref().map_or(ptr::null(), |t| t as *const HgTensor),
        weight: &tw,
        out: &mut tout,
        temperature: 1.5,
        has_markov_emb: if has_markov_emb { 1 } else { 0 },
    };

    let ws_fn = backend
        .vt()
        .draft_confidence_workspace
        .ok_or_else(|| anyhow::anyhow!("draft_confidence_workspace is NULL"))?;
    let run_fn = backend
        .vt()
        .draft_confidence
        .ok_or_else(|| anyhow::anyhow!("draft_confidence is NULL"))?;
    let mut ws_bytes = 0usize;
    backend.check(unsafe { ws_fn(&args, &mut ws_bytes) }, "draft_confidence_workspace")?;
    let ws = backend.malloc(ws_bytes)?;
    backend.check(
        unsafe { run_fn(&args, ws.ptr, ws.bytes, stream.ptr) },
        "draft_confidence",
    )?;
    stream.sync()?;

    let mut out_bytes = vec![0u8; (rows * 4) as usize];
    backend.memcpy_d2h_sync(&mut out_bytes, &out_buf, &stream)?;
    let hash = sha256_bytes(&out_bytes);
    Ok((f32_bytes_to_f32(&out_bytes), hash))
}

pub fn run_vision_tower_on_backend(
    backend: &LoadedBackend,
    batch: i64,
    patches_per_image: i64,
    n_heads: i64,
    head_dim: i64,
    seed: u64,
) -> Result<(Vec<f32>, String)> {
    let total = batch * patches_per_image;
    let mut rng = Rng::new(seed);
    let qb = u16_slice_to_bytes(
        &(0..(total * n_heads * head_dim) as usize)
            .map(|_| rng.next_bf16(-0.7, 0.7))
            .collect::<Vec<_>>(),
    );
    let kb = u16_slice_to_bytes(
        &(0..(total * n_heads * head_dim) as usize)
            .map(|_| rng.next_bf16(-0.7, 0.7))
            .collect::<Vec<_>>(),
    );
    let vb = u16_slice_to_bytes(
        &(0..(total * n_heads * head_dim) as usize)
            .map(|_| rng.next_bf16(-0.7, 0.7))
            .collect::<Vec<_>>(),
    );
    let half = (head_dim / 2) as usize;
    let mut cs = vec![0.0f32; (total * head_dim) as usize];
    for t in 0..(total as usize) {
        for c in 0..half {
            let theta = (t as f32) * (0.01 * ((c + 1) as f32));
            cs[t * (head_dim as usize) + c] = theta.cos();
            cs[t * (head_dim as usize) + half + c] = theta.sin();
        }
    }
    let csb = f32_slice_to_bytes(&cs);
    let cu: Vec<i32> = (0..=batch)
        .map(|b| (b * patches_per_image) as i32)
        .collect();
    let cub = i32_slice_to_bytes(&cu);

    let stream = backend.stream_create()?;
    let q_buf = backend.malloc(qb.len())?;
    let k_buf = backend.malloc(kb.len())?;
    let v_buf = backend.malloc(vb.len())?;
    let cs_buf = backend.malloc(csb.len())?;
    let cu_buf = backend.malloc(cub.len())?;
    let out_buf = backend.malloc(qb.len())?;
    backend.memcpy_h2d_sync(&q_buf, &qb, &stream)?;
    backend.memcpy_h2d_sync(&k_buf, &kb, &stream)?;
    backend.memcpy_h2d_sync(&v_buf, &vb, &stream)?;
    backend.memcpy_h2d_sync(&cs_buf, &csb, &stream)?;
    backend.memcpy_h2d_sync(&cu_buf, &cub, &stream)?;
    backend.fill_device_buf(&out_buf, 0xA5, &stream)?;

    let mut tq = HgTensor::row_major_3d(q_buf.ptr, total, n_heads, head_dim, HG_BF16);
    let mut tk = HgTensor::row_major_3d(k_buf.ptr, total, n_heads, head_dim, HG_BF16);
    let tv = HgTensor::row_major_3d(v_buf.ptr, total, n_heads, head_dim, HG_BF16);
    let tcs = HgTensor::row_major_2d(cs_buf.ptr, total, head_dim, HG_F32);
    let tcu = HgTensor::row_major_1d(cu_buf.ptr, batch + 1, HG_I32);
    let mut tout = HgTensor::row_major_3d(out_buf.ptr, total, n_heads, head_dim, HG_BF16);

    let rope_fn = backend
        .vt()
        .vision_rope_2d
        .ok_or_else(|| anyhow::anyhow!("vision_rope_2d is NULL"))?;
    let attn_ws_fn = backend
        .vt()
        .vision_attn_varlen_workspace
        .ok_or_else(|| anyhow::anyhow!("vision_attn_varlen_workspace is NULL"))?;
    let attn_fn = backend
        .vt()
        .vision_attn_varlen
        .ok_or_else(|| anyhow::anyhow!("vision_attn_varlen is NULL"))?;

    let rope_q = HgVisionRope2dArgs {
        x: &mut tq,
        cos_sin_cache: &tcs,
        seqlen_offset: 0,
        interleaved: 0,
    };
    let rope_k = HgVisionRope2dArgs {
        x: &mut tk,
        cos_sin_cache: &tcs,
        seqlen_offset: 0,
        interleaved: 0,
    };
    backend.check(unsafe { rope_fn(&rope_q, ptr::null_mut(), 0, stream.ptr) }, "vision_rope_2d(q)")?;
    backend.check(unsafe { rope_fn(&rope_k, ptr::null_mut(), 0, stream.ptr) }, "vision_rope_2d(k)")?;

    let attn_args = HgVisionAttnArgs {
        q: &tq,
        k: &tk,
        v: &tv,
        cu_seqlens: &tcu,
        out: &mut tout,
        softmax_scale: (head_dim as f32).powf(-0.5),
        is_causal: 0,
    };
    let mut ws_bytes = 0usize;
    backend.check(unsafe { attn_ws_fn(&attn_args, &mut ws_bytes) }, "vision_attn_varlen_workspace")?;
    let ws = backend.malloc(ws_bytes)?;
    backend.check(
        unsafe { attn_fn(&attn_args, ws.ptr, ws.bytes, stream.ptr) },
        "vision_attn_varlen",
    )?;
    stream.sync()?;

    let mut out_bytes = vec![0u8; qb.len()];
    backend.memcpy_d2h_sync(&mut out_bytes, &out_buf, &stream)?;
    let hash = sha256_bytes(&out_bytes);
    Ok((bf16_bytes_to_f32(&out_bytes), hash))
}

pub fn run_adaln_on_backend(
    backend: &LoadedBackend,
    rows: i64,
    hidden: i64,
    num_mod_rows: i64,
    do_rmsnorm: bool,
    seed: u64,
) -> Result<(Vec<f32>, String)> {
    let mut rng = Rng::new(seed);
    let xb = u16_slice_to_bytes(&(0..(rows * hidden) as usize).map(|_| rng.next_bf16(-1.0, 1.0)).collect::<Vec<_>>());
    let wb = u16_slice_to_bytes(&(0..hidden as usize).map(|_| rng.next_bf16(0.5, 1.5)).collect::<Vec<_>>());
    let mod_cols = 6 * hidden;
    let mb = u16_slice_to_bytes(&(0..(num_mod_rows * mod_cols) as usize).map(|_| rng.next_bf16(-0.5, 0.5)).collect::<Vec<_>>());
    let ob = u16_slice_to_bytes(&(0..(rows * hidden) as usize).map(|_| rng.next_bf16(-0.8, 0.8)).collect::<Vec<_>>());
    let idx: Vec<i32> = (0..rows).map(|r| (r % num_mod_rows) as i32).collect();
    let ib = i32_slice_to_bytes(&idx);

    let stream = backend.stream_create()?;
    let x_buf = backend.malloc(xb.len())?;
    let w_buf = backend.malloc(wb.len())?;
    let m_buf = backend.malloc(mb.len())?;
    let oth_buf = backend.malloc(ob.len())?;
    let i_buf = backend.malloc(ib.len())?;
    let mod_out_buf = backend.malloc(xb.len())?;
    let gate_out_buf = backend.malloc(xb.len())?;
    backend.memcpy_h2d_sync(&x_buf, &xb, &stream)?;
    backend.memcpy_h2d_sync(&w_buf, &wb, &stream)?;
    backend.memcpy_h2d_sync(&m_buf, &mb, &stream)?;
    backend.memcpy_h2d_sync(&oth_buf, &ob, &stream)?;
    backend.memcpy_h2d_sync(&i_buf, &ib, &stream)?;
    backend.fill_device_buf(&mod_out_buf, 0xA5, &stream)?;
    backend.fill_device_buf(&gate_out_buf, 0xA5, &stream)?;

    let tx = HgTensor::row_major_2d(x_buf.ptr, rows, hidden, HG_BF16);
    let tw = HgTensor::row_major_1d(w_buf.ptr, hidden, HG_BF16);
    let tm = HgTensor::row_major_2d(m_buf.ptr, num_mod_rows, mod_cols, HG_BF16);
    let toth = HgTensor::row_major_2d(oth_buf.ptr, rows, hidden, HG_BF16);
    let ti = HgTensor::row_major_1d(i_buf.ptr, rows, HG_I32);
    let mut tmod = HgTensor::row_major_2d(mod_out_buf.ptr, rows, hidden, HG_BF16);
    let mut tgate = HgTensor::row_major_2d(gate_out_buf.ptr, rows, hidden, HG_BF16);

    let mod_ws = backend.vt().adaln_modulate_workspace.ok_or_else(|| anyhow::anyhow!("adaln_modulate_workspace is NULL"))?;
    let mod_fn = backend.vt().adaln_modulate.ok_or_else(|| anyhow::anyhow!("adaln_modulate is NULL"))?;
    let gate_ws = backend.vt().adaln_gate_residual_workspace.ok_or_else(|| anyhow::anyhow!("adaln_gate_residual_workspace is NULL"))?;
    let gate_fn = backend.vt().adaln_gate_residual.ok_or_else(|| anyhow::anyhow!("adaln_gate_residual is NULL"))?;

    let margs = HgAdalnModulateArgs {
        x: &tx,
        weight: &tw,
        mod_table: &tm,
        indices: &ti,
        out: &mut tmod,
        shift_col_offset: 0,
        scale_col_offset: hidden,
        eps: 1e-5,
        do_rmsnorm: if do_rmsnorm { 1 } else { 0 },
    };
    let mut ws_b = 0usize;
    backend.check(unsafe { mod_ws(&margs, &mut ws_b) }, "adaln_modulate_workspace")?;
    let ws1 = backend.malloc(ws_b)?;
    backend.check(unsafe { mod_fn(&margs, ws1.ptr, ws1.bytes, stream.ptr) }, "adaln_modulate")?;

    let gargs = HgAdalnGateResidualArgs {
        residual: &tmod,
        other: &toth,
        mod_table: &tm,
        indices: &ti,
        out: &mut tgate,
        gate_col_offset: 2 * hidden,
    };
    let mut ws_b2 = 0usize;
    backend.check(unsafe { gate_ws(&gargs, &mut ws_b2) }, "adaln_gate_residual_workspace")?;
    let ws2 = backend.malloc(ws_b2)?;
    backend.check(unsafe { gate_fn(&gargs, ws2.ptr, ws2.bytes, stream.ptr) }, "adaln_gate_residual")?;
    stream.sync()?;

    let mut out_bytes = vec![0u8; xb.len()];
    backend.memcpy_d2h_sync(&mut out_bytes, &gate_out_buf, &stream)?;
    let hash = sha256_bytes(&out_bytes);
    Ok((bf16_bytes_to_f32(&out_bytes), hash))
}

pub fn run_qknorm_rope_3d_on_backend(
    backend: &LoadedBackend,
    tokens: i64,
    hq: i64,
    hk: i64,
    hd: i64,
    rot_dim: i32,
    seed: u64,
) -> Result<(Vec<f32>, String)> {
    let mut rng = Rng::new(seed);
    let qb = u16_slice_to_bytes(&(0..(tokens * hq * hd) as usize).map(|_| rng.next_bf16(-1.0, 1.0)).collect::<Vec<_>>());
    let kb = u16_slice_to_bytes(&(0..(tokens * hk * hd) as usize).map(|_| rng.next_bf16(-1.0, 1.0)).collect::<Vec<_>>());
    let qwb = u16_slice_to_bytes(&(0..hd as usize).map(|_| rng.next_bf16(0.5, 1.5)).collect::<Vec<_>>());
    let kwb = u16_slice_to_bytes(&(0..hd as usize).map(|_| rng.next_bf16(0.5, 1.5)).collect::<Vec<_>>());
    let half = (rot_dim / 2) as usize;
    let mut cs_u16 = vec![0u16; (tokens as usize) * (rot_dim as usize)];
    for p in 0..(tokens as usize) {
        for j in 0..half {
            let ang = ((p + 1) as f32) * 0.017f32 * ((j + 1) as f32);
            cs_u16[p * (rot_dim as usize) + j] = f32_to_bf16(ang.cos());
            cs_u16[p * (rot_dim as usize) + half + j] = f32_to_bf16(ang.sin());
        }
    }
    let csb = u16_slice_to_bytes(&cs_u16);
    let pos: Vec<i32> = (0..tokens as i32).rev().collect();
    let pb = i32_slice_to_bytes(&pos);

    let stream = backend.stream_create()?;
    let q_buf = backend.malloc(qb.len())?;
    let k_buf = backend.malloc(kb.len())?;
    let qw_buf = backend.malloc(qwb.len())?;
    let kw_buf = backend.malloc(kwb.len())?;
    let cs_buf = backend.malloc(csb.len())?;
    let p_buf = backend.malloc(pb.len())?;
    let qo_buf = backend.malloc(qb.len())?;
    let ko_buf = backend.malloc(kb.len())?;
    backend.memcpy_h2d_sync(&q_buf, &qb, &stream)?;
    backend.memcpy_h2d_sync(&k_buf, &kb, &stream)?;
    backend.memcpy_h2d_sync(&qw_buf, &qwb, &stream)?;
    backend.memcpy_h2d_sync(&kw_buf, &kwb, &stream)?;
    backend.memcpy_h2d_sync(&cs_buf, &csb, &stream)?;
    backend.memcpy_h2d_sync(&p_buf, &pb, &stream)?;
    backend.fill_device_buf(&qo_buf, 0xA5, &stream)?;
    backend.fill_device_buf(&ko_buf, 0xA5, &stream)?;

    let tq = HgTensor::row_major_3d(q_buf.ptr, tokens, hq, hd, HG_BF16);
    let tk = HgTensor::row_major_3d(k_buf.ptr, tokens, hk, hd, HG_BF16);
    let tqw = HgTensor::row_major_1d(qw_buf.ptr, hd, HG_BF16);
    let tkw = HgTensor::row_major_1d(kw_buf.ptr, hd, HG_BF16);
    let tcs = HgTensor::row_major_2d(cs_buf.ptr, tokens, rot_dim as i64, HG_BF16);
    let tp = HgTensor::row_major_1d(p_buf.ptr, tokens, HG_I32);
    let mut tqo = HgTensor::row_major_3d(qo_buf.ptr, tokens, hq, hd, HG_BF16);
    let mut tko = HgTensor::row_major_3d(ko_buf.ptr, tokens, hk, hd, HG_BF16);

    let ws_fn = backend.vt().qknorm_rope_3d_workspace.ok_or_else(|| anyhow::anyhow!("qknorm_rope_3d_workspace is NULL"))?;
    let run_fn = backend.vt().qknorm_rope_3d.ok_or_else(|| anyhow::anyhow!("qknorm_rope_3d is NULL"))?;
    let args = HgQknormRope3dArgs {
        q: &tq,
        k: &tk,
        q_weight: &tqw,
        k_weight: &tkw,
        cos_sin_cache: &tcs,
        positions: &tp,
        q_out: &mut tqo,
        k_out: &mut tko,
        rot_dim,
        eps: 1e-5,
    };
    let mut ws_bytes = 0usize;
    backend.check(unsafe { ws_fn(&args, &mut ws_bytes) }, "qknorm_rope_3d_workspace")?;
    let ws = backend.malloc(ws_bytes)?;
    backend.check(unsafe { run_fn(&args, ws.ptr, ws.bytes, stream.ptr) }, "qknorm_rope_3d")?;
    stream.sync()?;

    let mut q_out_b = vec![0u8; qb.len()];
    let mut k_out_b = vec![0u8; kb.len()];
    backend.memcpy_d2h_sync(&mut q_out_b, &qo_buf, &stream)?;
    backend.memcpy_d2h_sync(&mut k_out_b, &ko_buf, &stream)?;
    let mut combined = Vec::with_capacity(q_out_b.len() + k_out_b.len());
    combined.extend_from_slice(&q_out_b);
    combined.extend_from_slice(&k_out_b);
    let hash = sha256_bytes(&combined);
    Ok((bf16_bytes_to_f32(&combined), hash))
}

pub fn run_dit_attn_varlen_on_backend(
    backend: &LoadedBackend,
    batch: i64,
    seq_len: i64,
    hq: i64,
    hkv: i64,
    hd: i64,
    is_causal: bool,
    is_fp8: bool,
    seed: u64,
) -> Result<(Vec<f32>, String)> {
    let total = batch * seq_len;
    let mut rng = Rng::new(seed);
    let (qb, kb, vb) = if is_fp8 {
        let qv: Vec<u8> = (0..(total * hq * hd) as usize).map(|_| rng.next_fp8_e4m3()).collect();
        let kv: Vec<u8> = (0..(total * hkv * hd) as usize).map(|_| rng.next_fp8_e4m3()).collect();
        let vv: Vec<u8> = (0..(total * hkv * hd) as usize).map(|_| rng.next_fp8_e4m3()).collect();
        (qv, kv, vv)
    } else {
        let qv = u16_slice_to_bytes(&(0..(total * hq * hd) as usize).map(|_| rng.next_bf16(-0.5, 0.5)).collect::<Vec<_>>());
        let kv = u16_slice_to_bytes(&(0..(total * hkv * hd) as usize).map(|_| rng.next_bf16(-0.5, 0.5)).collect::<Vec<_>>());
        let vv = u16_slice_to_bytes(&(0..(total * hkv * hd) as usize).map(|_| rng.next_bf16(-0.5, 0.5)).collect::<Vec<_>>());
        (qv, kv, vv)
    };
    let cu: Vec<i32> = (0..=batch).map(|b| (b * seq_len) as i32).collect();
    let cub = i32_slice_to_bytes(&cu);

    let stream = backend.stream_create()?;
    let q_buf = backend.malloc(qb.len())?;
    let k_buf = backend.malloc(kb.len())?;
    let v_buf = backend.malloc(vb.len())?;
    let cu_buf = backend.malloc(cub.len())?;
    let out_bytes_len = (total * hq * hd * 2) as usize;
    let out_buf = backend.malloc(out_bytes_len)?;
    backend.memcpy_h2d_sync(&q_buf, &qb, &stream)?;
    backend.memcpy_h2d_sync(&k_buf, &kb, &stream)?;
    backend.memcpy_h2d_sync(&v_buf, &vb, &stream)?;
    backend.memcpy_h2d_sync(&cu_buf, &cub, &stream)?;
    backend.fill_device_buf(&out_buf, 0xA5, &stream)?;

    let in_dtype = if is_fp8 { HG_FP8_E4M3 } else { HG_BF16 };
    let tq = HgTensor::row_major_3d(q_buf.ptr, total, hq, hd, in_dtype);
    let tk = HgTensor::row_major_3d(k_buf.ptr, total, hkv, hd, in_dtype);
    let tv = HgTensor::row_major_3d(v_buf.ptr, total, hkv, hd, in_dtype);
    let tcu = HgTensor::row_major_1d(cu_buf.ptr, batch + 1, HG_I32);
    let mut tout = HgTensor::row_major_3d(out_buf.ptr, total, hq, hd, HG_BF16);

    let ws_fn = backend.vt().dit_attn_varlen_workspace.ok_or_else(|| anyhow::anyhow!("dit_attn_varlen_workspace is NULL"))?;
    let run_fn = backend.vt().dit_attn_varlen.ok_or_else(|| anyhow::anyhow!("dit_attn_varlen is NULL"))?;
    let args = HgDitAttnVarlenArgs {
        q: &tq,
        k: &tk,
        v: &tv,
        cu_seqlens: &tcu,
        out: &mut tout,
        softmax_scale: (hd as f32).powf(-0.5),
        descale_q: if is_fp8 { 0.25 } else { 1.0 },
        descale_k: if is_fp8 { 0.25 } else { 1.0 },
        descale_v: if is_fp8 { 0.25 } else { 1.0 },
        is_causal: if is_causal { 1 } else { 0 },
    };
    let mut ws_bytes = 0usize;
    backend.check(unsafe { ws_fn(&args, &mut ws_bytes) }, "dit_attn_varlen_workspace")?;
    let ws = backend.malloc(ws_bytes)?;
    backend.check(unsafe { run_fn(&args, ws.ptr, ws.bytes, stream.ptr) }, "dit_attn_varlen")?;
    stream.sync()?;

    let mut out_bytes = vec![0u8; out_bytes_len];
    backend.memcpy_d2h_sync(&mut out_bytes, &out_buf, &stream)?;
    let hash = sha256_bytes(&out_bytes);
    Ok((bf16_bytes_to_f32(&out_bytes), hash))
}

pub fn run_ulysses_relayout_on_backend(
    backend: &LoadedBackend,
    local_rows: i64,
    n_heads: i64,
    head_dim: i64,
    world_size: i32,
    seed: u64,
) -> Result<(Vec<f32>, String)> {
    let mut rng = Rng::new(seed);
    let qkv_elems = (local_rows * n_heads * head_dim) as usize;
    let qb = u16_slice_to_bytes(&(0..qkv_elems).map(|_| rng.next_bf16(-1.0, 1.0)).collect::<Vec<_>>());
    let kb = u16_slice_to_bytes(&(0..qkv_elems).map(|_| rng.next_bf16(-1.0, 1.0)).collect::<Vec<_>>());
    let vb = u16_slice_to_bytes(&(0..qkv_elems).map(|_| rng.next_bf16(-1.0, 1.0)).collect::<Vec<_>>());
    let h_local = n_heads / (world_size as i64);

    let stream = backend.stream_create()?;
    let q_buf = backend.malloc(qb.len())?;
    let k_buf = backend.malloc(kb.len())?;
    let v_buf = backend.malloc(vb.len())?;
    let packed_buf = backend.malloc(qb.len() * 3)?;
    let merge_in_buf = backend.malloc(qb.len())?;
    let merge_out_buf = backend.malloc(qb.len())?;
    backend.memcpy_h2d_sync(&q_buf, &qb, &stream)?;
    backend.memcpy_h2d_sync(&k_buf, &kb, &stream)?;
    backend.memcpy_h2d_sync(&v_buf, &vb, &stream)?;
    backend.memcpy_h2d_sync(&merge_in_buf, &qb, &stream)?;
    backend.fill_device_buf(&packed_buf, 0xA5, &stream)?;
    backend.fill_device_buf(&merge_out_buf, 0xA5, &stream)?;

    let tq = HgTensor::row_major_3d(q_buf.ptr, local_rows, n_heads, head_dim, HG_BF16);
    let tk = HgTensor::row_major_3d(k_buf.ptr, local_rows, n_heads, head_dim, HG_BF16);
    let tv = HgTensor::row_major_3d(v_buf.ptr, local_rows, n_heads, head_dim, HG_BF16);
    let mut tpack = HgTensor::row_major_2d(
        packed_buf.ptr,
        world_size as i64,
        local_rows * h_local * 3 * head_dim,
        HG_BF16,
    );

    let pack_ws = backend.vt().ulysses_pack_qkv_workspace.ok_or_else(|| anyhow::anyhow!("ulysses_pack_qkv_workspace is NULL"))?;
    let pack_fn = backend.vt().ulysses_pack_qkv.ok_or_else(|| anyhow::anyhow!("ulysses_pack_qkv is NULL"))?;
    let merge_ws = backend.vt().ulysses_merge_heads_workspace.ok_or_else(|| anyhow::anyhow!("ulysses_merge_heads_workspace is NULL"))?;
    let merge_fn = backend.vt().ulysses_merge_heads.ok_or_else(|| anyhow::anyhow!("ulysses_merge_heads is NULL"))?;

    let pargs = HgUlyssesPackQkvArgs {
        q: &tq,
        k: &tk,
        v: &tv,
        packed_out: &mut tpack,
        world_size,
    };
    let mut ws1_b = 0usize;
    backend.check(unsafe { pack_ws(&pargs, &mut ws1_b) }, "ulysses_pack_qkv_workspace")?;
    let ws1 = backend.malloc(ws1_b)?;
    backend.check(unsafe { pack_fn(&pargs, ws1.ptr, ws1.bytes, stream.ptr) }, "ulysses_pack_qkv")?;

    let mut trecv = HgTensor::default();
    trecv.data = merge_in_buf.ptr;
    trecv.dtype = HG_BF16;
    trecv.ndim = 4;
    trecv.shape = [world_size as i64, local_rows, h_local, head_dim];
    trecv.stride = [local_rows * h_local * head_dim, h_local * head_dim, head_dim, 1];
    let mut tout = HgTensor::row_major_3d(merge_out_buf.ptr, local_rows, n_heads, head_dim, HG_BF16);
    let margs = HgUlyssesMergeHeadsArgs {
        recv_buf: &trecv,
        out: &mut tout,
        world_size,
    };
    let mut ws2_b = 0usize;
    backend.check(unsafe { merge_ws(&margs, &mut ws2_b) }, "ulysses_merge_heads_workspace")?;
    let ws2 = backend.malloc(ws2_b)?;
    backend.check(unsafe { merge_fn(&margs, ws2.ptr, ws2.bytes, stream.ptr) }, "ulysses_merge_heads")?;
    stream.sync()?;

    let mut packed_out_b = vec![0u8; qb.len() * 3];
    let mut merged_out_b = vec![0u8; qb.len()];
    backend.memcpy_d2h_sync(&mut packed_out_b, &packed_buf, &stream)?;
    backend.memcpy_d2h_sync(&mut merged_out_b, &merge_out_buf, &stream)?;
    packed_out_b.extend_from_slice(&merged_out_b);
    let hash = sha256_bytes(&packed_out_b);
    Ok((bf16_bytes_to_f32(&packed_out_b), hash))
}

pub fn run_swiglu_quant_on_backend(
    backend: &LoadedBackend,
    rows: i64,
    ffn_dim: i64,
    do_quant: bool,
    swizzle_32_4_4: bool,
    seed: u64,
) -> Result<(Vec<f32>, String)> {
    let mut rng = Rng::new(seed);
    let gub = u16_slice_to_bytes(&(0..(rows * 2 * ffn_dim) as usize).map(|_| rng.next_bf16(-1.5, 1.5)).collect::<Vec<_>>());
    let stream = backend.stream_create()?;
    let gu_buf = backend.malloc(gub.len())?;
    backend.memcpy_h2d_sync(&gu_buf, &gub, &stream)?;

    let out_bytes_len = if do_quant { (rows * ffn_dim) as usize } else { (rows * ffn_dim * 2) as usize };
    let out_buf = backend.malloc(out_bytes_len)?;
    backend.fill_device_buf(&out_buf, 0xA5, &stream)?;

    let kb = ffn_dim / 32;
    let sf_bytes_len = if do_quant {
        if swizzle_32_4_4 {
            let r_pad = ((rows + 127) / 128) * 128;
            let kb_pad = ((kb + 3) / 4) * 4;
            (r_pad * kb_pad) as usize
        } else {
            (rows * kb) as usize
        }
    } else {
        0
    };
    let sf_buf = if do_quant {
        let b = backend.malloc(sf_bytes_len)?;
        backend.zero_device_buf(&b, &stream)?;
        Some(b)
    } else {
        None
    };

    let tgu = HgTensor::row_major_2d(gu_buf.ptr, rows, 2 * ffn_dim, HG_BF16);
    let mut tout = HgTensor::row_major_2d(out_buf.ptr, rows, ffn_dim, if do_quant { HG_FP8_E4M3 } else { HG_BF16 });
    let mut tsf = sf_buf.as_ref().map(|b| HgTensor::row_major_2d(b.ptr, rows, kb, HG_UE8M0));

    let ws_fn = backend.vt().swiglu_quant_workspace.ok_or_else(|| anyhow::anyhow!("swiglu_quant_workspace is NULL"))?;
    let run_fn = backend.vt().swiglu_quant.ok_or_else(|| anyhow::anyhow!("swiglu_quant is NULL"))?;
    let args = HgSwigluQuantArgs {
        gate_up: &tgu,
        out: &mut tout,
        out_scale: tsf.as_mut().map_or(ptr::null_mut(), |t| t as *mut HgTensor),
        group_size: 32,
        swizzle_32_4_4: if swizzle_32_4_4 { 1 } else { 0 },
    };
    let mut ws_bytes = 0usize;
    backend.check(unsafe { ws_fn(&args, &mut ws_bytes) }, "swiglu_quant_workspace")?;
    let ws = backend.malloc(ws_bytes)?;
    backend.check(unsafe { run_fn(&args, ws.ptr, ws.bytes, stream.ptr) }, "swiglu_quant")?;
    stream.sync()?;

    let mut out_bytes = vec![0u8; out_bytes_len];
    backend.memcpy_d2h_sync(&mut out_bytes, &out_buf, &stream)?;
    if !do_quant {
        let hash = sha256_bytes(&out_bytes);
        return Ok((bf16_bytes_to_f32(&out_bytes), hash));
    }
    let mut sf_bytes = vec![0u8; sf_bytes_len];
    backend.memcpy_d2h_sync(&mut sf_bytes, sf_buf.as_ref().unwrap(), &stream)?;
    let mut hash_in = out_bytes.clone();
    hash_in.extend_from_slice(&sf_bytes);
    let hash = sha256_bytes(&hash_in);

    // Dequantize FP8 + UE8M0 back to f32 (accounting for SWIZZLE_32_4_4) for parity check.
    let kb_tiles = (kb + 3) / 4;
    let mut deq = Vec::with_capacity((rows * ffn_dim) as usize);
    for r in 0..rows {
        for j in 0..ffn_dim {
            let b = j / 32;
            let sf_byte = if swizzle_32_4_4 {
                let tile_r = r / 128;
                let in_r = r % 128;
                let row_group = in_r % 32;
                let quad = in_r / 32;
                let tile_c = b / 4;
                let in_c = b % 4;
                let off = (((tile_r * kb_tiles + tile_c) * 32 + row_group) * 16 + quad * 4 + in_c) as usize;
                sf_bytes[off]
            } else {
                sf_bytes[(r * kb + b) as usize]
            };
            let q = e4m3_to_f32(out_bytes[(r * ffn_dim + j) as usize]);
            deq.push(q * ue8m0_to_f32(sf_byte));
        }
    }
    Ok((deq, hash))
}

pub fn run_temporal_groupnorm_silu_on_backend(
    backend: &LoadedBackend,
    frames: i64,
    channels: i64,
    spatial: i64,
    num_groups: i32,
    is_bf16: bool,
    do_silu: bool,
    seed: u64,
) -> Result<(Vec<f32>, String)> {
    let mut rng = Rng::new(seed);
    let n = (frames * channels * spatial) as usize;
    let xb = if is_bf16 {
        u16_slice_to_bytes(&(0..n).map(|_| rng.next_bf16(-1.5, 1.5)).collect::<Vec<_>>())
    } else {
        f32_slice_to_bytes(&(0..n).map(|_| rng.next_f32(-1.5, 1.5)).collect::<Vec<_>>())
    };
    let wb = f32_slice_to_bytes(&(0..channels as usize).map(|_| rng.next_f32(0.5, 1.5)).collect::<Vec<_>>());
    let bb = f32_slice_to_bytes(&(0..channels as usize).map(|_| rng.next_f32(-0.3, 0.3)).collect::<Vec<_>>());

    let stream = backend.stream_create()?;
    let x_buf = backend.malloc(xb.len())?;
    let w_buf = backend.malloc(wb.len())?;
    let b_buf = backend.malloc(bb.len())?;
    let out_buf = backend.malloc(xb.len())?;
    backend.memcpy_h2d_sync(&x_buf, &xb, &stream)?;
    backend.memcpy_h2d_sync(&w_buf, &wb, &stream)?;
    backend.memcpy_h2d_sync(&b_buf, &bb, &stream)?;
    backend.fill_device_buf(&out_buf, 0xA5, &stream)?;

    let dt = if is_bf16 { HG_BF16 } else { HG_F32 };
    let tx = HgTensor::row_major_3d(x_buf.ptr, frames, channels, spatial, dt);
    let tw = HgTensor::row_major_1d(w_buf.ptr, channels, HG_F32);
    let tb = HgTensor::row_major_1d(b_buf.ptr, channels, HG_F32);
    let mut tout = HgTensor::row_major_3d(out_buf.ptr, frames, channels, spatial, dt);

    let ws_fn = backend.vt().temporal_groupnorm_silu_workspace.ok_or_else(|| anyhow::anyhow!("temporal_groupnorm_silu_workspace is NULL"))?;
    let run_fn = backend.vt().temporal_groupnorm_silu.ok_or_else(|| anyhow::anyhow!("temporal_groupnorm_silu is NULL"))?;
    let args = HgTemporalGroupnormSiluArgs {
        x: &tx,
        weight: &tw,
        bias: &tb,
        out: &mut tout,
        num_groups,
        eps: 1e-6,
        do_silu: if do_silu { 1 } else { 0 },
    };
    let mut ws_bytes = 0usize;
    backend.check(unsafe { ws_fn(&args, &mut ws_bytes) }, "temporal_groupnorm_silu_workspace")?;
    let ws = backend.malloc(ws_bytes)?;
    backend.check(unsafe { run_fn(&args, ws.ptr, ws.bytes, stream.ptr) }, "temporal_groupnorm_silu")?;
    stream.sync()?;

    let mut out_bytes = vec![0u8; xb.len()];
    backend.memcpy_d2h_sync(&mut out_bytes, &out_buf, &stream)?;
    let hash = sha256_bytes(&out_bytes);
    let vals = if is_bf16 {
        bf16_bytes_to_f32(&out_bytes)
    } else {
        f32_bytes_to_f32(&out_bytes)
    };
    Ok((vals, hash))
}

pub fn run_ulysses_worker(
    backend_path: &std::path::Path,
    dir: &str,
    tag: &str,
    rank: i32,
    num_ranks: i32,
) -> Result<()> {
    let dev_id = rank;
    let backend = LoadedBackend::load(backend_path, dev_id, true, None)?;
    if backend.caps.is_reference_cpu != 0 {
        return Ok(());
    }
    let ep_create = backend.vt().ep_create.ok_or_else(|| anyhow::anyhow!("ep_create is NULL"))?;
    let ep_destroy = backend.vt().ep_destroy.ok_or_else(|| anyhow::anyhow!("ep_destroy is NULL"))?;
    let a2a_fn = backend.vt().ulysses_a2a.ok_or_else(|| anyhow::anyhow!("ulysses_a2a is NULL"))?;

    let c_dir = CString::new(dir)?;
    let c_tag = CString::new(tag)?;
    let cfg = HgEpConfig {
        rendezvous_dir: c_dir.as_ptr(),
        session_tag: c_tag.as_ptr(),
        num_ranks,
        rank,
        device_id: dev_id,
        num_experts: num_ranks * 8,
        num_topk: 2,
        hidden: 5376,
        max_tokens_per_rank: 512,
        expert_alignment: 128,
        timeout_ms: 30000,
        reserved: 0,
    };
    let mut handle: HgEpHandle = ptr::null_mut();
    backend.check(unsafe { ep_create(&cfg, &mut handle) }, "ep_create(ulysses)")?;

    let stream = backend.stream_create()?;
    // 64 local rows * 7 local heads * 3 (QKV) * 128 dim = 172,032 BF16 elems per peer (~2.75 MB total/rank).
    let chunk_elems: i64 = 64 * 7 * 3 * 128;
    let total_elems = (num_ranks as usize) * (chunk_elems as usize);
    let mut send_u16 = vec![0u16; total_elems];
    for dst_r in 0..(num_ranks as usize) {
        let val = f32_to_bf16((rank as f32) * 10.0 + (dst_r as f32) + 0.5);
        for i in 0..(chunk_elems as usize) {
            send_u16[dst_r * (chunk_elems as usize) + i] = val;
        }
    }
    let send_bytes = u16_slice_to_bytes(&send_u16);
    let s_buf = backend.malloc(send_bytes.len())?;
    let r_buf = backend.malloc(send_bytes.len())?;
    backend.memcpy_h2d_sync(&s_buf, &send_bytes, &stream)?;
    backend.fill_device_buf(&r_buf, 0xA5, &stream)?;

    let ts = HgTensor::row_major_2d(s_buf.ptr, num_ranks as i64, chunk_elems, HG_BF16);
    let mut tr = HgTensor::row_major_2d(r_buf.ptr, num_ranks as i64, chunk_elems, HG_BF16);
    let args = HgUlyssesA2aArgs {
        ep_handle: handle,
        send_buf: &ts,
        recv_buf: &mut tr,
        world_size: num_ranks,
    };
    backend.check(unsafe { a2a_fn(&args, ptr::null_mut(), 0, stream.ptr) }, "ulysses_a2a")?;
    stream.sync()?;

    let mut recv_bytes = vec![0u8; send_bytes.len()];
    backend.memcpy_d2h_sync(&mut recv_bytes, &r_buf, &stream)?;
    let recv_f32 = bf16_bytes_to_f32(&recv_bytes);
    for src_r in 0..(num_ranks as usize) {
        let expected = (src_r as f32) * 10.0 + (rank as f32) + 0.5;
        let sample_first = recv_f32[src_r * (chunk_elems as usize)];
        let sample_last = recv_f32[(src_r + 1) * (chunk_elems as usize) - 1];
        if (sample_first - expected).abs() > 1e-2 || (sample_last - expected).abs() > 1e-2 {
            let _ = unsafe { ep_destroy(handle) };
            bail!(
                "ulysses8 rank {} mismatch from peer {}: expected {} got ({}, {})",
                rank, src_r, expected, sample_first, sample_last
            );
        }
    }
    backend.check(unsafe { ep_destroy(handle) }, "ep_destroy(ulysses)")?;
    Ok(())
}
