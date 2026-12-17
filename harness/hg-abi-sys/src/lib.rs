//! Raw C99 FFI bindings and dynamic `dlopen` loader for `spec/dsv41f/v1/hg_abi.h`.

use anyhow::{bail, Context, Result};
use libc::{c_char, c_void};
use libloading::{Library, Symbol};
use std::ffi::{CStr, CString};
use std::path::{Path, PathBuf};
use std::ptr;

pub const HG_ABI_VERSION_MAJOR: u32 = 1;
pub const HG_ABI_VERSION_MINOR: u32 = 0;
pub const HG_ABI_VERSION: u32 = (HG_ABI_VERSION_MAJOR << 16) | HG_ABI_VERSION_MINOR;

pub const HG_OK: i32 = 0;
pub const HG_ERR_INVALID: i32 = 1;
pub const HG_ERR_SHAPE: i32 = 2;
pub const HG_ERR_UNSUPPORTED: i32 = 3;
pub const HG_ERR_WORKSPACE: i32 = 4;
pub const HG_ERR_BACKEND: i32 = 5;

pub const HG_F32: i32 = 0;
pub const HG_BF16: i32 = 1;
pub const HG_FP16: i32 = 2;
pub const HG_FP8_E4M3: i32 = 3;
pub const HG_FP8_E5M2: i32 = 4;
pub const HG_MXFP4: i32 = 5;
pub const HG_INT8: i32 = 6;
pub const HG_INT4: i32 = 7;
pub const HG_I32: i32 = 8;
pub const HG_I64: i32 = 9;
pub const HG_UE8M0: i32 = 10;
pub const HG_U8: i32 = 11;
pub const HG_U32: i32 = 12;
pub const HG_U64: i32 = 13;

pub const HG_LAYOUT_ROW_MAJOR: i32 = 0;
pub const HG_LAYOUT_SF_TMA_PACKED: i32 = 1;
pub const HG_LAYOUT_Q_PERMUTED: i32 = 2;
pub const HG_LAYOUT_MOE_INTERLEAVED: i32 = 3;
pub const HG_LAYOUT_VENDOR_PRIVATE: i32 = 100;

pub const HG_QUANT_NONE: u32 = 0;
pub const HG_QUANT_BF16: u32 = 1 << 0;
pub const HG_QUANT_FP8_UE8M0_32X32: u32 = 1 << 1;
pub const HG_QUANT_MXFP4_FP8: u32 = 1 << 2;
pub const HG_QUANT_W8A8_INT8: u32 = 1 << 3;
pub const HG_QUANT_W4A8: u32 = 1 << 4;

pub const HG_MEMCPY_H2D: i32 = 0;
pub const HG_MEMCPY_D2H: i32 = 1;
pub const HG_MEMCPY_D2D: i32 = 2;

pub const HG_OP_GEMM_NT: i32 = 1;
pub const HG_OP_MOE_GROUPED_GEMM: i32 = 2;
pub const HG_OP_MLA_Q_PROJ: i32 = 3;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct HgTensor {
    pub data: *mut c_void,
    pub shape: [i64; 4],
    pub stride: [i64; 4],
    pub ndim: i32,
    pub dtype: i32,
    pub scale_data: *mut c_void,
    pub scale_shape: [i64; 4],
    pub scale_stride: [i64; 4],
    pub scale_ndim: i32,
    pub scale_dtype: i32,
    pub scale_layout_tag: i32,
    pub layout_tag: i32,
}

impl Default for HgTensor {
    fn default() -> Self {
        Self {
            data: ptr::null_mut(),
            shape: [0; 4],
            stride: [0; 4],
            ndim: 0,
            dtype: HG_F32,
            scale_data: ptr::null_mut(),
            scale_shape: [0; 4],
            scale_stride: [0; 4],
            scale_ndim: 0,
            scale_dtype: HG_UE8M0,
            scale_layout_tag: HG_LAYOUT_ROW_MAJOR,
            layout_tag: HG_LAYOUT_ROW_MAJOR,
        }
    }
}

impl HgTensor {
    pub fn row_major_1d(data: *mut c_void, n: i64, dtype: i32) -> Self {
        let mut t = Self::default();
        t.data = data;
        t.ndim = 1;
        t.dtype = dtype;
        t.shape[0] = n;
        t.stride[0] = 1;
        t
    }

    pub fn row_major_2d(data: *mut c_void, d0: i64, d1: i64, dtype: i32) -> Self {
        let mut t = Self::default();
        t.data = data;
        t.ndim = 2;
        t.dtype = dtype;
        t.shape[0] = d0;
        t.shape[1] = d1;
        t.stride[0] = d1;
        t.stride[1] = 1;
        t
    }

    pub fn row_major_3d(data: *mut c_void, d0: i64, d1: i64, d2: i64, dtype: i32) -> Self {
        let mut t = Self::default();
        t.data = data;
        t.ndim = 3;
        t.dtype = dtype;
        t.shape[0] = d0;
        t.shape[1] = d1;
        t.shape[2] = d2;
        t.stride[0] = d1 * d2;
        t.stride[1] = d2;
        t.stride[2] = 1;
        t
    }
}

#[repr(C)]
#[derive(Clone, Copy)]
pub struct HgCaps {
    pub abi_version: u32,
    pub backend_name: [c_char; 64],
    pub device_name: [c_char; 128],
    pub arch_name: [c_char; 32],
    pub num_devices: i32,
    pub supported_quants: u32,
    pub preferred_quant: u32,
    pub supports_graph: i32,
    pub supports_p2p: i32,
    pub supports_deterministic: i32,
    pub is_reference_cpu: i32,
    pub reserved: i32,
    pub spec_hbm_bw_gbs: f64,
    pub spec_fp8_tflops: f64,
    pub spec_fp4_tflops: f64,
    pub spec_bf16_tflops: f64,
}

impl Default for HgCaps {
    fn default() -> Self {
        unsafe { std::mem::zeroed() }
    }
}

impl HgCaps {
    pub fn backend_name_str(&self) -> String {
        cstr_fixed(&self.backend_name)
    }
    pub fn device_name_str(&self) -> String {
        cstr_fixed(&self.device_name)
    }
    pub fn arch_name_str(&self) -> String {
        cstr_fixed(&self.arch_name)
    }
}

fn cstr_fixed(buf: &[c_char]) -> String {
    let bytes: Vec<u8> = buf
        .iter()
        .take_while(|&&b| b != 0)
        .map(|&b| b as u8)
        .collect();
    String::from_utf8_lossy(&bytes).into_owned()
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct HgBackendConfig {
    pub device_id: i32,
    pub deterministic: i32,
    pub cache_dir: *const c_char,
    pub extra_json: *const c_char,
}

#[repr(C)]
#[derive(Clone, Copy, Debug, Default)]
pub struct HgP2pProbeResult {
    pub p2p_unidir_gbs: f64,
    pub p2p_bidir_gbs: f64,
    pub small_msg_us: f64,
    pub p2p_accessible: i32,
    pub reserved: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct HgEpConfig {
    pub rendezvous_dir: *const c_char,
    pub session_tag: *const c_char,
    pub num_ranks: i32,
    pub rank: i32,
    pub device_id: i32,
    pub num_experts: i32,
    pub num_topk: i32,
    pub hidden: i32,
    pub max_tokens_per_rank: i32,
    pub expert_alignment: i32,
    pub timeout_ms: i32,
    pub reserved: i32,
}

pub type HgEpHandle = *mut c_void;

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct HgMlaArgs {
    pub q: *const HgTensor,
    pub kv: *const HgTensor,
    pub indices: *const HgTensor,
    pub topk_length: *const HgTensor,
    pub page_table: *const HgTensor,
    pub seq_lens: *const HgTensor,
    pub cu_seqlens_q: *const HgTensor,
    pub token_positions: *const HgTensor,
    pub cos_sin_cache: *const HgTensor,
    pub attn_sink: *const HgTensor,
    pub out: *mut HgTensor,
    pub softmax_lse: *mut HgTensor,
    pub sm_scale: f32,
    pub rms_norm_eps: f32,
    pub enable_q_norm: i32,
    pub sliding_window: i32,
    pub rope_dim: i32,
    pub is_causal: i32,
    pub is_decode: i32,
    pub reserved: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct HgIndexerArgs {
    pub q: *const HgTensor,
    pub k: *const HgTensor,
    pub weights: *const HgTensor,
    pub cu_seq_len_k_start: *const HgTensor,
    pub cu_seq_len_k_end: *const HgTensor,
    pub scores: *mut HgTensor,
    pub topk_indices: *mut HgTensor,
    pub top_k: i32,
    pub reserved: i32,
    pub softmax_scale: f32,
    pub head_scale: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct HgCandidateChainArgs {
    pub scores: *const HgTensor,
    pub valid_lens: *const HgTensor,
    pub blocks: *mut HgTensor,
    pub valid_blocks: *mut HgTensor,
    pub indices: *mut HgTensor,
    pub selected: *mut HgTensor,
    pub mode: i32,
    pub block_size: i32,
    pub topk_blocks: i32,
    pub top_k: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct HgRmsnormQuantArgs {
    pub x: *const HgTensor,
    pub w: *const HgTensor,
    pub residual: *const HgTensor,
    pub y: *mut HgTensor,
    pub residual_out: *mut HgTensor,
    pub y_origin: *mut HgTensor,
    pub eps: f32,
    pub out_scale: f32,
    pub group_size: i32,
    pub round_sf_ue8m0: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct HgKvNormRopeArgs {
    pub kv: *const HgTensor,
    pub weight: *const HgTensor,
    pub positions: *const HgTensor,
    pub cos_sin_cache: *const HgTensor,
    pub out: *mut HgTensor,
    pub kv_cache: *mut HgTensor,
    pub slot_mapping: *const HgTensor,
    pub norm_eps: f32,
    pub rope_dim: i32,
    pub rope_offset: i32,
    pub cast_back: i32,
    pub group_size: i32,
    pub reserved: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct HgMoeGateArgs {
    pub x: *const HgTensor,
    pub weight: *const HgTensor,
    pub bias: *const HgTensor,
    pub mask: *const HgTensor,
    pub topk_idx: *mut HgTensor,
    pub topk_weights: *mut HgTensor,
    pub expert_counts: *mut HgTensor,
    pub permute_indices: *mut HgTensor,
    pub num_topk: i32,
    pub routed_scaling_factor: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct HgMhcPreArgs {
    pub x_trunk: *const HgTensor,
    pub input_mixes: *const HgTensor,
    pub mhc_scale: *const HgTensor,
    pub mhc_base: *const HgTensor,
    pub pre_mix: *mut HgTensor,
    pub post_mix: *mut HgTensor,
    pub comb_sinkhorn: *mut HgTensor,
    pub out_mixed: *mut HgTensor,
    pub sinkhorn_eps: f32,
    pub sinkhorn_iters: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct HgMhcPostArgs {
    pub comb_sinkhorn: *const HgTensor,
    pub residual: *const HgTensor,
    pub post_mix: *const HgTensor,
    pub layer_out: *const HgTensor,
    pub out_trunk: *mut HgTensor,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct HgSamplingTop2Args {
    pub logits: *const HgTensor,
    pub top1_index: *mut HgTensor,
    pub top2_index: *mut HgTensor,
    pub top1_value: *mut HgTensor,
    pub top2_value: *mut HgTensor,
    pub nonfinite: *mut HgTensor,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct HgSamplingSampleArgs {
    pub logits: *const HgTensor,
    pub temperatures: *const HgTensor,
    pub top_k: *const HgTensor,
    pub top_p: *const HgTensor,
    pub min_p: *const HgTensor,
    pub bitmask: *const HgTensor,
    pub rng_seeds: *const HgTensor,
    pub uniform_draws: *const HgTensor,
    pub out_token_ids: *mut HgTensor,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct HgEngramGateArgs {
    pub hidden: *const HgTensor,
    pub kv: *const HgTensor,
    pub weight_fused: *const HgTensor,
    pub image_mask: *const HgTensor,
    pub out: *mut HgTensor,
    pub eps: f32,
    pub clamp_value: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct HgDraftConfidenceArgs {
    pub x0: *const HgTensor,
    pub x1: *const HgTensor,
    pub weight: *const HgTensor,
    pub out: *mut HgTensor,
    pub temperature: f32,
    pub has_markov_emb: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct HgVisionRope2dArgs {
    pub x: *mut HgTensor,
    pub cos_sin_cache: *const HgTensor,
    pub seqlen_offset: i32,
    pub interleaved: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct HgVisionAttnArgs {
    pub q: *const HgTensor,
    pub k: *const HgTensor,
    pub v: *const HgTensor,
    pub cu_seqlens: *const HgTensor,
    pub out: *mut HgTensor,
    pub softmax_scale: f32,
    pub is_causal: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct HgAdalnModulateArgs {
    pub x: *const HgTensor,
    pub weight: *const HgTensor,
    pub mod_table: *const HgTensor,
    pub indices: *const HgTensor,
    pub out: *mut HgTensor,
    pub shift_col_offset: i64,
    pub scale_col_offset: i64,
    pub eps: f32,
    pub do_rmsnorm: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct HgAdalnGateResidualArgs {
    pub residual: *const HgTensor,
    pub other: *const HgTensor,
    pub mod_table: *const HgTensor,
    pub indices: *const HgTensor,
    pub out: *mut HgTensor,
    pub gate_col_offset: i64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct HgQknormRope3dArgs {
    pub q: *const HgTensor,
    pub k: *const HgTensor,
    pub q_weight: *const HgTensor,
    pub k_weight: *const HgTensor,
    pub cos_sin_cache: *const HgTensor,
    pub positions: *const HgTensor,
    pub q_out: *mut HgTensor,
    pub k_out: *mut HgTensor,
    pub rot_dim: i32,
    pub eps: f32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct HgDitAttnVarlenArgs {
    pub q: *const HgTensor,
    pub k: *const HgTensor,
    pub v: *const HgTensor,
    pub cu_seqlens: *const HgTensor,
    pub out: *mut HgTensor,
    pub softmax_scale: f32,
    pub descale_q: f32,
    pub descale_k: f32,
    pub descale_v: f32,
    pub is_causal: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct HgUlyssesPackQkvArgs {
    pub q: *const HgTensor,
    pub k: *const HgTensor,
    pub v: *const HgTensor,
    pub packed_out: *mut HgTensor,
    pub world_size: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct HgUlyssesA2aArgs {
    pub ep_handle: HgEpHandle,
    pub send_buf: *const HgTensor,
    pub recv_buf: *mut HgTensor,
    pub world_size: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct HgUlyssesMergeHeadsArgs {
    pub recv_buf: *const HgTensor,
    pub out: *mut HgTensor,
    pub world_size: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct HgSwigluQuantArgs {
    pub gate_up: *const HgTensor,
    pub out: *mut HgTensor,
    pub out_scale: *mut HgTensor,
    pub group_size: i32,
    pub swizzle_32_4_4: i32,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct HgTemporalGroupnormSiluArgs {
    pub x: *const HgTensor,
    pub weight: *const HgTensor,
    pub bias: *const HgTensor,
    pub out: *mut HgTensor,
    pub num_groups: i32,
    pub eps: f32,
    pub do_silu: i32,
}

#[repr(C)]
pub struct HgVtable {
    pub abi_version: u32,
    pub struct_size: u32,

    pub query_caps: Option<unsafe extern "C" fn(*mut HgCaps) -> i32>,
    pub backend_init: Option<unsafe extern "C" fn(*const HgBackendConfig) -> i32>,
    pub backend_shutdown: Option<unsafe extern "C" fn() -> i32>,
    pub last_error: Option<unsafe extern "C" fn() -> *const c_char>,

    pub rt_malloc: Option<unsafe extern "C" fn(i32, usize, *mut *mut c_void) -> i32>,
    pub rt_free: Option<unsafe extern "C" fn(i32, *mut c_void) -> i32>,
    pub rt_malloc_host_pinned: Option<unsafe extern "C" fn(usize, *mut *mut c_void) -> i32>,
    pub rt_free_host_pinned: Option<unsafe extern "C" fn(*mut c_void) -> i32>,
    pub rt_mem_info: Option<unsafe extern "C" fn(i32, *mut usize, *mut usize) -> i32>,

    pub rt_stream_create: Option<unsafe extern "C" fn(i32, *mut *mut c_void) -> i32>,
    pub rt_stream_destroy: Option<unsafe extern "C" fn(*mut c_void) -> i32>,
    pub rt_stream_sync: Option<unsafe extern "C" fn(*mut c_void) -> i32>,
    pub rt_event_create: Option<unsafe extern "C" fn(i32, *mut *mut c_void) -> i32>,
    pub rt_event_destroy: Option<unsafe extern "C" fn(*mut c_void) -> i32>,
    pub rt_event_record: Option<unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32>,
    pub rt_event_elapsed_ms: Option<unsafe extern "C" fn(*mut c_void, *mut c_void, *mut f32) -> i32>,
    pub rt_stream_wait_event: Option<unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32>,
    pub rt_memcpy_async: Option<unsafe extern "C" fn(*mut c_void, *const c_void, usize, i32, *mut c_void) -> i32>,

    pub rt_graph_capture_begin: Option<unsafe extern "C" fn(*mut c_void) -> i32>,
    pub rt_graph_capture_end: Option<unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> i32>,
    pub rt_graph_instantiate: Option<unsafe extern "C" fn(*mut c_void, *mut *mut c_void) -> i32>,
    pub rt_graph_launch: Option<unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32>,
    pub rt_graph_destroy: Option<unsafe extern "C" fn(*mut c_void, *mut c_void) -> i32>,
    pub rt_graph_node_count: Option<unsafe extern "C" fn(*mut c_void, *mut usize) -> i32>,

    pub rt_probe_hbm_read_bw: Option<unsafe extern "C" fn(i32, usize, i32, *mut f64) -> i32>,
    pub rt_probe_p2p_bw: Option<unsafe extern "C" fn(i32, i32, usize, i32, *mut HgP2pProbeResult) -> i32>,

    pub weight_repack_query: Option<
        unsafe extern "C" fn(
            *const HgTensor,
            i32,
            *mut usize,
            *mut usize,
            *mut i32,
            *mut i32,
            *mut HgTensor,
        ) -> i32,
    >,
    pub weight_repack: Option<unsafe extern "C" fn(*const HgTensor, *mut HgTensor, i32, *mut c_void) -> i32>,

    pub gemm_nt_workspace: Option<unsafe extern "C" fn(*const HgTensor, *const HgTensor, *const HgTensor, *mut usize) -> i32>,
    pub gemm_nt: Option<unsafe extern "C" fn(*const HgTensor, *const HgTensor, *mut HgTensor, *mut c_void, usize, *mut c_void) -> i32>,

    pub moe_grouped_gemm_workspace: Option<
        unsafe extern "C" fn(*const HgTensor, *const HgTensor, *const HgTensor, *const HgTensor, *const HgTensor, *mut usize) -> i32,
    >,
    pub moe_grouped_gemm: Option<
        unsafe extern "C" fn(*const HgTensor, *const HgTensor, *const HgTensor, *const HgTensor, *mut HgTensor, f32, *mut c_void, usize, *mut c_void) -> i32,
    >,

    pub mla_prefill_workspace: Option<unsafe extern "C" fn(*const HgMlaArgs, *mut usize) -> i32>,
    pub mla_prefill: Option<unsafe extern "C" fn(*const HgMlaArgs, *mut c_void, usize, *mut c_void) -> i32>,
    pub mla_decode_workspace: Option<unsafe extern "C" fn(*const HgMlaArgs, *mut usize) -> i32>,
    pub mla_decode: Option<unsafe extern "C" fn(*const HgMlaArgs, *mut c_void, usize, *mut c_void) -> i32>,

    pub indexer_topk_workspace: Option<unsafe extern "C" fn(*const HgIndexerArgs, *mut usize) -> i32>,
    pub indexer_topk: Option<unsafe extern "C" fn(*const HgIndexerArgs, *mut c_void, usize, *mut c_void) -> i32>,
    pub candidate_chain_workspace: Option<unsafe extern "C" fn(*const HgCandidateChainArgs, *mut usize) -> i32>,
    pub candidate_chain: Option<unsafe extern "C" fn(*const HgCandidateChainArgs, *mut c_void, usize, *mut c_void) -> i32>,

    pub ep_create: Option<unsafe extern "C" fn(*const HgEpConfig, *mut HgEpHandle) -> i32>,
    pub ep_destroy: Option<unsafe extern "C" fn(HgEpHandle) -> i32>,
    pub ep_selftest: Option<unsafe extern "C" fn(HgEpHandle, i32) -> i32>,
    pub ep_dispatch_workspace: Option<unsafe extern "C" fn(HgEpHandle, *const HgTensor, *const HgTensor, *mut usize) -> i32>,
    pub ep_dispatch: Option<
        unsafe extern "C" fn(
            HgEpHandle,
            *const HgTensor,
            *const HgTensor,
            *mut HgTensor,
            *mut HgTensor,
            *mut HgTensor,
            *mut HgTensor,
            *mut c_void,
            usize,
            *mut c_void,
        ) -> i32,
    >,
    pub ep_combine_workspace: Option<unsafe extern "C" fn(HgEpHandle, *const HgTensor, *const HgTensor, *mut usize) -> i32>,
    pub ep_combine: Option<
        unsafe extern "C" fn(
            HgEpHandle,
            *const HgTensor,
            *const HgTensor,
            *const HgTensor,
            *const HgTensor,
            *mut HgTensor,
            *mut c_void,
            usize,
            *mut c_void,
        ) -> i32,
    >,

    pub rmsnorm_quant_workspace: Option<unsafe extern "C" fn(*const HgRmsnormQuantArgs, *mut usize) -> i32>,
    pub rmsnorm_quant: Option<unsafe extern "C" fn(*const HgRmsnormQuantArgs, *mut c_void, usize, *mut c_void) -> i32>,

    pub kv_norm_rope_write_workspace: Option<unsafe extern "C" fn(*const HgKvNormRopeArgs, *mut usize) -> i32>,
    pub kv_norm_rope_write: Option<unsafe extern "C" fn(*const HgKvNormRopeArgs, *mut c_void, usize, *mut c_void) -> i32>,

    pub moe_router_gate_workspace: Option<unsafe extern "C" fn(*const HgMoeGateArgs, *mut usize) -> i32>,
    pub moe_router_gate: Option<unsafe extern "C" fn(*const HgMoeGateArgs, *mut c_void, usize, *mut c_void) -> i32>,

    pub mhc_pre_mix_workspace: Option<unsafe extern "C" fn(*const HgMhcPreArgs, *mut usize) -> i32>,
    pub mhc_pre_mix: Option<unsafe extern "C" fn(*const HgMhcPreArgs, *mut c_void, usize, *mut c_void) -> i32>,
    pub mhc_post_mix_workspace: Option<unsafe extern "C" fn(*const HgMhcPostArgs, *mut usize) -> i32>,
    pub mhc_post_mix: Option<unsafe extern "C" fn(*const HgMhcPostArgs, *mut c_void, usize, *mut c_void) -> i32>,

    pub sampling_top2_workspace: Option<unsafe extern "C" fn(*const HgSamplingTop2Args, *mut usize) -> i32>,
    pub sampling_top2: Option<unsafe extern "C" fn(*const HgSamplingTop2Args, *mut c_void, usize, *mut c_void) -> i32>,
    pub sampling_sample_workspace: Option<unsafe extern "C" fn(*const HgSamplingSampleArgs, *mut usize) -> i32>,
    pub sampling_sample: Option<unsafe extern "C" fn(*const HgSamplingSampleArgs, *mut c_void, usize, *mut c_void) -> i32>,

    /* Phase 2 Optional Extension Slots (OP-C1..C3) */
    pub engram_gate_workspace: Option<unsafe extern "C" fn(*const HgEngramGateArgs, *mut usize) -> i32>,
    pub engram_gate: Option<unsafe extern "C" fn(*const HgEngramGateArgs, *mut c_void, usize, *mut c_void) -> i32>,
    pub draft_confidence_workspace: Option<unsafe extern "C" fn(*const HgDraftConfidenceArgs, *mut usize) -> i32>,
    pub draft_confidence: Option<unsafe extern "C" fn(*const HgDraftConfidenceArgs, *mut c_void, usize, *mut c_void) -> i32>,
    pub vision_rope_2d_workspace: Option<unsafe extern "C" fn(*const HgVisionRope2dArgs, *mut usize) -> i32>,
    pub vision_rope_2d: Option<unsafe extern "C" fn(*const HgVisionRope2dArgs, *mut c_void, usize, *mut c_void) -> i32>,
    pub vision_attn_varlen_workspace: Option<unsafe extern "C" fn(*const HgVisionAttnArgs, *mut usize) -> i32>,
    pub vision_attn_varlen: Option<unsafe extern "C" fn(*const HgVisionAttnArgs, *mut c_void, usize, *mut c_void) -> i32>,

    /* Phase 2 Video Model Extension Slots (OP-C4..C9) */
    pub adaln_modulate_workspace: Option<unsafe extern "C" fn(*const HgAdalnModulateArgs, *mut usize) -> i32>,
    pub adaln_modulate: Option<unsafe extern "C" fn(*const HgAdalnModulateArgs, *mut c_void, usize, *mut c_void) -> i32>,
    pub adaln_gate_residual_workspace: Option<unsafe extern "C" fn(*const HgAdalnGateResidualArgs, *mut usize) -> i32>,
    pub adaln_gate_residual: Option<unsafe extern "C" fn(*const HgAdalnGateResidualArgs, *mut c_void, usize, *mut c_void) -> i32>,
    pub qknorm_rope_3d_workspace: Option<unsafe extern "C" fn(*const HgQknormRope3dArgs, *mut usize) -> i32>,
    pub qknorm_rope_3d: Option<unsafe extern "C" fn(*const HgQknormRope3dArgs, *mut c_void, usize, *mut c_void) -> i32>,
    pub dit_attn_varlen_workspace: Option<unsafe extern "C" fn(*const HgDitAttnVarlenArgs, *mut usize) -> i32>,
    pub dit_attn_varlen: Option<unsafe extern "C" fn(*const HgDitAttnVarlenArgs, *mut c_void, usize, *mut c_void) -> i32>,
    pub ulysses_pack_qkv_workspace: Option<unsafe extern "C" fn(*const HgUlyssesPackQkvArgs, *mut usize) -> i32>,
    pub ulysses_pack_qkv: Option<unsafe extern "C" fn(*const HgUlyssesPackQkvArgs, *mut c_void, usize, *mut c_void) -> i32>,
    pub ulysses_a2a_workspace: Option<unsafe extern "C" fn(*const HgUlyssesA2aArgs, *mut usize) -> i32>,
    pub ulysses_a2a: Option<unsafe extern "C" fn(*const HgUlyssesA2aArgs, *mut c_void, usize, *mut c_void) -> i32>,
    pub ulysses_merge_heads_workspace: Option<unsafe extern "C" fn(*const HgUlyssesMergeHeadsArgs, *mut usize) -> i32>,
    pub ulysses_merge_heads: Option<unsafe extern "C" fn(*const HgUlyssesMergeHeadsArgs, *mut c_void, usize, *mut c_void) -> i32>,
    pub swiglu_quant_workspace: Option<unsafe extern "C" fn(*const HgSwigluQuantArgs, *mut usize) -> i32>,
    pub swiglu_quant: Option<unsafe extern "C" fn(*const HgSwigluQuantArgs, *mut c_void, usize, *mut c_void) -> i32>,
    pub temporal_groupnorm_silu_workspace: Option<unsafe extern "C" fn(*const HgTemporalGroupnormSiluArgs, *mut usize) -> i32>,
    pub temporal_groupnorm_silu: Option<unsafe extern "C" fn(*const HgTemporalGroupnormSiluArgs, *mut c_void, usize, *mut c_void) -> i32>,
}

pub fn status_name(code: i32) -> &'static str {
    match code {
        HG_OK => "HG_OK",
        HG_ERR_INVALID => "HG_ERR_INVALID",
        HG_ERR_SHAPE => "HG_ERR_SHAPE",
        HG_ERR_UNSUPPORTED => "HG_ERR_UNSUPPORTED",
        HG_ERR_WORKSPACE => "HG_ERR_WORKSPACE",
        HG_ERR_BACKEND => "HG_ERR_BACKEND",
        _ => "HG_ERR_UNKNOWN",
    }
}

pub struct LoadedBackend {
    _lib: Library,
    pub path: PathBuf,
    vtable: Box<HgVtable>,
    pub caps: HgCaps,
    pub device_id: i32,
}

impl LoadedBackend {
    pub fn load(path: &Path, device_id: i32, deterministic: bool, cache_dir: Option<&str>) -> Result<Self> {
        let abs_path = std::fs::canonicalize(path)
            .with_context(|| format!("backend shared library not found: {}", path.display()))?;
        let lib = unsafe { Library::new(&abs_path) }
            .with_context(|| format!("dlopen failed for {}", abs_path.display()))?;
        let get_vtable: Symbol<unsafe extern "C" fn(u32) -> *const HgVtable> = unsafe {
            lib.get(b"hg_get_vtable\0")
                .context("missing symbol hg_get_vtable")?
        };
        let raw_vtable = unsafe { get_vtable(HG_ABI_VERSION) };
        if raw_vtable.is_null() {
            bail!("hg_get_vtable(0x{:08x}) returned NULL", HG_ABI_VERSION);
        }
        let raw_header = unsafe { std::slice::from_raw_parts(raw_vtable as *const u32, 2) };
        let abi_ver = raw_header[0];
        let raw_size = raw_header[1];
        if abi_ver != HG_ABI_VERSION {
            bail!(
                "ABI version mismatch: got 0x{:08x}, expected 0x{:08x}",
                abi_ver,
                HG_ABI_VERSION
            );
        }
        let expected_size = std::mem::size_of::<HgVtable>() as u32;
        let phase1_min_size = std::mem::offset_of!(HgVtable, engram_gate_workspace) as u32;
        if raw_size < phase1_min_size || raw_size > expected_size {
            bail!(
                "HgVtable struct_size mismatch: got {}, expected [{}, {}]",
                raw_size,
                phase1_min_size,
                expected_size
            );
        }
        let mut owned_vt = Box::new(unsafe { std::mem::zeroed::<HgVtable>() });
        unsafe {
            ptr::copy_nonoverlapping(
                raw_vtable as *const u8,
                (&mut *owned_vt as *mut HgVtable) as *mut u8,
                raw_size as usize,
            );
        }
        let vt = &*owned_vt;

        let query_caps = vt.query_caps.context("vtable->query_caps is NULL")?;
        let mut caps = HgCaps::default();
        let rc = unsafe { query_caps(&mut caps) };
        if rc != HG_OK {
            bail!("query_caps failed: {}", status_name(rc));
        }

        let effective_dev = if caps.num_devices > 0 {
            if device_id < 0 { 0 } else { device_id % caps.num_devices }
        } else {
            0
        };

        let init_fn = vt.backend_init.context("vtable->backend_init is NULL")?;
        let c_cache = cache_dir.map(|s| CString::new(s)).transpose()?;
        let cfg = HgBackendConfig {
            device_id: effective_dev,
            deterministic: if deterministic { 1 } else { 0 },
            cache_dir: c_cache.as_ref().map_or(ptr::null(), |s| s.as_ptr()),
            extra_json: ptr::null(),
        };
        let rc = unsafe { init_fn(&cfg) };
        if rc != HG_OK {
            let err = last_error_from_vtable(vt);
            bail!("backend_init failed ({}): {}", status_name(rc), err);
        }

        Ok(Self {
            _lib: lib,
            path: abs_path,
            vtable: owned_vt,
            caps,
            device_id: effective_dev,
        })
    }

    pub fn vt(&self) -> &HgVtable {
        &self.vtable
    }

    pub fn last_error(&self) -> String {
        last_error_from_vtable(self.vt())
    }

    pub fn check(&self, rc: i32, op: &str) -> Result<()> {
        if rc == HG_OK {
            Ok(())
        } else {
            bail!("{} failed with {} ({}): {}", op, status_name(rc), rc, self.last_error())
        }
    }

    pub fn malloc(&self, bytes: usize) -> Result<DeviceBuffer<'_>> {
        let f = self.vt().rt_malloc.context("rt_malloc is NULL")?;
        let mut ptr: *mut c_void = ptr::null_mut();
        let alloc_bytes = bytes.max(16);
        let rc = unsafe { f(self.device_id, alloc_bytes, &mut ptr) };
        self.check(rc, "rt_malloc")?;
        Ok(DeviceBuffer {
            backend: self,
            ptr,
            bytes,
        })
    }

    pub fn mem_info(&self) -> Result<(usize, usize)> {
        let f = self.vt().rt_mem_info.context("rt_mem_info is NULL")?;
        let mut free_b = 0usize;
        let mut total_b = 0usize;
        let rc = unsafe { f(self.device_id, &mut free_b, &mut total_b) };
        self.check(rc, "rt_mem_info")?;
        Ok((free_b, total_b))
    }

    pub fn stream_create(&self) -> Result<Stream<'_>> {
        let f = self.vt().rt_stream_create.context("rt_stream_create is NULL")?;
        let mut s: *mut c_void = ptr::null_mut();
        let rc = unsafe { f(self.device_id, &mut s) };
        self.check(rc, "rt_stream_create")?;
        Ok(Stream { backend: self, ptr: s })
    }

    pub fn event_create(&self) -> Result<Event<'_>> {
        let f = self.vt().rt_event_create.context("rt_event_create is NULL")?;
        let mut e: *mut c_void = ptr::null_mut();
        let rc = unsafe { f(self.device_id, &mut e) };
        self.check(rc, "rt_event_create")?;
        Ok(Event { backend: self, ptr: e })
    }

    pub fn memcpy_h2d_sync<T: Copy>(&self, dst: &DeviceBuffer<'_>, src: &[T], stream: &Stream<'_>) -> Result<()> {
        let bytes = std::mem::size_of_val(src);
        if bytes > dst.bytes {
            bail!("memcpy_h2d overflow: src {} > dst {}", bytes, dst.bytes);
        }
        if bytes == 0 {
            return Ok(());
        }
        let f = self.vt().rt_memcpy_async.context("rt_memcpy_async is NULL")?;
        let rc = unsafe { f(dst.ptr, src.as_ptr() as *const c_void, bytes, HG_MEMCPY_H2D, stream.ptr) };
        self.check(rc, "rt_memcpy_async(H2D)")?;
        stream.sync()
    }

    pub fn memcpy_d2h_sync<T: Copy>(&self, dst: &mut [T], src: &DeviceBuffer<'_>, stream: &Stream<'_>) -> Result<()> {
        let bytes = std::mem::size_of_val(dst);
        if bytes > src.bytes {
            bail!("memcpy_d2h overflow: dst {} > src {}", bytes, src.bytes);
        }
        if bytes == 0 {
            return Ok(());
        }
        let f = self.vt().rt_memcpy_async.context("rt_memcpy_async is NULL")?;
        let rc = unsafe { f(dst.as_mut_ptr() as *mut c_void, src.ptr, bytes, HG_MEMCPY_D2H, stream.ptr) };
        self.check(rc, "rt_memcpy_async(D2H)")?;
        stream.sync()
    }

    pub fn memcpy_d2d_async(
        &self,
        dst: &DeviceBuffer<'_>,
        src: &DeviceBuffer<'_>,
        bytes: usize,
        stream: &Stream<'_>,
    ) -> Result<()> {
        if bytes > dst.bytes || bytes > src.bytes {
            bail!(
                "memcpy_d2d overflow: bytes {} > dst {} or src {}",
                bytes,
                dst.bytes,
                src.bytes
            );
        }
        if bytes == 0 {
            return Ok(());
        }
        let f = self.vt().rt_memcpy_async.context("rt_memcpy_async is NULL")?;
        let rc = unsafe { f(dst.ptr, src.ptr as *const c_void, bytes, HG_MEMCPY_D2D, stream.ptr) };
        self.check(rc, "rt_memcpy_async(D2D)")
    }

    pub fn fill_device_buf(&self, dst: &DeviceBuffer<'_>, byte: u8, stream: &Stream<'_>) -> Result<()> {
        let pattern = vec![byte; dst.bytes];
        self.memcpy_h2d_sync(dst, &pattern, stream)
    }

    pub fn zero_device_buf(&self, dst: &DeviceBuffer<'_>, stream: &Stream<'_>) -> Result<()> {
        self.fill_device_buf(dst, 0u8, stream)
    }
}

impl Drop for LoadedBackend {
    fn drop(&mut self) {
        if let Some(shutdown) = self.vt().backend_shutdown {
            unsafe {
                let _ = shutdown();
            }
        }
    }
}

fn last_error_from_vtable(vt: &HgVtable) -> String {
    match vt.last_error {
        Some(f) => unsafe {
            let p = f();
            if p.is_null() {
                String::new()
            } else {
                CStr::from_ptr(p).to_string_lossy().into_owned()
            }
        },
        None => String::new(),
    }
}

pub struct DeviceBuffer<'a> {
    pub backend: &'a LoadedBackend,
    pub ptr: *mut c_void,
    pub bytes: usize,
}

impl<'a> Drop for DeviceBuffer<'a> {
    fn drop(&mut self) {
        if !self.ptr.is_null() {
            if let Some(f) = self.backend.vt().rt_free {
                unsafe {
                    let _ = f(self.backend.device_id, self.ptr);
                }
            }
        }
    }
}

pub struct Stream<'a> {
    pub backend: &'a LoadedBackend,
    pub ptr: *mut c_void,
}

impl<'a> Stream<'a> {
    pub fn sync(&self) -> Result<()> {
        let f = self.backend.vt().rt_stream_sync.context("rt_stream_sync is NULL")?;
        let rc = unsafe { f(self.ptr) };
        self.backend.check(rc, "rt_stream_sync")
    }
}

impl<'a> Drop for Stream<'a> {
    fn drop(&mut self) {
        if let Some(f) = self.backend.vt().rt_stream_destroy {
            unsafe {
                let _ = f(self.ptr);
            }
        }
    }
}

pub struct Event<'a> {
    pub backend: &'a LoadedBackend,
    pub ptr: *mut c_void,
}

impl<'a> Event<'a> {
    pub fn record(&self, stream: &Stream<'_>) -> Result<()> {
        let f = self.backend.vt().rt_event_record.context("rt_event_record is NULL")?;
        let rc = unsafe { f(self.ptr, stream.ptr) };
        self.backend.check(rc, "rt_event_record")
    }

    pub fn elapsed_ms(&self, end: &Event<'_>) -> Result<f32> {
        let f = self.backend.vt().rt_event_elapsed_ms.context("rt_event_elapsed_ms is NULL")?;
        let mut ms = 0.0f32;
        let rc = unsafe { f(self.ptr, end.ptr, &mut ms) };
        self.backend.check(rc, "rt_event_elapsed_ms")?;
        Ok(ms)
    }
}

impl<'a> Drop for Event<'a> {
    fn drop(&mut self) {
        if let Some(f) = self.backend.vt().rt_event_destroy {
            unsafe {
                let _ = f(self.ptr);
            }
        }
    }
}

pub struct GraphExec<'a> {
    pub backend: &'a LoadedBackend,
    pub graph: *mut c_void,
    pub exec: *mut c_void,
}

impl<'a> GraphExec<'a> {
    pub fn capture_one<F>(stream: &Stream<'a>, mut f: F) -> Result<Self>
    where
        F: FnMut() -> Result<()>,
    {
        let vt = stream.backend.vt();
        let begin = vt.rt_graph_capture_begin.context("rt_graph_capture_begin is NULL")?;
        let end = vt.rt_graph_capture_end.context("rt_graph_capture_end is NULL")?;
        let inst = vt.rt_graph_instantiate.context("rt_graph_instantiate is NULL")?;

        stream.backend.check(unsafe { begin(stream.ptr) }, "rt_graph_capture_begin")?;
        if let Err(err) = f() {
            let mut g_tmp: *mut c_void = ptr::null_mut();
            unsafe {
                let _ = end(stream.ptr, &mut g_tmp);
                if let Some(destroy) = vt.rt_graph_destroy {
                    if !g_tmp.is_null() {
                        let _ = destroy(g_tmp, ptr::null_mut());
                    }
                }
            }
            return Err(err);
        }
        let mut graph: *mut c_void = ptr::null_mut();
        stream.backend.check(unsafe { end(stream.ptr, &mut graph) }, "rt_graph_capture_end")?;
        if let Some(node_cnt_fn) = vt.rt_graph_node_count {
            let mut nodes = 0usize;
            stream.backend.check(unsafe { node_cnt_fn(graph, &mut nodes) }, "rt_graph_node_count")?;
            if nodes == 0 {
                if let Some(destroy) = vt.rt_graph_destroy {
                    unsafe {
                        let _ = destroy(graph, ptr::null_mut());
                    }
                }
                bail!("captured graph has 0 nodes");
            }
        }
        let mut exec: *mut c_void = ptr::null_mut();
        stream.backend.check(unsafe { inst(graph, &mut exec) }, "rt_graph_instantiate")?;
        Ok(Self {
            backend: stream.backend,
            graph,
            exec,
        })
    }

    pub fn launch(&self, stream: &Stream<'_>) -> Result<()> {
        let f = self.backend.vt().rt_graph_launch.context("rt_graph_launch is NULL")?;
        let rc = unsafe { f(self.exec, stream.ptr) };
        self.backend.check(rc, "rt_graph_launch")
    }
}

impl<'a> Drop for GraphExec<'a> {
    fn drop(&mut self) {
        if let Some(f) = self.backend.vt().rt_graph_destroy {
            unsafe {
                let _ = f(self.graph, self.exec);
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::mem::size_of;

    #[test]
    fn tensor_size_is_168() {
        assert_eq!(size_of::<HgTensor>(), 168);
    }
}
