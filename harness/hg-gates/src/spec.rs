//! Parser for `spec/dsv41f/v1/shapes.toml`.

use anyhow::{Context, Result};
use serde::Deserialize;
use std::path::Path;

#[derive(Debug, Clone, Deserialize)]
pub struct SpecConfig {
    pub meta: MetaSpec,
    pub gates: GatesSpec,
    #[serde(default)]
    pub op_a1: Vec<OpA1Shape>,
    #[serde(default)]
    pub op_a2: Vec<OpA2Shape>,
    #[serde(default)]
    pub op_a3: Vec<OpA3Shape>,
    #[serde(default)]
    pub op_a4: Vec<OpA4Shape>,
    #[serde(default)]
    pub op_a5: Vec<OpA5Shape>,
    #[serde(default)]
    pub op_b1: Vec<OpB1Shape>,
    #[serde(default)]
    pub op_b2: Vec<OpB2Shape>,
    #[serde(default)]
    pub op_b3: Vec<OpB3Shape>,
    #[serde(default)]
    pub op_b4: Vec<OpB4Shape>,
    #[serde(default)]
    pub op_b5: Vec<OpB5Shape>,
    #[serde(default)]
    pub op_c1: Vec<OpC1Shape>,
    #[serde(default)]
    pub op_c2: Vec<OpC2Shape>,
    #[serde(default)]
    pub op_c3: Vec<OpC3Shape>,
    #[serde(default)]
    pub op_c4: Vec<OpC4Shape>,
    #[serde(default)]
    pub op_c5: Vec<OpC5Shape>,
    #[serde(default)]
    pub op_c6: Vec<OpC6Shape>,
    #[serde(default)]
    pub op_c7: Vec<OpC7Shape>,
    #[serde(default)]
    pub op_c8: Vec<OpC8Shape>,
    #[serde(default)]
    pub op_c9: Vec<OpC9Shape>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct MetaSpec {
    pub spec: String,
    pub model: String,
    pub hidden_size: i64,
    pub vocab_size: i64,
    pub num_layers: i64,
    pub num_routed_experts: i64,
    pub num_experts_per_rank: i64,
    pub num_topk: i64,
    pub moe_intermediate: i64,
    pub head_dim: i64,
    pub rope_dim: i64,
    pub n_heads: i64,
    pub n_kv_heads: i64,
    pub sliding_window: i64,
    pub index_n_heads: i64,
    pub index_head_dim: i64,
    pub index_topk: i64,
    pub hc_mult: i64,
    pub sinkhorn_iters: i32,
    pub rms_norm_eps: f32,
    pub hc_eps: f32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct GatesSpec {
    pub accuracy: AccuracyThresholds,
    pub system: SystemThresholds,
    pub roofline: RooflineThresholds,
}

#[derive(Debug, Clone, Deserialize)]
pub struct AccuracyThresholds {
    pub bf16_min_cos: f64,
    pub bf16_max_rel_l2: f64,
    pub fp8_min_cos: f64,
    pub fp8_max_rel_l2: f64,
    pub fp4_min_cos: f64,
    pub fp4_max_rel_l2: f64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct SystemThresholds {
    pub max_host_launch_us: f64,
    pub warmups: usize,
    pub measure_iters: usize,
    pub graph_replays: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct RooflineThresholds {
    pub phase1_min_mbu: f64,
    pub phase1_min_mfu: f64,
    pub phase2_target_mbu: f64,
    pub phase2_target_mfu: f64,
    pub max_host_gap_ratio: f64,
    pub hbm_probe_bytes: usize,
}

#[derive(Debug, Clone, Deserialize)]
pub struct OpA1Shape {
    pub name: String,
    pub phase: String,
    pub regime: String,
    pub profile: String,
    pub m: i64,
    pub n: i64,
    pub k: i64,
    pub dtypes: Vec<String>,
    #[serde(default)]
    pub is_fpeak_probe: bool,
}

fn default_moe_dtypes() -> Vec<String> {
    vec!["bf16".to_string()]
}

#[derive(Debug, Clone, Deserialize)]
pub struct OpA2Shape {
    pub name: String,
    pub phase: String,
    pub regime: String,
    pub profile: String,
    pub num_experts: i64,
    pub total_tokens: i64,
    pub hidden: i64,
    pub intermediate: i64,
    pub skew: String,
    #[serde(default = "default_moe_dtypes")]
    pub dtypes: Vec<String>,
}

#[derive(Debug, Clone, Deserialize)]
pub struct OpA3Shape {
    pub name: String,
    pub phase: String,
    pub regime: String,
    pub profile: String,
    pub is_decode: bool,
    pub batch: i64,
    pub seq_q: i64,
    pub seq_kv: i64,
    pub n_heads: i64,
    pub head_dim: i64,
    pub rope_dim: i64,
    pub topk: i64,
    pub sliding_window: i64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct OpA4Shape {
    pub name: String,
    pub phase: String,
    pub regime: String,
    pub profile: String,
    pub seq_q: i64,
    pub seq_kv: i64,
    pub n_heads: i64,
    pub head_dim: i64,
    pub topk: i64,
    pub block_size: i64,
    pub topk_blocks: i64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct OpA5Shape {
    pub name: String,
    pub phase: String,
    pub regime: String,
    pub profile: String,
    pub ranks: i64,
    pub tokens_per_rank: i64,
    pub hidden: i64,
    pub num_experts: i64,
    pub topk: i64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct OpB1Shape {
    pub name: String,
    pub phase: String,
    pub regime: String,
    pub profile: String,
    pub m: i64,
    pub d: i64,
    pub group_size: i32,
    pub do_quant: bool,
    pub has_residual: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct OpB2Shape {
    pub name: String,
    pub phase: String,
    pub regime: String,
    pub profile: String,
    pub n: i64,
    pub d: i64,
    pub rope_dim: i32,
    pub cast_back: i32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct OpB3Shape {
    pub name: String,
    pub phase: String,
    pub regime: String,
    pub profile: String,
    pub tokens: i64,
    pub num_experts: i64,
    pub hidden: i64,
    pub num_topk: i32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct OpB4Shape {
    pub name: String,
    pub phase: String,
    pub regime: String,
    pub profile: String,
    pub tokens: i64,
    pub hidden: i64,
    pub hc_mult: i64,
    pub sinkhorn_iters: i32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct OpB5Shape {
    pub name: String,
    pub phase: String,
    pub regime: String,
    pub profile: String,
    pub batch: i64,
    pub vocab: i64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct OpC1Shape {
    pub name: String,
    pub phase: String,
    pub regime: String,
    pub profile: String,
    pub tokens: i64,
    pub hc_mult: i64,
    pub hidden: i64,
    #[serde(default)]
    pub with_image_mask: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct OpC2Shape {
    pub name: String,
    pub phase: String,
    pub regime: String,
    pub profile: String,
    pub rows: i64,
    pub n_embed: i64,
    pub markov_rank: i64,
    #[serde(default)]
    pub has_markov_emb: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct OpC3Shape {
    pub name: String,
    pub phase: String,
    pub regime: String,
    pub profile: String,
    pub batch: i64,
    pub patches_per_image: i64,
    pub n_heads: i64,
    pub head_dim: i64,
}

#[derive(Debug, Clone, Deserialize)]
pub struct OpC4Shape {
    pub name: String,
    pub phase: String,
    pub regime: String,
    pub profile: String,
    pub rows: i64,
    pub hidden: i64,
    pub num_mod_rows: i64,
    pub do_rmsnorm: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct OpC5Shape {
    pub name: String,
    pub phase: String,
    pub regime: String,
    pub profile: String,
    pub tokens: i64,
    pub n_heads_q: i64,
    pub n_heads_kv: i64,
    pub head_dim: i64,
    pub rot_dim: i32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct OpC6Shape {
    pub name: String,
    pub phase: String,
    pub regime: String,
    pub profile: String,
    pub batch: i64,
    pub seq_len: i64,
    pub n_heads_q: i64,
    pub n_heads_kv: i64,
    pub head_dim: i64,
    #[serde(default)]
    pub is_causal: bool,
    #[serde(default)]
    pub is_fp8: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct OpC7Shape {
    pub name: String,
    pub phase: String,
    pub regime: String,
    pub profile: String,
    pub local_rows: i64,
    pub n_heads: i64,
    pub head_dim: i64,
    pub world_size: i32,
}

#[derive(Debug, Clone, Deserialize)]
pub struct OpC8Shape {
    pub name: String,
    pub phase: String,
    pub regime: String,
    pub profile: String,
    pub rows: i64,
    pub ffn_dim: i64,
    #[serde(default)]
    pub do_quant: bool,
    #[serde(default)]
    pub swizzle_32_4_4: bool,
}

#[derive(Debug, Clone, Deserialize)]
pub struct OpC9Shape {
    pub name: String,
    pub phase: String,
    pub regime: String,
    pub profile: String,
    pub frames: i64,
    pub channels: i64,
    pub spatial: i64,
    pub num_groups: i32,
    #[serde(default)]
    pub is_bf16: bool,
    #[serde(default = "default_true")]
    pub do_silu: bool,
}

fn default_true() -> bool {
    true
}

impl SpecConfig {
    pub fn load(path: &Path) -> Result<Self> {
        let text = std::fs::read_to_string(path)
            .with_context(|| format!("failed to read spec file: {}", path.display()))?;
        let spec: SpecConfig =
            toml::from_str(&text).with_context(|| format!("invalid TOML in {}", path.display()))?;
        Ok(spec)
    }
}
