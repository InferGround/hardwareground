//! Independent pure-Rust mathematical oracle used to cross-check `cpu-ref` itself.

use crate::math::{bf16_to_f32, e4m3_to_f32, f32_to_bf16, f32_to_fp8_e4m3, ue8m0_to_f32};

pub fn gemm_nt_bf16(a: &[u16], b: &[u16], m: usize, n: usize, k: usize) -> Vec<u16> {
    let mut d = vec![0u16; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f64;
            for kk in 0..k {
                acc += (bf16_to_f32(a[i * k + kk]) as f64) * (bf16_to_f32(b[j * k + kk]) as f64);
            }
            d[i * n + j] = f32_to_bf16(acc as f32);
        }
    }
    d
}

pub fn gemm_nt_fp8(
    a: &[u8],
    sfa: &[u8],
    b: &[u8],
    sfb: &[u8],
    m: usize,
    n: usize,
    k: usize,
) -> Vec<u16> {
    let kb = k / 32;
    let mut d = vec![0u16; m * n];
    for i in 0..m {
        for j in 0..n {
            let mut acc = 0.0f64;
            for blk in 0..kb {
                let sa = ue8m0_to_f32(sfa[i * kb + blk]) as f64;
                let sb = ue8m0_to_f32(sfb[(j / 32) * kb + blk]) as f64;
                let mut inner = 0.0f64;
                let off_a = i * k + blk * 32;
                let off_b = j * k + blk * 32;
                for kk in 0..32 {
                    inner += (e4m3_to_f32(a[off_a + kk]) as f64) * (e4m3_to_f32(b[off_b + kk]) as f64);
                }
                acc += inner * sa * sb;
            }
            d[i * n + j] = f32_to_bf16(acc as f32);
        }
    }
    d
}

pub fn rmsnorm_quant_bf16(
    x: &[u16],
    w: &[u16],
    residual: Option<&[u16]>,
    m: usize,
    d: usize,
    eps: f32,
    group_size: usize,
    do_quant: bool,
) -> (Vec<u8>, Vec<u8>, Vec<u16>) {
    let mut y_bf16 = Vec::new();
    let mut y_fp8 = Vec::new();
    let mut sf = Vec::new();
    let mut y_origin = vec![0u16; m * d];
    if do_quant {
        y_fp8.resize(m * d, 0);
        sf.resize(m * (d / group_size), 0);
    } else {
        y_bf16.resize(m * d * 2, 0);
    }

    for row in 0..m {
        let mut x_buf = vec![0.0f32; d];
        let mut sq = 0.0f32;
        for j in 0..d {
            let mut v = bf16_to_f32(x[row * d + j]);
            if let Some(res) = residual {
                v = bf16_to_f32(f32_to_bf16(v + bf16_to_f32(res[row * d + j])));
            }
            x_buf[j] = v;
            sq += v * v;
        }
        let rstd = 1.0f32 / (sq / (d as f32) + eps).sqrt();
        let mut y_row = vec![0.0f32; d];
        for j in 0..d {
            let val = x_buf[j] * rstd * bf16_to_f32(w[j]);
            y_row[j] = val;
            let b = f32_to_bf16(val);
            y_origin[row * d + j] = b;
            if !do_quant {
                y_bf16[(row * d + j) * 2..(row * d + j) * 2 + 2].copy_from_slice(&b.to_le_bytes());
            }
        }
        if do_quant {
            let gs = d / group_size;
            for g in 0..gs {
                let mut amax = 0.0f32;
                for c in 0..group_size {
                    let q = bf16_to_f32(y_origin[row * d + g * group_size + c]).abs();
                    if q > amax {
                        amax = q;
                    }
                }
                if !(amax > 1e-4f32) {
                    amax = 1e-4f32;
                }
                let raw_scale = amax / 448.0f32;
                let bits = raw_scale.to_bits();
                let exp = (((bits.wrapping_sub(1)) >> 23).wrapping_add(1)) as i32 - 127;
                let quant_scale = f32::from_bits(((-exp + 127) as u32) << 23);
                sf[row * gs + g] = (-(-exp) + 127) as u8;
                for c in 0..group_size {
                    let q = bf16_to_f32(y_origin[row * d + g * group_size + c]);
                    y_fp8[row * d + g * group_size + c] = f32_to_fp8_e4m3(q * quant_scale);
                }
            }
        }
    }

    if do_quant {
        (y_fp8, sf, y_origin)
    } else {
        (y_bf16, sf, y_origin)
    }
}

pub fn moe_gate_ref(
    x: &[u16],
    w: &[u16],
    bias: Option<&[f32]>,
    tokens: usize,
    hidden: usize,
    experts: usize,
    topk: usize,
    scale: f32,
) -> (Vec<i32>, Vec<f32>) {
    let mut out_idx = vec![0i32; tokens * topk];
    let mut out_w = vec![0.0f32; tokens * topk];
    for t in 0..tokens {
        let mut scores = vec![0.0f64; experts];
        let mut order: Vec<usize> = (0..experts).collect();
        for e in 0..experts {
            let mut dot = 0.0f64;
            for h in 0..hidden {
                dot += (bf16_to_f32(x[t * hidden + h]) as f64)
                    * (bf16_to_f32(w[e * hidden + h]) as f64);
            }
            let sp = if dot > 20.0 { dot } else { (1.0 + dot.exp()).ln() };
            scores[e] = sp.sqrt();
        }
        order.sort_by(|&a, &b| {
            let ra = scores[a] + bias.map_or(0.0, |v| v[a] as f64);
            let rb = scores[b] + bias.map_or(0.0, |v| v[b] as f64);
            rb.partial_cmp(&ra)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.cmp(&b))
        });
        let denom: f64 = order.iter().take(topk).map(|&e| scores[e]).sum();
        for j in 0..topk {
            let e = order[j];
            out_idx[t * topk + j] = e as i32;
            out_w[t * topk + j] = (scores[e] / denom * (scale as f64)) as f32;
        }
    }
    (out_idx, out_w)
}

pub fn top2_row_ref(logits_bf16: &[u16], batch: usize, vocab: usize) -> (Vec<i32>, Vec<i32>, Vec<f32>, Vec<f32>, Vec<i32>) {
    let mut t1_i = vec![0i32; batch];
    let mut t2_i = vec![-1i32; batch];
    let mut t1_v = vec![f32::NEG_INFINITY; batch];
    let mut t2_v = vec![f32::NEG_INFINITY; batch];
    let mut nf = vec![0i32; batch];

    for b in 0..batch {
        let row = &logits_bf16[b * vocab..(b + 1) * vocab];
        let mut best1_i = 0i32;
        let mut best1_v = f32::NEG_INFINITY;
        let mut nonfin = 0i32;
        for (i, &bits) in row.iter().enumerate() {
            let v = bf16_to_f32(bits);
            if !v.is_finite() {
                nonfin += 1;
            }
            if v > best1_v {
                best1_v = v;
                best1_i = i as i32;
            }
        }
        let mut best2_i = -1i32;
        let mut best2_v = f32::NEG_INFINITY;
        for (i, &bits) in row.iter().enumerate() {
            if i as i32 == best1_i {
                continue;
            }
            let v = bf16_to_f32(bits);
            if v > best2_v {
                best2_v = v;
                best2_i = i as i32;
            }
        }
        t1_i[b] = best1_i;
        t2_i[b] = best2_i;
        t1_v[b] = best1_v;
        t2_v[b] = best2_v;
        nf[b] = nonfin;
    }
    (t1_i, t2_i, t1_v, t2_v, nf)
}
