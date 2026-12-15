//! Deterministic PRNG, exact scalar format conversions, numerical metrics, and SHA-256 hashing.

use sha2::{Digest, Sha256};

#[derive(Clone, Debug)]
pub struct Rng {
    state: u64,
}

impl Rng {
    pub fn new(seed: u64) -> Self {
        Self {
            state: seed ^ 0x9e37_79b9_7f4a_7c15,
        }
    }

    pub fn next_u64(&mut self) -> u64 {
        self.state = self.state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    pub fn next_f32(&mut self, lo: f32, hi: f32) -> f32 {
        let u = ((self.next_u64() >> 40) as f32) / ((1u32 << 24) as f32);
        lo + u * (hi - lo)
    }

    pub fn next_bf16(&mut self, lo: f32, hi: f32) -> u16 {
        f32_to_bf16(self.next_f32(lo, hi))
    }

    pub fn next_ue8m0(&mut self, min_exp: i32, max_exp: i32) -> u8 {
        let span = (max_exp - min_exp + 1) as u64;
        let e = min_exp + (self.next_u64() % span) as i32;
        (e + 127) as u8
    }

    pub fn next_e4m3_bounded(&mut self, lo: f32, hi: f32) -> u8 {
        f32_to_fp8_e4m3(self.next_f32(lo, hi))
    }

    pub fn next_fp8_e4m3(&mut self) -> u8 {
        self.next_e4m3_bounded(-2.0, 2.0)
    }
}

#[inline]
pub fn bf16_to_f32(bits: u16) -> f32 {
    f32::from_bits((bits as u32) << 16)
}

#[inline]
pub fn f32_to_bf16(val: f32) -> u16 {
    let mut bits = val.to_bits();
    if (bits & 0x7fff_ffff) > 0x7f80_0000 {
        return ((bits >> 16) as u16) | 0x0040;
    }
    let lsb = (bits >> 16) & 1;
    bits = bits.wrapping_add(0x7fff + lsb);
    (bits >> 16) as u16
}

#[inline]
pub fn e4m3_to_f32(bits: u8) -> f32 {
    let sign = (bits >> 7) & 1;
    let exp = ((bits >> 3) & 0xf) as i32;
    let mant = (bits & 0x7) as f32;
    let mag = if exp == 0 {
        (mant / 8.0) * 2.0f32.powi(-6)
    } else if exp == 0xf && (bits & 0x7) == 0x7 {
        return f32::NAN;
    } else {
        (1.0 + mant / 8.0) * 2.0f32.powi(exp - 7)
    };
    if sign != 0 {
        -mag
    } else {
        mag
    }
}

fn round_half_even(v: f32) -> i32 {
    let base = v.floor();
    let frac = v - base;
    let mut res = base as i32;
    if frac > 0.5 || (frac == 0.5 && (res & 1) != 0) {
        res += 1;
    }
    res
}

pub fn f32_to_fp8_e4m3(val: f32) -> u8 {
    let sign: u8 = if val.to_bits() >> 31 != 0 { 0x80 } else { 0x00 };
    let mag = val.abs();
    if mag.is_nan() {
        return sign | 0x7f;
    }
    if mag == 0.0 {
        return sign;
    }
    let mut e8 = mag.log2().floor() as i32;
    if e8 < -6 {
        e8 = -6;
    }
    let quantum = 2.0f32.powi(e8 - 3);
    let mut q = round_half_even(mag / quantum);
    if q >= 16 {
        q = 8;
        e8 += 1;
    }
    if e8 > 8 || (e8 == 8 && q > 14) {
        return sign | 0x7e;
    }
    let (exp_field, mant_field) = if e8 == -6 && q < 8 {
        (0, q)
    } else {
        (e8 + 7, q - 8)
    };
    sign | ((exp_field as u8) << 3) | (mant_field as u8)
}

#[inline]
pub fn ue8m0_to_f32(byte: u8) -> f32 {
    if byte == 0xff {
        return f32::NAN;
    }
    f32::from_bits((byte as u32) << 23)
}

#[inline]
pub fn e2m1_to_f32(nibble: u8) -> f32 {
    const MAGS: [f32; 8] = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0];
    let m = MAGS[(nibble & 0x7) as usize];
    if (nibble & 0x8) != 0 {
        -m
    } else {
        m
    }
}

pub fn sha256_bytes(bytes: &[u8]) -> String {
    let mut hasher = Sha256::new();
    hasher.update(bytes);
    let digest = hasher.finalize();
    digest.iter().map(|b| format!("{:02x}", b)).collect()
}

#[derive(Debug, Clone, Copy)]
pub struct AccuracyMetrics {
    pub cosine_similarity: f64,
    pub rel_l2_err: f64,
    pub max_abs_err: f64,
    pub nonfinite_count: usize,
}

pub fn compare_f32_slices(got: &[f32], want: &[f32]) -> AccuracyMetrics {
    assert_eq!(got.len(), want.len());
    let mut dot = 0.0f64;
    let mut norm_g = 0.0f64;
    let mut norm_w = 0.0f64;
    let mut diff_sq = 0.0f64;
    let mut max_abs = 0.0f64;
    let mut nonfinite = 0usize;

    for (&g, &w) in got.iter().zip(want.iter()) {
        if !g.is_finite() || !w.is_finite() {
            nonfinite += 1;
            continue;
        }
        let gf = g as f64;
        let wf = w as f64;
        dot += gf * wf;
        norm_g += gf * gf;
        norm_w += wf * wf;
        let d = (gf - wf).abs();
        diff_sq += d * d;
        if d > max_abs {
            max_abs = d;
        }
    }

    let cos = if norm_g == 0.0 && norm_w == 0.0 {
        1.0
    } else if norm_g == 0.0 || norm_w == 0.0 {
        0.0
    } else {
        (dot / (norm_g.sqrt() * norm_w.sqrt())).clamp(-1.0, 1.0)
    };
    let rel_l2 = if norm_w == 0.0 {
        diff_sq.sqrt()
    } else {
        diff_sq.sqrt() / norm_w.sqrt()
    };

    AccuracyMetrics {
        cosine_similarity: cos,
        rel_l2_err: rel_l2,
        max_abs_err: max_abs,
        nonfinite_count: nonfinite,
    }
}

pub fn bf16_bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(2)
        .map(|c| bf16_to_f32(u16::from_le_bytes([c[0], c[1]])))
        .collect()
}

pub fn fp8_e4m3_bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes.iter().map(|&b| e4m3_to_f32(b)).collect()
}

pub fn f32_bytes_to_f32(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

pub fn u16_slice_to_bytes(vals: &[u16]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 2);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub fn f32_slice_to_bytes(vals: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub fn i32_slice_to_bytes(vals: &[i32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(vals.len() * 4);
    for &v in vals {
        out.extend_from_slice(&v.to_le_bytes());
    }
    out
}

pub fn bytes_to_i32_vec(bytes: &[u8]) -> Vec<i32> {
    bytes
        .chunks_exact(4)
        .map(|c| i32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}
