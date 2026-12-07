//! Encrypted inference for a 784 -> 128 -> x² -> 10 network.
//!
//! Packing. A ciphertext has 4096 slots, cut into two 2048-slot blocks, one image
//! each. Inside a block the 784 pixels (padded to 1024) are written twice,
//! [x | x], so that rotating by up to 1023 slots still reads pixels in cyclic
//! order: that is what lets one rotation serve every row of the matrix.
//!
//! Matrix × vector. The 128×1024 weight matrix is multiplied with the
//! "extended diagonal" method (Halevi–Shoup): z = Σ_i diag_i ⊙ rot(x, i), with
//! the 128 rotations organised as baby-step/giant-step (15 rotations by 1 and 7
//! by 16 instead of 127), then folded with log-depth rotate-and-add.
//!
//! The server only ever holds ciphertexts and evaluation keys.

use crate::ckks::*;
use crate::rng::ChaCha20;

pub const IN: usize = 784;
pub const HID: usize = 128;
pub const OUT: usize = 10;
pub const BLOCK: usize = 2048;
pub const HALF: usize = 1024;
const BABY: usize = 16;
const GIANT: usize = HID / BABY;

/// The parameters used everywhere: N = 8192, primes 50 + 3×30 bits, special prime 50 bits.
/// log2(PQ) = 190 ≤ 218, the 128-bit-security bound for N = 8192 (HomomorphicEncryption.org standard).
pub fn params() -> Params { Params::new(13, 50, 30, 3, 50) }

/// The rotations the server needs keys for.
pub const ROTATIONS: [i64; 6] = [1, BABY as i64, 128, 256, 512, -(HALF as i64)];

pub struct Weights {
    pub w1: Vec<f32>, // HID x IN
    pub b1: Vec<f32>,
    pub w2: Vec<f32>, // OUT x HID
    pub b2: Vec<f32>,
}

impl Weights {
    pub fn from_bytes(b: &[u8]) -> Weights {
        let f: Vec<f32> = b.chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect();
        assert_eq!(f.len(), HID * IN + HID + OUT * HID + OUT, "model file has the wrong size");
        let (w1, r) = f.split_at(HID * IN);
        let (b1, r) = r.split_at(HID);
        let (w2, b2) = r.split_at(OUT * HID);
        Weights { w1: w1.to_vec(), b1: b1.to_vec(), w2: w2.to_vec(), b2: b2.to_vec() }
    }

    /// The same network in plain f64, for checking the encrypted result.
    pub fn plain(&self, x: &[f32]) -> [f64; OUT] {
        let mut h = [0f64; HID];
        for (r, hr) in h.iter_mut().enumerate() {
            let s: f64 = (0..IN).map(|c| self.w1[r * IN + c] as f64 * x[c] as f64).sum::<f64>() + self.b1[r] as f64;
            *hr = s * s;
        }
        let mut o = [0f64; OUT];
        for (r, or) in o.iter_mut().enumerate() {
            *or = (0..HID).map(|c| self.w2[r * HID + c] as f64 * h[c]).sum::<f64>() + self.b2[r] as f64;
        }
        o
    }
}

/// Client side: lay out up to two images (pixels in [0,1]) in the slot vector.
pub fn pack(images: &[&[f32]], slots: usize) -> Vec<f64> {
    assert!(images.len() * BLOCK <= slots);
    let mut v = vec![0f64; slots];
    for (k, img) in images.iter().enumerate() {
        for (i, &p) in img.iter().enumerate() {
            v[k * BLOCK + i] = p as f64;
            v[k * BLOCK + HALF + i] = p as f64;
        }
    }
    v
}

/// Client side: read the 10 logits of each image out of the decrypted slots.
pub fn unpack(slots: &[f64], images: usize) -> Vec<[f64; OUT]> {
    (0..images).map(|k| { let mut o = [0f64; OUT]; o.copy_from_slice(&slots[k * BLOCK..k * BLOCK + OUT]); o }).collect()
}

fn rotate_vec(v: &[f64], r: isize) -> Vec<f64> {
    // out[s] = v[s + r]
    let n = v.len() as isize;
    (0..n).map(|s| v[(s + r).rem_euclid(n) as usize]).collect()
}

/// Server side: the network with its weights pre-encoded as CKKS plaintexts.
pub struct EncryptedModel {
    diag1: Vec<Vec<Poly>>, // [giant][baby], level 3
    diag2: Vec<Vec<Poly>>, // level 1
    b1: Vec<f64>,          // bias vectors laid out in slots; encoded at the
    b2: Vec<f64>,          // ciphertext's exact scale when they are added
}

impl EncryptedModel {
    pub fn new(p: &Params, w: &Weights) -> EncryptedModel {
        let slots = p.slots;
        assert_eq!(p.max_level(), 3);
        // Layer 1: diag_i[j] = W1[j mod 128][(j + i) mod 1024] for in-block j < 1024, 0 elsewhere
        let diag1 = Self::bsgs_diagonals(p, 3, slots, |j, i| {
            let col = (j + i) % HALF;
            if col < IN { w.w1[(j % HID) * IN + col] as f64 } else { 0.0 }
        }, HALF);
        // Layer 2: diag_i[j] = W2[j][(j + i) mod 128] for j < 10
        let diag2 = Self::bsgs_diagonals(p, 1, slots, |j, i| {
            if j < OUT { w.w2[j * HID + (j + i) % HID] as f64 } else { 0.0 }
        }, OUT);
        let b1 = (0..slots).map(|s| if s % BLOCK < HALF { w.b1[s % HID] as f64 } else { 0.0 }).collect();
        let b2 = (0..slots).map(|s| if s % BLOCK < OUT { w.b2[s % BLOCK] as f64 } else { 0.0 }).collect();
        EncryptedModel { diag1, diag2, b1, b2 }
    }

    /// Pre-rotated diagonals for BSGS, encoded at scale q_level so that the
    /// following rescale restores the ciphertext's scale exactly.
    fn bsgs_diagonals(p: &Params, level: usize, slots: usize, entry: impl Fn(usize, usize) -> f64, rows: usize) -> Vec<Vec<Poly>> {
        let q = p.q[level] as f64;
        (0..GIANT).map(|g| (0..BABY).map(|b| {
            let i = g * BABY + b;
            let d: Vec<f64> = (0..slots).map(|s| { let j = s % BLOCK; if j < rows { entry(j, i) } else { 0.0 } }).collect();
            p.encode(&rotate_vec(&d, -((g * BABY) as isize)), level, q)
        }).collect()).collect()
    }

    /// Σ_i diag_i ⊙ rot(x, i) with baby steps (rot by 1) and giant steps (rot by 16, Horner).
    fn matvec(p: &Params, x: &Ciphertext, diags: &[Vec<Poly>], ek: &EvalKeys) -> Ciphertext {
        let q = p.q[x.level] as f64;
        let mut baby = vec![x.clone()];
        for _ in 1..BABY { let r = p.rotate(baby.last().unwrap(), 1, ek); baby.push(r); }
        let mut acc: Option<Ciphertext> = None;
        for g in (0..GIANT).rev() {
            let mut inner = None;
            for (b, ct) in baby.iter().enumerate() { p.mul_plain_acc(ct, &diags[g][b], q, &mut inner); }
            let inner = inner.unwrap();
            acc = Some(match acc { None => inner, Some(a) => { let mut r = p.rotate(&a, BABY as i64, ek); p.add_assign(&mut r, &inner); r } });
        }
        p.rescale(&acc.unwrap())
    }

    /// Server side. Input: encryption of `pack(images)` at the top level.
    pub fn infer(&self, p: &Params, x: &Ciphertext, ek: &EvalKeys) -> Ciphertext {
        // layer 1 (level 3 -> 2)
        let z = Self::matvec(p, x, &self.diag1, ek);
        // fold the 8 partial row sums: replicate [z | z], then rotate-and-add by 128, 256, 512
        let mut y = p.add(&z, &p.rotate(&z, -(HALF as i64), ek));
        for r in [128i64, 256, 512] { let t = p.rotate(&y, r, ek); p.add_assign(&mut y, &t); }
        let y = p.add_plain(&y, &p.encode(&self.b1, y.level, y.scale));
        // activation x² (level 2 -> 1)
        let a = p.rescale(&p.square(&y, ek));
        // layer 2 (level 1 -> 0)
        let o = Self::matvec(p, &a, &self.diag2, ek);
        p.add_plain(&o, &p.encode(&self.b2, o.level, o.scale))
    }
}

/// Convenience for tests and benchmarks: keys + one encrypted batch.
pub fn keys(p: &Params, rng: &mut ChaCha20) -> (SecretKey, PublicKey, EvalKeys) {
    let (sk, pk) = p.keygen(rng);
    let ek = p.eval_keys(&sk, &ROTATIONS, rng);
    (sk, pk, ek)
}
