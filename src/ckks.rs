//! CKKS approximate homomorphic encryption (Cheon–Kim–Kim–Song 2017), RNS variant.
//!
//! A ciphertext encrypts a vector of N/2 real numbers ("slots"). The server can
//! add, multiply, and rotate those vectors without the secret key; every
//! multiplication consumes one prime of the modulus chain ("level").
//!
//!   plaintext   m(X) in Z[X]/(X^N+1), m = round(Δ · decode^-1(values))
//!   ciphertext  (c0, c1) with c0 + c1·s ≈ m  (mod Q_ℓ = q0·q1···qℓ)
//!
//! Every polynomial is stored in RNS + NTT form: one residue vector per prime,
//! already transformed, so multiplication is pointwise.

use crate::arith::*;
use crate::rng::ChaCha20;
use std::f64::consts::PI;

pub const SIGMA: f64 = 3.2;

#[derive(Clone, Debug, PartialEq)]
pub struct Poly {
    pub r: Vec<Vec<u64>>, // r[j] = residues mod modulus j, NTT domain
}

pub struct Params {
    pub n: usize,
    pub slots: usize,
    pub q: Vec<u64>,      // q0 (big, holds the final result) .. qL (≈ scale each)
    pub p: u64,           // special prime for key switching
    pub scale: f64,
    ntt: Vec<Ntt>,        // one per q, then P last
    rot_group: Vec<usize>,
    ksi: Vec<(f64, f64)>,
}

impl Params {
    /// N = 2^log_n, first prime ~2^q0_bits, `levels` primes ~2^scale_bits, special prime ~2^p_bits.
    pub fn new(log_n: u32, q0_bits: u32, scale_bits: u32, levels: usize, p_bits: u32) -> Params {
        let n = 1usize << log_n;
        let q0 = ntt_primes(q0_bits, n, 1, &[])[0];
        let mid = ntt_primes(scale_bits, n, levels, &[q0]);
        let p = ntt_primes(p_bits, n, 1, &[q0])[0];
        let mut q = vec![q0];
        q.extend(mid);
        let mut ntt: Vec<Ntt> = q.iter().map(|&qi| Ntt::new(qi, n)).collect();
        ntt.push(Ntt::new(p, n));
        let m = 2 * n;
        let mut rot_group = vec![0; n / 2];
        let mut g = 1usize;
        for r in rot_group.iter_mut() { *r = g; g = g * 5 % m; }
        let ksi = (0..=m).map(|k| { let a = 2.0 * PI * k as f64 / m as f64; (a.cos(), a.sin()) }).collect();
        Params { n, slots: n / 2, q, p, scale: (1u64 << scale_bits) as f64, ntt, rot_group, ksi }
    }

    pub fn max_level(&self) -> usize { self.q.len() - 1 }
    /// modulus by index: 0..=L are the q's, L+1 is P
    pub fn modulus(&self, j: usize) -> u64 { if j < self.q.len() { self.q[j] } else { self.p } }
    pub fn ntt(&self, j: usize) -> &Ntt { &self.ntt[j] }
    pub fn p_index(&self) -> usize { self.q.len() }
    /// bits of the full modulus P·Q: the number that decides security
    pub fn log_qp(&self) -> f64 { self.q.iter().chain([&self.p]).map(|&x| (x as f64).log2()).sum() }

    // ------------------------------------------------------------- encoding
    fn fft_special_inv(&self, v: &mut [(f64, f64)]) {
        let size = v.len();
        let m = 2 * self.n;
        let mut len = size;
        while len >= 1 {
            let lenh = len >> 1;
            let lenq = len << 2;
            let gap = m / lenq;
            for i in (0..size).step_by(len.max(1)) {
                for j in 0..lenh {
                    let idx = (lenq - (self.rot_group[j] % lenq)) * gap;
                    let (a, b) = (v[i + j], v[i + j + lenh]);
                    let u = (a.0 + b.0, a.1 + b.1);
                    let d = (a.0 - b.0, a.1 - b.1);
                    let w = self.ksi[idx];
                    v[i + j] = u;
                    v[i + j + lenh] = (d.0 * w.0 - d.1 * w.1, d.0 * w.1 + d.1 * w.0);
                }
            }
            len >>= 1;
        }
        bit_reverse_vec(v);
        for x in v.iter_mut() { x.0 /= size as f64; x.1 /= size as f64; }
    }

    fn fft_special(&self, v: &mut [(f64, f64)]) {
        let size = v.len();
        let m = 2 * self.n;
        bit_reverse_vec(v);
        let mut len = 2;
        while len <= size {
            let lenh = len >> 1;
            let lenq = len << 2;
            let gap = m / lenq;
            for i in (0..size).step_by(len) {
                for j in 0..lenh {
                    let idx = (self.rot_group[j] % lenq) * gap;
                    let (u, b) = (v[i + j], v[i + j + lenh]);
                    let w = self.ksi[idx];
                    let t = (b.0 * w.0 - b.1 * w.1, b.0 * w.1 + b.1 * w.0);
                    v[i + j] = (u.0 + t.0, u.1 + t.1);
                    v[i + j + lenh] = (u.0 - t.0, u.1 - t.1);
                }
            }
            len <<= 1;
        }
    }

    /// Real values into slots (missing slots are zero), as a plaintext at `level` and `scale`.
    pub fn encode(&self, values: &[f64], level: usize, scale: f64) -> Poly {
        assert!(values.len() <= self.slots);
        let mut v = vec![(0.0, 0.0); self.slots];
        for (i, x) in values.iter().enumerate() { v[i].0 = *x; }
        self.fft_special_inv(&mut v);
        let mut coeffs = vec![0i64; self.n];
        for i in 0..self.slots {
            coeffs[i] = (v[i].0 * scale).round() as i64;
            coeffs[i + self.slots] = (v[i].1 * scale).round() as i64;
        }
        self.from_signed(&coeffs, (0..=level).collect::<Vec<_>>().as_slice())
    }

    /// Decode a plaintext (NTT form, any level). Uses only the q0 residue, which
    /// is exact as long as |values · scale| < q0 / 2.
    pub fn decode(&self, pt: &Poly, scale: f64) -> Vec<f64> {
        let mut c = pt.r[0].clone();
        self.ntt[0].inverse(&mut c);
        let q0 = self.q[0];
        let centered = |x: u64| if x > q0 / 2 { -((q0 - x) as f64) } else { x as f64 };
        let mut v: Vec<(f64, f64)> = (0..self.slots).map(|i| (centered(c[i]) / scale, centered(c[i + self.slots]) / scale)).collect();
        self.fft_special(&mut v);
        v.into_iter().map(|x| x.0).collect()
    }

    // ------------------------------------------------------------- polynomials
    /// Signed coefficients -> RNS/NTT polynomial over the given moduli indices.
    pub fn from_signed(&self, coeffs: &[i64], moduli: &[usize]) -> Poly {
        Poly {
            r: moduli.iter().map(|&j| {
                let q = self.modulus(j);
                let mut v: Vec<u64> = coeffs.iter().map(|&c| c.rem_euclid(q as i64) as u64).collect();
                self.ntt[j].forward(&mut v);
                v
            }).collect(),
        }
    }

    fn sample_uniform(&self, rng: &mut ChaCha20, moduli: &[usize]) -> Poly {
        // uniform in coefficient or NTT domain is the same distribution
        Poly { r: moduli.iter().map(|&j| { let q = self.modulus(j); (0..self.n).map(|_| rng.uniform(q)).collect() }).collect() }
    }

    fn sample_small(&self, rng: &mut ChaCha20, moduli: &[usize], ternary: bool) -> Poly {
        let c: Vec<i64> = (0..self.n).map(|_| if ternary { rng.ternary() } else { rng.gaussian(SIGMA) }).collect();
        self.from_signed(&c, moduli)
    }
}

fn bit_reverse_vec<T>(v: &mut [T]) {
    let n = v.len();
    let mut j = 0;
    for i in 1..n {
        let mut bit = n >> 1;
        while j & bit != 0 { j ^= bit; bit >>= 1; }
        j |= bit;
        if i < j { v.swap(i, j); }
    }
}

// ---------------------------------------------------------------- pointwise ops
// `moduli[k]` says which prime residue k of each poly belongs to.
fn mul_into(p: &Params, a: &Poly, b: &Poly, out: &mut Poly, moduli: &[usize], add: bool) {
    for (k, &j) in moduli.iter().enumerate() {
        let q = p.modulus(j);
        let (mu, kb) = barrett(q);
        let (x, y, o) = (&a.r[k], &b.r[k], &mut out.r[k]);
        if add { for i in 0..p.n { o[i] = add_mod(o[i], mul_mod_b(x[i], y[i], q, mu, kb), q); } }
        else { for i in 0..p.n { o[i] = mul_mod_b(x[i], y[i], q, mu, kb); } }
    }
}

fn zero(p: &Params, k: usize) -> Poly { Poly { r: vec![vec![0; p.n]; k] } }

fn levels(l: usize) -> Vec<usize> { (0..=l).collect() }

#[derive(Clone, Debug)]
pub struct Ciphertext {
    pub c0: Poly,
    pub c1: Poly,
    pub level: usize,
    pub scale: f64,
}

/// A key-switching key: lets the server turn a ciphertext under s' into one under s.
/// One (b_i, a_i) pair per prime of Q; each over all of q0..qL and P.
pub struct SwitchKey {
    pub b: Vec<Poly>,
    pub a: Vec<Poly>,  // pseudo-random: regenerated from `seed`, never transmitted
    pub seed: [u8; 32],
}

pub struct SecretKey {
    pub s: Poly, // over all moduli q0..qL, P
}

pub struct PublicKey {
    pub b: Poly,
    pub a: Poly,
}

/// Everything the server needs, and nothing that decrypts.
pub struct EvalKeys {
    pub relin: SwitchKey,
    pub galois: Vec<(i64, SwitchKey)>, // (slot rotation, key)
}

impl Params {
    pub fn keygen(&self, rng: &mut ChaCha20) -> (SecretKey, PublicKey) {
        let all: Vec<usize> = (0..=self.p_index()).collect();
        let s_coeffs: Vec<i64> = (0..self.n).map(|_| rng.ternary()).collect();
        let sk = SecretKey { s: self.from_signed(&s_coeffs, &all) };
        let ql = levels(self.max_level());
        let a = self.sample_uniform(rng, &ql);
        let e = self.sample_small(rng, &ql, false);
        let mut b = zero(self, ql.len());
        mul_into(self, &a, &sk.s, &mut b, &ql, false);
        for (k, &j) in ql.iter().enumerate() {
            let q = self.modulus(j);
            for i in 0..self.n { b.r[k][i] = sub_mod(e.r[k][i], b.r[k][i], q); }
        }
        (sk, PublicKey { b, a })
    }

    /// Key switching key from s2 (NTT form over all moduli) to sk.s.
    pub fn switch_key(&self, sk: &SecretKey, s2: &Poly, rng: &mut ChaCha20) -> SwitchKey {
        let all: Vec<usize> = (0..=self.p_index()).collect();
        let (mut bs, mut as_) = (Vec::new(), Vec::new());
        let mut seed = [0u8; 32];
        for c in seed.chunks_mut(4) { c.copy_from_slice(&rng.next_u32().to_le_bytes()); }
        let mut arng = ChaCha20::from_seed(seed);
        for i in 0..=self.max_level() {
            let a = self.sample_uniform(&mut arng, &all);
            let e = self.sample_small(rng, &all, false);
            let mut b = zero(self, all.len());
            mul_into(self, &a, &sk.s, &mut b, &all, false);
            for &j in &all {
                let q = self.modulus(j);
                // b = -a·s + e + P·[1 if j == i else 0]·s2, i.e. the gadget P·δ_i
                let pm = if j == i { self.p % q } else { 0 };
                for k in 0..self.n {
                    let mut v = sub_mod(e.r[j][k], b.r[j][k], q);
                    if pm != 0 { v = add_mod(v, mul_mod(pm, s2.r[j][k], q), q); }
                    b.r[j][k] = v;
                }
            }
            bs.push(b);
            as_.push(a);
        }
        SwitchKey { b: bs, a: as_, seed }
    }

    pub fn eval_keys(&self, sk: &SecretKey, rotations: &[i64], rng: &mut ChaCha20) -> EvalKeys {
        let all: Vec<usize> = (0..=self.p_index()).collect();
        let mut s2 = zero(self, all.len());
        mul_into(self, &sk.s, &sk.s, &mut s2, &all, false);
        let relin = self.switch_key(sk, &s2, rng);
        let galois = rotations.iter().map(|&r| {
            let g = self.galois_element(r);
            let s_g = self.automorphism(&sk.s, g, &all);
            (r, self.switch_key(sk, &s_g, rng))
        }).collect();
        EvalKeys { relin, galois }
    }

    pub fn galois_element(&self, rot: i64) -> usize {
        let m = 2 * self.n;
        let r = rot.rem_euclid(self.slots as i64) as u64;
        pow_mod(5, r, m as u64) as usize
    }

    /// X -> X^g applied to an NTT-form poly. In the NTT domain this is just a
    /// permutation of evaluation points: slot i holds a(ψ^(2·br(i)+1)), and
    /// a(X^g) at that point is a at ψ^((2·br(i)+1)·g).
    pub fn automorphism(&self, a: &Poly, g: usize, moduli: &[usize]) -> Poly {
        let perm = self.automorphism_perm(g);
        Poly { r: moduli.iter().enumerate().map(|(k, _)| perm.iter().map(|&src| a.r[k][src]).collect()).collect() }
    }

    fn automorphism_perm(&self, g: usize) -> Vec<usize> {
        let n = self.n;
        let bits = n.trailing_zeros();
        let br = |x: usize| x.reverse_bits() >> (usize::BITS - bits);
        let m = 2 * n;
        (0..n).map(|i| {
            let e = (2 * br(i) + 1) * g % m; // odd exponent
            br((e - 1) / 2)
        }).collect()
    }

    // ------------------------------------------------------------- encrypt/decrypt
    pub fn encrypt(&self, pk: &PublicKey, pt: &Poly, level: usize, scale: f64, rng: &mut ChaCha20) -> Ciphertext {
        let ql = levels(level);
        let u = self.sample_small(rng, &ql, true);
        let e0 = self.sample_small(rng, &ql, false);
        let e1 = self.sample_small(rng, &ql, false);
        let (mut c0, mut c1) = (zero(self, ql.len()), zero(self, ql.len()));
        mul_into(self, &pk.b, &u, &mut c0, &ql, false);
        mul_into(self, &pk.a, &u, &mut c1, &ql, false);
        for (k, &j) in ql.iter().enumerate() {
            let q = self.modulus(j);
            for i in 0..self.n {
                c0.r[k][i] = add_mod(add_mod(c0.r[k][i], e0.r[k][i], q), pt.r[k][i], q);
                c1.r[k][i] = add_mod(c1.r[k][i], e1.r[k][i], q);
            }
        }
        Ciphertext { c0, c1, level, scale }
    }

    pub fn decrypt(&self, sk: &SecretKey, ct: &Ciphertext) -> Poly {
        let ql = levels(ct.level);
        let mut m = ct.c0.clone();
        mul_into(self, &ct.c1, &sk.s, &mut m, &ql, true);
        m
    }

    pub fn decrypt_decode(&self, sk: &SecretKey, ct: &Ciphertext) -> Vec<f64> {
        self.decode(&self.decrypt(sk, ct), ct.scale)
    }

    // ------------------------------------------------------------- homomorphic ops
    pub fn add(&self, a: &Ciphertext, b: &Ciphertext) -> Ciphertext {
        assert_eq!(a.level, b.level);
        let mut out = a.clone();
        for k in 0..=a.level {
            let q = self.q[k];
            for i in 0..self.n {
                out.c0.r[k][i] = add_mod(out.c0.r[k][i], b.c0.r[k][i], q);
                out.c1.r[k][i] = add_mod(out.c1.r[k][i], b.c1.r[k][i], q);
            }
        }
        out
    }

    pub fn add_assign(&self, a: &mut Ciphertext, b: &Ciphertext) {
        for k in 0..=a.level {
            let q = self.q[k];
            for i in 0..self.n {
                a.c0.r[k][i] = add_mod(a.c0.r[k][i], b.c0.r[k][i], q);
                a.c1.r[k][i] = add_mod(a.c1.r[k][i], b.c1.r[k][i], q);
            }
        }
    }

    pub fn add_plain(&self, a: &Ciphertext, pt: &Poly) -> Ciphertext {
        let mut out = a.clone();
        for k in 0..=a.level {
            let q = self.q[k];
            for i in 0..self.n { out.c0.r[k][i] = add_mod(out.c0.r[k][i], pt.r[k][i], q); }
        }
        out
    }

    /// ct ⊙ pt (slot-wise), accumulated into `acc` if given. Scale multiplies.
    pub fn mul_plain_acc(&self, ct: &Ciphertext, pt: &Poly, pt_scale: f64, acc: &mut Option<Ciphertext>) {
        let ql = levels(ct.level);
        match acc {
            None => {
                let mut o = Ciphertext { c0: zero(self, ql.len()), c1: zero(self, ql.len()), level: ct.level, scale: ct.scale * pt_scale };
                mul_into(self, &ct.c0, pt, &mut o.c0, &ql, false);
                mul_into(self, &ct.c1, pt, &mut o.c1, &ql, false);
                *acc = Some(o);
            }
            Some(o) => {
                mul_into(self, &ct.c0, pt, &mut o.c0, &ql, true);
                mul_into(self, &ct.c1, pt, &mut o.c1, &ql, true);
            }
        }
    }

    /// The key-switching core: given d (NTT, level ℓ) returns (u0, u1) with
    /// u0 + u1·s ≈ d·s' where s' is the key `ksk` was made for.
    fn key_switch(&self, d: &Poly, level: usize, ksk: &SwitchKey) -> (Poly, Poly) {
        let pi = self.p_index();
        let ext: Vec<usize> = (0..=level).chain([pi]).collect();
        // digit i = (d mod q_i) as small integers: one inverse NTT each
        let digits: Vec<Vec<u64>> = (0..=level).map(|i| { let mut di = d.r[i].clone(); self.ntt[i].inverse(&mut di); di }).collect();
        // every output modulus is independent: one thread each
        let parts: Vec<(Vec<u64>, Vec<u64>)> = std::thread::scope(|sc| {
            let hs: Vec<_> = ext.iter().map(|&j| {
                let digits = &digits;
                sc.spawn(move || {
                    let q = self.modulus(j);
                    let (mu, kk) = barrett(q);
                    let (mut a0, mut a1) = (vec![0u64; self.n], vec![0u64; self.n]);
                    let mut tmp = vec![0u64; self.n];
                    for i in 0..=level {
                        if j == i {
                            tmp.copy_from_slice(&d.r[i]);
                        } else {
                            for t in 0..self.n { let x = digits[i][t]; tmp[t] = if x >= q { x % q } else { x }; }
                            self.ntt[j].forward(&mut tmp);
                        }
                        let (kb, ka) = (&ksk.b[i].r[j], &ksk.a[i].r[j]);
                        for t in 0..self.n {
                            a0[t] = add_mod(a0[t], mul_mod_b(tmp[t], kb[t], q, mu, kk), q);
                            a1[t] = add_mod(a1[t], mul_mod_b(tmp[t], ka[t], q, mu, kk), q);
                        }
                    }
                    (a0, a1)
                })
            }).collect();
            hs.into_iter().map(|h| h.join().unwrap()).collect()
        });
        let (r0, r1): (Vec<_>, Vec<_>) = parts.into_iter().unzip();
        (self.mod_down(Poly { r: r0 }, level), self.mod_down(Poly { r: r1 }, level))
    }

    /// Divide by P and round: drop the special modulus.
    fn mod_down(&self, mut u: Poly, level: usize) -> Poly {
        let pi = self.p_index();
        let mut last = u.r.pop().unwrap();
        self.ntt[pi].inverse(&mut last);
        let p = self.p;
        for j in 0..=level {
            let q = self.q[j];
            let mut t: Vec<u64> = last.iter().map(|&x| if x > p / 2 { q - ((p - x) % q) } else { x % q }).map(|x| if x == q { 0 } else { x }).collect();
            self.ntt[j].forward(&mut t);
            let pinv = inv_mod(p % q, q);
            let ps = shoup(pinv, q);
            for k in 0..self.n { u.r[j][k] = mul_shoup(sub_mod(u.r[j][k], t[k], q), pinv, ps, q); }
        }
        u
    }

    pub fn mul(&self, a: &Ciphertext, b: &Ciphertext, ek: &EvalKeys) -> Ciphertext {
        assert_eq!(a.level, b.level);
        let ql = levels(a.level);
        let (mut d0, mut d1, mut d2) = (zero(self, ql.len()), zero(self, ql.len()), zero(self, ql.len()));
        mul_into(self, &a.c0, &b.c0, &mut d0, &ql, false);
        mul_into(self, &a.c0, &b.c1, &mut d1, &ql, false);
        mul_into(self, &a.c1, &b.c0, &mut d1, &ql, true);
        mul_into(self, &a.c1, &b.c1, &mut d2, &ql, false);
        let (u0, u1) = self.key_switch(&d2, a.level, &ek.relin);
        let mut out = Ciphertext { c0: d0, c1: d1, level: a.level, scale: a.scale * b.scale };
        for k in 0..=a.level {
            let q = self.q[k];
            for i in 0..self.n {
                out.c0.r[k][i] = add_mod(out.c0.r[k][i], u0.r[k][i], q);
                out.c1.r[k][i] = add_mod(out.c1.r[k][i], u1.r[k][i], q);
            }
        }
        out
    }

    pub fn square(&self, a: &Ciphertext, ek: &EvalKeys) -> Ciphertext { self.mul(a, a, ek) }

    /// Divide by the last prime: keeps the scale near Δ and the noise small.
    pub fn rescale(&self, ct: &Ciphertext) -> Ciphertext {
        let l = ct.level;
        assert!(l > 0, "out of levels");
        let ql = self.q[l];
        let mut out = ct.clone();
        for c in [&mut out.c0, &mut out.c1] {
            let mut last = c.r.pop().unwrap();
            self.ntt[l].inverse(&mut last);
            for j in 0..l {
                let q = self.q[j];
                let mut t: Vec<u64> = last.iter().map(|&x| if x > ql / 2 { (q - ((ql - x) % q)) % q } else { x % q }).collect();
                self.ntt[j].forward(&mut t);
                let inv = inv_mod(ql % q, q);
                let is = shoup(inv, q);
                for k in 0..self.n { c.r[j][k] = mul_shoup(sub_mod(c.r[j][k], t[k], q), inv, is, q); }
            }
        }
        out.level = l - 1;
        out.scale = ct.scale / ql as f64;
        out
    }

    /// Rotate the slot vector left by `r` (slot i receives slot i + r).
    pub fn rotate(&self, ct: &Ciphertext, r: i64, ek: &EvalKeys) -> Ciphertext {
        let key = &ek.galois.iter().find(|(k, _)| *k == r).unwrap_or_else(|| panic!("no rotation key for {r}")).1;
        let g = self.galois_element(r);
        let ql = levels(ct.level);
        let c0 = self.automorphism(&ct.c0, g, &ql);
        let c1 = self.automorphism(&ct.c1, g, &ql);
        let (u0, u1) = self.key_switch(&c1, ct.level, key);
        let mut out = Ciphertext { c0, c1: u1, level: ct.level, scale: ct.scale };
        for k in 0..=ct.level {
            let q = self.q[k];
            for i in 0..self.n { out.c0.r[k][i] = add_mod(out.c0.r[k][i], u0.r[k][i], q); }
        }
        out
    }

    /// Drop primes until the ciphertext is at `level` (no scale change).
    pub fn drop_to(&self, ct: &Ciphertext, level: usize) -> Ciphertext {
        let mut out = ct.clone();
        out.c0.r.truncate(level + 1);
        out.c1.r.truncate(level + 1);
        out.level = level;
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn setup() -> (Params, SecretKey, PublicKey, EvalKeys, ChaCha20) {
        let p = Params::new(11, 50, 30, 3, 50);
        let mut rng = ChaCha20::from_seed([1; 32]);
        let (sk, pk) = p.keygen(&mut rng);
        let ek = p.eval_keys(&sk, &[1, 5, -3], &mut rng);
        (p, sk, pk, ek, rng)
    }

    fn close(a: &[f64], b: &[f64], tol: f64) {
        for (i, (x, y)) in a.iter().zip(b).enumerate() { assert!((x - y).abs() < tol, "slot {i}: {x} vs {y}"); }
    }

    #[test]
    fn encode_decode_roundtrip() {
        let p = Params::new(11, 50, 30, 3, 50);
        let v: Vec<f64> = (0..p.slots).map(|i| (i as f64 * 0.37).sin()).collect();
        let pt = p.encode(&v, 3, p.scale);
        close(&p.decode(&pt, p.scale), &v, 1e-6);
    }

    #[test]
    fn encrypt_add_mul_rescale() {
        let (p, sk, pk, ek, mut rng) = setup();
        let a: Vec<f64> = (0..p.slots).map(|i| (i as f64 * 0.1).cos()).collect();
        let b: Vec<f64> = (0..p.slots).map(|i| 1.0 - i as f64 / p.slots as f64).collect();
        let ca = p.encrypt(&pk, &p.encode(&a, 3, p.scale), 3, p.scale, &mut rng);
        let cb = p.encrypt(&pk, &p.encode(&b, 3, p.scale), 3, p.scale, &mut rng);
        close(&p.decrypt_decode(&sk, &ca), &a, 1e-4);
        let sum = p.add(&ca, &cb);
        close(&p.decrypt_decode(&sk, &sum), &a.iter().zip(&b).map(|(x, y)| x + y).collect::<Vec<_>>(), 1e-4);
        let prod = p.rescale(&p.mul(&ca, &cb, &ek));
        assert_eq!(prod.level, 2);
        close(&p.decrypt_decode(&sk, &prod), &a.iter().zip(&b).map(|(x, y)| x * y).collect::<Vec<_>>(), 1e-3);
        // depth 3: ((a·b)^2)^2 all the way down to q0
        let sq = p.rescale(&p.square(&prod, &ek));
        let sq2 = p.rescale(&p.square(&sq, &ek));
        assert_eq!(sq2.level, 0);
        close(&p.decrypt_decode(&sk, &sq2), &a.iter().zip(&b).map(|(x, y)| (x * y).powi(4)).collect::<Vec<_>>(), 1e-2);
    }

    #[test]
    fn wire_format_roundtrips() {
        let (p, sk, pk, ek, mut rng) = setup();
        let v: Vec<f64> = (0..p.slots).map(|i| (i % 9) as f64 / 9.0).collect();
        let c = p.encrypt(&pk, &p.encode(&v, 3, p.scale), 3, p.scale, &mut rng);
        let bytes = p.ciphertext_to_bytes(&c);
        let c2 = p.ciphertext_from_bytes(&bytes);
        assert_eq!(c2.c0, c.c0);
        assert_eq!(c2.c1, c.c1);
        let ek2 = p.eval_keys_from_bytes(&p.eval_keys_to_bytes(&ek));
        // keys rebuilt from their seeds work exactly like the originals
        let r1 = p.decrypt_decode(&sk, &p.rotate(&c2, 5, &ek2));
        close(&r1, &(0..p.slots).map(|i| v[(i + 5) % p.slots]).collect::<Vec<_>>(), 1e-3);
        let m = p.rescale(&p.mul(&c2, &c2, &ek2));
        close(&p.decrypt_decode(&sk, &m), &v.iter().map(|x| x * x).collect::<Vec<_>>(), 1e-3);
    }

    #[test]
    fn rotations_move_slots() {
        let (p, sk, pk, ek, mut rng) = setup();
        let v: Vec<f64> = (0..p.slots).map(|i| i as f64 / 100.0).collect();
        let c = p.encrypt(&pk, &p.encode(&v, 3, p.scale), 3, p.scale, &mut rng);
        for r in [1i64, 5, -3] {
            let out = p.decrypt_decode(&sk, &p.rotate(&c, r, &ek));
            let want: Vec<f64> = (0..p.slots).map(|i| v[(i as i64 + r).rem_euclid(p.slots as i64) as usize]).collect();
            close(&out, &want, 1e-3);
        }
        // rotation also works lower in the modulus chain
        let low = p.drop_to(&c, 1);
        close(&p.decrypt_decode(&sk, &p.rotate(&low, 1, &ek)), &(0..p.slots).map(|i| v[(i + 1) % p.slots]).collect::<Vec<_>>(), 1e-3);
    }

    #[test]
    fn plaintext_multiply_keeps_scale_exact() {
        let (p, sk, pk, _ek, mut rng) = setup();
        let v: Vec<f64> = (0..p.slots).map(|i| (i % 17) as f64 / 17.0).collect();
        let w: Vec<f64> = (0..p.slots).map(|i| ((i % 5) as f64 - 2.0) / 3.0).collect();
        let c = p.encrypt(&pk, &p.encode(&v, 3, p.scale), 3, p.scale, &mut rng);
        let q3 = p.q[3] as f64;
        let mut acc = None;
        p.mul_plain_acc(&c, &p.encode(&w, 3, q3), q3, &mut acc);
        let r = p.rescale(&acc.unwrap());
        assert_eq!(r.scale, p.scale); // encoded at exactly q3, so rescale restores Δ
        close(&p.decrypt_decode(&sk, &r), &v.iter().zip(&w).map(|(x, y)| x * y).collect::<Vec<_>>(), 1e-4);
    }
}

// ---------------------------------------------------------------- wire format
// Residues mod q are bit-packed at ceil(log2 q) bits each: a level-3 ciphertext
// is 280 KB instead of 512 KB of u64s.

struct BitWriter { out: Vec<u8>, acc: u128, n: u32 }
impl BitWriter {
    fn new() -> Self { BitWriter { out: Vec::new(), acc: 0, n: 0 } }
    fn put(&mut self, v: u64, bits: u32) {
        self.acc |= (v as u128) << self.n;
        self.n += bits;
        while self.n >= 8 { self.out.push(self.acc as u8); self.acc >>= 8; self.n -= 8; }
    }
    fn finish(mut self) -> Vec<u8> { if self.n > 0 { self.out.push(self.acc as u8); } self.out }
}

struct BitReader<'a> { b: &'a [u8], pos: usize, acc: u128, n: u32 }
impl<'a> BitReader<'a> {
    fn new(b: &'a [u8]) -> Self { BitReader { b, pos: 0, acc: 0, n: 0 } }
    fn get(&mut self, bits: u32) -> u64 {
        while self.n < bits { self.acc |= (*self.b.get(self.pos).expect("truncated") as u128) << self.n; self.pos += 1; self.n += 8; }
        let v = (self.acc & ((1u128 << bits) - 1)) as u64;
        self.acc >>= bits;
        self.n -= bits;
        v
    }
}

impl Params {
    fn bits(&self, j: usize) -> u32 { 64 - self.modulus(j).leading_zeros() }

    fn write_poly(&self, w: &mut BitWriter, p: &Poly, moduli: &[usize]) {
        for (k, &j) in moduli.iter().enumerate() { let b = self.bits(j); for &x in &p.r[k] { w.put(x, b); } }
    }

    fn read_poly(&self, r: &mut BitReader, moduli: &[usize]) -> Poly {
        Poly { r: moduli.iter().map(|&j| { let b = self.bits(j); let q = self.modulus(j); (0..self.n).map(|_| { let x = r.get(b); assert!(x < q, "residue out of range"); x }).collect() }).collect() }
    }

    pub fn ciphertext_to_bytes(&self, ct: &Ciphertext) -> Vec<u8> {
        let mut head = vec![ct.level as u8];
        head.extend(ct.scale.to_le_bytes());
        let mut w = BitWriter::new();
        let ml = levels(ct.level);
        self.write_poly(&mut w, &ct.c0, &ml);
        self.write_poly(&mut w, &ct.c1, &ml);
        head.extend(w.finish());
        head
    }

    pub fn ciphertext_from_bytes(&self, b: &[u8]) -> Ciphertext {
        let level = b[0] as usize;
        assert!(level <= self.max_level(), "bad level");
        let scale = f64::from_le_bytes(b[1..9].try_into().unwrap());
        let mut r = BitReader::new(&b[9..]);
        let ml = levels(level);
        let c0 = self.read_poly(&mut r, &ml);
        let c1 = self.read_poly(&mut r, &ml);
        Ciphertext { c0, c1, level, scale }
    }

    fn write_key(&self, out: &mut Vec<u8>, k: &SwitchKey) {
        out.extend(k.seed);
        let all: Vec<usize> = (0..=self.p_index()).collect();
        let mut w = BitWriter::new();
        for b in &k.b { self.write_poly(&mut w, b, &all); }
        let body = w.finish();
        out.extend((body.len() as u32).to_le_bytes());
        out.extend(body);
    }

    fn read_key(&self, b: &[u8], pos: &mut usize) -> SwitchKey {
        let seed: [u8; 32] = b[*pos..*pos + 32].try_into().unwrap();
        let len = u32::from_le_bytes(b[*pos + 32..*pos + 36].try_into().unwrap()) as usize;
        let mut r = BitReader::new(&b[*pos + 36..*pos + 36 + len]);
        *pos += 36 + len;
        let all: Vec<usize> = (0..=self.p_index()).collect();
        let bs = (0..=self.max_level()).map(|_| self.read_poly(&mut r, &all)).collect();
        let mut arng = ChaCha20::from_seed(seed);
        let as_ = (0..=self.max_level()).map(|_| self.sample_uniform(&mut arng, &all)).collect();
        SwitchKey { b: bs, a: as_, seed }
    }

    pub fn eval_keys_to_bytes(&self, ek: &EvalKeys) -> Vec<u8> {
        let mut out = vec![ek.galois.len() as u8];
        self.write_key(&mut out, &ek.relin);
        for (r, k) in &ek.galois { out.extend(r.to_le_bytes()); self.write_key(&mut out, k); }
        out
    }

    pub fn eval_keys_from_bytes(&self, b: &[u8]) -> EvalKeys {
        let n = b[0] as usize;
        let mut pos = 1;
        let relin = self.read_key(b, &mut pos);
        let galois = (0..n).map(|_| {
            let r = i64::from_le_bytes(b[pos..pos + 8].try_into().unwrap());
            pos += 8;
            (r, self.read_key(b, &mut pos))
        }).collect();
        EvalKeys { relin, galois }
    }
}
