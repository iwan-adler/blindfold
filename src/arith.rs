//! Modular arithmetic on word-sized primes, prime search, and the negacyclic NTT
//! that makes polynomial multiplication in Z_q[X]/(X^N + 1) cost O(N log N).

#[inline(always)]
pub fn mul_mod(a: u64, b: u64, q: u64) -> u64 {
    ((a as u128 * b as u128) % q as u128) as u64
}

/// Precomputed Shoup companion of a fixed multiplier w: floor(w · 2^64 / q).
#[inline(always)]
pub fn shoup(w: u64, q: u64) -> u64 { (((w as u128) << 64) / q as u128) as u64 }

/// a·w mod q using w's Shoup companion: one high multiply, no division.
#[inline(always)]
pub fn mul_shoup(a: u64, w: u64, ws: u64, q: u64) -> u64 {
    let qhat = ((a as u128 * ws as u128) >> 64) as u64;
    let r = a.wrapping_mul(w).wrapping_sub(qhat.wrapping_mul(q));
    r.min(r.wrapping_sub(q))
}

/// Barrett constants for q: (mu, k) with k = bit length and mu = floor(2^(2k) / q).
pub fn barrett(q: u64) -> (u64, u32) {
    let k = 64 - q.leading_zeros();
    ((((1u128) << (2 * k)) / q as u128) as u64, k)
}

/// a·b mod q for a, b < q < 2^62 with Barrett reduction.
#[inline(always)]
pub fn mul_mod_b(a: u64, b: u64, q: u64, mu: u64, k: u32) -> u64 {
    let x = a as u128 * b as u128;
    let qhat = (((x >> (k - 1)) * mu as u128) >> (k + 1)) as u64;
    let r = (x as u64).wrapping_sub(qhat.wrapping_mul(q)); // in [0, 3q)
    let r = r.min(r.wrapping_sub(q));
    r.min(r.wrapping_sub(q))
}

/// a·b mod q for q < 2^50, without a 128-bit division: estimate the quotient in
/// floating point, then correct the (exact, wrapping) 64-bit remainder by ±q.
#[inline(always)]
pub fn mul_mod_f(a: u64, b: u64, q: u64, qinv: f64) -> u64 {
    let quot = (a as f64 * b as f64 * qinv) as u64;
    let r = a.wrapping_mul(b).wrapping_sub(quot.wrapping_mul(q)) as i64;
    let q = q as i64;
    let r = if r < 0 { r + q } else if r >= q { r - q } else { r };
    r as u64
}

#[inline(always)]
pub fn add_mod(a: u64, b: u64, q: u64) -> u64 {
    // branchless: on random residues a branch here mispredicts half the time
    let s = a + b;
    s.min(s.wrapping_sub(q))
}

#[inline(always)]
pub fn sub_mod(a: u64, b: u64, q: u64) -> u64 {
    let d = a.wrapping_sub(b);
    d.min(d.wrapping_add(q))
}

pub fn pow_mod(mut a: u64, mut e: u64, q: u64) -> u64 {
    let mut r = 1u64;
    a %= q;
    while e > 0 {
        if e & 1 == 1 { r = mul_mod(r, a, q); }
        a = mul_mod(a, a, q);
        e >>= 1;
    }
    r
}

pub fn inv_mod(a: u64, q: u64) -> u64 {
    pow_mod(a, q - 2, q) // q is prime
}

/// Deterministic Miller–Rabin for all 64-bit integers.
pub fn is_prime(n: u64) -> bool {
    if n < 2 { return false; }
    for p in [2u64, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37] {
        if n % p == 0 { return n == p; }
    }
    let (mut d, mut s) = (n - 1, 0);
    while d % 2 == 0 { d /= 2; s += 1; }
    'witness: for a in [2u64, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37] {
        let mut x = pow_mod(a, d, n);
        if x == 1 || x == n - 1 { continue; }
        for _ in 1..s {
            x = mul_mod(x, x, n);
            if x == n - 1 { continue 'witness; }
        }
        return false;
    }
    true
}

/// `count` distinct primes q ≡ 1 (mod 2N) just below 2^bits, skipping `avoid`.
pub fn ntt_primes(bits: u32, n: usize, count: usize, avoid: &[u64]) -> Vec<u64> {
    let m = 2 * n as u64;
    let mut q = ((1u64 << bits) / m) * m + 1;
    let mut out = Vec::new();
    while out.len() < count {
        q -= m;
        if is_prime(q) && !avoid.contains(&q) { out.push(q); }
    }
    out
}

/// A primitive 2N-th root of unity mod q.
fn primitive_root_2n(q: u64, n: usize) -> u64 {
    let m = 2 * n as u64;
    // find a generator-ish element g whose (q-1)/m power has order exactly m
    for g in 2..q {
        let r = pow_mod(g, (q - 1) / m, q);
        if pow_mod(r, n as u64, q) == q - 1 { return r; }
    }
    unreachable!()
}

fn bit_reverse(mut x: usize, bits: u32) -> usize {
    let mut r = 0;
    for _ in 0..bits { r = (r << 1) | (x & 1); x >>= 1; }
    r
}

/// Precomputed tables for the negacyclic NTT modulo one prime.
#[derive(Clone)]
pub struct Ntt {
    pub q: u64,
    pub n: usize,
    psi_rev: Vec<u64>,      // powers of psi in bit-reversed order
    psi_inv_rev: Vec<u64>,
    psi_rev_s: Vec<u64>,    // their Shoup companions
    psi_inv_rev_s: Vec<u64>,
    n_inv_s: u64,
    n_inv: u64,
}

impl Ntt {
    pub fn new(q: u64, n: usize) -> Ntt {
        let psi = primitive_root_2n(q, n);
        let psi_inv = inv_mod(psi, q);
        let bits = n.trailing_zeros();
        let mut psi_rev = vec![0; n];
        let mut psi_inv_rev = vec![0; n];
        let (mut p, mut pi) = (1u64, 1u64);
        for i in 0..n {
            let r = bit_reverse(i, bits);
            psi_rev[r] = p;
            psi_inv_rev[r] = pi;
            p = mul_mod(p, psi, q);
            pi = mul_mod(pi, psi_inv, q);
        }
        assert!(q < 1 << 50, "fast mulmod needs q < 2^50");
        let psi_rev_s = psi_rev.iter().map(|&w| shoup(w, q)).collect();
        let psi_inv_rev_s = psi_inv_rev.iter().map(|&w| shoup(w, q)).collect();
        let n_inv = inv_mod(n as u64, q);
        Ntt { q, n, psi_rev, psi_inv_rev, psi_rev_s, psi_inv_rev_s, n_inv, n_inv_s: shoup(n_inv, q) }
    }

    /// In-place forward transform (coefficients -> evaluations at odd powers of psi),
    /// output in bit-reversed order. Cooley–Tukey with the negacyclic twist merged in.
    pub fn forward(&self, a: &mut [u64]) {
        let q = self.q;
        let mut t = self.n;
        let mut m = 1;
        while m < self.n {
            t >>= 1;
            for i in 0..m {
                let (s, ss) = (self.psi_rev[m + i], self.psi_rev_s[m + i]);
                let j1 = 2 * i * t;
                let (lo, hi) = a[j1..j1 + 2 * t].split_at_mut(t);
                for (x, y) in lo.iter_mut().zip(hi.iter_mut()) {
                    let u = *x;
                    let v = mul_shoup(*y, s, ss, q);
                    *x = add_mod(u, v, q);
                    *y = sub_mod(u, v, q);
                }
            }
            m <<= 1;
        }
    }

    /// In-place inverse transform (Gentleman–Sande).
    pub fn inverse(&self, a: &mut [u64]) {
        let q = self.q;
        let mut t = 1;
        let mut m = self.n;
        while m > 1 {
            let h = m >> 1;
            let mut j1 = 0;
            for i in 0..h {
                let (s, ss) = (self.psi_inv_rev[h + i], self.psi_inv_rev_s[h + i]);
                let (lo, hi) = a[j1..j1 + 2 * t].split_at_mut(t);
                for (x, y) in lo.iter_mut().zip(hi.iter_mut()) {
                    let (u, v) = (*x, *y);
                    *x = add_mod(u, v, q);
                    *y = mul_shoup(sub_mod(u, v, q), s, ss, q);
                }
                j1 += 2 * t;
            }
            t <<= 1;
            m = h;
        }
        for x in a.iter_mut() { *x = mul_shoup(*x, self.n_inv, self.n_inv_s, q); }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn negacyclic_schoolbook(a: &[u64], b: &[u64], q: u64) -> Vec<u64> {
        let n = a.len();
        let mut c = vec![0u64; n];
        for i in 0..n {
            for j in 0..n {
                let p = mul_mod(a[i], b[j], q);
                if i + j < n { c[i + j] = add_mod(c[i + j], p, q); } else { c[i + j - n] = sub_mod(c[i + j - n], p, q); }
            }
        }
        c
    }

    #[test]
    fn fast_mulmod_matches_u128() {
        let q = ntt_primes(50, 8192, 1, &[])[0];
        let mut x = 12345u64;
        for _ in 0..100000 {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
            let (a, b) = (x % q, (x >> 7) % q);
            assert_eq!(mul_mod_f(a, b, q, 1.0 / q as f64), mul_mod(a, b, q));
        }
        assert_eq!(mul_mod_f(q - 1, q - 1, q, 1.0 / q as f64), 1);
        for q in [q, ntt_primes(30, 8192, 1, &[])[0]] {
            let (mu, k) = barrett(q);
            for i in 0..100000u64 {
                let (a, b) = (i.wrapping_mul(0x9e3779b97f4a7c15) % q, (i * 7 + 3) % q);
                assert_eq!(mul_mod_b(a, b, q, mu, k), mul_mod(a, b, q));
                assert_eq!(mul_shoup(a, b, shoup(b, q), q), mul_mod(a, b, q));
            }
        }
    }

    #[test]
    fn primes_are_ntt_friendly() {
        for q in ntt_primes(50, 8192, 3, &[]) {
            assert!(is_prime(q) && q % 16384 == 1 && q < 1 << 50);
        }
    }

    #[test]
    fn ntt_multiplies_mod_x_n_plus_1() {
        let n = 64;
        let q = ntt_primes(30, n, 1, &[])[0];
        let t = Ntt::new(q, n);
        let a: Vec<u64> = (0..n as u64).map(|i| (i * 7919 + 3) % q).collect();
        let b: Vec<u64> = (0..n as u64).map(|i| (i * i * 104729 + 11) % q).collect();
        let want = negacyclic_schoolbook(&a, &b, q);
        let (mut fa, mut fb) = (a.clone(), b.clone());
        t.forward(&mut fa);
        t.forward(&mut fb);
        let mut c: Vec<u64> = fa.iter().zip(&fb).map(|(x, y)| mul_mod(*x, *y, q)).collect();
        t.inverse(&mut c);
        assert_eq!(c, want);
        let mut back = fa.clone();
        t.inverse(&mut back);
        assert_eq!(back, a);
    }
}
