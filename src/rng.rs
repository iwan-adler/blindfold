//! ChaCha20 as a cryptographically secure random generator, plus the three
//! distributions CKKS needs: uniform mod q, ternary secrets, and small Gaussian errors.

pub struct ChaCha20 {
    key: [u32; 8],
    nonce: [u32; 3],
    counter: u32,
    buf: [u32; 16],
    pos: usize,
}

#[inline(always)]
fn qr(s: &mut [u32; 16], a: usize, b: usize, c: usize, d: usize) {
    s[a] = s[a].wrapping_add(s[b]); s[d] ^= s[a]; s[d] = s[d].rotate_left(16);
    s[c] = s[c].wrapping_add(s[d]); s[b] ^= s[c]; s[b] = s[b].rotate_left(12);
    s[a] = s[a].wrapping_add(s[b]); s[d] ^= s[a]; s[d] = s[d].rotate_left(8);
    s[c] = s[c].wrapping_add(s[d]); s[b] ^= s[c]; s[b] = s[b].rotate_left(7);
}

impl ChaCha20 {
    pub fn from_seed(seed: [u8; 32]) -> ChaCha20 {
        let mut key = [0u32; 8];
        for i in 0..8 { key[i] = u32::from_le_bytes(seed[4 * i..4 * i + 4].try_into().unwrap()); }
        ChaCha20 { key, nonce: [0; 3], counter: 0, buf: [0; 16], pos: 16 }
    }

    /// Seeded from the operating system (native builds only).
    #[cfg(not(target_arch = "wasm32"))]
    pub fn from_os() -> ChaCha20 {
        use std::io::Read;
        let mut seed = [0u8; 32];
        std::fs::File::open("/dev/urandom").and_then(|mut f| f.read_exact(&mut seed)).expect("no OS randomness");
        ChaCha20::from_seed(seed)
    }

    fn block(&mut self) {
        let mut s = [0x61707865, 0x3320646e, 0x79622d32, 0x6b206574,
            self.key[0], self.key[1], self.key[2], self.key[3], self.key[4], self.key[5], self.key[6], self.key[7],
            self.counter, self.nonce[0], self.nonce[1], self.nonce[2]];
        let init = s;
        for _ in 0..10 {
            qr(&mut s, 0, 4, 8, 12); qr(&mut s, 1, 5, 9, 13); qr(&mut s, 2, 6, 10, 14); qr(&mut s, 3, 7, 11, 15);
            qr(&mut s, 0, 5, 10, 15); qr(&mut s, 1, 6, 11, 12); qr(&mut s, 2, 7, 8, 13); qr(&mut s, 3, 4, 9, 14);
        }
        for i in 0..16 { self.buf[i] = s[i].wrapping_add(init[i]); }
        self.counter = self.counter.wrapping_add(1);
        if self.counter == 0 { self.nonce[0] = self.nonce[0].wrapping_add(1); }
        self.pos = 0;
    }

    pub fn next_u32(&mut self) -> u32 {
        if self.pos == 16 { self.block(); }
        self.pos += 1;
        self.buf[self.pos - 1]
    }

    pub fn next_u64(&mut self) -> u64 { (self.next_u32() as u64) << 32 | self.next_u32() as u64 }

    /// Uniform in [0, q) by rejection (no modulo bias).
    pub fn uniform(&mut self, q: u64) -> u64 {
        let bits = 64 - q.leading_zeros();
        let mask = if bits == 64 { u64::MAX } else { (1u64 << bits) - 1 };
        loop {
            let x = self.next_u64() & mask;
            if x < q { return x; }
        }
    }

    pub fn f64(&mut self) -> f64 { (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64 }

    /// -1, 0 or 1 with probability 1/3 each.
    pub fn ternary(&mut self) -> i64 {
        loop {
            let x = self.next_u32() & 3;
            if x < 3 { return x as i64 - 1; }
        }
    }

    /// Rounded Gaussian with standard deviation sigma, cut off at 6 sigma.
    pub fn gaussian(&mut self, sigma: f64) -> i64 {
        loop {
            let (u1, u2) = (self.f64().max(1e-300), self.f64());
            let z = (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos() * sigma;
            if z.abs() <= 6.0 * sigma { return z.round() as i64; }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chacha20_rfc8439_block() {
        // RFC 8439 §2.3.2 test vector
        let mut key = [0u8; 32];
        for (i, k) in key.iter_mut().enumerate() { *k = i as u8; }
        let mut c = ChaCha20::from_seed(key);
        c.counter = 1;
        c.nonce = [0x09000000, 0x4a000000, 0x00000000];
        assert_eq!(c.next_u32(), 0xe4e7f110);
        assert_eq!(c.next_u32(), 0x15593bd1);
    }

    #[test]
    fn distributions() {
        let mut r = ChaCha20::from_seed([7; 32]);
        let g: Vec<i64> = (0..20000).map(|_| r.gaussian(3.2)).collect();
        let var = g.iter().map(|x| (*x * *x) as f64).sum::<f64>() / g.len() as f64;
        assert!((var.sqrt() - 3.2).abs() < 0.1);
        let t: i64 = (0..30000).map(|_| r.ternary()).sum();
        assert!(t.abs() < 600);
    }
}
