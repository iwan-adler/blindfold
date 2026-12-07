use blindfold::arith::*;
use std::time::Instant;
fn main() {
    let q = ntt_primes(50, 8192, 1, &[])[0];
    let t = Ntt::new(q, 8192);
    let mut a: Vec<u64> = (0..8192u64).map(|i| i * 12345 % q).collect();
    let s = Instant::now();
    for _ in 0..200 { t.forward(&mut a); t.inverse(&mut a); }
    println!("ntt pair {:.1} us", s.elapsed().as_secs_f64() * 1e6 / 200.0);
    let qi = 1.0 / q as f64;
    let s = Instant::now();
    let mut x = 1u64;
    for i in 0..10_000_000u64 { x = mul_mod_f(x ^ i, 0x1234567, q, qi); }
    println!("mul_mod_f {:.2} ns {x}", s.elapsed().as_secs_f64() * 1e9 / 1e7);
    let s = Instant::now();
    for i in 0..10_000_000u64 { x = mul_mod(x ^ i, 0x1234567, q); }
    println!("mul_mod u128 {:.2} ns {x}", s.elapsed().as_secs_f64() * 1e9 / 1e7);
}
