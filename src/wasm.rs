//! The client, compiled to WebAssembly: key generation, encryption and
//! decryption all happen in the browser. The secret key never leaves the page.
use crate::ckks::{Params, PublicKey, SecretKey};
use crate::model::{pack, params, unpack, ROTATIONS};
use crate::rng::ChaCha20;
use std::cell::RefCell;

struct Client {
    p: Params,
    sk: SecretKey,
    pk: PublicKey,
    rng: ChaCha20,
    eval_keys: Vec<u8>,
    out: Vec<u8>,
    logits: [f64; 10],
}

thread_local! {
    static CLIENT: RefCell<Option<Client>> = const { RefCell::new(None) };
    static INBOX: RefCell<Vec<u8>> = const { RefCell::new(Vec::new()) };
}

/// Scratch buffer the page writes inputs into (seed, pixels, ciphertexts).
#[unsafe(no_mangle)]
pub extern "C" fn bf_inbox(len: usize) -> *mut u8 {
    INBOX.with(|b| { let mut b = b.borrow_mut(); b.clear(); b.resize(len, 0); b.as_mut_ptr() })
}

/// Generate a key pair and evaluation keys from 32 random bytes in the inbox.
#[unsafe(no_mangle)]
pub extern "C" fn bf_keygen() -> usize {
    let seed: [u8; 32] = INBOX.with(|b| b.borrow()[..32].try_into().unwrap());
    let p = params();
    let mut rng = ChaCha20::from_seed(seed);
    let (sk, pk) = p.keygen(&mut rng);
    let ek = p.eval_keys(&sk, &ROTATIONS, &mut rng);
    let eval_keys = p.eval_keys_to_bytes(&ek);
    let n = eval_keys.len();
    CLIENT.with(|c| *c.borrow_mut() = Some(Client { p, sk, pk, rng, eval_keys, out: Vec::new(), logits: [0.0; 10] }));
    n
}

#[unsafe(no_mangle)]
pub extern "C" fn bf_eval_keys() -> *const u8 { CLIENT.with(|c| c.borrow().as_ref().unwrap().eval_keys.as_ptr()) }

/// Encrypt the 784 f32 pixels in the inbox; returns the ciphertext length (read it at bf_out).
#[unsafe(no_mangle)]
pub extern "C" fn bf_encrypt() -> usize {
    let px: Vec<f32> = INBOX.with(|b| b.borrow()[..784 * 4].chunks_exact(4).map(|c| f32::from_le_bytes(c.try_into().unwrap())).collect());
    CLIENT.with(|c| {
        let mut c = c.borrow_mut();
        let cl = c.as_mut().unwrap();
        let p = &cl.p;
        let pt = p.encode(&pack(&[&px], p.slots), p.max_level(), p.scale);
        let ct = p.encrypt(&cl.pk, &pt, p.max_level(), p.scale, &mut cl.rng);
        cl.out = p.ciphertext_to_bytes(&ct);
        cl.out.len()
    })
}

#[unsafe(no_mangle)]
pub extern "C" fn bf_out() -> *const u8 { CLIENT.with(|c| c.borrow().as_ref().unwrap().out.as_ptr()) }

/// Decrypt the result ciphertext in the inbox; returns a pointer to 10 f64 logits.
#[unsafe(no_mangle)]
pub extern "C" fn bf_decrypt() -> *const f64 {
    let bytes = INBOX.with(|b| b.borrow().clone());
    CLIENT.with(|c| {
        let mut c = c.borrow_mut();
        let cl = c.as_mut().unwrap();
        let ct = cl.p.ciphertext_from_bytes(&bytes);
        let slots = cl.p.decrypt_decode(&cl.sk, &ct);
        cl.logits = unpack(&slots, 1)[0];
        cl.logits.as_ptr()
    })
}
