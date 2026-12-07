//! The untrusted server: a tiny HTTP/1.1 server (std only) that runs the
//! network on ciphertexts. It holds evaluation keys, which allow computing on
//! encrypted data but not decrypting it.
use crate::ckks::{EvalKeys, Params};
use crate::model::{params, EncryptedModel, Weights};
use crate::rng::ChaCha20;
use std::collections::HashMap;
use std::io::{BufRead, BufReader, Read, Write};
use std::net::{TcpListener, TcpStream};
use std::sync::{Arc, Mutex};
use std::time::Instant;

struct State {
    p: Params,
    model: EncryptedModel,
    sessions: Mutex<HashMap<String, Arc<EvalKeys>>>,
    rng: Mutex<ChaCha20>,
    web: String,
}

pub fn serve(addr: &str, weights: &[u8], web_dir: &str) {
    let p = params();
    let model = EncryptedModel::new(&p, &Weights::from_bytes(weights));
    let st = Arc::new(State { p, model, sessions: Mutex::new(HashMap::new()), rng: Mutex::new(ChaCha20::from_os()), web: web_dir.into() });
    let l = TcpListener::bind(addr).expect("bind");
    println!("blindfold server on http://{addr}  (the server never sees an image or a prediction)");
    for s in l.incoming().flatten() {
        let st = st.clone();
        std::thread::spawn(move || { let _ = handle(&st, s); });
    }
}

fn respond(s: &mut TcpStream, code: &str, ctype: &str, body: &[u8], extra: &str) -> std::io::Result<()> {
    write!(s, "HTTP/1.1 {code}\r\nContent-Type: {ctype}\r\nContent-Length: {}\r\nCache-Control: no-store\r\n{extra}Connection: close\r\n\r\n", body.len())?;
    s.write_all(body)
}

fn handle(st: &State, mut s: TcpStream) -> std::io::Result<()> {
    let mut r = BufReader::new(s.try_clone()?);
    let mut line = String::new();
    r.read_line(&mut line)?;
    let parts: Vec<&str> = line.split_whitespace().collect();
    if parts.len() < 2 { return Ok(()); }
    let (method, path) = (parts[0].to_string(), parts[1].to_string());
    let mut len = 0usize;
    loop {
        let mut h = String::new();
        r.read_line(&mut h)?;
        if h.trim().is_empty() { break; }
        if let Some((k, v)) = h.split_once(':') { if k.eq_ignore_ascii_case("content-length") { len = v.trim().parse().unwrap_or(0); } }
    }
    if len > 64 << 20 { return respond(&mut s, "413 Too Large", "text/plain", b"too large", ""); }
    let mut body = vec![0u8; len];
    r.read_exact(&mut body)?;
    match (method.as_str(), path.as_str()) {
        ("GET", "/") => file(&mut s, &format!("{}/index.html", st.web), "text/html; charset=utf-8"),
        ("GET", "/blindfold.wasm") => file(&mut s, &format!("{}/blindfold.wasm", st.web), "application/wasm"),
        ("POST", "/api/keys") => {
            let t = Instant::now();
            let ek = std::panic::catch_unwind(|| st.p.eval_keys_from_bytes(&body));
            let Ok(ek) = ek else { return respond(&mut s, "400 Bad Request", "text/plain", b"bad keys", ""); };
            let id = format!("{:016x}", st.rng.lock().unwrap().next_u64());
            st.sessions.lock().unwrap().insert(id.clone(), Arc::new(ek));
            println!("session {id}: received {:.1} MB of evaluation keys ({:.0} ms to load)", len as f64 / 1e6, t.elapsed().as_secs_f64() * 1e3);
            respond(&mut s, "200 OK", "text/plain", id.as_bytes(), "")
        }
        ("POST", p) if p.starts_with("/api/infer/") => {
            let id = &p["/api/infer/".len()..];
            let Some(ek) = st.sessions.lock().unwrap().get(id).cloned() else { return respond(&mut s, "404 Not Found", "text/plain", b"unknown session", ""); };
            let ct = std::panic::catch_unwind(|| st.p.ciphertext_from_bytes(&body));
            let Ok(ct) = ct else { return respond(&mut s, "400 Bad Request", "text/plain", b"bad ciphertext", ""); };
            if ct.level != st.p.max_level() { return respond(&mut s, "400 Bad Request", "text/plain", b"ciphertext must be fresh", ""); }
            let t = Instant::now();
            let out = st.model.infer(&st.p, &ct, &ek);
            let ms = t.elapsed().as_secs_f64() * 1e3;
            let bytes = st.p.ciphertext_to_bytes(&out);
            let hex: String = body[9..25].iter().map(|b| format!("{b:02x}")).collect();
            println!("session {id}: ciphertext {:.0} KB in ({hex}...), inference {ms:.0} ms, {:.0} KB out", len as f64 / 1e3, bytes.len() as f64 / 1e3);
            respond(&mut s, "200 OK", "application/octet-stream", &bytes, &format!("X-Server-Ms: {ms:.0}\r\nAccess-Control-Expose-Headers: X-Server-Ms\r\n"))
        }
        _ => respond(&mut s, "404 Not Found", "text/plain", b"not found", ""),
    }
}

fn file(s: &mut TcpStream, path: &str, ctype: &str) -> std::io::Result<()> {
    match std::fs::read(path) {
        Ok(b) => respond(s, "200 OK", ctype, &b, ""),
        Err(_) => respond(s, "404 Not Found", "text/plain", b"not found (build the wasm client: ./build-web.sh)", ""),
    }
}
