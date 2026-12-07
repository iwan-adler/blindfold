use blindfold::ckks::Params;
use blindfold::model::*;
use blindfold::rng::ChaCha20;
use blindfold::mnist;
use std::time::Instant;

fn argmax(v: &[f64]) -> usize { (0..v.len()).max_by(|&a, &b| v[a].partial_cmp(&v[b]).unwrap()).unwrap() }

fn bench(n: usize) {
    let p: Params = params();
    let w = Weights::from_bytes(&std::fs::read("model/mlp.bin").expect("run tools/train.py first"));
    let imgs = mnist::images(&std::fs::read("data/t10k-images-idx3-ubyte").unwrap());
    let labels = mnist::labels(&std::fs::read("data/t10k-labels-idx1-ubyte").unwrap());
    let mut rng = ChaCha20::from_os();
    println!("CKKS N={} slots={} log2(PQ)={:.0} levels={}", p.n, p.slots, p.log_qp(), p.max_level());
    let t = Instant::now();
    let (sk, pk, ek) = keys(&p, &mut rng);
    println!("keygen {:.2}s", t.elapsed().as_secs_f64());
    let t = Instant::now();
    let model = EncryptedModel::new(&p, &w);
    println!("encode weights {:.2}s", t.elapsed().as_secs_f64());
    let (mut ok_enc, mut ok_plain, mut agree, mut max_err) = (0, 0, 0, 0f64);
    let (mut t_enc, mut t_inf, mut t_dec) = (0.0, 0.0, 0.0);
    let mut i = 0;
    while i < n {
        let batch: Vec<&[f32]> = imgs[i..(i + 2).min(n)].iter().map(|v| v.as_slice()).collect();
        let t = Instant::now();
        let ct = p.encrypt(&pk, &p.encode(&pack(&batch, p.slots), p.max_level(), p.scale), p.max_level(), p.scale, &mut rng);
        t_enc += t.elapsed().as_secs_f64();
        let t = Instant::now();
        let out = model.infer(&p, &ct, &ek);
        t_inf += t.elapsed().as_secs_f64();
        let t = Instant::now();
        let res = unpack(&p.decrypt_decode(&sk, &out), batch.len());
        t_dec += t.elapsed().as_secs_f64();
        for (k, logits) in res.iter().enumerate() {
            let plain = w.plain(batch[k]);
            for o in 0..OUT { max_err = max_err.max((logits[o] - plain[o]).abs()); }
            let (pe, pp) = (argmax(logits), argmax(&plain));
            ok_enc += (pe == labels[i + k] as usize) as usize;
            ok_plain += (pp == labels[i + k] as usize) as usize;
            agree += (pe == pp) as usize;
        }
        i += batch.len();
        if i % 200 == 0 { eprintln!("  {i}/{n}: encrypted acc {:.4}", ok_enc as f64 / i as f64); }
    }
    let nb = (n + 1) / 2;
    println!("images {n}: encrypted accuracy {:.4}, plaintext accuracy {:.4}, same prediction {}/{}, max |logit error| {:.2e}",
        ok_enc as f64 / n as f64, ok_plain as f64 / n as f64, agree, n, max_err);
    println!("per ciphertext (2 images): encrypt {:.1} ms, server inference {:.0} ms, decrypt {:.1} ms",
        1e3 * t_enc / nb as f64, 1e3 * t_inf / nb as f64, 1e3 * t_dec / nb as f64);
    if agree != n { std::process::exit(1); }
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    match args.get(1).map(|s| s.as_str()) {
        Some("bench") => bench(args.get(2).and_then(|s| s.parse().ok()).unwrap_or(100)),
        Some("serve") => blindfold::server::serve(args.get(2).map(|s| s.as_str()).unwrap_or("127.0.0.1:8000"),
            &std::fs::read("model/mlp.bin").expect("model/mlp.bin missing"), "web"),
        _ => eprintln!("usage:\n  blindfold bench [images]     encrypted vs plaintext accuracy on MNIST test images\n  blindfold serve [addr]       web demo: draw a digit, the server classifies it encrypted"),
    }
}
