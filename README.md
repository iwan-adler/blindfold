# blindfold

**A neural network that classifies images it cannot see.** Draw a digit in the
browser; it is encrypted there with CKKS homomorphic encryption, the server
runs the whole network on the ciphertext, and only your browser can decrypt the
answer. The secret key never leaves the page.

Everything is written from scratch in Rust with no dependencies: number
theoretic transforms, RNS arithmetic, the CKKS scheme with relinearisation and
rotations, the encrypted matrix-vector products, an HTTP server, and a
WebAssembly client.

![demo](docs/demo.png)

## Results

On all 10,000 MNIST test images, encrypted inference gives **the same
prediction as plaintext inference for 10,000 / 10,000 images**:

| | |
|---|---|
| accuracy, plaintext | 97.70 % |
| accuracy, encrypted | 97.70 % |
| same prediction | 10,000 / 10,000 |
| max logit error from encryption | 2.2 × 10⁻³ |
| encrypt (client) | 4 ms per ciphertext |
| inference (server) | 220 to 250 ms per ciphertext, which holds 2 images |
| decrypt (client) | 0.3 ms |
| key generation in the browser (WASM) | 156 ms |
| evaluation keys uploaded once | 5.4 MB |
| ciphertext up / down | 287 KB / 102 KB |

Server times are on a 4-vCPU cloud VM. Reproduce with
`./fetch-mnist.sh && cargo run --release -- bench 10000`.

## How it works

### The network

`784 → dense(128) → x² → dense(10)`, trained in NumPy (`tools/train.py`).
Homomorphic encryption can only add and multiply, so the activation is a
square instead of ReLU, as in CryptoNets. The trained weights are in
`model/mlp.bin`.

### CKKS

CKKS encrypts a vector of 4,096 real numbers as a pair of polynomials in
`Z_Q[X]/(X^8192 + 1)`. Adding or multiplying ciphertexts adds or multiplies the
vectors slot by slot, with a small error that behaves like fixed-point
rounding. Rotating the slots needs a Galois automorphism followed by a key
switch.

| piece | where |
|---|---|
| NTT with Shoup-precomputed twiddles; branchless Barrett/Shoup modular arithmetic | `arith.rs` |
| ChaCha20 RNG (RFC 8439 test vector), ternary secrets, Gaussian errors | `rng.rs` |
| encoding via the special FFT onto the canonical embedding | `ckks.rs` |
| RNS representation: q0 = 50 bits, 3 × 30-bit primes, special prime P = 50 bits | `ckks.rs` |
| hybrid key switching for relinearisation and rotations, automorphisms applied directly in the NTT domain | `ckks.rs` |
| rescaling (drops one 30-bit prime per multiplication) | `ckks.rs` |
| compact wire format for ciphertexts and keys, with seeded `a` components | `ckks.rs` |

Getting the NTT fast mattered most. A plain `u128 %` multiply-mod made the NTT
555 µs; Shoup multiplication with precomputed quotients and branchless
conditional subtraction brought it to 142 µs.

### Encrypted matrix-vector products

The first layer multiplies a 128 × 784 matrix by an encrypted vector. It uses
the Halevi–Shoup diagonal method: the matrix is split into its generalised
diagonals, and `W·x = Σ_i diag_i ⊙ rot(x, i)`. Done naively that needs
hundreds of rotations, each costing a key switch. Baby-step giant-step cuts it
to 16 baby rotations of the input plus 8 giant rotations of partial sums, and
the giant steps are folded Horner-style so each needs only one rotation key.

Two images share one ciphertext. Each image sits in a 2,048-slot block as
`[x | x]` so that rotations wrap inside the block. The layer costs one plaintext
multiplication level, the square costs one, and the second layer one more: three
30-bit primes, three levels, nothing to spare.

### Security

`N = 8192` with `log2(QP) = 190`. The HomomorphicEncryption.org standard allows
up to 218 bits at N = 8192 for 128-bit security with ternary secrets, so these
parameters sit inside it.

The server sees the evaluation keys and ciphertexts only. Decrypting needs the
secret key, which is generated in the browser by the WebAssembly client and
never sent.

## Run it

```
./fetch-mnist.sh                      # test images for the benchmark
cargo run --release -- bench 1000     # encrypted vs plaintext accuracy and timings
cargo run --release -- serve          # web demo at http://127.0.0.1:8000
cargo test --release
```

The web client (`web/blindfold.wasm`) is prebuilt. Rebuild it with
`./build-web.sh` (needs the `wasm32-unknown-unknown` target). Retrain the model
with `python tools/train.py` (NumPy only).

## Limitations

* **CKKS is approximate.** Results carry a small numerical error (≤ 2.2e-3 on
  the logits here), which never changed a prediction on the test set but could
  in principle flip a near-tie.
* **Small network.** Three multiplicative levels fit one hidden layer. Deeper
  networks need more primes (bigger N for the same security) or
  bootstrapping, which is not implemented.
* **The model is not hidden.** The server knows its own weights; the scheme
  protects the client's input and output, not the model.
* **Semi-honest server.** Nothing proves the server ran the right network.
  It cannot learn the input, but it could return garbage.
* Not constant-time and not audited.
