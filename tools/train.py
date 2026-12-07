"""Train the network that blindfold evaluates on encrypted images.

    784 pixels -> dense(128) -> x^2 -> dense(10)

Homomorphic encryption can only add and multiply, so the activation is a
square instead of ReLU (as in CryptoNets). Squares make training touchier, so
inputs are scaled to [0, 1], weights start small and gradients are clipped.
Writes model/mlp.bin (float32, little endian): W1 [128x784], b1, W2 [10x128], b2.
"""
import os
import struct
import sys

import numpy as np

ROOT = os.path.join(os.path.dirname(__file__), "..")


def idx(name):
    p = os.path.join(ROOT, "data", name)
    with open(p, "rb") as f:
        data = f.read()
    magic, n = struct.unpack(">II", data[:8])
    if magic == 0x803:
        return np.frombuffer(data, np.uint8, offset=16).reshape(n, 784).astype(np.float32) / 255
    return np.frombuffer(data, np.uint8, offset=8).astype(np.int64)


def forward(p, x):
    h = x @ p["W1"].T + p["b1"]
    a = h * h
    return h, a, a @ p["W2"].T + p["b2"]


def main():
    rng = np.random.default_rng(0)
    X, y = idx("train-images-idx3-ubyte"), idx("train-labels-idx1-ubyte")
    Xt, yt = idx("t10k-images-idx3-ubyte"), idx("t10k-labels-idx1-ubyte")
    H = 128
    p = {"W1": rng.normal(0, 0.03, (H, 784)), "b1": np.zeros(H), "W2": rng.normal(0, 0.05, (10, H)), "b2": np.zeros(10)}
    m = {k: np.zeros_like(v) for k, v in p.items()}
    v = {k: np.zeros_like(v) for k, v in p.items()}
    lr, B, epochs, t = 1e-3, 128, int(sys.argv[1]) if len(sys.argv) > 1 else 15, 0
    for ep in range(epochs):
        perm = rng.permutation(len(X))
        for s in range(0, len(X), B):
            idx_b = perm[s:s + B]
            xb, yb = X[idx_b], y[idx_b]
            h, a, z = forward(p, xb)
            z = z - z.max(1, keepdims=True)
            prob = np.exp(z)
            prob /= prob.sum(1, keepdims=True)
            dz = prob
            dz[np.arange(len(yb)), yb] -= 1
            dz /= len(yb)
            g = {"W2": dz.T @ a, "b2": dz.sum(0)}
            dh = (dz @ p["W2"]) * 2 * h
            g["W1"], g["b1"] = dh.T @ xb, dh.sum(0)
            t += 1
            for k in p:  # Adam with gradient clipping
                gk = np.clip(g[k], -1, 1)
                m[k] = 0.9 * m[k] + 0.1 * gk
                v[k] = 0.999 * v[k] + 0.001 * gk * gk
                p[k] -= lr * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-8)
        lr *= 0.8
        acc = (forward(p, Xt)[2].argmax(1) == yt).mean()
        print(f"epoch {ep + 1}: test accuracy {acc:.4f}", flush=True)
    h = Xt @ p["W1"].T + p["b1"]
    print(f"hidden pre-activation range on test set: [{h.min():.2f}, {h.max():.2f}]")
    os.makedirs(os.path.join(ROOT, "model"), exist_ok=True)
    with open(os.path.join(ROOT, "model", "mlp.bin"), "wb") as f:
        for k in ("W1", "b1", "W2", "b2"):
            f.write(p[k].astype("<f4").tobytes())


if __name__ == "__main__":
    main()
