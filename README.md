# tiny-lm-rs

A Rust/WebAssembly port of [tiny-lm](../tiny-lm/index.html) — a tiny GPT that trains
live in the browser. The original is plain JavaScript with a tape-based autograd
engine; this version is Rust compiled to WASM with hand-written, layer-by-layer
backpropagation (no autograd tape). The UI is unchanged from the original.

## What's inside

- `src/model.rs` — the whole model: token/position embeddings (tied head),
  pre-norm LayerNorm, causal multi-head self-attention, GELU MLP, mean
  cross-entropy, AdamW (β 0.9/0.95, weight decay 0.01 on weights only, grad
  clip 1.0). Every gradient is written out by hand and verified by a
  finite-difference check that runs at startup.
- `src/lib.rs` — training engine (batching, LR warmup + cosine schedule,
  validation, temperature sampling, internals visualisation data: attention
  matrices, embedding PCA, weight crops, drift) and the `wasm-bindgen` API.
- `www-src/shim.js` — a small JS shim that replaces the original Web Worker
  with direct WASM calls, speaking the exact message protocol the page expects.
- `www/index.html` — the original page, minus the worker, plus the shim.
- `tests/` — native tests, including one that runs the full flow on the real
  corpus dumped from the original page.

## Build & run

```sh
wasm-pack build --target web --release
rm -rf www/pkg && cp -r pkg www/pkg
cd www && python3 -m http.server 8766
# open http://localhost:8766
```

Native tests (fast iteration, no browser):

```sh
cargo test --release
```

## Verified

- Gradient check: 48 finite-difference probes, max relative error ~2.6e-4
  (runs in the browser at startup, same as the original).
- Training: loss falls from ~4.7 to ~2.5 within the first ~50 steps at
  ~2.2k letters/sec; loss chart, attention heatmap, embedding PCA and weight
  visualisations all render.
- Presets: 2L·64D (~108k params), 3L·96D, 4L·128D — switch with the size
  slider and Reset, as in the original.

## License

MIT (same as the original).
