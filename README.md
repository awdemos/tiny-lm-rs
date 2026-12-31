# tiny-lm-rs

[![Sponsor on GitHub](https://img.shields.io/badge/Sponsor-GitHub%20Sponsors-ea4aaa?logo=githubsponsors&logoColor=white)](https://github.com/sponsors/awdemos)

A Rust port of tiny-lm, a small GPT-style language model that trains live in the browser. The model is written in Rust, compiled to WebAssembly (WASM), and driven from the demo page through a small JavaScript shim, so the training loop runs in WASM instead of plain JavaScript.

## What it does

The page trains a tiny transformer on a text corpus while you watch: the loss curve updates, and the attention matrices, embedding projections and weight crops are drawn as training goes on. Sampling uses temperature-controlled generation from the current weights.

The original tiny-lm is plain JavaScript with a tape-based autograd engine, where the framework records operations and replays them backwards to compute gradients. This port drops the tape: every gradient is written out by hand, layer by layer, and checked against a finite-difference estimate (two forward passes that perturb one weight and measure the change in loss) so the hand-written math can be validated at runtime.

## What's inside

- `src/model.rs`: the model itself. Token and position embeddings with a tied output head, pre-norm LayerNorm, causal multi-head self-attention, a GELU (Gaussian Error Linear Unit) MLP, mean cross-entropy loss, and AdamW (learning rate betas 0.9 and 0.95, weight decay 0.01 applied to weights only, gradient clipping at 1.0). The gradient check runs here.
- `src/lib.rs`: the training engine (batching, learning rate warmup followed by a cosine decay schedule, validation, temperature sampling, and the data the page visualises: attention matrices, embedding principal component analysis (PCA), weight crops, weight drift) plus the `wasm-bindgen` API the page calls.
- `www-src/shim.js`: a JavaScript shim that replaces the original Web Worker with direct WASM calls, keeping the message format the page already used.
- `www/index.html`: the demo page, without the worker, loading the shim.
- `tests/`: native (non-browser) tests, including a full training run over the text corpus in `tests/corpus`.

## Build and run

Prerequisites: a Rust toolchain that supports edition 2021 (see `Cargo.toml`), `wasm-pack`, and Python 3 for the static file server. Check `.cargo/config.toml` in the repo root before adding any target flags, since it may already configure the build.

1. Build the crate as a WASM package:

   ```sh
   wasm-pack build --target web --release
   ```

2. Copy the build output into the page directory. `www/index.html` loads the package from `www/pkg`, so this step puts the artifacts where the page expects them:

   ```sh
   rm -rf www/pkg && cp -r pkg www/pkg
   ```

3. Serve the page from the `www` directory (WASM needs to be fetched over HTTP, not opened from the filesystem):

   ```sh
   cd www && python3 -m http.server 8766
   ```

4. Open `http://localhost:8766`.

## Native tests

For fast iteration without a browser:

```sh
cargo test --release
```

These run the model and training code natively, including the gradient check and a training run over the corpus in `tests/corpus`.

## What the checks cover

- Gradient check: the hand-written gradients are compared against finite-difference estimates for a set of probes across the model, and the relative error stays small. This runs in the browser at startup, as in the original.
- Training: loss drops steadily over the first few dozen steps, and the loss chart, attention heatmap, embedding PCA and weight visualisations all render.
- Presets: three model sizes (2 layers x 64 dims, 3 x 96, 4 x 128) selectable with the size slider and Reset, as in the original.

Exact numbers move as the code changes, so read them off a run rather than trusting a figure in this file.

## License

MIT, see [LICENSE](LICENSE).


---

## Related book

**[CUDA Rust in Practice](https://leanpub.com/cuda-rust-in-practice)** by Andrew White: 32 chapters plus 7 appendices on writing SIMT and tensor-core GPU kernels in Rust with cuda-oxide and cuTile-rs: ownership, warps, tiling, GEMM, and fused attention.

Read the free sample and details on [Leanpub](https://leanpub.com/cuda-rust-in-practice). Launch coupon link ($15, 100 copies): https://leanpub.com/cuda-rust-in-practice/c/CR15

All 5 of Andrew White's technical books are also available together in the [Systems and AI Engineering Bundle](https://leanpub.com/b/andrew-white-systems-ai-library) ($45, free samples on each book page).
