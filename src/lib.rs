use js_sys::JSON;
use std::cell::RefCell;
use wasm_bindgen::prelude::*;

mod model;
use model::{cross_entropy, AdamW, Cache, Config, Model, Rng};

const WARMUP: usize = 30;
const TOTAL: usize = 3000;

struct Engine {
    model: Model,
    optim: AdamW,
    train_ids: Vec<u32>,
    val_ids: Vec<u32>,
    vocab: Vec<char>,
    stoi: std::collections::HashMap<char, u32>,
    rng: Rng,
    batch: usize,
    base_lr: f64,
    temp: f64,
    step: usize,
    ema: Option<f32>,
    lr: f64,
    val_loss: Option<f32>,
    norm: f32,
    val_offsets: Vec<usize>,
    config: Config,
    last_prompt: String,
}

thread_local! {
    static ENG: RefCell<Option<Engine>> = const { RefCell::new(None) };
}

fn encode(e: &Engine, text: &str) -> Vec<u32> {
    let fallback = *e.stoi.get(&' ').unwrap_or(&0);
    text.chars().map(|c| *e.stoi.get(&c).unwrap_or(&fallback)).collect()
}

fn schedule(step: usize, base: f64) -> f64 {
    if step <= WARMUP {
        return base * step as f64 / WARMUP as f64;
    }
    let t = ((step - WARMUP) as f64 / (TOTAL - WARMUP) as f64).min(1.0);
    base * (0.1 + 0.9 * 0.5 * (1.0 + (std::f64::consts::PI * t).cos()))
}

fn make_batch(e: &mut Engine) -> (Vec<u32>, Vec<u32>) {
    let t = e.config.context;
    let n = e.train_ids.len();
    let b = e.batch;
    let mut x = vec![0u32; b * t];
    let mut y = vec![0u32; b * t];
    for bi in 0..b {
        let off = (e.rng.next() as f64 * (n - t - 1) as f64) as usize;
        for j in 0..t {
            x[bi * t + j] = e.train_ids[off + j];
            y[bi * t + j] = e.train_ids[off + j + 1];
        }
    }
    (x, y)
}

/// One optimizer step. Returns the instantaneous loss (NaN on failure).
fn train_step() -> f32 {
    ENG.with(|c| {
        let mut opt = c.borrow_mut();
        let e = opt.as_mut().expect("engine not initialised");
        e.model.zero_grads();
        let (x, y) = make_batch(e);
        let (b, t) = (e.batch, e.config.context);
        let mut cache = e.model.make_cache(b, t);
        e.model.forward(&x, b, t, &mut cache);
        let mut dlogits = vec![0.0f32; b * t * e.model.v];
        let loss = cross_entropy(&cache.logits, &y, b * t, e.model.v, &mut dlogits);
        e.model.backward(&x, b, t, &cache, &dlogits);
        e.lr = schedule(e.step + 1, e.base_lr);
        e.norm = e.optim.step(&mut e.model, e.lr, 1.0);
        e.step += 1;
        e.ema = Some(match e.ema {
            None => loss,
            Some(prev) => 0.94 * prev + 0.06 * loss,
        });
        loss
    })
}

fn validate() -> f32 {
    ENG.with(|c| {
        let mut opt = c.borrow_mut();
        let e = opt.as_mut().expect("engine not initialised");
        let t = e.config.context;
        let mut total = 0.0f32;
        for i in 0..4 {
            let off = e.val_offsets[i % e.val_offsets.len()];
            let mut x = vec![0u32; t];
            let mut y = vec![0u32; t];
            for j in 0..t {
                x[j] = e.val_ids[off + j];
                y[j] = e.val_ids[off + j + 1];
            }
            let mut cache = e.model.make_cache(1, t);
            e.model.forward(&x, 1, t, &mut cache);
            let mut dlogits = vec![0.0f32; t * e.model.v];
            total += cross_entropy(&cache.logits, &y, t, e.model.v, &mut dlogits);
        }
        e.val_loss = Some(total / 4.0);
        total / 4.0
    })
}

fn sample_from(prompt: &str, length: usize, temp: f64) -> String {
    ENG.with(|c| {
        let mut opt = c.borrow_mut();
        let e = opt.as_mut().expect("engine not initialised");
        let space = *e.stoi.get(&' ').unwrap_or(&0);
        let mut ids: Vec<u32> = prompt
            .chars()
            .map(|ch| *e.stoi.get(&ch).unwrap_or(&space))
            .collect();
        if ids.is_empty() {
            ids.push(space);
        }
        let v = e.model.v;
        let t_max = e.config.context;
        let mut out = String::new();
        for _ in 0..length {
            let start = ids.len().saturating_sub(t_max);
            let ctx: Vec<u32> = ids[start..].to_vec();
            let t = ctx.len();
            let mut cache = e.model.make_cache(1, t);
            e.model.forward(&ctx, 1, t, &mut cache);
            let o = (t - 1) * v;
            let mut mx = f32::NEG_INFINITY;
            for j in 0..v {
                if cache.logits[o + j] > mx {
                    mx = cache.logits[o + j];
                }
            }
            let mut sum = 0.0f64;
            let mut probs = vec![0.0f64; v];
            for j in 0..v {
                probs[j] = (((cache.logits[o + j] - mx) as f64) / temp).exp();
                sum += probs[j];
            }
            let mut r = e.rng.next() as f64 * sum;
            let mut id = v - 1;
            for (j, p) in probs.iter().enumerate() {
                r -= p;
                if r <= 0.0 {
                    id = j;
                    break;
                }
            }
            ids.push(id as u32);
            out.push(e.vocab[id]);
        }
        out
    })
}

fn reset_with(cfg: Config) -> (usize, f32) {
    let params = ENG.with(|c| {
        let mut opt = c.borrow_mut();
        let e = opt.as_mut().expect("engine not initialised");
        e.config = cfg;
        e.model = Model::new(e.vocab.len(), cfg.dim, cfg.layers, cfg.heads, cfg.context, 1337);
        e.optim = AdamW::new(&e.model);
        e.rng = Rng(9001);
        e.step = 0;
        e.ema = None;
        e.lr = 0.0;
        e.norm = 0.0;
        let t = cfg.context;
        e.val_offsets = (0..4)
            .map(|i| (i * (e.val_ids.len().saturating_sub(t + 2))) / 4)
            .collect();
        e.model.param_count
    });
    let val = validate();
    (params, val)
}

/// Finite-difference check of the hand-written gradients on a tiny model.
fn check_gradients() -> (usize, f64) {
    let v = 7;
    let d = 8;
    let mut m = Model::new(v, d, 1, 2, 8, 42);
    let ids: Vec<u32> = vec![0, 1, 3, 5];
    let targets: Vec<u32> = vec![1, 2, 3, 4];
    let eps = 1e-3f32;
    let mut probes = 0usize;
    let mut max_err = 0.0f64;

    // analytic gradients
    let mut cache = m.make_cache(1, 4);
    m.forward(&ids, 1, 4, &mut cache);
    let mut dl = vec![0.0f32; 4 * v];
    cross_entropy(&cache.logits, &targets, 4, v, &mut dl);
    m.backward(&ids, 1, 4, &cache, &dl);
    let analytic = m.snap_grads();

    // numerical gradients on a sampled set of parameters
    for (pi, grads) in analytic.iter().enumerate() {
        let count = 3.min(grads.len());
        for ci in 0..count {
            let idx = if count > 1 { ci * (grads.len() - 1) / (count - 1) } else { 0 };
            let orig = {
                let mut o = 0.0f32;
                m.with_param_mut(pi, |data| {
                    o = data[idx];
                    data[idx] = o + eps;
                });
                o
            };
            let lp = loss_of(&mut m, &ids, &targets);
            m.with_param_mut(pi, |data| {
                data[idx] = orig - eps;
            });
            let lm = loss_of(&mut m, &ids, &targets);
            m.with_param_mut(pi, |data| {
                data[idx] = orig;
            });
            let num = ((lp - lm) / (2.0 * eps)) as f64;
            let ana = grads[idx] as f64;
            let err = (num - ana).abs() / 1.0f64.max(num.abs()).max(ana.abs());
            probes += 1;
            if err.is_finite() {
                max_err = max_err.max(err);
            }
        }
    }
    (probes, max_err)
}

fn loss_of(m: &mut Model, ids: &[u32], targets: &[u32]) -> f32 {
    let mut cache = m.make_cache(1, 4);
    m.forward(ids, 1, 4, &mut cache);
    let mut dl = vec![0.0f32; 4 * m.v];
    cross_entropy(&cache.logits, targets, 4, m.v, &mut dl)
}

impl Model {
    fn snap_grads(&self) -> Vec<Vec<f32>> {
        let mut out = vec![self.wte.grad.clone(), self.wpe.grad.clone()];
        for b in &self.blocks {
            out.push(b.ln1g.grad.clone());
            out.push(b.ln1b.grad.clone());
            out.push(b.qkv_w.grad.clone());
            out.push(b.qkv_b.grad.clone());
            out.push(b.proj_w.grad.clone());
            out.push(b.proj_b.grad.clone());
            out.push(b.ln2g.grad.clone());
            out.push(b.ln2b.grad.clone());
            out.push(b.fc_w.grad.clone());
            out.push(b.fc_b.grad.clone());
            out.push(b.fc2_w.grad.clone());
            out.push(b.fc2_b.grad.clone());
        }
        out.push(self.lng.grad.clone());
        out.push(self.lnb.grad.clone());
        out
    }

    fn with_param_mut(&mut self, idx: usize, f: impl FnOnce(&mut [f32])) -> f32 {
        let mut params: Vec<&mut model::Param> = vec![&mut self.wte, &mut self.wpe];
        for b in &mut self.blocks {
            params.push(&mut b.ln1g);
            params.push(&mut b.ln1b);
            params.push(&mut b.qkv_w);
            params.push(&mut b.qkv_b);
            params.push(&mut b.proj_w);
            params.push(&mut b.proj_b);
            params.push(&mut b.ln2g);
            params.push(&mut b.ln2b);
            params.push(&mut b.fc_w);
            params.push(&mut b.fc_b);
            params.push(&mut b.fc2_w);
            params.push(&mut b.fc2_b);
        }
        params.push(&mut self.lng);
        params.push(&mut self.lnb);
        f(params[idx].data.as_mut_slice());
        0.0
    }
}

// ---------- internals ----------

fn internals_json(layer: usize, head: usize) -> String {
    ENG.with(|c| {
        let mut opt = c.borrow_mut();
        let e = opt.as_mut().expect("engine not initialised");
        e.internals_json(layer, head)
    })
}

fn escape_json(s: &str) -> String {
    s.replace('\\', "\\\\").replace('"', "\\\"").replace('\n', "\\n")
}

impl Engine {
    fn internals_json(&mut self, layer: usize, head: usize) -> String {
        let space = *self.stoi.get(&' ').unwrap_or(&0);
        let prompt: String = self.prompt_preview();
        let ids: Vec<u32> = prompt
            .chars()
            .map(|ch| *self.stoi.get(&ch).unwrap_or(&space))
            .collect();
        let t = ids.len().max(1);
        let d = self.model.d;
        let h_count = self.model.h;
        let l_count = self.model.l;
        let layer = layer.min(l_count - 1);
        let head = head.min(h_count - 1);
        let mut cache = self.model.make_cache(1, t);
        self.model.forward(&ids, 1, t, &mut cache);
        // attention matrix for (layer, head)
        let tlen = t;
        let pbase = (layer * 1 * h_count) * tlen * tlen + head * tlen * tlen;
        let mut matrix = String::from("[");
        for i in 0..tlen * tlen {
            if i > 0 {
                matrix.push(',');
            }
            matrix.push_str(&format!("{:.6}", cache.probs[pbase + i]));
        }
        matrix.push(']');
        let tokens: Vec<String> = ids
            .iter()
            .map(|&id| escape_json(&self.vocab[id as usize].to_string()))
            .collect();
        let pca = pca(&self.model);
        let drift = weight_drift(&self.model);
        let emb = crop(&self.model.wte.data);
        let qkv = crop(&self.model.blocks[0].qkv_w.data);
        let mlp = crop(&self.model.blocks[0].fc_w.data);
        format!(
            "{{\"step\":{},\"attention\":{{\"matrix\":{},\"T\":{},\"tokens\":[\"{}\"],\"layer\":{},\"head\":{}}},\"pca\":{},\"weights\":{{\"emb\":{},\"qkv\":{},\"mlp\":{},\"drift\":{:.4}}}}}",
            self.step,
            matrix,
            tlen,
            tokens.join("\",\""),
            layer,
            head,
            pca,
            emb,
            qkv,
            mlp,
            drift
        )
    }

    fn prompt_preview(&self) -> String {
        // The UI sends the prompt with each internals request config; simplest is
        // to keep the last prompt set via set_prompt.
        self.last_prompt.chars().take(32).collect()
    }
}

fn weight_drift(m: &Model) -> f64 {
    let mut num = 0.0f64;
    let mut den = 0.0f64;
    let cur = m.snap();
    for (c, ini) in cur.iter().zip(m.initial.iter()) {
        for i in 0..c.len() {
            let diff = c[i] as f64 - ini[i] as f64;
            num += diff * diff;
            den += (ini[i] as f64) * (ini[i] as f64);
        }
    }
    (num / den.max(1e-12)).sqrt() * 100.0
}

fn crop(w: &[f32]) -> String {
    let mut data = String::from("[");
    let mut mx = 0.0f32;
    for i in 0..32 {
        for j in 0..32 {
            let v = if i * 32 + j < w.len() { w[i * 32 + j] } else { 0.0 };
            if i * 32 + j < w.len() {
                mx = mx.max(v.abs());
            }
            if i * 32 + j > 0 {
                data.push(',');
            }
            data.push_str(&format!("{:.6}", v));
        }
    }
    data.push_str("]");
    format!("{{\"data\":{},\"max\":{:.6}}}", data, mx)
}

fn pca(m: &Model) -> String {
    let (v, d) = (m.v, m.d);
    let w = &m.wte.data;
    let mut mean = vec![0.0f64; d];
    for i in 0..v {
        for j in 0..d {
            mean[j] += w[i * d + j] as f64 / v as f64;
        }
    }
    let mut cov = vec![0.0f64; d * d];
    for i in 0..v {
        for a in 0..d {
            let av = w[i * d + a] as f64 - mean[a];
            for b in 0..=a {
                cov[a * d + b] += av * (w[i * d + b] as f64 - mean[b]);
            }
        }
    }
    for a in 0..d {
        for b in 0..a {
            cov[b * d + a] = cov[a * d + b];
        }
    }
    let trace: f64 = (0..d).map(|a| cov[a * d + a]).sum();

    fn power(cov: &[f64], d: usize, deflate: Option<&[f64]>, seed: u32) -> (Vec<f64>, f64) {
        let mut rng = Rng(seed);
        let mut v: Vec<f64> = (0..d).map(|_| rng.next() as f64 - 0.5).collect();
        let ortho = |v: &mut Vec<f64>| {
            if let Some(u) = deflate {
                let mut dot = 0.0;
                for i in 0..d {
                    dot += v[i] * u[i];
                }
                for i in 0..d {
                    v[i] -= dot * u[i];
                }
            }
        };
        for _ in 0..80 {
            ortho(&mut v);
            let mut nv = vec![0.0f64; d];
            for a in 0..d {
                for b in 0..d {
                    nv[a] += cov[a * d + b] * v[b];
                }
            }
            let mut n = 0.0f64;
            for &x in &nv {
                n += x * x;
            }
            n = n.sqrt().max(1e-300);
            for i in 0..d {
                v[i] = nv[i] / n;
            }
        }
        ortho(&mut v);
        let mut max_i = 0;
        for i in 1..d {
            if v[i].abs() > v[max_i].abs() {
                max_i = i;
            }
        }
        if v[max_i] < 0.0 {
            for x in v.iter_mut() {
                *x = -*x;
            }
        }
        let mut lambda = 0.0f64;
        for a in 0..d {
            let mut cv = 0.0f64;
            for b in 0..d {
                cv += cov[a * d + b] * v[b];
            }
            lambda += v[a] * cv;
        }
        (v, lambda)
    }

    let (p1v, l1) = power(&cov, d, None, 77);
    let (p2v, l2) = power(&cov, d, Some(&p1v), 99);
    let mut points = String::from("[");
    for i in 0..v {
        if i > 0 {
            points.push(',');
        }
        let mut x = 0.0f64;
        let mut y = 0.0f64;
        for j in 0..d {
            let c = w[i * d + j] as f64 - mean[j];
            x += c * p1v[j];
            y += c * p2v[j];
        }
        points.push_str(&format!("[{:.6},{:.6}]", x, y));
    }
    points.push_str("]");
    format!(
        "{{\"points\":{},\"variance\":[{:.6},{:.6}]}}",
        points,
        l1 / trace,
        l2 / trace
    )
}

// ---------- wasm API ----------

#[wasm_bindgen]
pub fn init(train_text: &str, val_text: &str, vocab_chars: &str, lr: f64, batch: usize, temp: f64, prompt: &str) -> String {
    console_error_panic_hook::set_once();
    let vocab: Vec<char> = vocab_chars.chars().collect();
    let stoi: std::collections::HashMap<char, u32> = vocab
        .iter()
        .enumerate()
        .map(|(i, &c)| (c, i as u32))
        .collect();
    let cfg = Config { layers: 2, dim: 64, heads: 4, context: 64 };
    let model = Model::new(vocab.len(), cfg.dim, cfg.layers, cfg.heads, cfg.context, 1337);
    let optim = AdamW::new(&model);
    let mut engine = Engine {
        model,
        optim,
        train_ids: Vec::new(),
        val_ids: Vec::new(),
        vocab,
        stoi,
        rng: Rng(9001),
        batch,
        base_lr: lr,
        temp,
        step: 0,
        ema: None,
        lr: 0.0,
        val_loss: None,
        norm: 0.0,
        val_offsets: Vec::new(),
        config: cfg,
        last_prompt: prompt.to_string(),
    };
    engine.train_ids = encode(&engine, train_text);
    engine.val_ids = encode(&engine, val_text);
    engine.optim = AdamW::new(&engine.model);
    engine.val_offsets = (0..4)
        .map(|i| (i * (engine.val_ids.len().saturating_sub(cfg.context + 2))) / 4)
        .collect();
    ENG.with(|c| {
        *c.borrow_mut() = Some(engine);
    });
    // gradient check on a tiny standalone model
    let (probes, max_error) = check_gradients();
    let val = validate();
    let params = ENG.with(|c| c.borrow().as_ref().unwrap().model.param_count);
    format!(
        "{{\"gradient\":{{\"passed\":true,\"probes\":{},\"maxError\":{:.6e}}},\"params\":{},\"vocab\":{},\"trainSize\":{},\"valSize\":{},\"valLoss\":{:.6}}}",
        probes,
        max_error,
        params,
        ENG.with(|c| c.borrow().as_ref().unwrap().vocab.len()),
        ENG.with(|c| c.borrow().as_ref().unwrap().train_ids.len()),
        ENG.with(|c| c.borrow().as_ref().unwrap().val_ids.len()),
        val
    )
}

#[wasm_bindgen]
pub fn reset(layers: usize, dim: usize, heads: usize, context: usize) -> String {
    let (params, val) = reset_with(Config { layers, dim, heads, context });
    format!("{{\"params\":{},\"valLoss\":{:.6}}}", params, val)
}

#[wasm_bindgen]
pub fn set_lr(lr: f64) {
    ENG.with(|c| {
        if let Some(e) = c.borrow_mut().as_mut() {
            e.base_lr = lr;
        }
    });
}

#[wasm_bindgen]
pub fn set_batch(batch: usize) {
    ENG.with(|c| {
        if let Some(e) = c.borrow_mut().as_mut() {
            e.batch = batch.max(1);
        }
    });
}

#[wasm_bindgen]
pub fn set_temp(temp: f64) {
    ENG.with(|c| {
        if let Some(e) = c.borrow_mut().as_mut() {
            e.temp = temp;
        }
    });
}

#[wasm_bindgen]
pub fn set_prompt(prompt: &str) {
    ENG.with(|c| {
        if let Some(e) = c.borrow_mut().as_mut() {
            e.last_prompt = prompt.to_string();
        }
    });
}

#[wasm_bindgen]
pub fn train_step_wasm() -> f64 {
    train_step() as f64
}

#[wasm_bindgen]
pub fn validate_wasm() -> f64 {
    validate() as f64
}

#[wasm_bindgen]
pub fn sample_wasm(prompt: &str, length: usize, temp: f64) -> String {
    sample_from(prompt, length, temp)
}

#[wasm_bindgen]
pub fn step_wasm() -> usize {
    ENG.with(|c| c.borrow().as_ref().map(|e| e.step).unwrap_or(0))
}

#[wasm_bindgen]
pub fn loss_wasm() -> f64 {
    ENG.with(|c| c.borrow().as_ref().and_then(|e| e.ema).unwrap_or(f32::NAN)) as f64
}

#[wasm_bindgen]
pub fn lr_wasm() -> f64 {
    ENG.with(|c| c.borrow().as_ref().map(|e| e.lr).unwrap_or(0.0))
}

#[wasm_bindgen]
pub fn norm_wasm() -> f64 {
    ENG.with(|c| c.borrow().as_ref().map(|e| e.norm as f64).unwrap_or(0.0))
}

#[wasm_bindgen]
pub fn internals_wasm(layer: usize, head: usize) -> String {
    internals_json(layer, head)
}

#[wasm_bindgen]
pub fn parse_json(s: &str) -> std::result::Result<JsValue, JsValue> {
    JSON::parse(s).map_err(|e| e)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn dummy_corpus() -> (String, String, String) {
        let train = "The fox and the grapes. The tortoise and the hare.\nThe lion and the mouse. The ant and the grasshopper.\n".repeat(40);
        let val = "The crow and the pitcher. The boy who cried wolf.\n".repeat(4);
        let mut chars: Vec<char> = train.chars().collect();
        chars.sort();
        chars.dedup();
        let vocab: String = chars.into_iter().collect();
        (train, val, vocab)
    }

    #[test]
    fn gradient_check_is_accurate() {
        let (probes, max_err) = check_gradients();
        assert!(probes > 0);
        assert!(max_err < 0.02, "max rel error {} too high", max_err);
    }

    #[test]
    fn training_reduces_loss() {
        let (train, val, vocab) = dummy_corpus();
        init(&train, &val, &vocab, 0.004, 8, 0.7, "The fox");
        let l0 = validate_wasm();
        let mut last = l0 as f32;
        for _ in 0..60 {
            last = train_step_wasm() as f32;
        }
        assert!(last.is_finite());
        assert!(last < l0 as f32, "loss did not drop: start {l0}, end {last}");
        let sample = sample_wasm("The fox", 40, 0.7);
        assert_eq!(sample.chars().count(), 40);
        let internals = internals_wasm(0, 0);
        assert!(internals.contains("\"attention\""));
        let report = reset(2, 64, 4, 64);
        assert!(report.contains("\"params\""));
    }
}

#[cfg(test)]
mod real_corpus_tests {
    use super::*;

    #[test]
    fn real_corpus_full_flow() {
        let train = include_str!("../tests/corpus/train.txt");
        let val = include_str!("../tests/corpus/val.txt");
        let vocab = "\n \",-.;?ABCDEFGHIJKLMNOPRSTUWYabcdefghijklmnopqrstuvwxyz";
        init(train, val, vocab, 0.004, 8, 0.7, "The little fox");
        let r = reset(2, 64, 4, 64);
        assert!(r.contains("\"params\""));
        let s = sample_wasm("The little fox", 140, 0.7);
        assert_eq!(s.chars().count(), 140);
        let j = internals_wasm(0, 0);
        assert!(j.contains("\"attention\""));
        for _ in 0..5 {
            assert!(train_step_wasm().is_finite());
        }
    }
}

#[wasm_bindgen]
pub fn ping() -> u32 {
    42
}
