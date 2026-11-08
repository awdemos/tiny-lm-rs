// Tiny decoder-only transformer with hand-written forward/backward.
// Mirrors the math of the original JS autograd implementation, but with
// explicit, fused layer-wise gradients instead of a tape.

pub struct Rng(pub u32);

impl Rng {
    pub fn next(&mut self) -> f32 {
        let a = self.0.wrapping_add(0x6D2B79F5);
        self.0 = a;
        let mut t = (a ^ (a >> 15)).wrapping_mul(1 | a);
        t = t.wrapping_add((t ^ (t >> 7)).wrapping_mul(61 | t)) ^ t;
        ((t ^ (t >> 14)) as f64 / 4294967296.0) as f32
    }
    pub fn normal(&mut self) -> f32 {
        let mut u = 0.0f32;
        while u == 0.0 {
            u = self.next();
        }
        let mut v = 0.0f32;
        while v == 0.0 {
            v = self.next();
        }
        (-2.0 * u.ln()).sqrt() * (2.0 * std::f32::consts::PI * v).cos()
    }
}

pub struct Param {
    pub data: Vec<f32>,
    pub grad: Vec<f32>,
    pub decay: bool,
}

impl Param {
    fn new(n: usize, decay: bool) -> Param {
        Param { data: vec![0.0; n], grad: vec![0.0; n], decay }
    }
    fn zero_grad(&mut self) {
        self.grad.fill(0.0);
    }
}

pub struct Block {
    pub ln1g: Param,
    pub ln1b: Param,
    pub qkv_w: Param,
    pub qkv_b: Param,
    pub proj_w: Param,
    pub proj_b: Param,
    pub ln2g: Param,
    pub ln2b: Param,
    pub fc_w: Param,
    pub fc_b: Param,
    pub fc2_w: Param,
    pub fc2_b: Param,
}

#[derive(Clone, Copy)]
pub struct Config {
    pub layers: usize,
    pub dim: usize,
    pub heads: usize,
    pub context: usize,
}

pub struct Model {
    pub v: usize,
    pub d: usize,
    pub l: usize,
    pub h: usize,
    pub c: usize,
    pub wte: Param,
    pub wpe: Param,
    pub blocks: Vec<Block>,
    pub lng: Param,
    pub lnb: Param,
    pub initial: Vec<Vec<f32>>,
    pub param_count: usize,
}

/// Intermediates for one forward pass, allocated per (batch, seq len).
pub struct Cache {
    pub x0: Vec<f32>, // M*D residual stream start
    pub ln1: Vec<f32>,
    pub ln1_norm: Vec<f32>,
    pub ln1_mean: Vec<f32>,
    pub ln1_inv: Vec<f32>,
    pub qkv: Vec<f32>, // M*3D
    pub att: Vec<f32>, // M*D
    pub probs: Vec<f32>, // L * B*H*T*T (kept for internals viz)
    pub proj: Vec<f32>,
    pub ln2: Vec<f32>,
    pub ln2_norm: Vec<f32>,
    pub ln2_mean: Vec<f32>,
    pub ln2_inv: Vec<f32>,
    pub fc: Vec<f32>,   // M*4D
    pub gelu: Vec<f32>, // M*4D
    pub mlp: Vec<f32>,
    pub lnf: Vec<f32>,
    pub lnf_norm: Vec<f32>,
    pub lnf_mean: Vec<f32>,
    pub lnf_inv: Vec<f32>,
    pub logits: Vec<f32>, // M*V
}

fn ones(n: usize) -> Param {
    let mut p = Param::new(n, false);
    p.data.fill(1.0);
    p
}

impl Model {
    pub fn new(v: usize, d: usize, l: usize, h: usize, c: usize, seed: u32) -> Model {
        let mut rng = Rng(seed);
        let mut mk = |n: usize, std: f32, decay: bool| -> Param {
            let mut p = Param::new(n, decay);
            for x in p.data.iter_mut() {
                *x = rng.normal() * std;
            }
            p
        };
        let mut blocks = Vec::with_capacity(l);
        for _ in 0..l {
            let s = 0.02 / ((2 * l) as f32).sqrt();
            blocks.push(Block {
                ln1g: ones(d),
                ln1b: mk(d, 0.0, false),
                qkv_w: mk(d * 3 * d, 0.06, true),
                qkv_b: mk(3 * d, 0.0, false),
                proj_w: mk(d * d, s, true),
                proj_b: mk(d, 0.0, false),
                ln2g: ones(d),
                ln2b: mk(d, 0.0, false),
                fc_w: mk(d * 4 * d, 0.06, true),
                fc_b: mk(4 * d, 0.0, false),
                fc2_w: mk(4 * d * d, s, true),
                fc2_b: mk(d, 0.0, false),
            });
        }
        let mut m = Model {
            v,
            d,
            l,
            h,
            c,
            wte: mk(v * d, 0.08, true),
            wpe: mk(c * d, 0.02, true),
            blocks,
            lng: ones(d),
            lnb: mk(d, 0.0, false),
            initial: Vec::new(),
            param_count: 0,
        };
        m.initial = m.snap();
        m.param_count = m.initial.iter().map(|p| p.len()).sum();
        m
    }

    /// Flat snapshot of all parameters (order shared with `initial` and AdamW).
    pub fn snap(&self) -> Vec<Vec<f32>> {
        let mut out = vec![self.wte.data.clone(), self.wpe.data.clone()];
        for b in &self.blocks {
            out.push(b.ln1g.data.clone());
            out.push(b.ln1b.data.clone());
            out.push(b.qkv_w.data.clone());
            out.push(b.qkv_b.data.clone());
            out.push(b.proj_w.data.clone());
            out.push(b.proj_b.data.clone());
            out.push(b.ln2g.data.clone());
            out.push(b.ln2b.data.clone());
            out.push(b.fc_w.data.clone());
            out.push(b.fc_b.data.clone());
            out.push(b.fc2_w.data.clone());
            out.push(b.fc2_b.data.clone());
        }
        out.push(self.lng.data.clone());
        out.push(self.lnb.data.clone());
        out
    }

    fn params_mut(&mut self) -> Vec<&mut Param> {
        let mut out: Vec<&mut Param> = vec![&mut self.wte, &mut self.wpe];
        for b in &mut self.blocks {
            out.push(&mut b.ln1g);
            out.push(&mut b.ln1b);
            out.push(&mut b.qkv_w);
            out.push(&mut b.qkv_b);
            out.push(&mut b.proj_w);
            out.push(&mut b.proj_b);
            out.push(&mut b.ln2g);
            out.push(&mut b.ln2b);
            out.push(&mut b.fc_w);
            out.push(&mut b.fc_b);
            out.push(&mut b.fc2_w);
            out.push(&mut b.fc2_b);
        }
        out.push(&mut self.lng);
        out.push(&mut self.lnb);
        out
    }

    pub fn zero_grads(&mut self) {
        for p in self.params_mut() {
            p.zero_grad();
        }
    }

    pub fn make_cache(&self, batch: usize, t_len: usize) -> Cache {
        let (m, d, v) = (batch * t_len, self.d, self.v);
        Cache {
            x0: vec![0.0; m * d],
            ln1: vec![0.0; m * d],
            ln1_norm: vec![0.0; m * d],
            ln1_mean: vec![0.0; m],
            ln1_inv: vec![0.0; m],
            qkv: vec![0.0; m * 3 * d],
            att: vec![0.0; m * d],
            probs: vec![0.0; self.l * batch * self.h * t_len * t_len],
            proj: vec![0.0; m * d],
            ln2: vec![0.0; m * d],
            ln2_norm: vec![0.0; m * d],
            ln2_mean: vec![0.0; m],
            ln2_inv: vec![0.0; m],
            fc: vec![0.0; m * 4 * d],
            gelu: vec![0.0; m * 4 * d],
            mlp: vec![0.0; m * d],
            lnf: vec![0.0; m * d],
            lnf_norm: vec![0.0; m * d],
            lnf_mean: vec![0.0; m],
            lnf_inv: vec![0.0; m],
            logits: vec![0.0; m * v],
        }
    }

    pub fn forward(&self, ids: &[u32], batch: usize, t_len: usize, cache: &mut Cache) {
        let d = self.d;
        let m = batch * t_len;
        for j in 0..m {
            let t = j % t_len;
            let s = ids[j] as usize * d;
            let dst = j * d;
            let ps = t * d;
            for k in 0..d {
                cache.x0[dst + k] = self.wte.data[s + k] + self.wpe.data[ps + k];
            }
        }
        let mut h = cache.x0.clone();
        for (li, blk) in self.blocks.iter().enumerate() {
            layer_norm(&h, &blk.ln1g.data, &blk.ln1b.data, &mut cache.ln1, &mut cache.ln1_norm, &mut cache.ln1_mean, &mut cache.ln1_inv, m, d);
            linear(&cache.ln1, &blk.qkv_w.data, Some(&blk.qkv_b.data), &mut cache.qkv, m, d, 3 * d);
            let pbase = li * batch * self.h * t_len * t_len;
            attention_fwd(&cache.qkv, &mut cache.att, &mut cache.probs[pbase..], batch, t_len, self.h, d);
            linear(&cache.att, &blk.proj_w.data, Some(&blk.proj_b.data), &mut cache.proj, m, d, d);
            for i in 0..m * d {
                h[i] += cache.proj[i];
            }
            layer_norm(&h, &blk.ln2g.data, &blk.ln2b.data, &mut cache.ln2, &mut cache.ln2_norm, &mut cache.ln2_mean, &mut cache.ln2_inv, m, d);
            linear(&cache.ln2, &blk.fc_w.data, Some(&blk.fc_b.data), &mut cache.fc, m, d, 4 * d);
            gelu(&cache.fc, &mut cache.gelu);
            linear(&cache.gelu, &blk.fc2_w.data, Some(&blk.fc2_b.data), &mut cache.mlp, m, 4 * d, d);
            for i in 0..m * d {
                h[i] += cache.mlp[i];
            }
        }
        layer_norm(&h, &self.lng.data, &self.lnb.data, &mut cache.lnf, &mut cache.lnf_norm, &mut cache.lnf_mean, &mut cache.lnf_inv, m, d);
        linear_t(&cache.lnf, &self.wte.data, &mut cache.logits, m, d, self.v);
    }

    pub fn backward(&mut self, ids: &[u32], batch: usize, t_len: usize, cache: &Cache, dlogits: &[f32]) {
        let d = self.d;
        let m = batch * t_len;
        let mut dh = vec![0.0f32; m * d];
        {
            let mut dlnf = vec![0.0f32; m * d];
            linear_t_bwd(&cache.lnf, dlogits, &self.wte.data, &mut self.wte.grad, &mut dlnf, m, d, self.v);
            layer_norm_bwd(&dlnf, &cache.lnf_norm, &cache.lnf_inv, &self.lng.data, &mut self.lng.grad, &mut self.lnb.grad, &mut dh, m, d);
        }

        for li in (0..self.l).rev() {
            // MLP branch: dh -> d(gelu_out) -> dfc -> dln2
            let blk = &mut self.blocks[li];
            let d_gelu_out = linear_bwd(&cache.gelu, &dh, &mut blk.fc2_w, &mut blk.fc2_b.grad, m, 4 * d, d);
            let mut dfc = vec![0.0f32; m * 4 * d];
            gelu_bwd(&d_gelu_out, &cache.fc, &mut dfc);
            let dln2 = linear_bwd(&cache.ln2, &dfc, &mut blk.fc_w, &mut blk.fc_b.grad, m, d, 4 * d);
            {
                let (g, bg) = (&mut blk.ln2g.grad, &mut blk.ln2b.grad);
                let gd = blk.ln2g.data.clone();
                let mut dx = vec![0.0f32; m * d];
                layer_norm_bwd(&dln2, &cache.ln2_norm, &cache.ln2_inv, &gd, g, bg, &mut dx, m, d);
                for i in 0..m * d {
                    dh[i] += dx[i];
                }
            }
            // Attention branch: dh -> d(att_out) via proj_w -> dqkv -> dln1
            let d_att = linear_bwd(&cache.att, &dh, &mut blk.proj_w, &mut blk.proj_b.grad, m, d, d);
            let mut dqkv = vec![0.0f32; m * 3 * d];
            {
                let pbase = li * batch * self.h * t_len * t_len;
                attention_bwd(&cache.qkv, &cache.probs[pbase..], &d_att, &mut dqkv, batch, t_len, self.h, d);
            }
            let dln1 = linear_bwd(&cache.ln1, &dqkv, &mut blk.qkv_w, &mut blk.qkv_b.grad, m, d, 3 * d);
            {
                let (g, bg) = (&mut blk.ln1g.grad, &mut blk.ln1b.grad);
                let gd = blk.ln1g.data.clone();
                let mut dx = vec![0.0f32; m * d];
                layer_norm_bwd(&dln1, &cache.ln1_norm, &cache.ln1_inv, &gd, g, bg, &mut dx, m, d);
                for i in 0..m * d {
                    dh[i] += dx[i];
                }
            }
        }
        // Embedding backward into tied wte/wpe.
        for j in 0..m {
            let t = j % t_len;
            let s = ids[j] as usize * d;
            let src = j * d;
            let ps = t * d;
            for k in 0..d {
                self.wte.grad[s + k] += dh[src + k];
                self.wpe.grad[ps + k] += dh[src + k];
            }
        }
    }
}

/// y = x @ w + b. x: M*K, w: K*N.
pub fn linear(x: &[f32], w: &[f32], b: Option<&[f32]>, y: &mut [f32], m: usize, k: usize, n: usize) {
    for i in 0..m {
        let ro = i * n;
        let xo = i * k;
        for j in 0..n {
            let mut acc = 0.0f32;
            for kk in 0..k {
                acc += x[xo + kk] * w[kk * n + j];
            }
            y[ro + j] = acc + b.map_or(0.0, |bb| bb[j]);
        }
    }
}

/// Backward of y = x@w + b. Accumulates into w.grad and db; returns dx (M*K).
pub fn linear_bwd(x: &[f32], dy: &[f32], w: &mut Param, db: &mut [f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let mut dx = vec![0.0f32; m * k];
    for i in 0..m {
        let ro = i * n;
        let xo = i * k;
        for j in 0..n {
            let g = dy[ro + j];
            if g == 0.0 {
                continue;
            }
            db[j] += g;
            for kk in 0..k {
                let widx = kk * n + j;
                w.grad[widx] += x[xo + kk] * g;
                dx[xo + kk] += g * w.data[widx];
            }
        }
    }
    dx
}

/// y = x @ w^T with w laid out as N*K. x: M*K, y: M*N.
pub fn linear_t(x: &[f32], w: &[f32], y: &mut [f32], m: usize, k: usize, n: usize) {
    for i in 0..m {
        let ro = i * n;
        let xo = i * k;
        for j in 0..n {
            let wo = j * k;
            let mut acc = 0.0f32;
            for kk in 0..k {
                acc += x[xo + kk] * w[wo + kk];
            }
            y[ro + j] = acc;
        }
    }
}

/// Backward of y = x@w^T (w: N*K). Accumulates dw (N*K) and returns dx (M*K).
pub fn linear_t_bwd(x: &[f32], dy: &[f32], w: &[f32], dw: &mut [f32], dx: &mut [f32], m: usize, k: usize, n: usize) {
    for i in 0..m {
        let ro = i * n;
        let xo = i * k;
        for j in 0..n {
            let g = dy[ro + j];
            if g == 0.0 {
                continue;
            }
            let wo = j * k;
            for kk in 0..k {
                dw[wo + kk] += g * x[xo + kk];
                dx[xo + kk] += g * w[wo + kk];
            }
        }
    }
}

pub fn layer_norm(x: &[f32], g: &[f32], b: &[f32], y: &mut [f32], norm: &mut [f32], mean: &mut [f32], inv: &mut [f32], m: usize, d: usize) {
    let eps = 1e-5f32;
    for i in 0..m {
        let o = i * d;
        let mut mu = 0.0f32;
        for j in 0..d {
            mu += x[o + j];
        }
        mu /= d as f32;
        let mut var = 0.0f32;
        for j in 0..d {
            let dd = x[o + j] - mu;
            var += dd * dd;
        }
        var /= d as f32;
        let s = 1.0 / (var + eps).sqrt();
        mean[i] = mu;
        inv[i] = s;
        for j in 0..d {
            let n = (x[o + j] - mu) * s;
            norm[o + j] = n;
            y[o + j] = n * g[j] + b[j];
        }
    }
}

/// Backward of layer_norm given dy, cached norm/inv, gain g. Fills dx, dg, db.
pub fn layer_norm_bwd(dy: &[f32], norm: &[f32], inv: &[f32], g: &[f32], dg: &mut [f32], db: &mut [f32], dx: &mut [f32], m: usize, d: usize) {
    for i in 0..m {
        let o = i * d;
        let s = inv[i];
        let mut md = 0.0f32;
        let mut mdn = 0.0f32;
        for j in 0..d {
            let dyy = dy[o + j] * g[j];
            md += dyy;
            mdn += dyy * norm[o + j];
        }
        md /= d as f32;
        mdn /= d as f32;
        for j in 0..d {
            let dyy = dy[o + j];
            dx[o + j] = s * (dyy * g[j] - md - norm[o + j] * mdn);
            dg[j] += dyy * norm[o + j];
            db[j] += dyy;
        }
    }
}

pub fn gelu(x: &[f32], y: &mut [f32]) {
    let c = 0.7978845608028654f32;
    for i in 0..x.len() {
        let v = x[i];
        let t = (c * (v + 0.044715 * v * v * v)).tanh();
        y[i] = 0.5 * v * (1.0 + t);
    }
}

pub fn gelu_bwd(dy: &[f32], x: &[f32], dx: &mut [f32]) {
    let c = 0.7978845608028654f32;
    for i in 0..x.len() {
        let v = x[i];
        let t = (c * (v + 0.044715 * v * v * v)).tanh();
        dx[i] = dy[i] * (0.5 * (1.0 + t) + 0.5 * v * (1.0 - t * t) * c * (1.0 + 3.0 * 0.044715 * v * v));
    }
}

pub fn attention_fwd(qkv: &[f32], out: &mut [f32], probs_all: &mut [f32], batch: usize, t_len: usize, h: usize, d: usize) {
    let dh = d / h;
    let scale = 1.0 / (dh as f32).sqrt();
    for b in 0..batch {
        for hd in 0..h {
            let base = b * t_len * 3 * d + hd * dh;
            let po = (b * h + hd) * t_len * t_len;
            let oo = b * t_len * d + hd * dh;
            for t1 in 0..t_len {
                let qb = base + t1 * 3 * d;
                let mut mx = f32::NEG_INFINITY;
                for t2 in 0..=t1 {
                    let kb = base + d + t2 * 3 * d;
                    let mut acc = 0.0f32;
                    for k in 0..dh {
                        acc += qkv[qb + k] * qkv[kb + k];
                    }
                    let sc = acc * scale;
                    probs_all[po + t1 * t_len + t2] = sc;
                    if sc > mx {
                        mx = sc;
                    }
                }
                let mut sum = 0.0f32;
                for t2 in 0..=t1 {
                    let e = (probs_all[po + t1 * t_len + t2] - mx).exp();
                    probs_all[po + t1 * t_len + t2] = e;
                    sum += e;
                }
                for t2 in 0..=t1 {
                    probs_all[po + t1 * t_len + t2] /= sum;
                }
                for t2 in (t1 + 1)..t_len {
                    probs_all[po + t1 * t_len + t2] = 0.0;
                }
            }
            for t1 in 0..t_len {
                let ob = oo + t1 * d;
                for k in 0..dh {
                    let mut acc = 0.0f32;
                    for t2 in 0..=t1 {
                        acc += probs_all[po + t1 * t_len + t2] * qkv[base + 2 * d + t2 * 3 * d + k];
                    }
                    out[ob + k] = acc;
                }
            }
        }
    }
}

pub fn attention_bwd(qkv: &[f32], probs: &[f32], dout: &[f32], dqkv: &mut [f32], batch: usize, t_len: usize, h: usize, d: usize) {
    let dh = d / h;
    let scale = 1.0 / (dh as f32).sqrt();
    for b in 0..batch {
        for hd in 0..h {
            let base = b * t_len * 3 * d + hd * dh;
            let po = (b * h + hd) * t_len * t_len;
            let oo = b * t_len * d + hd * dh;
            // dV = probs^T @ dctx
            for t2 in 0..t_len {
                let vb = base + 2 * d + t2 * 3 * d;
                for k in 0..dh {
                    let mut acc = 0.0f32;
                    for t1 in t2..t_len {
                        acc += probs[po + t1 * t_len + t2] * dout[oo + t1 * d + k];
                    }
                    dqkv[vb + k] += acc;
                }
            }
            for t1 in 0..t_len {
                let qb = base + t1 * 3 * d;
                let mut dscores = vec![0.0f32; t_len];
                let mut dot = 0.0f32;
                for t2 in 0..=t1 {
                    let kb = base + d + t2 * 3 * d;
                    let mut acc = 0.0f32;
                    for k in 0..dh {
                        acc += dout[oo + t1 * d + k] * qkv[kb + k];
                    }
                    dscores[t2] = acc;
                    dot += acc * probs[po + t1 * t_len + t2];
                }
                for t2 in 0..=t1 {
                    dscores[t2] = scale * probs[po + t1 * t_len + t2] * (dscores[t2] - dot);
                }
                for t2 in 0..=t1 {
                    let ds = dscores[t2];
                    if ds == 0.0 {
                        continue;
                    }
                    let kb = base + d + t2 * 3 * d;
                    for k in 0..dh {
                        dqkv[qb + k] += ds * qkv[kb + k];
                        dqkv[kb + k] += ds * qkv[qb + k];
                    }
                }
            }
        }
    }
}

/// Mean cross-entropy over rows; fills dlogits with (softmax - onehot)/M.
pub fn cross_entropy(logits: &[f32], targets: &[u32], m: usize, v: usize, dlogits: &mut [f32]) -> f32 {
    let mut loss = 0.0f64;
    for i in 0..m {
        let o = i * v;
        let mut mx = f32::NEG_INFINITY;
        for j in 0..v {
            if logits[o + j] > mx {
                mx = logits[o + j];
            }
        }
        let mut sum = 0.0f32;
        for j in 0..v {
            let e = (logits[o + j] - mx).exp();
            dlogits[o + j] = e;
            sum += e;
        }
        loss += (sum.ln() + mx - logits[o + targets[i] as usize]) as f64;
        let inv = 1.0 / sum;
        for j in 0..v {
            let p = dlogits[o + j] * inv;
            dlogits[o + j] = if j == targets[i] as usize { (p - 1.0) / m as f32 } else { p / m as f32 };
        }
    }
    (loss / m as f64) as f32
}

pub struct AdamW {
    pub m: Vec<Vec<f32>>,
    pub v: Vec<Vec<f32>>,
    pub t: u32,
}

impl AdamW {
    pub fn new(model: &Model) -> AdamW {
        let snap = model.snap();
        let m = snap.iter().map(|p| vec![0.0; p.len()]).collect();
        let v = snap.iter().map(|p| vec![0.0; p.len()]).collect();
        AdamW { m, v, t: 0 }
    }

    pub fn step(&mut self, model: &mut Model, lr: f64, clip: f32) -> f32 {
        let norm = {
            let params = model.params_mut();
            let mut sq = 0.0f64;
            for p in &params {
                for &x in p.grad.iter() {
                    sq += (x as f64) * (x as f64);
                }
            }
            sq.sqrt() as f32
        };
        let scale = (clip / (norm + 1e-6)).min(1.0);
        self.t += 1;
        let (b1, b2) = (0.9f32, 0.95f32);
        let c1 = 1.0 - b1.powi(self.t as i32);
        let c2 = 1.0 - b2.powi(self.t as i32);
        let params = model.params_mut();
        for (pi, p) in params.into_iter().enumerate() {
            let m = &mut self.m[pi];
            let v = &mut self.v[pi];
            let decay = if p.decay { 0.01f32 } else { 0.0 };
            for i in 0..p.grad.len() {
                let g = p.grad[i] * scale;
                m[i] = b1 * m[i] + (1.0 - b1) * g;
                v[i] = b2 * v[i] + (1.0 - b2) * g * g;
                p.data[i] -= (lr as f32) * ((m[i] / c1) / ((v[i] / c2).sqrt() + 1e-8) + decay * p.data[i]);
            }
        }
        norm
    }
}
