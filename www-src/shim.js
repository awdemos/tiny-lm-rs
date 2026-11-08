// Worker shim: replaces the original Web Worker with direct WASM calls,
// keeping the exact message protocol the UI expects.
import initWasm, * as wasm from './pkg/tiny_lm_rs.js';
await initWasm();

const WS = {
    ready: false, running: false, timer: null, step: 0, ema: null, lr: 0,
    tps: 0, elapsed: 0, norm: 0, history: [], valLoss: null,
    baseLR: 0.004, batch: 8, temp: 0.7, sampleEvery: 25, length: 140,
    prompt: 'The little fox', layer: 0, head: 0,
};
const worker = {
    onmessage: null,
    onerror: null,
    postMessage(m) { handle(m); },
};
function post(msg) { worker.onmessage && worker.onmessage({ data: msg }); }

function sendSample(manual) {
    const text = wasm.sample_wasm(WS.prompt, WS.length, WS.temp);
    post({ type: 'sample', step: WS.step, text, prompt: WS.prompt, loss: WS.ema, temp: WS.temp, manual });
}
function sendInternals() {
    try { post({ type: 'internals', ...JSON.parse(wasm.internals_wasm(WS.layer, WS.head)) }); }
    catch (e) { post({ type: 'error', message: 'Visualisation: ' + e.message }); }
}
function progressMsg() {
    return {
        type: 'progress', step: WS.step, loss: WS.ema, valLoss: WS.valLoss, lr: WS.lr,
        tps: WS.tps, elapsed: WS.elapsed, norm: WS.norm, running: WS.running,
        history: WS.history.slice(-2),
    };
}
function doTrainStep() {
    const t0 = performance.now();
    const loss = wasm.train_step_wasm();
    const dt = performance.now() - t0;
    if (!Number.isFinite(loss) || !Number.isFinite(wasm.norm_wasm())) {
        throw new Error('Non-finite loss or gradient; training stopped.');
    }
    WS.elapsed += dt / 1000;
    const inst = WS.batch * 64 / (dt / 1000);
    WS.tps = WS.tps ? 0.9 * WS.tps + 0.1 * inst : inst;
    WS.step = wasm.step_wasm();
    WS.lr = wasm.lr_wasm();
    WS.ema = wasm.loss_wasm();
    WS.norm = wasm.norm_wasm();
    WS.history.push({ step: WS.step, loss: WS.ema, lr: WS.lr, tps: WS.tps });
    if (WS.history.length > 6000) WS.history.splice(0, 1000);
    if (WS.step % 50 === 0) WS.valLoss = wasm.validate_wasm();
}
function tick() {
    WS.timer = null;
    if (!WS.running) return;
    try {
        doTrainStep();
        post(progressMsg());
        if (WS.step % WS.sampleEvery === 0) sendSample(false);
        if (WS.step % 10 === 0) sendInternals();
    } catch (e) {
        WS.running = false;
        post({ type: 'error', message: e.message });
        return;
    }
    WS.timer = setTimeout(tick, 0);
}
function stopTimer() { WS.running = false; if (WS.timer) clearTimeout(WS.timer); WS.timer = null; }
function doReset(cfg) {
    stopTimer();
    const rs = wasm.reset(cfg.layers, cfg.dim, cfg.heads, cfg.context);
    const r = JSON.parse(rs);
    WS.step = 0; WS.ema = null; WS.lr = 0; WS.tps = 0; WS.elapsed = 0; WS.norm = 0;
    WS.history = []; WS.valLoss = r.valLoss;
    post({ type: 'reset', params: r.params, config: cfg, valLoss: r.valLoss });
    sendSample(false);
    sendInternals();
}
function handle(m) {
    try {
        if (m.type === 'init') {
            const info = JSON.parse(wasm.init(m.trainText, m.valText, m.vocab.join(''), m.lr, m.batch, m.temp, m.prompt));
            post({ type: 'gradient', passed: info.gradient.passed, probes: info.gradient.probes, maxError: info.gradient.maxError });
            WS.ready = true;
            doReset(m.config);
            post({ type: 'ready', params: info.params, vocab: info.vocab, trainSize: info.trainSize, valSize: info.valSize });
        } else if (m.type === 'start') {
            if (!WS.ready || WS.running) return;
            WS.running = true;
            post({ type: 'status', running: true });
            WS.timer = setTimeout(tick, 0);
        } else if (m.type === 'pause') {
            stopTimer();
            post({ type: 'status', running: false });
            post(progressMsg());
        } else if (m.type === 'reset') {
            doReset(m.config);
        } else if (m.type === 'step') {
            if (!WS.ready) return;
            stopTimer();
            doTrainStep();
            post(progressMsg());
            sendSample(false);
            sendInternals();
        } else if (m.type === 'config') {
            if (m.lr !== undefined) WS.baseLR = m.lr;
            if (m.batch !== undefined) { WS.batch = m.batch; wasm.set_batch(m.batch); }
            if (m.temp !== undefined) WS.temp = m.temp;
            if (m.sampleEvery !== undefined) WS.sampleEvery = m.sampleEvery;
            if (m.length !== undefined) WS.length = m.length;
            if (m.prompt !== undefined) { WS.prompt = m.prompt; wasm.set_prompt(m.prompt); }
            if (m.layer !== undefined) WS.layer = m.layer;
            if (m.head !== undefined) WS.head = m.head;
            if (m.lr !== undefined) wasm.set_lr(m.lr);
            if (m.temp !== undefined) wasm.set_temp(m.temp);
            if (WS.ready) sendInternals();
        } else if (m.type === 'sample') {
            if (WS.ready) sendSample(true);
        } else if (m.type === 'internals') {
            if (WS.ready) sendInternals();
        }
    } catch (err) {
        WS.running = false;
        post({ type: 'error', message: err.message || String(err) });
    }
}
