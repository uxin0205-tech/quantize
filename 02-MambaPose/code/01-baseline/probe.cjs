"use strict";

const {roundEven, quantize} = require("../weights.cjs");

// Calibration only. Keep all network weights frozen. Match the old quantizer's
// RNE -> clamp order, softplus scale and gradient factor. Adam in float64.
function calibrate(arrays, method) {
  const offset = method.includes("offset"), lo = offset ? 0 : -128, hi = offset ? 255 : 127;
  let n = 0, min = Infinity, max = -Infinity;
  for (const xs of arrays) for (const x of xs) {
    ++n;
    min = Math.min(min, x);
    max = Math.max(max, x);
  }
  const initial = offset ? (max - min) / 255 : Math.max(-min, max) / 127;
  if (initial <= 1e-8) return {s: 1e-8, b: offset ? min : 0, lo, hi};
  let s = initial, b = offset ? min : 0, raw = Math.log(Math.expm1(s - 1e-8));
  let best = Infinity, chosen;
  const m = [0, 0], v = [0, 0], steps = method.startsWith("fit") ? 64 : 0;
  for (let t = 1; t <= steps + 1; ++t) {
    let loss = 0, ds = 0, db = 0;
    for (const xs of arrays) for (const x of xs) {
      const z = (x - b) / s, code = roundEven(z), q = Math.min(hi, Math.max(lo, code));
      const e = q * s + b - x;
      loss += e * e;
      ds += e * (q === code ? q - z : q);
      if (q !== code) db += e;
    }
    if (loss < best) { best = loss; chosen = {s, b, lo, hi}; }
    if (t > steps) break;
    const grad = [2 * ds / n / Math.sqrt(n * hi) * (1 - Math.exp(-(s - 1e-8))), 2 * db / n];
    const update = grad.map((g, i) => {
      m[i] = 0.9 * m[i] + 0.1 * g;
      v[i] = 0.999 * v[i] + 0.001 * g * g;
      return 0.01 * (m[i] / (1 - 0.9 ** t)) / (Math.sqrt(v[i] / (1 - 0.999 ** t)) + 1e-12);
    });
    raw -= update[0];
    s = Math.log1p(Math.exp(raw)) + 1e-8;
    if (offset) b -= initial * update[1];
  }
  return chosen;
}

function activation(values, calibration, method) {
  if (method === "fp32") return values;
  const dynamic = method.startsWith("token");
  const size = dynamic ? 256 : values.length, y = new Float32Array(values.length);
  for (let i = 0; i < values.length; i += size) {
    const row = values.subarray(i, i + size);
    const {s, b, lo, hi} = calibrate(dynamic ? [row] : calibration, method);
    y.set(row.map(x => Math.min(hi, Math.max(lo, roundEven((x - b) / s))) * s + b), i);
  }
  return y;
}

function linear(x, w, bias, relu) {
  const out = bias.length, width = w.length / out;
  const y = new Float32Array((x.length / width) * out);
  for (let i = 0; i < x.length / width; ++i) for (let r = 0; r < out; ++r) {
    let sum = bias[r];
    for (let j = 0; j < width; ++j) sum += x[i * width + j] * w[r * width + j];
    y[i * out + r] = relu ? Math.max(0, sum) : sum;
  }
  return y;
}

function relative(reference, predictions) {
  let err = 0, energy = 0;
  const folds = reference.map((row, i) => {
    let e = 0, r = 0;
    row.forEach((x, j) => { e += (x - predictions[i][j]) ** 2; r += x * x; });
    err += e;
    energy += r;
    return 100 * Math.sqrt(e / r);
  });
  return {percent: 100 * Math.sqrt(err / energy), folds};
}

function readM04(weights, reference, hash) {
  // Fixed uncompressed Torch storage offsets are valid only for these two SHA-256s.
  // Do not unpickle either file. Copy the bytes to aligned little-endian arrays.
  if (hash(weights) !== "8d539131943953f46876c22c55cf67542aacf1445cd5809012baf71125f10cb5" ||
      hash(reference) !== "1f81f692051303cc7a56e1fba3bb58fa31c0b9d76bd5abe7985f729835663e7d")
    throw Error("Expected M04 seed 219 and the pinned F-2 CPU reference");
  if (new Uint8Array(new Uint32Array([1]).buffer)[0] !== 1) throw Error("Requires little endian");
  const get = (file, start, size) =>
    new Float32Array(Uint8Array.from(file.subarray(start, start + 4 * size)).buffer);
  const w = get(weights, 1024, 224 * 256), b = get(weights, 230528, 224);
  const v = get(weights, 231552, 24 * 224), c = get(weights, 253184, 24);
  const joints = [], visual = [];
  for (const [batch, js, vs] of [[1, 177280, 194816], [2, 1006848, 1041792]]) {
    for (let i = 0; i < batch; ++i) {
      joints.push(get(reference, js + i * 17 * 256 * 4, 17 * 256));
      // visual is a strided view of the last 48 of 65 tokens, including item 2.
      visual.push(get(reference, vs + (i * 65 + 17) * 256 * 4, 48 * 256));
    }
  }
  return {w, b, v, c, joints, visual};
}

function run(weights, reference, hash) {
  const {w, b, v, c, joints, visual} = readM04(weights, reference, hash);
  const residual = (x, a = w, d = v) => linear(linear(x, a, b, true), d, c, false);
  const base = joints.map(x => residual(x)), activations = {}, matrices = {}, payloads = {};
  let dynamic;
  for (const method of ["sym", "fit_sym", "offset", "fit_offset", "token_sym", "token_offset"]) {
    const transform = rows => rows.map((x, i) =>
      activation(x, rows.filter((_, j) => j !== i), method));
    const j = transform(joints);
    if (method === "token_offset") dynamic = j;
    activations[method] = {
      joints: relative(joints, j), visual: relative(visual, transform(visual)),
      correction: relative(base, j.map(x => residual(x)))
    };
  }
  for (const [local, delta] of [[8, 8], [6, 8], [6, 6], [4, 4]]) {
    const a = quantize(w, b, local), d = quantize(v, c, delta);
    const bytes = new Uint8Array(a.bytes.length + d.bytes.length);
    bytes.set(a.bytes);
    bytes.set(d.bytes, a.bytes.length);
    const name = "w" + local + "_w" + delta;
    const compare = rows => relative(base, rows.map(x => residual(x, a.values, d.values)));
    matrices[name] = {bytes: bytes.length, sha256: hash(bytes),
      fp32Input: compare(joints), tokenA8Input: compare(dynamic)};
    if (delta === 8) payloads[name] = bytes;
  }
  return {report: {input: "F-2 CPU synthetic B1+B2, M04 correction only", activations, matrices}, payloads};
}

if (require.main === module) {
  const fs = require("node:fs"), path = require("node:path"), crypto = require("node:crypto");
  const ref = process.argv[2] || path.resolve(__dirname,
    "../../mambapose/workspace/architechure_research/whole/result/f2/evidence/cpu-reference.pt");
  const weights = path.resolve(__dirname, "../../system/mamba_part/results/mlp_margin-219.pt");
  const {report, payloads} = run(fs.readFileSync(weights), fs.readFileSync(ref),
    data => crypto.createHash("sha256").update(data).digest("hex"));
  if (process.argv[3]) throw Error("Legacy probe is report-only. Use integer.cjs to pack signed data.");
  console.log(JSON.stringify(report, null, 2));
}
module.exports = {run, readM04, linear};
