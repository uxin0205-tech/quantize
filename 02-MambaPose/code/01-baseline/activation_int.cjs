"use strict";

// Earlier v17 operator captures. These are real crop activations, not M04 AP data.
const NAMES = ["patch", "silu0", "mlp", "silu1", "silu2", "silu3", "stage3_mlp"];
const SPLITS = ["fit0", "fit1", "diagnostic"];
const SHA = [
  "2fe31357f0f9ea11ccc47775c0fe967923a4af2c82dae53fa5caf14af3f7fad5",
  "e50b70ab0d0aca2c22127fa7b7db402d6b5917df1f1e32215335bb9548ff2d82",
  "782eac1f9b44d4aa5c6f5fb58f32f6c53b064edfdf7c6fdf365b6769fac5134c"
];
const EDGES = [-512, -320, -256, -192, -128, -64, 0, 64, 128, 256, 512, 768,
  1024, 1536, 2048, 3072, 4096, 6144, 8192, 12288, 16384, 24576, 32768];
const SLOTS = EDGES.length - 1;
const ENTRY = 129 + 2 + SLOTS;

function readCaptures(read, hash) {
  return SPLITS.map((key, i) => {
    const bytes = read(key);
    if (hash(bytes) !== SHA[i]) throw Error("Mismatched " + key + " capture");
    // Offsets refer only to the three pinned archives. Tensor layout [2,32768].
    return NAMES.map((name, j) => {
      const p = 1152 + j * 262272;
      const xy = new Float32Array(Uint8Array.from(bytes.subarray(p, p + 262144)).buffer);
      return {name, x: xy.subarray(0, 32768), y: xy.subarray(32768)};
    });
  });
}

function interval(y) {
  let i = 0;
  while (i < SLOTS - 1 && y >= EDGES[i + 1]) ++i;
  return i;
}

// Fit a small even residual around ReLU. Table data are signed bytes, with
// offset -128 and a fixed Q10 unit for GELU or two Q10 units for SiLU.
function fit(train, escape) {
  const data = new Int8Array(ENTRY), table = data.subarray(0, 129);
  const count = new Int32Array(129), sum = new Float64Array(129);
  const hist = new Int32Array(SLOTS);
  const scale = data[129] = train.name.startsWith("silu") ? 2 : 1;
  const bins = data.subarray(131);
  let min = 0, max = 0;
  train.x.forEach((x, i) => {
    const y = train.y[i], k = Math.round(Math.abs(x) * 16);
    if (k <= 128) { ++count[k]; sum[k] += Math.max(0, x) - y; }
    const v = Math.round(y * 1024);
    ++hist[interval(v)];
    min = Math.min(min, v);
    max = Math.max(max, v);
  });
  const value = sum.map((v, i) => v * 1024 / (scale * (count[i] || 1)));
  value[0] = value[128] = 0;
  let last = 0;
  for (let k = 1; k <= 128; ++k) if (count[k] || k === 128) {
    for (let j = last + 1; j < k; ++j)
      value[j] = value[last] + (value[k] - value[last]) * (j - last) / (k - last);
    last = k;
  }
  table.set(value.map(v => Math.min(255, Math.max(0, Math.round(v))) - 128));
  // Interval endpoints are shared between adjacent bands, including exact zero.
  // Allocate each next interval where it most reduces the histogram MSE model.
  bins.fill(1);
  const total = escape ? 254 : 255;
  for (let used = SLOTS; used < total; ++used) {
    let gain = -1, idx = -1;
    for (let k = 0; k < SLOTS; ++k) {
      const width = EDGES[k + 1] - EDGES[k], n = bins[k];
      if (n >= 127 || n >= width) continue;
      const benefit = hist[k] * width ** 2 * (1 / n ** 2 - 1 / (n + 1) ** 2);
      if (benefit > gain) { gain = benefit; idx = k; }
    }
    ++bins[idx];
  }
  const step = Math.max(1, Math.ceil((max - min) / total));
  return {data, step, zero: Math.round(-min / step), total};
}

// Runtime starts at an integer preactivation accumulator with ten fractional bits.
function response(x, data) {
  if ((x | 0) !== x || x < -32768 || x > 32767) throw Error("Q10 activation outside INT16");
  const u = Math.abs(x), k = u >> 6, f = u & 63;
  let y = Math.max(x, 0);
  if (k < 128) {
    const r = (data[k] + 128) * (64 - f) + (data[k + 1] + 128) * f;
    y -= (r * data[129] + 32) >> 6;
  }
  return y;
}
function codeOf(y, data) {
  const i = interval(y), width = EDGES[i + 1] - EDGES[i], n = data[131 + i];
  let code = -128;
  for (let j = 0; j < i; ++j) code += data[131 + j];
  const local = Math.floor(((y - EDGES[i]) * n + (width >> 1)) / width);
  return code + Math.min(n, Math.max(0, local));
}
function decode(code, data) {
  let offset = code + 128;
  for (let i = 0; i < SLOTS; ++i) {
    const n = data[131 + i];
    if (offset <= n) {
      const width = EDGES[i + 1] - EDGES[i];
      return EDGES[i] + Math.floor((offset * width + (n >> 1)) / n);
    }
    offset -= n;
  }
  throw Error("Expected a side value");
}
function encodeStream(acc, data, escape) {
  const codes = new Int8Array(acc.length), side = [];
  for (let k = 0; k < acc.length; ++k) {
    const y = response(acc[k], data), q = codeOf(y, data);
    if (escape && Math.abs(y - decode(q, data)) > data[130]) {
      if (y < -32768 || y > 32767) throw Error("Exceptional value outside INT16");
      codes[k] = 127;
      side.push(y);
    } else codes[k] = q;
  }
  return {codes, side: Int16Array.from(side)};
}
function decodeStream(stream, data, escape) {
  let p = 0;
  const out = Int32Array.from(stream.codes, c => {
    if (!escape || c !== 127) return decode(c, data);
    if (p >= stream.side.length) throw Error("Missing exceptional value");
    return stream.side[p++];
  });
  if (p !== stream.side.length) throw Error("Extra exceptional values");
  return out;
}

function tune(policy, sample) {
  const errors = Int32Array.from(sample.x, x => {
    const y = response(Math.round(x * 1024), policy.data);
    return Math.abs(decode(codeOf(y, policy.data), policy.data) - y);
  }).sort();
  const limit = errors[Math.floor(0.999 * errors.length)];
  if (limit > 127) throw Error("Limit outside signed byte");
  policy.data[130] = limit;
}

function run(captures) {
  const [fit0, fit1, diagnostic] = captures;
  const payload = new Int8Array(ENTRY * NAMES.length);
  const results = {uniform: {}, adaptive: {}, adaptiveWithExceptions: {}};
  const totals = {};
  NAMES.forEach((name, i) => {
    const ordinary = fit(fit0[i], false), marked = fit(fit0[i], true);
    tune(marked, fit1[i]);
    payload.set(marked.data, i * ENTRY);
    const sample = diagnostic[i], acc = Int32Array.from(sample.x, x => Math.round(x * 1024));
    for (const method of Object.keys(results)) {
      const escape = method === "adaptiveWithExceptions";
      const data = escape ? payload.subarray(i * ENTRY, (i + 1) * ENTRY) : ordinary.data;
      let values, sideCount = 0;
      if (method === "uniform") {
        const {zero, step} = ordinary;
        values = acc.map(x => {
          const q = Math.round(response(x, data) / step) + zero;
          return (Math.max(0, Math.min(255, q)) - zero) * step;
        });
      } else {
        const stream = encodeStream(acc, data, escape);
        values = decodeStream(stream, data, escape);
        sideCount = stream.side.length;
      }
      let sse = 0, energy = 0, peak = 0;
      values.forEach((v, j) => {
        const d = v / 1024 - sample.y[j];
        sse += d * d;
        energy += sample.y[j] ** 2;
        peak = Math.max(peak, Math.abs(d));
      });
      results[method][name] = {relativeL2Percent: 100 * Math.sqrt(sse / energy), peak, sideCount};
      const t = totals[method] ||= {sse: 0, energy: 0, peak: 0, sideCount: 0, count: 0};
      t.sse += sse;
      t.energy += energy;
      t.count += values.length;
      t.peak = Math.max(peak, t.peak);
      t.sideCount += sideCount;
    }
  });
  for (const t of Object.values(totals)) {
    t.relativeL2Percent = 100 * Math.sqrt(t.sse / t.energy);
    t.streamBytes = t.count + t.sideCount * 2;
  }
  return {payload, report: {scope: "Archived v17 operator captures, seven sites, no end-to-end prediction",
    parameterBytes: payload.length, totals, sites: results}};
}

if (require.main === module) {
  const fs = require("node:fs"), path = require("node:path"), crypto = require("node:crypto");
  const dir = process.argv[2] || path.resolve(__dirname,
    "../../mambapose/workspace/architechure_research/operator/study/operator/runs/operator-compact-20261120-v17");
  const captures = readCaptures(name => fs.readFileSync(path.join(dir, name + "-samples.pt")),
    data => crypto.createHash("sha256").update(data).digest("hex"));
  const {payload, report} = run(captures);
  if (process.argv[3]) fs.writeFileSync(process.argv[3], payload, {flag: "wx"});
  console.log(JSON.stringify(report, null, 2));
}
module.exports = {run, readCaptures, encodeStream, decodeStream};
