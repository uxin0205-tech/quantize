"use strict";

const fx = require("../fixed.cjs");
const {readS16} = require("./probe.cjs");

// Integer units of 1/32000 represent the three decision boundaries exactly.
// Use the original 8-bit decision budget for each interval. Learn spacing inside it.
const EDGES = [0, 40, 80, 160, 320, 640, 1280, 2560, 4800, 8000, 8800,
  12800, 16000, 19200, 22400, 25600, 28800, 30400, 32000];
const RANGES = [[0, 8, 38], [8, 9, 26], [9, 10, 6], [10, 18, 186]];
const THRESHOLDS = [[4800, 38], [8000, 64], [8800, 70]];
const interval = x => {
  if ((x | 0) !== x || x < 0 || x > 32000) throw Error("Invalid fixed-point score");
  let i = 0;
  while (i < 17 && x >= EDGES[i + 1]) ++i;
  return i;
};

// Offline. Minimize a histogram approximation of L1 error by marginal benefit.
function fitScores(scores, groups) {
  const counts = new Int32Array(18), bins = new Int8Array(18).fill(1);
  scores.forEach((v, i) => {
    if (!(groups[i] & 1)) ++counts[interval(Math.floor(v * 32000))];
  });
  for (const [first, stop, budget] of RANGES) {
    for (let b = stop - first; b < budget; ++b) {
      let best = -1, winner = -1;
      for (let i = first; i < stop; ++i) {
        if (bins[i] === 127) continue;
        const gain = counts[i] * (EDGES[i + 1] - EDGES[i]) / (bins[i] * (bins[i] + 1));
        if (gain > best) { best = gain; winner = i; }
      }
      if (winner < 0) throw Error("Code budget exhausted");
      ++bins[winner];
    }
  }
  return bins;
}

// Runtime: signed INT8 output. Threshold comparisons need no division or sigmoid.
function encodeScore(raw, bins) {
  const j = interval(raw);
  let base = -128;
  for (let i = 0; i < j; ++i) base += bins[i];
  const offset = Math.floor((raw - EDGES[j]) * bins[j] / (EDGES[j + 1] - EDGES[j]));
  return base + Math.min(bins[j] - 1, offset);
}
function decodeScore(code, bins) {
  let index = code + 128;
  for (let j = 0; j < bins.length; ++j) {
    if (index < bins[j])
      return EDGES[j] + Math.floor((2 * index + 1) * (EDGES[j + 1] - EDGES[j]) / (2 * bins[j]));
    index -= bins[j];
  }
  throw Error("Bad score code");
}

// Stage9 qSiLU dyadic coefficients. Integer shifts cover Q3 through Q6.
function qsilu(x, f) {
  if ((x | 0) !== x || x < -128 || x > 127 || ![3, 4, 5, 6].includes(f)) throw Error("Bad qSiLU input");
  const u = Math.abs(x), unit = 1 << f;
  if (u >= 8 * unit) return Math.max(x, 0);
  const [a, b, c] = u < unit ? [228, 0, 0] : u < 2 * unit ? [92, 272, -136] :
    u < 4 * unit ? [-22, 728, -592] : [-5, 592, -320];
  const raw = (512 * x + b * u + c * unit) * unit + a * u * u;
  return Math.min(127, Math.max(-128, fx.roundDiv(raw, 1024 * unit)));
}

// Box coordinates are signed Q4 pixels. The receiver already has the box.
// One signed byte per endpoint coordinate, no extra scale in the payload.
function endpoint(point, left, right) {
  for (const v of [point, left, right]) if ((v | 0) !== v || v > 32767 || v < -32768)
    throw Error("Q4 pixel out of range");
  let step = 1;
  while (254 * step < right - left) step *= 2;
  const center2 = left + right;
  const raw = fx.roundDiv(2 * point - center2, 2 * step);
  const code = Math.min(127, Math.max(-128, raw));
  return {code, clipped: code !== raw, value2: center2 + 2 * code * step};
}

function evaluateScores(data, bins, adaptive) {
  const {s, groups, tp, fp, g} = data;
  let n = 0, kept = 0, flips = 0, error = 0, keptError = 0, hits = 0, falseAlarms = 0;
  const gt = g.reduce((a, x, i) => a + (i & 1 ? x : 0), 0);
  s.forEach((x, i) => {
    if (!(groups[i] & 1)) return;
    const raw = Math.floor(32000 * x);
    const q = adaptive ? encodeScore(raw, bins) : fx.roundDiv(raw * 255, 32000) - 128;
    const decoded = adaptive ? decodeScore(q, bins) / 32000 : (q + 128) / 255;
    const accept = q >= -64;
    const diff = Math.abs(x - decoded);
    ++n;
    error += diff;
    if (x >= 0.25) { ++kept; keptError += diff; }
    if (accept !== (x >= 0.25)) ++flips;
    if (accept) { hits += tp[i * 10]; falseAlarms += fp[i * 10]; }
  });
  return {matches: n, fp32Kept: kept, flips, mae: error / n, keptMae: keptError / kept,
    fixedMatchF1Percent: 200 * hits / (gt + hits + falseAlarms)};
}

function run(panel, archive, frames, hash, inflate) {
  const data = readS16(panel, archive, frames, hash, inflate);
  const w = data.update.subarray(0, 256), b = data.update.subarray(256);
  const bytes = fx.fitMatrix(w, b);
  const bins = fitScores(data.s, data.groups);
  const payload = new Int8Array(bytes.length + bins.length);
  payload.set(bytes);
  payload.set(bins, bytes.length);
  const layer = fx.matrix(payload.subarray(0, 260), 1, 256), config = payload.subarray(260);
  const restored = Float32Array.from(layer.w, q => q * layer.mul[0] / 2 ** layer.fw);
  let prev = -129;
  for (let raw = 0; raw <= 32000; ++raw) {
    const code = encodeScore(raw, config);
    if (code < prev || code < -128 || code > 127) throw Error("Non-monotone score");
    for (const [threshold, boundary] of THRESHOLDS)
      if ((raw >= threshold) !== (code + 128 >= boundary)) throw Error("Decision changed");
    prev = code;
  }
  let count = 0, clipped = 0, sum = 0, peak = 0;
  for (const frame of frames) for (const bat of frame.bats) {
    const box = bat.bbox.map(v => Math.round(v * 16));
    for (const point of bat.keypoints) {
      const q = [0, 1].map(i => endpoint(Math.round(16 * point[i]), box[i], box[i + 2]));
      const d = Math.hypot(q[0].value2 / 32 - point[0], q[1].value2 / 32 - point[1]);
      ++count;
      if (q.some(v => v.clipped)) ++clipped;
      sum += d;
      peak = Math.max(peak, d);
    }
  }
  const report = {
    scope: "S16 classifier delta, cached person matches, bat endpoint coding",
    bytes: payload.length, sha256: hash(payload),
    ballDelta: {weightRelativeL2Percent: fx.error(w, restored).percent,
      biasAbsoluteError: Math.abs(b[0] - layer.bias[0] / 2 ** layer.fb)},
    scores: {split: "fit even group IDs, report odd group IDs", levels: Array.from(config),
      uniform: evaluateScores(data, config, false), aligned: evaluateScores(data, config, true)},
    endpoints: {count, clipped, meanPx: sum / count, peakPx: peak}
  };
  return {report, payload};
}

if (require.main === module) {
  const fs = require("node:fs"), path = require("node:path"), crypto = require("node:crypto");
  const read = file => fs.readFileSync(path.resolve(__dirname, "../../system", file));
  const {report, payload} = run(read("yolo_part/bbat_f1/results/panel.json"),
    read("comparision/results/s16-low-matches.npz"),
    JSON.parse(read("single_view_actshape_f2/data/20230908000001_results.json").toString()),
    data => crypto.createHash("sha256").update(data).digest("hex"),
    data => require("node:zlib").inflateRawSync(data));
  if (process.argv[2]) fs.writeFileSync(process.argv[2], payload, {flag: "wx"});
  console.log(JSON.stringify(report, null, 2));
}
module.exports = {run, encodeScore, decodeScore, endpoint, qsilu};
