"use strict";

const fx = require("../fixed.cjs");
const {readM04, linear} = require("./probe.cjs");
const {readROM} = require("./e1.cjs");
const transition = require("./scan_int.cjs");

const LOCAL = 2 + 224 * (256 + 2);
const DELTA = 2 + 24 * (224 + 2);

function readMLP(bytes) {
  if (!(bytes instanceof Int8Array) || bytes.length !== 4 + LOCAL + DELTA) throw Error("Invalid MLP");
  const [j, v, hidden, out] = bytes;
  return {j, v, hidden, out, local: fx.matrix(bytes.subarray(4, 4 + LOCAL), 224, 256),
    delta: fx.matrix(bytes.subarray(4 + LOCAL), 24, 224)};
}

// Integer part. Each tensor uses byte codes, byte zero points and byte step
// multipliers. Layer accumulators exist only until the next requantization.
function correct(model, joints, fixedRanges = {}) {
  if (joints.frac !== model.j) throw Error("Wrong joint format");
  const h = fx.encode(fx.linear(joints, model.local, model.hidden, true),
    224, model.hidden, fixedRanges.hidden);
  const d = fx.encode(fx.linear(h, model.delta, model.out),
    24, model.out, fixedRanges.out);
  return {h, d};
}

function packMLP(data) {
  const {w, b, v, c} = data;
  const local = fx.fitMatrix(w, b), delta = fx.fitMatrix(v, c);
  const layers = ["j", "v", "hidden", "out"];
  const rows = data.joints.map((j, i) => {
    const hidden = linear(j, w, b, true);
    return {j, v: data.visual[i], hidden, out: linear(hidden, v, c, false)};
  });
  function calibrate(cal) {
    const bytes = new Int8Array(4 + LOCAL + DELTA), ranges = {};
    for (let i = 0; i < layers.length; ++i) {
      const key = layers[i], arrays = cal.map(row => row[key]);
      bytes[i] = fx.inputQ(arrays);
      const joined = Float32Array.from(arrays.flatMap(a => Array.from(a)));
      ranges[key] = fx.range(fx.toFixed(joined, bytes[i]));
    }
    bytes.set(local, 4);
    bytes.set(delta, 4 + LOCAL);
    return {bytes, ranges};
  }
  const report = {};
  for (const mode of ["static", "token"]) {
    const metrics = {};
    for (const key of layers) metrics[key] = {sse: 0, energy: 0, clipped: 0, perSamplePercent: []};
    rows.forEach((row, i) => {
      const {bytes, ranges} = calibrate(rows.filter((_, j) => i !== j));
      const config = mode === "static" ? ranges : {};
      const model = readMLP(bytes);
      const j = fx.encode(fx.toFixed(row.j, model.j), 256, model.j, config.j);
      const v = fx.encode(fx.toFixed(row.v, model.v), 256, model.v, config.v);
      const {h, d} = correct(model, j, config);
      for (const [name, tensor] of Object.entries({j, v, hidden: h, out: d})) {
        const e = fx.error(row[name], fx.restore(tensor)), m = metrics[name];
        m.sse += e.sse;
        m.energy += e.energy;
        m.clipped += tensor.clipped;
        m.perSamplePercent.push(e.percent);
      }
    });
    for (const [key, item] of Object.entries(metrics)) {
      metrics[key] = {relativeL2Percent: 100 * Math.sqrt(item.sse / item.energy),
        clipped: item.clipped, perSamplePercent: item.perSamplePercent};
    }
    report[mode] = metrics;
  }
  // Refit the four fractional-bit counts on all three proxy inputs for local replay.
  // This payload is not the calibration of a full M04 on real crops.
  const {bytes} = calibrate(rows);
  return {bytes, report};
}

function run(rom, data, hash) {
  const scan = transition.pack(rom);
  const mlp = packMLP(data);
  const report = {
    scope: "Synthetic scan and F-2 CPU tokens with the actual M04 residual. No detector or AP.",
    scan: {bytes: scan.length, sha256: hash(scan), seed: 1219, variants: transition.test(rom, scan)},
    mlp: {bytes: mlp.bytes.length, sha256: hash(mlp.bytes), validation: mlp.report}
  };
  return {report, scan, reader: mlp.bytes};
}

if (require.main === module) {
  const fs = require("node:fs"), path = require("node:path"), crypto = require("node:crypto");
  const hash = x => crypto.createHash("sha256").update(x).digest("hex");
  const read = f => fs.readFileSync(path.resolve(__dirname, "../../system", f));
  const dir = "system_review/snapshot/archive/mambapose/workspace/architechure_research/operator/result/rom/";
  const rom = readROM(i => read(dir + "block" + i + ".mem"), hash);
  if (process.argv[3] === "--rom-only") {
    const scan = transition.pack(rom);
    const report = {bytes: scan.length, sha256: hash(scan), seed: 1219,
      variants: transition.test(rom, scan)};
    fs.writeFileSync(path.join(process.argv[2], "e1-int.bin"), scan, {flag: "wx"});
    console.log(JSON.stringify(report, null, 2));
    process.exit(0);
  }
  const ref = process.argv[3] || path.resolve(__dirname,
    "../../mambapose/workspace/architechure_research/whole/result/f2/evidence/cpu-reference.pt");
  const data = readM04(read("mamba_part/results/mlp_margin-219.pt"), fs.readFileSync(ref), hash);
  const {report, scan, reader} = run(rom, data, hash);
  if (process.argv[2]) {
    fs.writeFileSync(path.join(process.argv[2], "e1-int.bin"), scan, {flag: "wx"});
    fs.writeFileSync(path.join(process.argv[2], "m04-mlp-int.bin"), reader, {flag: "wx"});
  }
  console.log(JSON.stringify(report, null, 2));
}
module.exports = {run, correct, readMLP, packMLP};
