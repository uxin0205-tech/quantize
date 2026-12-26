"use strict";

const {roundEven, quantize} = require("../weights.cjs");

function scores(s, tp, fp, gt, transform) {
  let kept = 0, flips = 0, truePositive = 0, falsePositive = 0;
  s.forEach((x, i) => {
    const retain = transform(x) >= 0.25;
    if (retain !== (x >= 0.25)) ++flips;
    if (retain) {
      ++kept;
      // The cached (10, N) TP/FP arrays are stored in Fortran order.
      truePositive += tp[10 * i];
      falsePositive += fp[10 * i];
    }
  });
  return {kept, flips, truePositive, falsePositive,
    f1Percent: 200 * truePositive / (gt + truePositive + falsePositive)};
}

function geometry(frames, local) {
  const errors = [];
  let clipped = 0;
  for (const frame of frames) for (const bat of frame.bats) {
    const box = bat.bbox.map(p => Math.round(p * 16) / 16);
    for (const point of bat.keypoints) {
      let overflow = false;
      const d = point.slice(0, 2).map((p, i) => {
        const dim = [1920, 1080][i];
        if (!local) return Math.round(p * 255 / dim) * dim / 255 - p;
        const span = Math.max(1, box[i + 2] - box[i]), center = (box[i + 2] + box[i]) / 2;
        const step = 2 ** Math.ceil(Math.log2(span / 254));
        const code = Math.round((p - center) / step);
        if (code < -128 || code > 127) overflow = true;
        return center + Math.min(127, Math.max(-128, code)) * step - p;
      });
      if (overflow) ++clipped;
      errors.push(Math.hypot(...d));
    }
  }
  errors.sort((a, b) => a - b);
  return {count: errors.length, clipped, meanPx: errors.reduce((a, b) => a + b, 0) / errors.length,
    p95Px: errors[Math.ceil(0.95 * errors.length) - 1], maxPx: errors.at(-1)};
}

function readS16(panel, archive, frames, hash, inflate) {
  if (hash(panel) !== "73d373306004994a7315d473934b8486bf1b882fb05d52d611c4154f5aec6cb9" ||
      hash(archive) !== "65ecba7fb3a7f99ea747a6f2ec77e8527ba00873e9c8789e64cdbb5c872e5304")
    throw Error("Expected frozen S16 panel and S16-only matches");
  if (frames.length !== 294 || frames.some((f, i) => f.frame_index !== i)) throw Error("Wrong clip");
  const update = new Float32Array(JSON.parse(panel.toString()).controls["s16-1.0-1.5"].layers["1"]["0"]);
  if (update.length !== 257) throw Error("Wrong S16 correction");
  // Fixed offsets refer only to the SHA-256 checked NPZ above. Each NPY header is 128 bytes.
  const read = (start, length, size) => {
    const data = inflate(archive.subarray(start, start + length), size);
    if (data.length !== size) throw Error("Truncated NPY");
    return Uint8Array.from(data.subarray(128));
  };
  const g = new Float64Array(read(56, 3577, 40128).buffer);
  const tp = read(3689, 18903, 947978), fp = read(22648, 33544, 947978);
  const s = new Float64Array(read(252227, 253938, 758408).buffer);
  const gt = g.reduce((a, b) => a + b, 0);
  if (gt !== 10777 || s.length !== 94785) throw Error("Bad matches");
  const groups = new BigInt64Array(read(56252, 195915, 758408).buffer);
  return {update, s, tp, fp, gt, groups: Int32Array.from(groups, Number), g};
}

function run(panel, archive, frames, hash, inflate) {
  const {update, s, tp, fp, gt, g} = readS16(panel, archive, frames, hash, inflate);
  const delta = {};
  let payload;
  for (const bits of [8, 6, 4]) {
    const q = quantize(update.subarray(0, 256), update.subarray(256), bits);
    delta["w" + bits] = {relativeL2Percent: q.relativeL2Percent, bytes: q.bytes.length, sha256: hash(q.bytes)};
    if (bits === 8) payload = q.bytes;
  }

  const transforms = {
    original: x => x,
    uniform8: x => roundEven(255 * x) / 255,
    aligned240: x => (Math.min(239, Math.floor(240 * x)) + 0.5) / 240
  };
  const person = {images: g.length, matches: s.length, gt};
  for (const [method, transform] of Object.entries(transforms))
    person[method] = scores(s, tp, fp, gt, transform);
  const bat = {frames: frames.length, global8: geometry(frames, false), local8: geometry(frames, true)};
  return {report: {stride16BallDelta: delta, fixedPersonMatches: person, batEndpoints: bat}, payload};
}

if (require.main === module) {
  const fs = require("node:fs"), path = require("node:path"), crypto = require("node:crypto");
  const read = file => fs.readFileSync(path.resolve(__dirname, "../../system", file));
  const {report, payload} = run(read("yolo_part/bbat_f1/results/panel.json"),
    read("comparision/results/s16-low-matches.npz"),
    JSON.parse(read("single_view_actshape_f2/data/20230908000001_results.json").toString()),
    data => crypto.createHash("sha256").update(data).digest("hex"),
    data => require("node:zlib").inflateRawSync(data));
  if (process.argv[2]) throw Error("Legacy probe is report-only. Use integer.cjs to pack signed data.");
  console.log(JSON.stringify(report, null, 2));
}
module.exports = {run, readS16};
