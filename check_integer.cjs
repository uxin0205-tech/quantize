"use strict";

// Fixed test vectors shared with gpu_check.py. No model inputs are written.
const fx = require("./fixed.cjs");
const yolo = require("./yolo/integer.cjs");
const reader = require("./mambapose/integer.cjs");
const scan = require("./mambapose/scan_int.cjs");

function check(ok, msg) {
  if (!ok) throw Error(msg);
}
function fixture() {
  const q = Int8Array.from({length: 17 * 256}, (_, i) => ((37 * i + 17) & 255) - 128);
  const m = Int8Array.from({length: 17}, (_, i) => i + 1);
  const z = Int8Array.from({length: 17}, (_, i) => i % 11 - 5);
  return {q, m, z, width: 256};
}

function verifyS16(payload, digest) {
  check(payload.length === 278, "S16 delta length");
  const layer = fx.matrix(payload.subarray(0, 260), 1, 256);
  const bins = payload.subarray(260);
  const codes = Int8Array.from({length: 32001}, (_, i) => yolo.encodeScore(i, bins));
  for (const [t, k] of [[4800, 38], [8000, 64], [8800, 70]]) {
    for (let i = 0; i <= 32000; ++i) {
      check((codes[i] + 128 >= k) === (i >= t), "Score threshold failed");
      check((yolo.decodeScore(codes[i], bins) >= t) === (i >= t), "Score decode failed");
    }
  }
  // Compare with the original Stage9 dyadic spline, including ties and exact tails.
  const values = new Int8Array(4 * 256);
  for (let f = 3; f <= 6; ++f) for (let code = -128; code < 128; ++code) {
    const s = 2 ** f, x = code / s, u = Math.abs(x);
    const even = u < 1 ? 57 / 256 * u * u :
      u < 2 ? 23 / 256 * u * u + 17 / 64 * u - 17 / 128 :
      u < 4 ? -11 / 512 * u * u + 91 / 128 * u - 37 / 64 :
      u < 8 ? -5 / 1024 * u * u + 37 / 64 * u - 5 / 16 : u * 0.5;
    const expected = (x / 2 + even) * s;
    const rounded = Math.abs(expected % 1) === 0.5 ? 2 * Math.round(expected / 2) : Math.round(expected);
    const y = yolo.qsilu(code, f);
    check(y === rounded, "Stage9 qSiLU mismatch");
    values[(f - 3) * 256 + code + 128] = y;
  }
  const pred = fx.linear({...fixture(), frac: 10}, layer, 8);
  check(pred.every(v => v >= -32768 && v <= 32767), "Test output overflow");
  return {s16: digest([codes, values, Int16Array.from(pred)])};
}

function verifyM04(rom, mlp, digest) {
  const model = reader.readMLP(mlp);
  const {h, d} = reader.correct(model, {...fixture(), frac: model.j});
  const curves = scan.decode(rom);
  let rejected = false;
  try { scan.open(rom.subarray(0, -1)); } catch { rejected = true; }
  check(rejected, "Invalid payload accepted");
  const parts = [];
  for (let j = 0; j < 4; ++j) {
    const [channels, width] = scan.SHAPES[j], n = j === 3 ? 48 : 192;
    const states = new Int16Array(channels * n), shifts = new Int8Array(channels);
    for (let c = 0; c < channels; ++c) {
      const curve = curves[j].subarray(c * width, (c + 1) * width);
      const p = Uint8Array.from({length: n}, (_, t) => c % 4 ? (37 * c + 71 * t) & 255 : 0);
      const b = Int8Array.from({length: n}, (_, t) => c % 4 ?
        ((c * 17 + t * 19 + 13) & 255) - 128 : c % 8 ? -128 : 127);
      const result = scan.scan(curve, j === 0, p, b);
      check(result.clips === 0, "Bounded state clipped");
      states.set(result.out, c * n);
      shifts[c] = result.shift;
    }
    parts.push(curves[j], states, shifts);
  }
  return {scan: digest(parts), mlp: digest([h.q, h.m, h.z, d.q, d.m, d.z])};
}

if (require.main === module) {
  const fs = require("node:fs"), path = require("node:path"), crypto = require("node:crypto");
  const read = name => fs.readFileSync(path.join(process.argv[2], name));
  function digest(items) {
    const hash = crypto.createHash("sha256");
    for (const item of items) hash.update(item);
    return hash.digest("hex");
  }
  const result = {};
  if (process.argv[3] === "s16") Object.assign(result, verifyS16(Int8Array.from(read("s16-int.bin")), digest));
  else if (process.argv[3] === "m04")
    Object.assign(result, verifyM04(read("e1-int.bin"), Int8Array.from(read("m04-mlp-int.bin")), digest));
  else throw Error("Provide a directory and s16 or m04");
  console.log(JSON.stringify(result));
}
module.exports = {verifyS16, verifyM04};
