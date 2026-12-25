"use strict";

// Run with Node.js. One direct-address index per existing E-1 node, in ROM order.
const sources = [
  "181099e3f3af161d1bbbec707e0eb1f7636a5bc9d14ba8ea386c435a414d9462",
  "2a8e7d35631433d4fd287fbf6deeb79d25f2ead93ee0349ad5f40ad4e04cece7",
  "e19548849ad01d89970357becc09fd2db6b51936be4115b7f1556f8d65a7b0d8",
  "8beefeb95be3456120e7200cd2cb6bac4de398fe26ed7416cce0e9ff75e703e6"
];
const shapes = [[1536, 32], [1152, 16], [1152, 16], [2304, 16]];
const lengths = [192, 192, 192, 48];
const expected = "62a462e540bbe2b3b494a72013274a5aedaf846c10f91c9b3229c53526d0dca9";

function fit(rom, tail) {
  // Only the initialization knows the scan lengths. The Lloyd updates have unit weight.
  const grid = new Float32Array(256);
  for (let i = 1; i < 255; ++i) {
    let lo = 0, hi = 1;
    for (let k = 0; k < 32; ++k) {
      const a = (lo + hi) / 2;
      const p = tail ? (a + 0.1 * a ** 48 + 0.1 * a ** 192) / 1.2 : a;
      if (p < i / 255) lo = a;
      else hi = a;
    }
    grid[i] = (lo + hi) / 2;
  }
  grid[255] = 1;
  const sorted = Float32Array.from(rom.flatMap(row => Array.from(row))).sort();
  for (let iter = 0; iter < 60; ++iter) {
    const sums = new Float64Array(256), counts = new Uint32Array(256);
    let id = 0, changed = false;
    for (const a of sorted) {
      while (id < 255 && 2 * a > grid[id] + grid[id + 1]) ++id;
      sums[id] += a;
      ++counts[id];
    }
    for (let i = 1; i < 255; ++i) {
      if (!counts[i]) continue;
      const before = grid[i];
      grid[i] = sums[i] / counts[i];
      if (grid[i] !== before) changed = true;
    }
    if (!changed) break;
  }
  return grid;
}

function pack(rom, grid) {
  if (grid[0] !== 0 || grid[255] !== 1 ||
      grid.some((v, i) => i && !(grid[i - 1] < v))) throw Error("Invalid table");
  const bytes = new Uint8Array(1024 + 122880);
  const view = new DataView(bytes.buffer);
  grid.forEach((v, i) => view.setFloat32(4 * i, v, true));
  let pos = 1024;
  for (const row of rom) for (const a of row) {
    let lo = 0, hi = 255;
    while (lo < hi) {
      const i = (lo + hi) >>> 1;
      if (2 * a > grid[i] + grid[i + 1]) lo = i + 1;
      else hi = i;
    }
    bytes[pos++] = lo;
  }
  if (pos !== bytes.length) throw Error("Bad payload size");
  return bytes;
}

function decode(bytes) {
  const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.length);
  let pos = 1024;
  return shapes.map(([channels, width]) =>
    Float32Array.from({length: channels * width}, () => view.getFloat32(4 * bytes[pos++], true)));
}

// Identical interpolation inputs and additive terms for each candidate. Synthetic only.
function recurrence(rom, candidate, scenario) {
  let seed = 345, err = 0, energy = 0, count = 0;
  function random() {
    seed = (1664525 * seed + 1013904223) >>> 0;
    return seed / 4294967296;
  }
  for (let j = 0; j < 4; ++j) {
    const width = shapes[j][1], steps = lengths[j];
    for (let start = 0; start < rom[j].length; start += width) {
      let h = 0, hq = 0;
      for (let i = 0; i < steps; ++i) {
        const t = i / (steps - 1), r = random(), b = 2 * random() - 1;
        const z = scenario === "sweep" ? t : scenario === "near_one" ? 0.25 * r :
          scenario === "oscillating" ? 0.5 + 0.48 * Math.sin(8 * Math.PI * t) : r;
        const u = z * width, m = Math.min(width - 1, Math.floor(u)), k = start + m;
        function interp(row) {
          const left = m ? row[k - 1] : j === 0 ? row[k] : 1;
          return left + (row[k] - left) * (u - m);
        }
        h = h * interp(rom[j]) + b;
        hq = hq * interp(candidate[j]) + b;
        energy += h * h;
        err += (h - hq) ** 2;
        ++count;
      }
    }
  }
  if (count !== 847872) throw Error("Unexpected scan lengths");
  return 100 * Math.sqrt(err / energy);
}

function measure(rom, candidate) {
  let sum = 0, peak = 0, roundedToOne = 0, roundedToZero = 0;
  rom.forEach((row, j) => row.forEach((a, i) => {
    const q = candidate[j][i], d = Math.abs(a - q);
    peak = Math.max(peak, d);
    sum += d * d;
    if (a !== 1 && q === 1) ++roundedToOne;
    if (a !== 0 && q === 0) ++roundedToZero;
    if ((a === 0 || a === 1) && q !== a) throw Error("Endpoint changed");
  }));
  const stateRelativeL2Percent = {};
  for (const s of ["sweep", "near_one", "oscillating", "random"]) {
    stateRelativeL2Percent[s] = recurrence(rom, candidate, s);
  }
  return {rmse: Math.sqrt(sum / 122880), peak, roundedToOne, roundedToZero, stateRelativeL2Percent};
}

function readROM(read, hash) {
  return sources.map((source, i) => {
    const data = read(i);
    if (hash(data) !== source) throw Error("Wrong E-1 ROM " + i);
    const words = Uint32Array.from(data.toString().trim().split(/\s+/), s => parseInt(s, 16));
    const row = new Float32Array(words.buffer);
    if (row.length !== shapes[i][0] * shapes[i][1] ||
        row.some(a => !(a >= 0 && a <= 1))) throw Error("Malformed E-1 ROM");
    return row;
  });
}

function run(read, hash) {
  const rom = readROM(read, hash);
  const uniform = rom.map(row => row.map(a => Math.round(a * 255) / 255));
  const bytes = pack(rom, fit(rom, true));
  const sha256 = hash(bytes);
  if (sha256 !== expected) throw Error("Unexpected Scan8 digest " + sha256);
  const report = {
    sha256, fp32Bytes: 491520, uniformBytes: 122880, scan8Bytes: bytes.length,
    uniform: measure(rom, uniform),
    lloydUniformInit: measure(rom, decode(pack(rom, fit(rom, false)))),
    scan8: measure(rom, decode(bytes))
  };
  return {bytes, report};
}

if (require.main === module) {
  const fs = require("node:fs"), path = require("node:path"), crypto = require("node:crypto");
  const dir = process.argv[2] || path.resolve(__dirname,
    "../../system/system_review/snapshot/archive/mambapose/workspace/architechure_research/operator/result/rom");
  const {bytes, report} = run(i => fs.readFileSync(path.join(dir, "block" + i + ".mem")),
    data => crypto.createHash("sha256").update(data).digest("hex"));
  if (process.argv[3]) throw Error("Legacy probe is report-only. Use integer.cjs to pack signed data.");
  const bundled = path.join(__dirname, "e1_scan8.bin");
  if (fs.existsSync(bundled) && !fs.readFileSync(bundled).equals(bytes)) throw Error("Changed binary");
  console.log(JSON.stringify(report, null, 2));
}
module.exports = {run, readROM};
