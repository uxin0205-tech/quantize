"use strict";

// Offline fitting only. Indices and table values in the payload are integers.
// Exactly represent both 0 and 1 in signed 16 bits by centering Q15 on 0.5.
const SHAPES = [[1536, 32], [1152, 16], [1152, 16], [2304, 16]];
const ONE = 32768, LOW = 8, BANKS = 16;
const bankOf = (pos, length) => Math.floor((2 * pos + 1) * BANKS / (2 * length));

function fit(values) {
  values.sort((a, b) => a - b);
  if (!values.length) throw Error("Empty partition");
  const lo = values[0] / ONE, hi = values.at(-1) / ONE;
  const cdf = x => x + 0.08 * x ** 48 + 0.08 * x ** 192;
  const grid = new Int32Array(256);
  for (let i = 0; i < 256; ++i) {
    const p = cdf(lo) + i * (cdf(hi) - cdf(lo)) / 255;
    let a = lo, b = hi;
    for (let j = 0; j < 30; ++j) {
      const m = (a + b) / 2;
      if (cdf(m) < p) a = m;
      else b = m;
    }
    grid[i] = Math.round((a + b) * ONE / 2);
  }
  // Force every bank to admit the same smallest interior value. A feasible
  // non-increasing path always exists, even across adjacent codebooks.
  grid[0] = LOW + 1;
  for (let j = 0; j < 40; ++j) {
    const sum = new Int32Array(256), count = new Int32Array(256);
    let id = 0, changed = false;
    for (const x of values) {
      while (id < 255 && 2 * x > grid[id] + grid[id + 1]) ++id;
      sum[id] += x;
      ++count[id];
    }
    for (let i = 1; i < 256; ++i) if (count[i]) {
      const x = Math.round(sum[i] / count[i]);
      if (x !== grid[i]) changed = true;
      grid[i] = x;
    }
    if (!changed) break;
  }
  return grid;
}

// Pick the minimum total squared error subject to non-increasing decoded
// coefficients. Suffix minima over sorted codebooks cost O(256 * length).
function path(values, tables) {
  const n = values.length, codes = new Uint8Array(n);
  if (!n) return codes;
  let prev = new Float64Array(256), last;
  const parent = new Uint8Array(n * 256);
  for (let i = 0; i < n; ++i) {
    const grid = tables[bankOf(i, n)], current = new Float64Array(256);
    let k = 255, best = Infinity, index = 0;
    for (let j = 255; j >= 0; --j) {
      if (i) {
        while (k >= 0 && last[k] >= grid[j]) {
          if (prev[k] < best) { best = prev[k]; index = k; }
          --k;
        }
        parent[i * 256 + j] = index;
      }
      current[j] = (values[i] - grid[j]) ** 2 + (i ? best : 0);
    }
    prev = current;
    last = grid;
  }
  const best = Math.min(...prev);
  if (!Number.isFinite(best)) throw Error("No monotone path");
  codes[n - 1] = prev.indexOf(best);
  for (let i = n - 1; i > 0; --i) codes[i - 1] = parent[i * 256 + codes[i]];
  return codes;
}

function pack(rom) {
  const buckets = Array.from({length: BANKS}, () => []);
  const rows = SHAPES.map(([channels, width], j) => {
    if (rom[j].length !== channels * width) throw Error("Incorrect ROM shape");
    return Array.from({length: channels}, (_, c) => {
      const x = rom[j].subarray(c * width, (c + 1) * width);
      if (x.some((v, i) => !(v >= 0 && v <= 1) || (i && v > x[i - 1]))) throw Error("Bad curve");
      const q = Int32Array.from(x, v => Math.round(v * ONE));
      let start = 0, end = width;
      while (start < end && q[start] === ONE) ++start;
      while (end > start && q[end - 1] <= LOW) --end;
      const values = q.subarray(start, end);
      values.forEach((v, i) => buckets[bankOf(i, values.length)].push(v));
      return {start, values};
    });
  });
  const tables = buckets.map(fit);
  const bytes = new Uint8Array(BANKS * 512 + 3 * 6144 + 8 +
    buckets.reduce((acc, a) => acc + a.length, 0));
  const dv = new DataView(bytes.buffer);
  let p = 0;
  for (const grid of tables) for (const a of grid) {
    dv.setInt16(p, a - 16384, true);
    p += 2;
  }
  for (const block of rows) {
    const headers = p, offsets = headers + block.length;
    p = offsets + 2 * (block.length + 1);
    const base = p;
    for (let c = 0; c < block.length; ++c) {
      const {start, values} = block[c];
      bytes[headers + c] = start;
      dv.setInt16(offsets + c * 2, p - base, true);
      bytes.set(path(values, tables), p);
      p += values.length;
      if (p - base > 32767) throw Error("Block exceeds signed INT16 offset range");
    }
    dv.setInt16(offsets + block.length * 2, p - base, true);
  }
  if (p !== bytes.length) throw Error("Packing mismatch");
  return bytes;
}

// Deployment part. No floating-point coefficients, scales, or state.
// Q15 is centered by -16384 even when reading directly from packed storage.
function open(bytes) {
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.length);
  const read16 = p => dv.getInt16(p, true);
  let p = BANKS * 512;
  for (let bank = 0; bank < BANKS; ++bank) {
    let last = LOW;
    for (let i = 0; i < 256; ++i) {
      const v = read16(2 * (bank * 256 + i)) + 16384;
      if (v < last || v >= ONE) throw Error("Invalid coefficient");
      last = v;
    }
  }
  const get = SHAPES.map(([channels, width]) => {
    const starts = p, offsets = starts + channels, base = offsets + 2 * (channels + 1);
    if (read16(offsets) !== 0) throw Error("Invalid offset base");
    for (let i = 0; i < channels; ++i) {
      const a = read16(offsets + i * 2), b = read16(offsets + i * 2 + 2);
      if (a > b || bytes[starts + i] + b - a > width) throw Error("Invalid row");
    }
    p = base + read16(offsets + 2 * channels);
    if (p > bytes.length) throw Error("Truncated payload");
    return (c, k) => {
      const rel = k - bytes[starts + c];
      if (rel < 0) return 16384;
      const a = read16(offsets + 2 * c), n = read16(offsets + 2 * c + 2) - a;
      if (rel >= n) return -16384;
      const bank = bankOf(rel, n);
      return read16(2 * (bank * 256 + bytes[base + a + rel]));
    };
  });
  if (p !== bytes.length) throw Error("Unexpected trailing data");
  return get;
}

function decode(bytes) {
  const read = open(bytes);
  return SHAPES.map(([channels, width], j) => {
    const a = new Int16Array(channels * width);
    for (let c = 0; c < channels; ++c) for (let k = 0; k < width; ++k) {
      const i = c * width + k;
      a[i] = read[j](c, k);
      if (k && a[i] > a[i - 1]) throw Error("Non-monotone quantized curve");
    }
    return a;
  });
}

// A_t in [0,1] means that round(A_t * h) is between 0 and h. Therefore
// h_t lies between the smallest and largest suffix sums of the additive
// input. Prefix range bounds every suffix without knowing A_t in advance.
function safeShift(input) {
  if (!(input instanceof Int8Array) || !input.length || input.length > 192)
    throw Error("Expected signed Q7 increments for one scan");
  let sum = 0, lo = 0, hi = 0;
  for (const b of input) {
    sum += b;
    lo = Math.min(lo, sum);
    hi = Math.max(hi, sum);
  }
  let shift = 0;
  while (shift < 7 && ((hi - lo) << (shift + 1)) <= 32767) ++shift;
  return shift;
}

// Deployment primitive. Input positions are byte codes for the fixed knot domain.
// Coefficients and recurrent state are INT16. Products are transient INT32.
function scan(curve, repeatFirst, positions, increments, mode = "bounded") {
  if (!(curve instanceof Int16Array) || ![16, 32].includes(curve.length) ||
      !(positions instanceof Uint8Array) || positions.length !== increments.length ||
      !(increments instanceof Int8Array)) throw Error("Invalid scan input");
  if (!["int8", "bounded", "q7", "q10"].includes(mode)) throw Error("Unsupported state mode");
  const width = curve.length, small = mode === "int8";
  const shift = small ? -5 : mode === "q10" ? 3 : mode === "q7" ? 0 : safeShift(increments);
  const limit = small ? 127 : 32767;
  const out = small ? new Int8Array(positions.length) : new Int16Array(positions.length);
  let h = 0, clips = 0;
  for (let t = 0; t < positions.length; ++t) {
    const pos = positions[t] * width;
    const i = Math.min(width - 1, Math.floor(pos / 255)), f = pos - 255 * i;
    const a = i ? curve[i - 1] : repeatFirst ? curve[0] : 16384;
    const alpha = a + 16384 + Math.floor(((curve[i] - a) * f + 127) / 255);
    if (alpha < 0 || alpha > 32768) throw Error("Out-of-domain coefficient");
    const product = Math.imul(h, alpha);
    const raw = small ? (product + (increments[t] << 10) + 16384) >> 15 :
      ((product + 16384) >> 15) + (increments[t] << shift);
    if (raw > limit || raw < -limit - 1) ++clips;
    h = Math.max(-limit - 1, Math.min(limit, raw));
    out[t] = h;
  }
  if (mode === "bounded" && clips) throw Error("Broken prefix bound");
  return {out, shift, clips};
}

// Validation only. Every variant sees the same positions and increments,
// including the FP32-ROM reference. This isolates the recurrence from input error.
function test(rom, bytes, seed = 1219) {
  const tables = decode(bytes);
  const uq8 = rom.map(row => Int16Array.from(row, x => Math.round(Math.round(x * 255) * ONE / 255) - 16384));
  const full = rom.map(row => Int16Array.from(row, x => Math.round(x * ONE) - 16384));
  const variants = {
    uniform8: [uq8, "bounded"], full16: [full, "bounded"], bankState8: [tables, "int8"],
    bankQ7: [tables, "q7"], bankQ10: [tables, "q10"], bankBounded: [tables, "bounded"]
  };
  const stats = {};
  for (const [name, [v]] of Object.entries(variants)) {
    let sse = 0, peak = 0, roundsToOne = 0;
    v.forEach((values, j) => values.forEach((x, i) => {
      const y = rom[j][i], err = (x + 16384) / ONE - y;
      if (y < 1 && x === 16384) ++roundsToOne;
      sse += err * err;
      peak = Math.max(peak, Math.abs(err));
    }));
    stats[name] = {nodeRmse: Math.sqrt(sse / 122880), peak, roundsToOne, cases: {}};
  }
  for (const scenario of ["sweep", "near_one", "oscillating", "random", "dc"]) {
    let rng = seed, count = 0, energy = 0;
    const next = () => (rng = (Math.imul(1664525, rng) + 1013904223) >>> 0);
    const cases = Object.fromEntries(Object.keys(variants).map(k => [k, {sse: 0, clips: 0}]));
    const shifts = Array(8).fill(0);
    for (let j = 0; j < 4; ++j) {
      const [channels, width] = SHAPES[j], n = j === 3 ? 48 : 192;
      const p = new Uint8Array(n), b = new Int8Array(n), gt = new Float64Array(n);
      for (let c = 0; c < channels; ++c) {
        let h = 0;
        for (let i = 0; i < n; ++i) {
          const r = next() / 4294967296, u = i / (n - 1);
          const z = scenario === "sweep" ? u : scenario === "near_one" ? r / 4 :
            scenario === "oscillating" ? 0.5 + 0.48 * Math.sin(8 * Math.PI * u) : scenario === "dc" ? 0 : r;
          p[i] = Math.round(z * 255);
          b[i] = scenario === "dc" ? (c & 1 ? -128 : 127) : (next() >>> 24) - 128;
          const x = p[i] * width, k = Math.min(width - 1, Math.floor(x / 255));
          const off = c * width + k, row = rom[j], a = k ? row[off - 1] : j === 0 ? row[off] : 1;
          h = h * (a + (row[off] - a) * (x - 255 * k) / 255) + b[i] / 128;
          gt[i] = h;
          energy += h * h;
          ++count;
        }
        for (const [name, [v, mode]] of Object.entries(variants)) {
          const curve = v[j].subarray(c * width, (c + 1) * width);
          const {out, shift, clips} = scan(curve, j === 0, p, b, mode);
          const divisor = 2 ** (7 + shift);
          if (name === "bankBounded") ++shifts[shift];
          cases[name].clips += clips;
          for (let i = 0; i < n; ++i) cases[name].sse += (gt[i] - out[i] / divisor) ** 2;
        }
      }
    }
    if (count !== 847872) throw Error("Bad sequence lengths");
    for (const [name, {sse, clips}] of Object.entries(cases)) {
      const result = {relativeL2Percent: 100 * Math.sqrt(sse / energy), clips, count};
      if (name === "bankBounded") result.shiftHistogram = shifts;
      stats[name].cases[scenario] = result;
    }
  }
  return stats;
}

module.exports = {SHAPES, pack, open, decode, path, safeShift, scan, test};
