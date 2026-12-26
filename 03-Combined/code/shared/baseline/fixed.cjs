"use strict";

// Fixed-point reference for small dense layers. The only persisted parameters
// are signed bytes. Fraction counts are layer constants, not floating scales.
const clamp = (v, a, b) => Math.max(a, Math.min(v, b));
function check32(v) {
  if ((v | 0) !== v) throw Error("INT32 accumulator overflow");
  return v;
}
function roundDiv(v, d) {
  if (d < 1) throw Error("Invalid denominator");
  const q = Math.floor(v / d), rem = v - q * d;
  return q + +(rem * 2 > d || (rem * 2 === d && (q & 1)));
}
function rescale(v, from, to) {
  if (Math.abs(from - to) > 30) throw Error("Unsupported shift");
  return from >= to ? roundDiv(v, 1 << (from - to)) : check32(v * (1 << (to - from)));
}

// Offline calibration only.
function peak(a) {
  let p = 0;
  for (const x of a) {
    if (!Number.isFinite(x)) throw Error("Non-finite input");
    p = Math.max(p, Math.abs(x));
  }
  return p;
}
function fraction(p, limit) {
  if (!p) return 0;
  return clamp(Math.floor(Math.log2(limit / p)), -24, 24);
}
function fitMatrix(w, bias, bits = 8) {
  const rows = bias.length, cols = w.length / rows;
  if (!Number.isInteger(cols) || ![6, 8].includes(bits)) throw Error("Bad matrix");
  const max = (1 << (bits - 1)) - 1;
  const fw = fraction(peak(w), 127 * max), fb = fraction(peak(bias), 127);
  const bytes = new Int8Array(2 + 2 * rows + w.length);
  bytes[0] = fw;
  bytes[1] = fb;
  const model = matrix(bytes, rows, cols);
  for (let r = 0; r < rows; ++r) {
    // Exhaustive search over small integer multipliers, including clipping.
    const row = w.subarray(r * cols, (r + 1) * cols);
    let best = Infinity, m = 1;
    for (let s = 1; s <= 127; ++s) {
      let cost = 0;
      for (const v of row) {
        const q = clamp(Math.round(v * (2 ** fw) / s), -max - 1, max);
        cost += (v - q * s / (2 ** fw)) ** 2;
      }
      if (cost < best) { best = cost; m = s; }
    }
    model.mul[r] = m;
    model.bias[r] = Math.round(bias[r] * (2 ** fb));
    row.forEach((v, i) => {
      model.w[r * cols + i] = clamp(Math.round(v * (2 ** fw) / m), -max - 1, max);
    });
  }
  return bytes;
}
function matrix(data, rows, cols) {
  if (!(data instanceof Int8Array) || data.length !== 2 + rows * (cols + 2)) throw Error("Bad payload");
  return {rows, cols, fw: data[0], fb: data[1], mul: data.subarray(2, 2 + rows),
    bias: data.subarray(2 + rows, 2 + 2 * rows), w: data.subarray(2 + 2 * rows)};
}
function inputQ(arrays) {
  let span = 0;
  for (const a of arrays) {
    let lo = 0, hi = 0;
    for (const v of a) { lo = Math.min(lo, v); hi = Math.max(hi, v); }
    span = Math.max(span, hi - lo);
  }
  return fraction(span, 127 * 255);
}
function toFixed(a, frac) {
  return Int32Array.from(a, v => check32(Math.round(v * 2 ** frac)));
}

// Integer runtime. Dynamic ranges include zero and use an INT8 multiplier
// plus an INT8 zero point. No float scale is required at the dot product.
function range(input) {
  let lo = 0, hi = 0;
  for (const x of input) { lo = Math.min(lo, x); hi = Math.max(hi, x); }
  let step = clamp(roundDiv(hi - lo, 255), 1, 127);
  while (step < 127 && roundDiv(hi, step) - roundDiv(lo, step) > 255) ++step;
  return {step, zero: clamp(-roundDiv(lo, step) - 128, -128, 127)};
}
function encode(x, width, frac, fixed) {
  const n = x.length / width;
  if (!(x instanceof Int32Array) || !Number.isInteger(n)) throw Error("Input must be fixed point");
  const q = new Int8Array(x.length), m = new Int8Array(n), z = new Int8Array(n);
  let clipped = 0;
  for (let t = 0; t < n; ++t) {
    const a = t * width;
    const {step, zero} = fixed || range(x.subarray(a, a + width));
    m[t] = step;
    z[t] = zero;
    for (let i = a; i < a + width; ++i) {
      const v = roundDiv(x[i], step) + zero;
      if (v > 127 || v < -128) ++clipped;
      q[i] = clamp(v, -128, 127);
    }
  }
  return {q, m, z, frac, clipped, width};
}
function linear(input, layer, outputFrac, relu = false) {
  const {rows, cols, fw, fb, w, bias, mul} = layer;
  if (cols !== input.width || cols > 256) throw Error("Unsupported reduction length");
  const f = fw + input.frac - 7;
  const y = new Int32Array(input.m.length * rows);
  for (let t = 0; t < input.m.length; ++t) for (let r = 0; r < rows; ++r) {
    let sum = 0;
    for (let i = 0; i < cols; ++i)
      sum += (input.q[t * cols + i] - input.z[t]) * w[r * cols + i];
    // Round before applying the second multiplier to keep intermediates in INT32.
    const scaled = roundDiv(check32(sum * mul[r]), 128) * input.m[t];
    const raw = check32(check32(scaled) + rescale(bias[r], fb, f));
    const v = rescale(raw, f, outputFrac);
    y[t * rows + r] = relu ? Math.max(0, v) : v;
  }
  return y;  // Temporary accumulators. Requantize before storing the next activation.
}

// Scoring only. These floats never enter the integer runtime.
function restore(input) {
  return Float32Array.from(input.q, (q, i) => {
    const t = Math.floor(i / input.width);
    return (q - input.z[t]) * input.m[t] / 2 ** input.frac;
  });
}
function error(reference, y) {
  if (reference.length !== y.length) throw Error("Shape mismatch");
  let sse = 0, energy = 0;
  for (let i = 0; i < y.length; ++i) {
    sse += (reference[i] - y[i]) ** 2;
    energy += reference[i] ** 2;
  }
  return {sse, energy, percent: 100 * Math.sqrt(sse / (energy || 1))};
}
module.exports = {fitMatrix, matrix, inputQ, toFixed, range, encode, linear, restore, error, roundDiv};
