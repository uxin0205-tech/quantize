"use strict";

// Nearest-even symmetric weight grid, one FP32 step per output channel.
// Pack each matrix as [steps | float biases | signed codes, LSB first].
function roundEven(z) {
  return Math.abs(z % 1) === 0.5 ? 2 * Math.round(z / 2) : Math.round(z);
}

function quantize(w, bias, bits) {
  const f = Math.fround, rows = bias.length, cols = w.length / rows;
  if (![4, 6, 8].includes(bits) || !Number.isInteger(cols) || cols % 4) throw Error("Bad matrix");
  const top = 2 ** (bits - 1) - 1, mask = 2 ** bits - 1;
  const bytes = new Uint8Array(rows * 8 + w.length * bits / 8);
  const dv = new DataView(bytes.buffer), values = new Float32Array(w.length);
  let sse = 0, energy = 0, ptr = rows * 8;
  const code = (v, s) => Math.max(-top - 1, Math.min(top, roundEven(f(v / s))));
  for (let r = 0; r < rows; ++r) {
    const row = w.subarray(r * cols, (r + 1) * cols);
    let peak = 0, best = Infinity, step;
    for (const x of row) peak = Math.max(peak, Math.abs(x));
    for (const ratio of [1, 0.98, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.6, 0.5]) {
      const s = peak ? f(f(peak / top) * f(ratio)) : 1;
      let error = 0;
      for (const v of row) error += (v - f(code(v, s) * s)) ** 2;
      if (error < best) { best = error; step = s; }
    }
    if (!(step > 0) || !Number.isFinite(bias[r])) throw Error("Invalid parameter");
    dv.setFloat32(4 * r, step, true);
    dv.setFloat32(4 * (r + rows), bias[r], true);
    for (let i = 0; i < cols; i += 4) {
      let word = 0;
      for (let j = 0; j < 4; ++j) word |= (code(row[i + j], step) & mask) << (j * bits);
      for (let j = 0; j < bits / 2; ++j) bytes[ptr++] = word >>> (8 * j);
    }
  }
  if (ptr !== bytes.length) throw Error("Bad weight payload");
  // Score the actual serialized representation, including signed 6-bit boundaries.
  for (let i = 0; i < w.length; ++i) {
    const bit = i * bits, j = rows * 8 + (bit >>> 3);
    const v = ((bytes[j] | ((bytes[j + 1] || 0) << 8)) >>> (bit % 8)) & mask;
    const signed = v > top ? v - mask - 1 : v;
    const step = dv.getFloat32(4 * Math.floor(i / cols), true);
    if (signed !== code(w[i], step)) throw Error("Packing mismatch");
    values[i] = signed * step;
    sse += (w[i] - values[i]) ** 2;
    energy += w[i] ** 2;
  }
  return {bytes, values, relativeL2Percent: 100 * Math.sqrt(sse / (energy || 1))};
}
module.exports = {roundEven, quantize};
