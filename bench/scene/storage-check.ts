// How compactly can home store a vector without changing what a search returns?
// Compares each query's top 20 by full 32-bit vectors with the same search over
// 8-bit ones, two ways: a fixed scale (v × 127), and each vector scaled to its own
// largest value. Run from the repo root after bench.mjs:
//
//   npx tsx bench/scene/storage-check.ts
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { SceneModel } from "../../src/scene.js";

const here = path.dirname(fileURLToPath(import.meta.url));
const thumbs = fs.readdirSync(path.join(here, "out", "thumbs")).map((name) => path.join(here, "out", "thumbs", name)).sort();
const scene = new SceneModel({ modelsDir: path.join(here, "..", "..", "models", "scene"), threads: Number(process.env.THREADS || 8), idleMs: 0 });
const queries = ["snow", "mountains", "a lake", "boats", "flowers", "a dog", "a cat", "a horse", "food on a table", "an astronaut", "autumn leaves", "a beach", "a church", "sunset", "a city street", "a rocket", "hockey", "a wedding", "a birthday cake", "people at a table", "a child", "a bridge", "trees", "a car"];

const vectors: Float32Array[] = [];
for (const thumb of thumbs) vectors.push(await scene.embedImage(fs.readFileSync(thumb)));

const fixed = vectors.map((v) => Int8Array.from(v, (x) => Math.max(-127, Math.min(127, Math.round(x * 127)))));
const scaled = vectors.map((v) => {
  let max = 0; for (const x of v) max = Math.max(max, Math.abs(x));
  const q = Int8Array.from(v, (x) => Math.round((x / max) * 127));
  let norm = 0; for (const x of q) norm += x * x;
  return { q, norm: Math.sqrt(norm) };
});
let largest = 0; for (const v of vectors) for (const x of v) largest = Math.max(largest, Math.abs(x));
console.log(`${vectors.length} vectors; largest single value ${largest.toFixed(3)} (so v × 127 uses about ±${Math.round(largest * 127)} of ±127 at best)`);

const dot = (a: ArrayLike<number>, b: ArrayLike<number>) => { let s = 0; for (let i = 0; i < a.length; i += 1) s += a[i] * b[i]; return s; };
const top = (scores: number[], n: number) => scores.map((score, i) => ({ i, score })).sort((a, b) => b.score - a.score).slice(0, n);
let fixed20 = 0, scaled20 = 0, fixed8 = 0, scaled8 = 0, worst = 0;
for (const phrase of queries) {
  const q = await scene.embedText(phrase);
  const exact = vectors.map((v) => dot(q, v));
  const viaFixed = fixed.map((v) => dot(q, v));
  const viaScaled = scaled.map((v) => dot(q, v.q) / v.norm);
  for (let i = 0; i < exact.length; i += 1) worst = Math.max(worst, Math.abs(exact[i] - viaScaled[i]));
  for (const n of [20, 8]) {
    const want = new Set(top(exact, n).map((t) => t.i));
    const f = top(viaFixed, n).filter((t) => want.has(t.i)).length / n;
    const s = top(viaScaled, n).filter((t) => want.has(t.i)).length / n;
    if (n === 20) { fixed20 += f; scaled20 += s; } else { fixed8 += f; scaled8 += s; }
  }
}
const pct = (x: number) => `${((x / queries.length) * 100).toFixed(1)}%`;
console.log(`fixed scale:      top-20 kept ${pct(fixed20)}, top-8 kept ${pct(fixed8)}`);
console.log(`per-vector scale: top-20 kept ${pct(scaled20)}, top-8 kept ${pct(scaled8)}; largest score error ${worst.toFixed(5)}`);
await scene.unload();
