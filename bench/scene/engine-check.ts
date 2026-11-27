// Does the ENGINE's own implementation (src/scene.ts: its resize, its prompt, its
// runtime) rank like the reference the benchmark judged? Embeds the benchmark's
// thumbnails through SceneModel and compares each query's top eight with
// out/siglip-b16-q8.json. Run after bench.mjs siglip-b16-q8:
//
//   npx tsx bench/scene/engine-check.ts
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { SceneModel } from "../../src/scene.js";

const here = path.dirname(fileURLToPath(import.meta.url));
const reference = JSON.parse(fs.readFileSync(path.join(here, "out", "siglip-b16-q8.json"), "utf8")) as {
  results: { phrase: string; top: { thumb: string; score: number }[] }[];
};
const thumbs = fs.readdirSync(path.join(here, "out", "thumbs")).map((name) => path.join(here, "out", "thumbs", name)).sort();
const scene = new SceneModel({ modelsDir: path.join(here, "..", "..", "models", "scene"), threads: Number(process.env.THREADS || 4), idleMs: 0 });
const dot = (a: Float32Array, b: Float32Array) => { let s = 0; for (let i = 0; i < a.length; i += 1) s += a[i] * b[i]; return s; };

await scene.embedImage(fs.readFileSync(thumbs[0]));
const started = performance.now();
const vectors: Float32Array[] = [];
for (const thumb of thumbs) vectors.push(await scene.embedImage(fs.readFileSync(thumb)));
const seconds = (performance.now() - started) / 1000;
console.log(`${thumbs.length} photos, ${(thumbs.length / seconds).toFixed(1)} per second, rss ${Math.round(process.memoryUsage().rss / 1048576)} MB (image model only)`);

let shared = 0;
for (const { phrase, top } of reference.results) {
  // The reference was given "a photo of <phrase>"; the engine adds that itself.
  const query = await scene.embedText(phrase);
  const mine = vectors.map((v, i) => ({ thumb: thumbs[i], score: dot(query, v) })).sort((a, b) => b.score - a.score).slice(0, 8);
  const theirs = new Set(top.map((t) => path.basename(t.thumb)));
  const same = mine.filter((m) => theirs.has(path.basename(m.thumb))).length;
  shared += same;
  console.log(`${phrase.padEnd(18)} best ${mine[0].score.toFixed(3)} (reference ${top[0].score.toFixed(3)})  top-8 shared ${same}  same first: ${path.basename(mine[0].thumb) === path.basename(top[0].thumb)}`);
}
console.log(`mean shared of 8: ${(shared / reference.results.length).toFixed(1)}; rss ${Math.round(process.memoryUsage().rss / 1048576)} MB (both models)`);
await scene.unload();
