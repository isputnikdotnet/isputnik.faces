// Scene-search model benchmark (isputnik.home docs/scene-search-plan.md, phase S0).
// Throwaway: measures candidates, ships nothing.
//
//   node bench.mjs <model-key> <photo-dir> [<photo-dir> …]
//   THREADS=4 caps the ONNX runtime's threads (the owner's server has four cores).
//
// One model per process, so the memory figure is that model's alone. Writes
// out/<key>.json (numbers, top results per query) and out/<key>.jpg (a contact
// sheet: one row per query, best match first).
import fs from "node:fs";
import path from "node:path";
import crypto from "node:crypto";
import { fileURLToPath } from "node:url";
import sharp from "sharp";
import {
  env, AutoProcessor, AutoTokenizer, RawImage,
  CLIPVisionModelWithProjection, CLIPTextModelWithProjection,
  SiglipVisionModel, SiglipTextModel
} from "@huggingface/transformers";

const here = path.dirname(fileURLToPath(import.meta.url));
env.localModelPath = path.join(here, "models");
env.allowRemoteModels = false;
sharp.cache(false);

const MODELS = {
  "clip-b32": { repo: "Xenova/clip-vit-base-patch32", kind: "clip", dtype: "fp32" },
  "clip-b32-q8": { repo: "Xenova/clip-vit-base-patch32", kind: "clip", dtype: "q8" },
  "clip-b16": { repo: "Xenova/clip-vit-base-patch16", kind: "clip", dtype: "fp32" },
  "siglip-b16": { repo: "Xenova/siglip-base-patch16-224", kind: "siglip", dtype: "fp32" },
  "siglip-b16-q8": { repo: "Xenova/siglip-base-patch16-224", kind: "siglip", dtype: "q8" }
};

// What a person would type. The last three are NOT in the test photos: their best
// scores show where "no real match" sits, which is what the cutoff has to exclude.
const QUERIES = [
  "snow", "mountains", "a lake", "boats", "flowers", "a dog", "a cat", "a horse",
  "the Eiffel Tower", "food on a table", "an astronaut", "autumn leaves", "a beach",
  "a church", "sunset", "a city street", "a rocket",
  "hockey", "a wedding", "a birthday cake"
];
const ABSENT = new Set(["hockey", "a wedding", "a birthday cake"]);
const TOP = 8;

const key = process.argv[2];
const dirs = process.argv.slice(3);
const model = MODELS[key];
if (!model || dirs.length === 0) {
  console.error(`usage: node bench.mjs <${Object.keys(MODELS).join("|")}> <photo-dir> …`);
  process.exit(2);
}
const threads = Number(process.env.THREADS || 0) || undefined;
const sessionOptions = threads ? { intraOpNumThreads: threads, interOpNumThreads: 1 } : {};
const outDir = path.join(here, "out");
const thumbDir = path.join(outDir, "thumbs");
fs.mkdirSync(thumbDir, { recursive: true });

const mb = (bytes) => Math.round(bytes / 1048576);
const rss = () => mb(process.memoryUsage().rss);

function walk(dir, found = []) {
  for (const entry of fs.readdirSync(dir, { withFileTypes: true })) {
    const full = path.join(dir, entry.name);
    if (entry.isDirectory()) walk(full, found);
    else if (/\.(jpe?g|png|webp)$/i.test(entry.name)) found.push(full);
  }
  return found;
}

// Home would send a stored thumbnail, not the original: make the stand-in once.
async function thumbnails(files) {
  const thumbs = [];
  for (const file of files) {
    const name = `${crypto.createHash("sha1").update(file).digest("hex").slice(0, 16)}.jpg`;
    const target = path.join(thumbDir, name);
    if (!fs.existsSync(target)) {
      try {
        const bytes = await sharp(fs.readFileSync(file)).rotate().resize(512, 512, { fit: "inside", withoutEnlargement: true }).jpeg({ quality: 82 }).toBuffer();
        fs.writeFileSync(target, bytes);
      } catch {
        continue; // not a picture sharp can open; the real scan would mark it failed
      }
    }
    thumbs.push({ file, thumb: target });
  }
  return thumbs;
}

function normalise(data) {
  const out = new Float32Array(data.length);
  let sum = 0;
  for (const v of data) sum += v * v;
  const norm = Math.sqrt(sum) || 1;
  for (let i = 0; i < data.length; i += 1) out[i] = data[i] / norm;
  return out;
}
const dot = (a, b) => { let s = 0; for (let i = 0; i < a.length; i += 1) s += a[i] * b[i]; return s; };
// The storage the plan proposes: one signed byte per number.
const toInt8 = (v) => { const out = new Int8Array(v.length); for (let i = 0; i < v.length; i += 1) out[i] = Math.max(-127, Math.min(127, Math.round(v[i] * 127))); return out; };

const files = dirs.flatMap((dir) => walk(dir)).sort();
const photos = await thumbnails(files);
console.log(`${key}: ${photos.length} photos, threads=${threads ?? "default"}`);

const base = rss();
let t = performance.now();
const processor = await AutoProcessor.from_pretrained(model.repo);
const Vision = model.kind === "clip" ? CLIPVisionModelWithProjection : SiglipVisionModel;
const vision = await Vision.from_pretrained(model.repo, { dtype: model.dtype, session_options: sessionOptions });
const visionLoadMs = performance.now() - t;

const embedImage = async (file) => {
  const image = await RawImage.read(file);
  const inputs = await processor(image);
  const out = await vision(inputs);
  return normalise((out.image_embeds ?? out.pooler_output).data);
};

for (let i = 0; i < 3; i += 1) await embedImage(photos[i % photos.length].thumb); // warm up
const perPhoto = [];
const vectors = [];
t = performance.now();
for (const photo of photos) {
  const started = performance.now();
  vectors.push(await embedImage(photo.thumb));
  perPhoto.push(performance.now() - started);
}
const imageMs = performance.now() - t;
const rssVision = rss();

t = performance.now();
const tokenizer = await AutoTokenizer.from_pretrained(model.repo);
const Text = model.kind === "clip" ? CLIPTextModelWithProjection : SiglipTextModel;
const text = await Text.from_pretrained(model.repo, { dtype: model.dtype, session_options: sessionOptions });
const textLoadMs = performance.now() - t;

const embedText = async (phrase) => {
  const inputs = tokenizer([`a photo of ${phrase}`], model.kind === "clip" ? { padding: true, truncation: true } : { padding: "max_length", truncation: true });
  const out = await text(inputs);
  return normalise((out.text_embeds ?? out.pooler_output).data);
};
await embedText("warm up");
const perQuery = [];
const results = [];
const int8 = vectors.map(toInt8);
let overlapSum = 0;
for (const phrase of QUERIES) {
  const started = performance.now();
  const q = await embedText(phrase);
  perQuery.push(performance.now() - started);
  const scores = vectors.map((v, i) => ({ i, score: dot(q, v) })).sort((a, b) => b.score - a.score);
  const q8 = toInt8(q);
  const scores8 = int8.map((v, i) => ({ i, score: dot(q8, v) })).sort((a, b) => b.score - a.score);
  const top20 = new Set(scores.slice(0, 20).map((s) => s.i));
  overlapSum += scores8.slice(0, 20).filter((s) => top20.has(s.i)).length / 20;
  results.push({
    phrase,
    absent: ABSENT.has(phrase),
    best: scores[0].score,
    eighth: scores[TOP - 1].score,
    median: scores[Math.floor(scores.length / 2)].score,
    top: scores.slice(0, TOP).map((s) => ({ file: path.relative(dirs[0], photos[s.i].file), thumb: photos[s.i].thumb, score: Number(s.score.toFixed(4)) }))
  });
}
const rssAll = rss();

perPhoto.sort((a, b) => a - b);
const summary = {
  key,
  repo: model.repo,
  dtype: model.dtype,
  threads: threads ?? "default",
  photos: photos.length,
  dims: vectors[0].length,
  visionLoadMs: Math.round(visionLoadMs),
  textLoadMs: Math.round(textLoadMs),
  photosPerSecond: Number((photos.length / (imageMs / 1000)).toFixed(1)),
  msPerPhotoMedian: Number(perPhoto[Math.floor(perPhoto.length / 2)].toFixed(1)),
  msPerQueryMedian: Number(perQuery.sort((a, b) => a - b)[Math.floor(perQuery.length / 2)].toFixed(1)),
  rssBaseMb: base,
  rssVisionMb: rssVision,
  rssBothMb: rssAll,
  int8Top20Overlap: Number((overlapSum / QUERIES.length).toFixed(3))
};
fs.writeFileSync(path.join(outDir, `${key}.json`), JSON.stringify({ summary, results }, null, 2));

// The contact sheet: a label, then the eight best, per query.
const CELL = 150;
const LABEL = 190;
const composites = [];
for (let row = 0; row < results.length; row += 1) {
  const r = results[row];
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${LABEL}" height="${CELL}"><rect width="100%" height="100%" fill="${r.absent ? "#5a1f1f" : "#1d2733"}"/><text x="8" y="60" font-family="Arial" font-size="17" fill="#fff">${r.phrase}</text><text x="8" y="90" font-family="Arial" font-size="13" fill="#bbb">${r.best.toFixed(3)} … ${r.eighth.toFixed(3)}</text><text x="8" y="110" font-family="Arial" font-size="12" fill="#888">median ${r.median.toFixed(3)}</text></svg>`;
  composites.push({ input: Buffer.from(svg), left: 0, top: row * CELL });
  for (let col = 0; col < r.top.length; col += 1) {
    const cell = await sharp(fs.readFileSync(r.top[col].thumb)).resize(CELL - 4, CELL - 4, { fit: "cover" }).toBuffer();
    composites.push({ input: cell, left: LABEL + col * CELL + 2, top: row * CELL + 2 });
  }
}
await sharp({ create: { width: LABEL + TOP * CELL, height: results.length * CELL, channels: 3, background: "#111" } })
  .composite(composites).jpeg({ quality: 80 }).toFile(path.join(outDir, `${key}.jpg`));

console.log(JSON.stringify(summary));
