// Scores OCR engines on the pages from pages.mjs.
//
//   node bench.mjs ppocr [detSide]     PP-OCRv5 mobile (det + East Slavic rec)
//   node bench.mjs tesseract [fast]    Tesseract 5 (tesseract.js), eng+rus
//
// Per page: character error rate against the page's known text, and the share of
// its words (4+ letters or digits) that come out exactly — what search needs.
// Writes out/<engine>.json and prints a table.
import fs from "node:fs";
import path from "node:path";
import { buildPages } from "./pages.mjs";

const normalise = (text) => text.normalize("NFC").replace(/[_]{3,}/g, " ").replace(/\s+/g, " ").trim();

function editDistance(a, b) {
  let previous = Array.from({ length: b.length + 1 }, (_, i) => i);
  for (let i = 1; i <= a.length; i += 1) {
    const current = [i];
    for (let j = 1; j <= b.length; j += 1) {
      current[j] = Math.min(previous[j] + 1, current[j - 1] + 1, previous[j - 1] + (a[i - 1] === b[j - 1] ? 0 : 1));
    }
    previous = current;
  }
  return previous[b.length];
}

const words = (text) => (normalise(text).toLowerCase().match(/[\p{L}\p{N}]{4,}/gu) ?? []);

function score(truth, got) {
  const a = normalise(truth);
  const b = normalise(got);
  const wanted = words(truth);
  const have = new Set(words(got));
  return {
    cer: editDistance(a, b) / a.length,
    wordsFound: wanted.filter((word) => have.has(word)).length / wanted.length
  };
}

async function ppocr(detSide) {
  const { createOcr } = await import("./ppocr.mjs");
  const ocr = await createOcr({ det: "models/det.onnx", rec: "models/rec.onnx", dict: "models/rec.yml", threads: Number(process.env.THREADS ?? 4), detSide });
  return { read: async (file) => (await ocr.read(fs.readFileSync(file))).text, close: async () => {} };
}

async function tesseract(variant) {
  const { createWorker } = await import("tesseract.js");
  // The data ships gzipped in the npm packages; tesseract.js wants one folder.
  const langDir = path.resolve(`out/tessdata-${variant}`);
  fs.mkdirSync(langDir, { recursive: true });
  for (const lang of ["eng", "rus"]) {
    fs.copyFileSync(`node_modules/@tesseract.js-data/${lang}/${variant}/${lang}.traineddata.gz`, path.join(langDir, `${lang}.traineddata.gz`));
  }
  const worker = await createWorker(["rus", "eng"], 1, { langPath: langDir, cachePath: langDir, gzip: true });
  return { read: async (file) => (await worker.recognize(file)).data.text, close: () => worker.terminate() };
}

const [engineName, option] = process.argv.slice(2);
const label = engineName === "ppocr" ? `ppocr-${option ?? 1536}` : `tesseract-${option === "fast" ? "fast" : "best"}`;
const pages = await buildPages(path.resolve("out/pages"));

const before = process.memoryUsage().rss;
const loadStart = performance.now();
const engine = engineName === "ppocr" ? await ppocr(Number(option ?? 1536)) : await tesseract(option === "fast" ? "4.0.0" : "4.0.0_best_int");
const loadMs = performance.now() - loadStart;

const rows = [];
let peak = 0;
for (const page of pages) {
  const start = performance.now();
  const text = await engine.read(page.file);
  const ms = performance.now() - start;
  peak = Math.max(peak, process.memoryUsage().rss);
  rows.push({ name: page.name, language: page.language, face: page.face, wear: page.wear, ms: Math.round(ms), ...score(page.truth, text), text });
}
await engine.close();

const mean = (list, pick) => list.reduce((sum, row) => sum + pick(row), 0) / (list.length || 1);
const pct = (value) => `${(value * 100).toFixed(1)}%`;
const summary = {};
for (const key of ["en", "ru"]) {
  for (const wear of ["clean", "scan", "phone", "faint"]) {
    const group = rows.filter((row) => row.language === key && row.wear === wear);
    summary[`${key}-${wear}`] = { cer: mean(group, (r) => r.cer), wordsFound: mean(group, (r) => r.wordsFound) };
  }
}
const result = {
  engine: label,
  loadMs: Math.round(loadMs),
  secondsPerPage: mean(rows.slice(1), (r) => r.ms) / 1000,
  memoryMb: Math.round((peak - before) / 1024 / 1024),
  cer: mean(rows, (r) => r.cer),
  wordsFound: mean(rows, (r) => r.wordsFound),
  summary,
  rows
};
fs.writeFileSync(`out/${label}.json`, JSON.stringify(result, null, 1));

console.log(`\n${label}: load ${result.loadMs} ms, ${result.secondsPerPage.toFixed(2)} s/page, +${result.memoryMb} MB`);
console.log(`all pages: character errors ${pct(result.cer)}, words found ${pct(result.wordsFound)}`);
for (const [name, value] of Object.entries(summary)) console.log(`  ${name.padEnd(10)} errors ${pct(value.cer).padStart(6)}  words ${pct(value.wordsFound).padStart(6)}`);
const worst = rows.slice().sort((a, b) => b.cer - a.cer).slice(0, 3);
console.log("worst:", worst.map((row) => `${row.name} ${pct(row.cer)}`).join(", "));
