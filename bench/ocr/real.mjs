// Real pages: renders a few pages of a PDF with PDFium, reads them with both
// engines, and compares each with the PDF's own text layer where it has one.
//
//   node real.mjs <file.pdf> <page> [<page> …]      pages are 1-based
//
// The text layer of a scanned book is itself somebody's OCR, so this is
// agreement between readers, not a score against the truth. The outputs are
// written to out/real/ to be read by eye.
import fs from "node:fs";
import path from "node:path";
import sharp from "sharp";
import { PDFiumLibrary } from "@hyzyla/pdfium";
import { createWorker } from "tesseract.js";
import { createOcr } from "./ppocr.mjs";

const [file, ...pageArgs] = process.argv.slice(2);
const outDir = path.resolve("out/real");
fs.mkdirSync(outDir, { recursive: true });

const normalise = (text) => text.normalize("NFC").replace(/­/g, "").replace(/-\s*\n\s*/g, "").replace(/\s+/g, " ").trim();
const words = (text) => (normalise(text).toLowerCase().match(/[\p{L}\p{N}]{4,}/gu) ?? []);
const overlap = (a, b) => {
  const wanted = words(a);
  const have = new Set(words(b));
  return wanted.length ? wanted.filter((word) => have.has(word)).length / wanted.length : NaN;
};
const pct = (value) => (Number.isNaN(value) ? "  n/a" : `${(value * 100).toFixed(1)}%`.padStart(6));

const library = await PDFiumLibrary.init();
const openStart = performance.now();
const document = await library.loadDocument(fs.readFileSync(file));
console.log(`${path.basename(file)}: ${document.getPageCount()} pages, opened in ${Math.round(performance.now() - openStart)} ms`);

const paddle = await createOcr({ det: "models/det.onnx", rec: "models/rec.onnx", dict: "models/rec.yml", threads: 4, detSide: Number(process.env.DET ?? 1280) });
const langDir = path.resolve("out/tessdata-4.0.0_best_int");
const tess = await createWorker(["rus", "eng"], 1, { langPath: langDir, cachePath: langDir, gzip: true });

for (const arg of pageArgs) {
  const number = Number(arg);
  const page = document.getPage(number - 1);
  const layer = page.getText();

  // 200 dpi: a PDF page is measured in points, 72 to the inch.
  const renderStart = performance.now();
  const image = await page.render({
    scale: 200 / 72,
    render: (options) => sharp(options.data, { raw: { width: options.width, height: options.height, channels: 4 } }).png().toBuffer()
  });
  const renderMs = performance.now() - renderStart;
  const png = Buffer.from(image.data);
  fs.writeFileSync(path.join(outDir, `p${number}.png`), png);

  let start = performance.now();
  const p = (await paddle.read(png)).text;
  const paddleMs = performance.now() - start;
  start = performance.now();
  const t = (await tess.recognize(png)).data.text;
  const tessMs = performance.now() - start;

  fs.writeFileSync(path.join(outDir, `p${number}.layer.txt`), layer);
  fs.writeFileSync(path.join(outDir, `p${number}.ppocr.txt`), p);
  fs.writeFileSync(path.join(outDir, `p${number}.tesseract.txt`), t);

  console.log(`page ${number}: ${image.width}x${image.height}, render ${Math.round(renderMs)} ms, text layer ${normalise(layer).length} chars`);
  console.log(`  ppocr      ${Math.round(paddleMs)} ms, ${normalise(p).length} chars, layer words it has ${pct(overlap(layer, p))}, its words in tesseract ${pct(overlap(p, t))}`);
  console.log(`  tesseract  ${Math.round(tessMs)} ms, ${normalise(t).length} chars, layer words it has ${pct(overlap(layer, t))}, its words in ppocr ${pct(overlap(t, p))}`);
}
await tess.terminate();
document.destroy();
library.destroy();
