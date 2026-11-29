// What a page says: PP-OCRv5 (mobile) on onnxruntime-node, for home's documents
// library (home's docs/documents-plan.md, phase D2).
//
// Two small models. The detector finds where text is (a segmentation net, "DB");
// the recogniser reads one line of it (CTC). Between them this file does what
// PaddleOCR leaves to OpenCV: turns the detector's map into rectangles, joins the
// pieces of a line back into the line, and cuts each line out straightened.
//
// One recogniser, `eslav_PP-OCRv5_mobile_rec`, reads Russian, Ukrainian,
// Belarusian and English, so a page is never read twice and never needs to be
// told its language. Chosen by measurement against Tesseract (bench/ocr).
//
// Nothing a page says is ever logged or kept here: the text goes back to home in
// the answer and nowhere else.
import fs from "node:fs";
import path from "node:path";
import sharp from "sharp";
import type * as ort from "onnxruntime-node";
import { DecodeError, ModelsMissingError } from "./arcface.js";
import { LazySession } from "./scene.js";

/** The id home stamps on every page it stores text for. It names the weights AND
 *  how a page is prepared and its lines assembled: change the suffix when any of
 *  those change, and home reads its documents again. */
export const OCR_MODEL = "ppocr-v5-mobile-eslav/1";

/** The files in the models directory, as scripts/fetch-ocr-model.mjs names them. */
export const OCR_FILES = {
  detector: "det.onnx",
  recogniser: "rec.onnx",
  /** The recogniser's inference.yml: its alphabet is the `character_dict` list. */
  alphabet: "rec.yml"
} as const;

const DET_MEAN = [0.485, 0.456, 0.406];
const DET_STD = [0.229, 0.224, 0.225];
/** The detector looks at the page with its long side this many pixels. Measured
 *  (bench/ocr): 960 misses small print on a phone photo, 1536 buys nothing more. */
const DET_SIDE = 1280;
const REC_HEIGHT = 48;
const REC_MAX_WIDTH = 3200;
const REC_BATCH = 8;
/** As with the scene model, more threads than this wait on each other. */
const MAX_THREADS = 4;
/** A page larger than this on its long side is scaled down before anything else:
 *  a 600 dpi scan holds no more for the reader than the same page at 300. */
const MAX_PAGE_SIDE = 4000;

type OnnxRuntime = typeof import("onnxruntime-node");
let runtime: Promise<OnnxRuntime> | null = null;
function onnx(): Promise<OnnxRuntime> {
  runtime ??= import("onnxruntime-node");
  return runtime;
}

export interface OcrOptions {
  modelsDir: string;
  threads: number;
  /** Drop the models this long after their last use; 0 keeps them for good. */
  idleMs: number;
  log?: { warn(message: string): void; info(message: string): void };
}

export interface PageText {
  /** The page's text, a line per line of the page, top to bottom. */
  text: string;
  /** The page as it was read, in pixels. */
  width: number;
  height: number;
  /** Lines found on it. */
  lines: number;
}

export interface Pixels {
  data: Buffer;
  width: number;
  height: number;
}

/** A rectangle on the page, turned by `angle` (radians) about its centre. */
interface Box {
  cx: number;
  cy: number;
  w: number;
  h: number;
  angle: number;
  /** Which row of the page it belongs to, once lines are assembled. */
  row?: number;
}

/** The recogniser's alphabet, from the `character_dict` list in its inference.yml. */
export function readAlphabet(ymlPath: string): string[] {
  const lines = fs.readFileSync(ymlPath, "utf8").split(/\r?\n/);
  const start = lines.findIndex((line) => line.trim() === "character_dict:");
  if (start < 0) throw new ModelsMissingError(`No character_dict in ${ymlPath}.`);
  const chars: string[] = [];
  for (let i = start + 1; i < lines.length; i += 1) {
    const match = lines[i].match(/^\s*- (.*)$/);
    if (!match) break;
    let value = match[1];
    if (value.length >= 2 && value.startsWith("'") && value.endsWith("'")) value = value.slice(1, -1).replace(/''/g, "'");
    else if (value.length >= 2 && value.startsWith('"') && value.endsWith('"')) value = JSON.parse(value) as string;
    chars.push(value);
  }
  // Index 0 is the CTC blank; the model's last class is the space.
  return ["", ...chars, " "];
}

// ── The detector's map into rectangles ───────────────────────────────────────

type Point = [number, number];

function convexHull(points: Point[]): Point[] {
  const sorted = points.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const cross = (o: Point, a: Point, b: Point) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lower: Point[] = [];
  for (const p of sorted) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) lower.pop();
    lower.push(p);
  }
  const upper: Point[] = [];
  for (let i = sorted.length - 1; i >= 0; i -= 1) {
    const p = sorted[i];
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) upper.pop();
    upper.push(p);
  }
  return lower.slice(0, -1).concat(upper.slice(0, -1));
}

/** The smallest rectangle around a convex outline, with `w` along the text: the
 *  side within 45° of horizontal. */
export function minAreaRect(hull: Point[]): Box {
  let best: { area: number; cx: number; cy: number; w: number; h: number; angle: number } | null = null;
  const n = hull.length;
  for (let i = 0; i < n; i += 1) {
    const a = hull[i];
    const b = hull[(i + 1) % n];
    const len = Math.hypot(b[0] - a[0], b[1] - a[1]);
    if (len === 0) continue;
    const ux = (b[0] - a[0]) / len;
    const uy = (b[1] - a[1]) / len;
    let minU = Infinity, maxU = -Infinity, minV = Infinity, maxV = -Infinity;
    for (const p of hull) {
      const u = p[0] * ux + p[1] * uy;
      const v = -p[0] * uy + p[1] * ux;
      if (u < minU) minU = u;
      if (u > maxU) maxU = u;
      if (v < minV) minV = v;
      if (v > maxV) maxV = v;
    }
    const area = (maxU - minU) * (maxV - minV);
    if (!best || area < best.area) {
      const cu = (minU + maxU) / 2;
      const cv = (minV + maxV) / 2;
      best = { area, cx: cu * ux - cv * uy, cy: cu * uy + cv * ux, w: maxU - minU, h: maxV - minV, angle: Math.atan2(uy, ux) };
    }
  }
  if (!best) return { cx: hull[0]?.[0] ?? 0, cy: hull[0]?.[1] ?? 0, w: 0, h: 0, angle: 0 };
  let { w, h, angle } = best;
  while (angle > Math.PI / 4) { angle -= Math.PI / 2; [w, h] = [h, w]; }
  while (angle <= -Math.PI / 4) { angle += Math.PI / 2; [w, h] = [h, w]; }
  return { cx: best.cx, cy: best.cy, w, h, angle };
}

/** DB post-processing: threshold, connected regions, the smallest rectangle
 *  around each, grown back by the margin the net shrinks text by. Exported for
 *  the tests, which feed it a map drawn by hand. */
export function boxesFromMap(
  map: ArrayLike<number>, w: number, h: number, scaleX: number, scaleY: number,
  { thresh = 0.3, boxThresh = 0.6, unclip = 1.6, minSide = 3 } = {}
): Box[] {
  const seen = new Uint8Array(w * h);
  const stack: number[] = [];
  const boxes: Box[] = [];
  for (let start = 0; start < w * h; start += 1) {
    if (seen[start] || map[start] <= thresh) continue;
    seen[start] = 1;
    stack.push(start);
    // A region's outline is enough for its rectangle: the first and last pixel of each row.
    const rowMin = new Map<number, number>();
    const rowMax = new Map<number, number>();
    let sum = 0;
    let count = 0;
    while (stack.length > 0) {
      const at = stack.pop()!;
      const x = at % w;
      const y = (at - x) / w;
      sum += map[at];
      count += 1;
      const lo = rowMin.get(y);
      if (lo === undefined || x < lo) rowMin.set(y, x);
      const hi = rowMax.get(y);
      if (hi === undefined || x > hi) rowMax.set(y, x);
      for (let dy = -1; dy <= 1; dy += 1) {
        const ny = y + dy;
        if (ny < 0 || ny >= h) continue;
        for (let dx = -1; dx <= 1; dx += 1) {
          const nx = x + dx;
          if (nx < 0 || nx >= w) continue;
          const next = ny * w + nx;
          if (!seen[next] && map[next] > thresh) {
            seen[next] = 1;
            stack.push(next);
          }
        }
      }
    }
    if (count < 6 || sum / count < boxThresh) continue;
    const points: Point[] = [];
    for (const [y, x] of rowMin) points.push([x, y], [x, y + 1]);
    for (const [y, x] of rowMax) points.push([x + 1, y], [x + 1, y + 1]);
    const rect = minAreaRect(convexHull(points));
    if (Math.min(rect.w, rect.h) < minSide) continue;
    const grow = (rect.w * rect.h * unclip) / (2 * (rect.w + rect.h));
    // The page is scaled the same both ways to within a pixel; use the mean.
    const scale = (scaleX + scaleY) / 2;
    boxes.push({ cx: rect.cx * scaleX, cy: rect.cy * scaleY, w: (rect.w + 2 * grow) * scale, h: (rect.h + 2 * grow) * scale, angle: rect.angle });
  }
  return boxes;
}

// ── Pieces into lines ────────────────────────────────────────────────────────

function median(values: number[]): number {
  if (values.length === 0) return 0;
  const sorted = values.slice().sort((a, b) => a - b);
  return sorted[Math.floor(sorted.length / 2)];
}

/** The detector's pieces, joined into the lines they are pieces of. A justified
 *  page comes out word by word, and a short piece reads badly alone; a tilted
 *  page has its lines drifting down it. So: find the page's tilt, look at every
 *  piece along it, put pieces at one height in one row, and join neighbours that
 *  are a word-gap apart. A wider gap is a column, and stays two lines. */
export function mergeIntoLines(boxes: Box[]): Box[] {
  if (boxes.length === 0) return [];
  // The long pieces say how the page is tilted; a short one has no reliable angle.
  const long = boxes.filter((box) => box.w > box.h * 4);
  const tilt = median((long.length >= 3 ? long : boxes).map((box) => box.angle));
  const cos = Math.cos(tilt);
  const sin = Math.sin(tilt);
  const pieces = boxes
    .map((box) => ({ u: box.cx * cos + box.cy * sin, v: -box.cx * sin + box.cy * cos, w: box.w, h: box.h }))
    .sort((a, b) => a.v - b.v);

  const rows: { v: number; h: number; items: typeof pieces }[] = [];
  for (const piece of pieces) {
    const row = rows[rows.length - 1];
    if (row && Math.abs(piece.v - row.v) < Math.min(row.h, piece.h) * 0.5) {
      row.items.push(piece);
      row.v = (row.v * (row.items.length - 1) + piece.v) / row.items.length;
      row.h = Math.max(row.h, piece.h);
    } else {
      rows.push({ v: piece.v, h: piece.h, items: [piece] });
    }
  }

  const lines: Box[] = [];
  rows.forEach((row, rowIndex) => {
    row.items.sort((a, b) => a.u - b.u);
    let current: { left: number; right: number; top: number; bottom: number } | null = null;
    const flush = () => {
      if (!current) return;
      const u = (current.left + current.right) / 2;
      const v = (current.top + current.bottom) / 2;
      lines.push({ row: rowIndex, cx: u * cos - v * sin, cy: u * sin + v * cos, w: current.right - current.left, h: current.bottom - current.top, angle: tilt });
      current = null;
    };
    for (const piece of row.items) {
      const left = piece.u - piece.w / 2;
      const right = piece.u + piece.w / 2;
      const top = piece.v - piece.h / 2;
      const bottom = piece.v + piece.h / 2;
      if (current && left - current.right > row.h * 2) flush();
      if (!current) current = { left, right, top, bottom };
      else {
        current.right = Math.max(current.right, right);
        current.top = Math.min(current.top, top);
        current.bottom = Math.max(current.bottom, bottom);
      }
    }
    flush();
  });
  return lines;
}

// ── Look-alike letters ───────────────────────────────────────────────────────

const LATIN_TO_CYRILLIC = new Map<string, string>(Object.entries({
  A: "А", B: "В", C: "С", E: "Е", H: "Н", K: "К", M: "М", O: "О", P: "Р", T: "Т", X: "Х", Y: "У",
  a: "а", c: "с", e: "е", k: "к", o: "о", p: "р", x: "х", y: "у"
}));
const CYRILLIC_TO_LATIN = new Map<string, string>([...LATIN_TO_CYRILLIC].map(([latin, cyrillic]) => [cyrillic, latin]));
const CYRILLIC = /[Ѐ-ӿ]/;
const LATIN = /[A-Za-z]/;

/** A reader of two alphabets writes "НАС" as "HAC" now and then: the letters look
 *  the same and only their codes differ, which is exactly what a search cannot
 *  see past. A word is put into one alphabet when that is the only reading of it:
 *  a word of both, in the one most of its letters are; a word made wholly of
 *  look-alikes, in the alphabet of the page around it. */
export function repairScript(text: string): string {
  const cyrillic = (text.match(/[Ѐ-ӿ]/g) ?? []).length;
  const latin = (text.match(/[A-Za-z]/g) ?? []).length;
  const pageIsCyrillic = cyrillic > latin * 2;
  const pageIsLatin = latin > cyrillic * 2;
  return text.replace(/[A-Za-zЀ-ӿ]+/g, (word) => {
    const chars = [...word];
    const c = chars.filter((ch) => CYRILLIC.test(ch)).length;
    const l = chars.length - c;
    const allToCyrillic = chars.every((ch) => CYRILLIC.test(ch) || LATIN_TO_CYRILLIC.has(ch));
    const allToLatin = chars.every((ch) => LATIN.test(ch) || CYRILLIC_TO_LATIN.has(ch));
    const toCyrillic = () => chars.map((ch) => LATIN_TO_CYRILLIC.get(ch) ?? ch).join("");
    const toLatin = () => chars.map((ch) => CYRILLIC_TO_LATIN.get(ch) ?? ch).join("");
    if (c > 0 && l > 0) {
      // The alphabet most of the word is in, when the rest can be read that way;
      // failing that, the other one when the whole word can.
      const first = c >= l ? [allToCyrillic, toCyrillic] as const : [allToLatin, toLatin] as const;
      const second = c >= l ? [allToLatin, toLatin] as const : [allToCyrillic, toCyrillic] as const;
      if (first[0]) return first[1]();
      if (second[0]) return second[1]();
      return word;
    }
    if (l > 0 && pageIsCyrillic && allToCyrillic) return toCyrillic();
    if (c > 0 && pageIsLatin && allToLatin) return toLatin();
    return word;
  });
}

// ── The reader ───────────────────────────────────────────────────────────────

/** One line, cut out along its own angle and scaled to the recogniser's height. */
function cropLine(image: Pixels, box: Box): { data: Float32Array; width: number } {
  const width = Math.max(16, Math.min(REC_MAX_WIDTH, Math.round(box.w * (REC_HEIGHT / box.h))));
  const out = new Float32Array(3 * REC_HEIGHT * width);
  const cos = Math.cos(box.angle);
  const sin = Math.sin(box.angle);
  const stepX = box.w / width;
  const stepY = box.h / REC_HEIGHT;
  const plane = REC_HEIGHT * width;
  const { data, width: iw, height: ih } = image;
  // Outside the page is paper.
  const at = (x: number, y: number, c: number) => (x < 0 || y < 0 || x >= iw || y >= ih ? 255 : data[(y * iw + x) * 3 + c]);
  for (let y = 0; y < REC_HEIGHT; y += 1) {
    const v = (y + 0.5) * stepY - box.h / 2;
    for (let x = 0; x < width; x += 1) {
      const u = (x + 0.5) * stepX - box.w / 2;
      const sx = box.cx + u * cos - v * sin - 0.5;
      const sy = box.cy + u * sin + v * cos - 0.5;
      const x0 = Math.floor(sx);
      const y0 = Math.floor(sy);
      const fx = sx - x0;
      const fy = sy - y0;
      const index = y * width + x;
      for (let c = 0; c < 3; c += 1) {
        const value = at(x0, y0, c) * (1 - fx) * (1 - fy) + at(x0 + 1, y0, c) * fx * (1 - fy)
          + at(x0, y0 + 1, c) * (1 - fx) * fy + at(x0 + 1, y0 + 1, c) * fx * fy;
        // BGR planes, scaled to -1..1, as PaddleOCR feeds it.
        out[(2 - c) * plane + index] = value / 127.5 - 1;
      }
    }
  }
  return { data: out, width };
}

async function decode(bytes: Buffer): Promise<Pixels> {
  try {
    const { data, info } = await sharp(bytes, { failOn: "none", limitInputPixels: 200_000_000 }).rotate()
      // A see-through scan is read on white, not on the black its alpha hides.
      .flatten({ background: "#ffffff" })
      .toColourspace("srgb")
      .resize(MAX_PAGE_SIDE, MAX_PAGE_SIDE, { fit: "inside", withoutEnlargement: true })
      .raw().toBuffer({ resolveWithObject: true });
    if (info.channels === 3) return { data, width: info.width, height: info.height };
    if (info.channels !== 1) throw new DecodeError(`Unexpected ${info.channels}-channel image.`);
    const rgb = Buffer.alloc(info.width * info.height * 3);
    for (let i = 0; i < data.length; i += 1) rgb[i * 3] = rgb[i * 3 + 1] = rgb[i * 3 + 2] = data[i];
    return { data: rgb, width: info.width, height: info.height };
  } catch (err) {
    if (err instanceof DecodeError) throw err;
    throw new DecodeError(err instanceof Error ? err.message : String(err));
  }
}

export class OcrModel {
  private readonly detector: LazySession;
  private readonly recogniser: LazySession;
  private alphabet: string[] | null = null;

  constructor(private readonly options: OcrOptions) {
    const session = { ...options, threads: Math.min(options.threads, MAX_THREADS) };
    this.detector = new LazySession(path.join(options.modelsDir, OCR_FILES.detector), "text detector", {
      ...session,
      // The detector sees a whole page at a time and holds on to the memory for the
      // largest it has seen. Without its pool the reader as a whole needs half the
      // memory (365 MB against 727 on four scanned pages) at the same speed.
      leanMemory: true
    });
    this.recogniser = new LazySession(path.join(options.modelsDir, OCR_FILES.recogniser), "text reader", session);
    // The recogniser keeps its pool: it runs dozens of times a page, and without
    // one a page takes twice as long (measured: 26 s against 13 for four pages).
  }

  /** Whether every file is where it should be. */
  modelsPresent(): boolean {
    return Object.values(OCR_FILES).every((name) => fs.existsSync(path.join(this.options.modelsDir, name)));
  }

  loaded(): boolean {
    return this.detector.loaded() || this.recogniser.loaded();
  }

  private requireModels(): void {
    if (!this.modelsPresent()) {
      throw new ModelsMissingError(`Text reading models not found in ${this.options.modelsDir}. Run "npm run fetch:ocr-model" to download them (about 13 MB).`);
    }
  }

  /** What one page says. The bytes are an image: a scan or a photo of a paper. */
  async read(bytes: Buffer): Promise<PageText> {
    this.requireModels();
    return this.readPixels(await decode(bytes));
  }

  /** The same for a page already in memory as RGB pixels: a page of a PDF, drawn
   *  (src/pdf.ts). */
  async readPixels(image: Pixels): Promise<PageText> {
    this.requireModels();
    this.alphabet ??= readAlphabet(path.join(this.options.modelsDir, OCR_FILES.alphabet));
    const pieces = await this.detect(image);
    const boxes = mergeIntoLines(pieces);
    const lines = await this.recognise(image, boxes);

    const rows = new Map<number, { cx: number; text: string }[]>();
    for (const line of lines) {
      const row = rows.get(line.row) ?? [];
      row.push(line);
      rows.set(line.row, row);
    }
    const text = [...rows.keys()].sort((a, b) => a - b)
      .map((key) => rows.get(key)!.sort((a, b) => a.cx - b.cx).map((item) => item.text).join("  "))
      .join("\n");
    return { text: repairScript(text), width: image.width, height: image.height, lines: rows.size };
  }

  private async detect(image: Pixels): Promise<Box[]> {
    const ratio = DET_SIDE / Math.max(image.width, image.height);
    const w = Math.max(32, Math.round((image.width * ratio) / 32) * 32);
    const h = Math.max(32, Math.round((image.height * ratio) / 32) * 32);
    const resized = await sharp(image.data, { raw: { width: image.width, height: image.height, channels: 3 } })
      .resize(w, h, { fit: "fill", kernel: "lanczos3" }).raw().toBuffer();
    const plane = h * w;
    const input = new Float32Array(3 * plane);
    for (let i = 0; i < plane; i += 1) {
      input[i] = (resized[i * 3 + 2] / 255 - DET_MEAN[0]) / DET_STD[0];
      input[plane + i] = (resized[i * 3 + 1] / 255 - DET_MEAN[1]) / DET_STD[1];
      input[2 * plane + i] = (resized[i * 3] / 255 - DET_MEAN[2]) / DET_STD[2];
    }
    return this.detector.use(async (session) => {
      const { Tensor } = await onnx();
      const out = await session.run({ [session.inputNames[0]]: new Tensor("float32", input, [1, 3, h, w]) });
      return boxesFromMap(out[session.outputNames[0]].data as Float32Array, w, h, image.width / w, image.height / h);
    });
  }

  private async recognise(image: Pixels, boxes: Box[]): Promise<{ row: number; cx: number; text: string }[]> {
    const alphabet = this.alphabet!;
    const crops = boxes.map((box) => ({ box, ...cropLine(image, box) })).sort((a, b) => a.width - b.width);
    const lines: { row: number; cx: number; text: string }[] = [];
    await this.recogniser.use(async (session) => {
      const { Tensor } = await onnx();
      for (let start = 0; start < crops.length; start += REC_BATCH) {
        const batch = crops.slice(start, start + REC_BATCH);
        const width = batch[batch.length - 1].width;
        const plane = REC_HEIGHT * width;
        const input = new Float32Array(batch.length * 3 * plane);
        batch.forEach((crop, n) => {
          const own = REC_HEIGHT * crop.width;
          for (let c = 0; c < 3; c += 1) {
            for (let y = 0; y < REC_HEIGHT; y += 1) {
              input.set(crop.data.subarray(c * own + y * crop.width, c * own + (y + 1) * crop.width), n * 3 * plane + c * plane + y * width);
            }
          }
        });
        const out = await session.run({ [session.inputNames[0]]: new Tensor("float32", input, [batch.length, 3, REC_HEIGHT, width]) });
        const tensor = out[session.outputNames[0]] as ort.Tensor;
        const [, steps, classes] = tensor.dims as number[];
        const values = tensor.data as Float32Array;
        batch.forEach((crop, n) => {
          let text = "";
          let previous = 0;
          let confidence = 0;
          let kept = 0;
          for (let t = 0; t < steps; t += 1) {
            const offset = (n * steps + t) * classes;
            let best = 0;
            let bestValue = -Infinity;
            for (let c = 0; c < classes; c += 1) {
              const value = values[offset + c];
              if (value > bestValue) { bestValue = value; best = c; }
            }
            if (best !== 0 && best !== previous) {
              text += alphabet[best] ?? "";
              confidence += bestValue;
              kept += 1;
            }
            previous = best;
          }
          const clean = text.trim();
          // A line the reader is unsure of is noise on the paper more often than words.
          if (clean !== "" && kept > 0 && confidence / kept >= 0.5) lines.push({ row: crop.box.row ?? 0, cx: crop.box.cx, text: clean });
        });
      }
    });
    return lines;
  }

  /** Lets both models go now (shutdown, tests). */
  async unload(): Promise<void> {
    await Promise.all([this.detector.release(), this.recogniser.release()]);
  }
}
