// PP-OCRv5 (mobile) on onnxruntime, without OpenCV: find the lines of text on a
// page (the detector, a DB segmentation net), cut each one out straightened, and
// read it (the recogniser, CTC). The benchmark's copy of what src/ocr.ts does.
import fs from "node:fs";
import ort from "onnxruntime-node";
import sharp from "sharp";

const DET_MEAN = [0.485, 0.456, 0.406];
const DET_STD = [0.229, 0.224, 0.225];
const REC_HEIGHT = 48;
const REC_MAX_WIDTH = 3200;

/** The recogniser's alphabet, from the `character_dict` list in its inference.yml. */
export function readDictionary(ymlPath) {
  const lines = fs.readFileSync(ymlPath, "utf8").split(/\r?\n/);
  const start = lines.findIndex((line) => line.trim() === "character_dict:");
  if (start < 0) throw new Error("no character_dict in " + ymlPath);
  const chars = [];
  for (let i = start + 1; i < lines.length; i += 1) {
    const match = lines[i].match(/^\s*- (.*)$/);
    if (!match) break;
    let value = match[1];
    if (value.startsWith("'") && value.endsWith("'") && value.length >= 2) value = value.slice(1, -1).replace(/''/g, "'");
    else if (value.startsWith('"') && value.endsWith('"') && value.length >= 2) value = JSON.parse(value);
    chars.push(value);
  }
  // Index 0 is the CTC blank; the model's last class is the space.
  return ["", ...chars, " "];
}

export async function createOcr({ det, rec, dict, threads = 4, detSide = 1536 }) {
  const options = { intraOpNumThreads: threads, interOpNumThreads: 1, graphOptimizationLevel: "all" };
  const detSession = await ort.InferenceSession.create(det, options);
  const recSession = await ort.InferenceSession.create(rec, options);
  const alphabet = readDictionary(dict);
  return {
    async read(input) {
      const { data, info } = await sharp(input, { failOn: "none" }).rotate().flatten({ background: "#ffffff" }).removeAlpha().toColourspace("srgb").raw().toBuffer({ resolveWithObject: true });
      const image = { data, width: info.width, height: info.height };
      const found = await detect(detSession, image, detSide);
      // Whole lines read better than fragments: the recogniser uses context.
      const boxes = mergeIntoLines(found);
      const lines = await recognise(recSession, alphabet, image, boxes);
      return { text: repairScript(layout(lines)), lines, boxes: boxes.length, fragments: found.length };
    }
  };
}

// ── Detection ────────────────────────────────────────────────────────────────

async function detect(session, image, side) {
  const ratio = side / Math.max(image.width, image.height);
  const w = Math.max(32, Math.round((image.width * ratio) / 32) * 32);
  const h = Math.max(32, Math.round((image.height * ratio) / 32) * 32);
  const resized = await sharp(image.data, { raw: { width: image.width, height: image.height, channels: 3 } })
    .resize(w, h, { fit: "fill", kernel: "lanczos3" }).raw().toBuffer();

  // BGR, channel-first, ImageNet-normalised — as PaddleOCR feeds it.
  const input = new Float32Array(3 * h * w);
  const plane = h * w;
  for (let i = 0; i < plane; i += 1) {
    input[i] = (resized[i * 3 + 2] / 255 - DET_MEAN[0]) / DET_STD[0];
    input[plane + i] = (resized[i * 3 + 1] / 255 - DET_MEAN[1]) / DET_STD[1];
    input[2 * plane + i] = (resized[i * 3] / 255 - DET_MEAN[2]) / DET_STD[2];
  }
  const out = await session.run({ [session.inputNames[0]]: new ort.Tensor("float32", input, [1, 3, h, w]) });
  const map = out[session.outputNames[0]].data;
  return boxesFromMap(map, w, h, image.width / w, image.height / h);
}

/** DB post-processing: threshold, connected regions, the smallest rectangle
 *  around each, grown back by the margin the net shrinks text by. */
function boxesFromMap(map, w, h, scaleX, scaleY, { thresh = 0.3, boxThresh = 0.6, unclip = 1.6, minSide = 3 } = {}) {
  const labels = new Int32Array(w * h);
  const stack = [];
  const boxes = [];
  let label = 0;
  for (let start = 0; start < w * h; start += 1) {
    if (labels[start] !== 0 || map[start] <= thresh) continue;
    label += 1;
    labels[start] = label;
    stack.push(start);
    // The region's outline is enough for its rectangle: the first and last pixel of each row.
    const rowMin = new Map();
    const rowMax = new Map();
    let sum = 0;
    let count = 0;
    while (stack.length > 0) {
      const at = stack.pop();
      const x = at % w;
      const y = (at - x) / w;
      sum += map[at];
      count += 1;
      if (!rowMin.has(y) || x < rowMin.get(y)) rowMin.set(y, x);
      if (!rowMax.has(y) || x > rowMax.get(y)) rowMax.set(y, x);
      for (let dy = -1; dy <= 1; dy += 1) {
        const ny = y + dy;
        if (ny < 0 || ny >= h) continue;
        for (let dx = -1; dx <= 1; dx += 1) {
          const nx = x + dx;
          if (nx < 0 || nx >= w) continue;
          const next = ny * w + nx;
          if (labels[next] === 0 && map[next] > thresh) {
            labels[next] = label;
            stack.push(next);
          }
        }
      }
    }
    if (count < 6 || sum / count < boxThresh) continue;
    const points = [];
    for (const [y, x] of rowMin) { points.push([x, y], [x, y + 1]); }
    for (const [y, x] of rowMax) { points.push([x + 1, y], [x + 1, y + 1]); }
    const rect = minAreaRect(convexHull(points));
    if (Math.min(rect.w, rect.h) < minSide) continue;
    const grow = (rect.w * rect.h * unclip) / (2 * (rect.w + rect.h));
    boxes.push({
      cx: rect.cx * scaleX,
      cy: rect.cy * scaleY,
      // The page is scaled the same both ways to within a pixel; use the mean.
      w: (rect.w + 2 * grow) * ((scaleX + scaleY) / 2),
      h: (rect.h + 2 * grow) * ((scaleX + scaleY) / 2),
      angle: rect.angle
    });
  }
  return boxes;
}

function convexHull(points) {
  const sorted = points.slice().sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lower = [];
  for (const p of sorted) {
    while (lower.length >= 2 && cross(lower[lower.length - 2], lower[lower.length - 1], p) <= 0) lower.pop();
    lower.push(p);
  }
  const upper = [];
  for (let i = sorted.length - 1; i >= 0; i -= 1) {
    const p = sorted[i];
    while (upper.length >= 2 && cross(upper[upper.length - 2], upper[upper.length - 1], p) <= 0) upper.pop();
    upper.push(p);
  }
  return lower.slice(0, -1).concat(upper.slice(0, -1));
}

/** The smallest rectangle around a convex outline, with `w` along the text:
 *  the side within 45° of horizontal. `angle` is that side's, in radians. */
function minAreaRect(hull) {
  let best = null;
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
  // Bring the angle into (-45°, 45°], swapping the sides when the edge found was a short one.
  let { w, h, angle } = best;
  while (angle > Math.PI / 4) { angle -= Math.PI / 2; [w, h] = [h, w]; }
  while (angle <= -Math.PI / 4) { angle += Math.PI / 2; [w, h] = [h, w]; }
  return { cx: best.cx, cy: best.cy, w, h, angle };
}

// ── Recognition ──────────────────────────────────────────────────────────────

/** One line, cut out along its own angle and scaled to the recogniser's height. */
function cropLine(image, box) {
  const scale = REC_HEIGHT / box.h;
  const width = Math.max(16, Math.min(REC_MAX_WIDTH, Math.round(box.w * scale)));
  const out = new Float32Array(3 * REC_HEIGHT * width);
  const cos = Math.cos(box.angle);
  const sin = Math.sin(box.angle);
  const stepX = box.w / width;
  const stepY = box.h / REC_HEIGHT;
  const plane = REC_HEIGHT * width;
  const { data, width: iw, height: ih } = image;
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
      const at = y * width + x;
      for (let c = 0; c < 3; c += 1) {
        const p = (xx, yy) => (xx < 0 || yy < 0 || xx >= iw || yy >= ih ? 255 : data[(yy * iw + xx) * 3 + c]);
        const value = p(x0, y0) * (1 - fx) * (1 - fy) + p(x0 + 1, y0) * fx * (1 - fy) + p(x0, y0 + 1) * (1 - fx) * fy + p(x0 + 1, y0 + 1) * fx * fy;
        // BGR planes, scaled to [-1, 1].
        out[(2 - c) * plane + at] = value / 127.5 - 1;
      }
    }
  }
  return { data: out, width };
}

async function recognise(session, alphabet, image, boxes, batchSize = 8) {
  const crops = boxes.map((box, index) => ({ index, box, ...cropLine(image, box) })).sort((a, b) => a.width - b.width);
  const lines = [];
  for (let start = 0; start < crops.length; start += batchSize) {
    const batch = crops.slice(start, start + batchSize);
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
    const out = await session.run({ [session.inputNames[0]]: new ort.Tensor("float32", input, [batch.length, 3, REC_HEIGHT, width]) });
    const tensor = out[session.outputNames[0]];
    const [, steps, classes] = tensor.dims;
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
          const value = tensor.data[offset + c];
          if (value > bestValue) { bestValue = value; best = c; }
        }
        if (best !== 0 && best !== previous) {
          text += alphabet[best] ?? "";
          confidence += bestValue;
          kept += 1;
        }
        previous = best;
      }
      lines.push({ index: crop.index, box: crop.box, text: text.trim(), confidence: kept ? confidence / kept : 0 });
    });
  }
  return lines.filter((line) => line.text !== "" && line.confidence >= 0.5).sort((a, b) => a.index - b.index);
}

// ── Lines and reading order ──────────────────────────────────────────────────

const median = (values) => {
  if (values.length === 0) return 0;
  const sorted = values.slice().sort((a, b) => a - b);
  return sorted[Math.floor(sorted.length / 2)];
};

/** The detector's pieces, joined into the lines they are pieces of. A justified
 *  page comes out word by word; a tilted one has its lines drifting down the
 *  page. So: find the page's tilt, look at every piece along it, put pieces at
 *  the same height in one row, and join neighbours that are a word-gap apart. */
function mergeIntoLines(boxes) {
  if (boxes.length === 0) return [];
  // The long pieces say how the page is tilted; short ones have no reliable angle.
  const long = boxes.filter((box) => box.w > box.h * 4);
  const tilt = median((long.length >= 3 ? long : boxes).map((box) => box.angle));
  const cos = Math.cos(tilt);
  const sin = Math.sin(tilt);
  const pieces = boxes.map((box) => ({
    u: box.cx * cos + box.cy * sin,
    v: -box.cx * sin + box.cy * cos,
    w: box.w,
    h: box.h
  })).sort((a, b) => a.v - b.v);

  const rows = [];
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

  const lines = [];
  rows.forEach((row, rowIndex) => {
    row.items.sort((a, b) => a.u - b.u);
    let current = null;
    const flush = () => {
      if (!current) return;
      const u = (current.left + current.right) / 2;
      const v = (current.top + current.bottom) / 2;
      lines.push({
        row: rowIndex,
        cx: u * cos - v * sin,
        cy: u * sin + v * cos,
        w: current.right - current.left,
        h: current.bottom - current.top,
        angle: tilt
      });
      current = null;
    };
    for (const piece of row.items) {
      const left = piece.u - piece.w / 2;
      const right = piece.u + piece.w / 2;
      const top = piece.v - piece.h / 2;
      const bottom = piece.v + piece.h / 2;
      // Further apart than two line-heights is a column gap, not a word gap.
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

/** Rows top to bottom, each left to right. */
function layout(lines) {
  const rows = new Map();
  for (const line of lines) {
    const row = rows.get(line.box.row) ?? [];
    row.push(line);
    rows.set(line.box.row, row);
  }
  return [...rows.keys()].sort((a, b) => a - b)
    .map((key) => rows.get(key).sort((a, b) => a.box.cx - b.box.cx).map((item) => item.text).join("  "))
    .join(String.fromCharCode(10));
}

// ── Look-alike letters ───────────────────────────────────────────────────────

const LATIN_TO_CYRILLIC = new Map(Object.entries({
  A: "А", B: "В", C: "С", E: "Е", H: "Н", K: "К", M: "М", O: "О", P: "Р", T: "Т", X: "Х", Y: "У",
  a: "а", c: "с", e: "е", k: "к", o: "о", p: "р", x: "х", y: "у"
}));
const CYRILLIC_TO_LATIN = new Map([...LATIN_TO_CYRILLIC].map(([latin, cyrillic]) => [cyrillic, latin]));

/** A recogniser that reads two alphabets writes "НАС" as "HAC" now and then:
 *  the letters look the same and only the code differs, which is exactly what a
 *  search cannot see past. A word is put into one alphabet when that is the only
 *  reading of it: a word of both, in the one most of its letters are; a word
 *  made wholly of look-alikes, in the alphabet of the page around it. */
export function repairScript(text) {
  const cyrillic = (text.match(/[Ѐ-ӿ]/g) ?? []).length;
  const latin = (text.match(/[A-Za-z]/g) ?? []).length;
  const pageIsCyrillic = cyrillic > latin * 2;
  const pageIsLatin = latin > cyrillic * 2;
  return text.replace(/[A-Za-zЀ-ӿ]+/g, (word) => {
    const c = (word.match(/[Ѐ-ӿ]/g) ?? []).length;
    const l = word.length - c;
    const allToCyrillic = [...word].every((ch) => /[Ѐ-ӿ]/.test(ch) || LATIN_TO_CYRILLIC.has(ch));
    const allToLatin = [...word].every((ch) => /[A-Za-z]/.test(ch) || CYRILLIC_TO_LATIN.has(ch));
    const toCyrillic = () => [...word].map((ch) => LATIN_TO_CYRILLIC.get(ch) ?? ch).join("");
    const toLatin = () => [...word].map((ch) => CYRILLIC_TO_LATIN.get(ch) ?? ch).join("");
    if (c > 0 && l > 0) {
      if (c >= l && allToCyrillic) return toCyrillic();
      if (l > c && allToLatin) return toLatin();
      return word;
    }
    if (l > 0 && pageIsCyrillic && allToCyrillic) return toCyrillic();
    if (c > 0 && pageIsLatin && allToLatin) return toLatin();
    return word;
  });
}
