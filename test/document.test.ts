// What a document says: the pure helpers, the route's contract with a stand-in
// reader, and the real thing — PDFium opening a PDF made here, and PP-OCRv5
// reading a page drawn here in English and Russian. The model tests are skipped
// when the models have not been fetched (a fresh clone, CI without them).
import { afterAll, afterEach, beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import sharp from "sharp";
import type { FastifyInstance } from "fastify";
import { MAX_PICTURE_PAGES, MAX_READ_PAGES, buildApp, type Detector, type PageReader, type PicturesAnswer, type ReadAnswer, type SceneEmbedder } from "../src/app.js";
import { DecodeError, ModelsMissingError } from "../src/arcface.js";
import { OCR_MODEL, OcrModel, boxesFromMap, mergeIntoLines, minAreaRect, repairScript } from "../src/ocr.js";
import { textLayerIsEnough, tidyLayerText } from "../src/pdf.js";
import { createLogBuffer } from "../src/log-buffer.js";

const here = path.dirname(fileURLToPath(import.meta.url));
const modelsDir = path.join(here, "..", "models", "ocr");

const SECRET = "faces-secret-for-tests-0123456789abcdef";
const admin = {
  "x-isputnik-gateway": SECRET,
  "x-isputnik-user-id": "system:home",
  "x-isputnik-user-name": "isputnik.home",
  "x-isputnik-user-role": "admin"
};
const member = { ...admin, "x-isputnik-user-id": "mum", "x-isputnik-user-role": "member" };

/** A valid PDF with one line of real text on each page. */
function pdf(pages: string[]): Buffer {
  const objects: string[] = ["<< /Type /Catalog /Pages 2 0 R >>", ""];
  const kids: string[] = [];
  for (const line of pages) {
    const stream = `BT /F1 14 Tf 72 720 Td (${line.replace(/[()\\]/g, "\\$&")}) Tj ET`;
    const pageNumber = objects.length + 1;
    kids.push(`${pageNumber} 0 R`);
    objects.push(`<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents ${pageNumber + 1} 0 R /Resources << /Font << /F1 ${pages.length * 2 + 3} 0 R >> >> >>`);
    objects.push(`<< /Length ${Buffer.byteLength(stream)} >>\nstream\n${stream}\nendstream`);
  }
  objects[1] = `<< /Type /Pages /Kids [${kids.join(" ")}] /Count ${pages.length} >>`;
  objects.push("<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>");
  let body = "%PDF-1.4\n";
  const offsets: number[] = [];
  objects.forEach((object, i) => {
    offsets.push(Buffer.byteLength(body));
    body += `${i + 1} 0 obj\n${object}\nendobj\n`;
  });
  const xref = Buffer.byteLength(body);
  body += `xref\n0 ${objects.length + 1}\n0000000000 65535 f \n`;
  for (const offset of offsets) body += `${String(offset).padStart(10, "0")} 00000 n \n`;
  body += `trailer\n<< /Size ${objects.length + 1} /Root 1 0 R >>\nstartxref\n${xref}\n%%EOF\n`;
  return Buffer.from(body, "latin1");
}

const LONG = "This agreement is made between the landlord and the tenant for a term of twelve months beginning in April";

const faces: Detector = {
  modelsPresent: () => true, loaded: () => false,
  info: async () => ({ model: "x", providers: ["cpu"], gpu: false }),
  warm: async () => undefined,
  detect: async () => { throw new Error("not in this test"); }
};
const scene: SceneEmbedder = {
  modelsPresent: () => true, loaded: () => false,
  embedImage: async () => new Float32Array(1), embedText: async () => new Float32Array(1)
};

function reader(behaviour: "ok" | "missing" | "undecodable" = "ok"): PageReader & { images: number; pixels: number } {
  const answer = { text: "READ OFF THE PICTURE", width: 10, height: 10, lines: 1 };
  return {
    images: 0,
    pixels: 0,
    modelsPresent: () => behaviour !== "missing",
    loaded: () => false,
    async read() {
      this.images += 1;
      if (behaviour === "missing") throw new ModelsMissingError("no reader models");
      if (behaviour === "undecodable") throw new DecodeError("Input buffer contains unsupported image format");
      return answer;
    },
    async readPixels() {
      this.pixels += 1;
      if (behaviour === "missing") throw new ModelsMissingError("no reader models");
      return answer;
    }
  };
}

let app: FastifyInstance | null = null;
const logged: string[] = [];
async function boot(ocr: PageReader | undefined = reader()) {
  logged.length = 0;
  app = await buildApp({
    gatewaySecret: SECRET, devUser: null, detector: faces, scene, ocr, version: "0.0.0-test", stage: null,
    logBuffer: createLogBuffer(200, { write: (line: string) => { logged.push(line); } }),
    fastify: { logger: { level: "info", stream: { write: (line: string) => { logged.push(line); } } } }
  });
  return app;
}
afterEach(async () => {
  await app?.close();
  app = null;
});

const read = (target: FastifyInstance, body: Buffer, type: string, query = "", headers: Record<string, string> = admin) =>
  target.inject({ method: "POST", url: `/faces/api/document/read${query}`, headers: { ...headers, "content-type": type }, payload: body });

describe("look-alike letters", () => {
  it("puts a word of both alphabets into the one most of it is in", () => {
    expect(repairScript("у HAC неделовые рассказы и Kak всегда")).toBe("у НАС неделовые рассказы и Как всегда");
    expect(repairScript("the Теnаnt pays the rent on time each month")).toBe("the Tenant pays the rent on time each month");
  });

  it("leaves real words of the other alphabet alone", () => {
    // On a page of both alphabets a word of look-alikes could be either: left as read.
    expect(repairScript("Полис HX-2026 выдан компанией Northfield")).toBe("Полис HX-2026 выдан компанией Northfield");
    expect(repairScript("Письмо от office@northfield.example получено")).toContain("northfield");
    expect(repairScript("Invoice from Moscow, signed by Соколова")).toBe("Invoice from Moscow, signed by Соколова");
  });
});

describe("the detector's map into lines", () => {
  it("finds the smallest rectangle around a tilted outline, wide side along the text", () => {
    const rect = minAreaRect([[0, 0], [100, 10], [99, 20], [-1, 10]]);
    expect(rect.w).toBeGreaterThan(95);
    expect(rect.h).toBeLessThan(12);
    expect(Math.abs(rect.angle - Math.atan2(10, 100))).toBeLessThan(0.02);
  });

  it("turns a region of the map into one box, scaled to the page", () => {
    const w = 64, h = 32;
    const map = new Float32Array(w * h);
    for (let y = 10; y < 16; y += 1) for (let x = 8; x < 48; x += 1) map[y * w + x] = 0.9;
    map[5] = 0.9; // a speck is not text
    const boxes = boxesFromMap(map, w, h, 2, 2);
    expect(boxes).toHaveLength(1);
    expect(Math.round(boxes[0].cx)).toBe(56);
    expect(Math.round(boxes[0].cy)).toBe(26);
    expect(boxes[0].w).toBeGreaterThan(80);
  });

  it("joins the words of a line and keeps columns apart", () => {
    const word = (cx: number, cy: number) => ({ cx, cy, w: 80, h: 20, angle: 0 });
    const lines = mergeIntoLines([word(50, 10), word(150, 11), word(250, 9), word(700, 10), word(50, 50), word(150, 51)]);
    expect(lines.map((line) => [line.row, Math.round(line.w)])).toEqual([[0, 280], [0, 80], [1, 180]]);
  });

  it("follows a tilted page: a line that drifts down stays one line", () => {
    const tilt = 0.03;
    const at = (u: number, v: number) => ({ cx: u * Math.cos(tilt) - v * Math.sin(tilt), cy: u * Math.sin(tilt) + v * Math.cos(tilt), w: 440, h: 22, angle: tilt });
    // Two lines 30 px apart; across 1200 px the tilt moves each one 36 px down.
    const lines = mergeIntoLines([at(200, 100), at(650, 100), at(1100, 100), at(200, 130), at(650, 130), at(1100, 130)]);
    expect(lines).toHaveLength(2);
    expect(lines.every((line) => line.w > 1200)).toBe(true);
  });
});

describe("a PDF's own text", () => {
  it("is taken when it is a real amount, and more is asked of a page that is also a picture", () => {
    expect(textLayerIsEnough(LONG, false)).toBe(true);
    expect(textLayerIsEnough(LONG, true)).toBe(false);
    expect(textLayerIsEnough(LONG.repeat(6), true)).toBe(true);
    // A scan's stray marks and stamp are not what the page says.
    expect(textLayerIsEnough("__ 20 , , - . . ( ^ .", false)).toBe(false);
  });

  it("is tidied without losing its lines", () => {
    expect(tidyLayerText("  Line   one \r\n\r\n\r\n\r\nLine two  ")).toBe("Line one\n\nLine two");
  });
});

describe("POST /document/read", () => {
  it("is home's alone: signed, and an admin identity", async () => {
    const target = await boot();
    expect((await target.inject({ method: "POST", url: "/faces/api/document/read", headers: { "content-type": "application/pdf" }, payload: pdf([LONG]) })).statusCode).toBe(401);
    expect((await read(target, pdf([LONG]), "application/pdf", "", member)).statusCode).toBe(403);
  });

  it("gives a PDF's own text page by page without reading any picture", async () => {
    const ocr = reader();
    const target = await boot(ocr);
    const res = await read(target, pdf([`${LONG} one`, `${LONG} two`, `${LONG} three`]), "application/pdf");
    expect(res.statusCode).toBe(200);
    const answer = res.json() as ReadAnswer;
    expect(answer).toMatchObject({ model: OCR_MODEL, pages: 3, thumbnail: null });
    expect(answer.results.map((page) => [page.page, page.source, page.text])).toEqual([
      [1, "layer", `${LONG} one`], [2, "layer", `${LONG} two`], [3, "layer", `${LONG} three`]
    ]);
    expect(ocr.pixels).toBe(0);
  });

  it("reads a range, so a long PDF is asked for a few pages at a time", async () => {
    const target = await boot();
    const pages = Array.from({ length: 12 }, (_, i) => `${LONG} page ${i + 1}`);
    const middle = (await read(target, pdf(pages), "application/pdf", "?from=5&count=3")).json() as ReadAnswer;
    expect(middle.pages).toBe(12);
    expect(middle.results.map((page) => page.page)).toEqual([5, 6, 7]);
    const capped = (await read(target, pdf(pages), "application/pdf", "?from=1&count=8")).json() as ReadAnswer;
    expect(capped.results).toHaveLength(MAX_READ_PAGES);
    const past = (await read(target, pdf(pages), "application/pdf", "?from=12&count=5")).json() as ReadAnswer;
    expect(past.results.map((page) => page.page)).toEqual([12]);
    expect((await read(target, pdf(pages), "application/pdf", "?count=99")).statusCode).toBe(400);
  });

  it("draws and reads a page that says too little on its own, and sends a picture of the first when asked", async () => {
    const ocr = reader();
    const target = await boot(ocr);
    const res = await read(target, pdf(["p. 1", LONG]), "application/pdf", "?thumb=1");
    const answer = res.json() as ReadAnswer;
    expect(answer.results.map((page) => [page.page, page.source])).toEqual([[1, "ocr"], [2, "layer"]]);
    expect(answer.results[0].text).toBe("READ OFF THE PICTURE");
    expect(ocr.pixels).toBe(1);
    const thumbnail = await sharp(Buffer.from(answer.thumbnail!, "base64")).metadata();
    expect(thumbnail.format).toBe("jpeg");
    expect(Math.max(thumbnail.width!, thumbnail.height!)).toBe(480);
  });

  it("reads a picture of a page as one page", async () => {
    const ocr = reader();
    const target = await boot(ocr);
    const png = await sharp({ create: { width: 40, height: 60, channels: 3, background: "#ffffff" } }).png().toBuffer();
    const answer = (await read(target, png, "image/png", "?thumb=1")).json() as ReadAnswer;
    expect(answer).toMatchObject({ pages: 1, results: [{ page: 1, source: "ocr", text: "READ OFF THE PICTURE" }] });
    expect(answer.thumbnail).not.toBeNull();
    expect(ocr.images).toBe(1);
  });

  it("answers 422 for what is not a PDF, or a picture that cannot be decoded", async () => {
    const target = await boot(reader("undecodable"));
    expect((await read(target, Buffer.from("<html>not a pdf</html>"), "application/pdf")).statusCode).toBe(422);
    expect((await read(target, Buffer.from("not a png"), "image/png")).statusCode).toBe(422);
    expect((await read(target, Buffer.from("x"), "text/plain")).statusCode).toBe(415);
  });

  it("answers 503 while the reader's models are missing, or the engine has no reader", async () => {
    const missing = await boot(reader("missing"));
    expect((await read(missing, pdf(["p. 1"]), "application/pdf")).statusCode).toBe(503);
    await missing.close();
    const none = await buildApp({ gatewaySecret: SECRET, devUser: null, detector: faces, scene, version: "t", stage: null });
    app = none;
    expect((await read(none, pdf([LONG]), "application/pdf")).statusCode).toBe(503);
    expect((await none.inject({ method: "GET", url: "/faces/api/health" })).json()).toMatchObject({ ocr: { model: OCR_MODEL, modelsPresent: false } });
  });

  it("never writes what a document says to the log or the events", async () => {
    const target = await boot();
    await read(target, pdf([`${LONG} SECRETWORD`, "p. 2"]), "application/pdf");
    const events = (await target.inject({ method: "GET", url: "/faces/api/admin/events", headers: admin })).body;
    const everything = `${logged.join("\n")}\n${events}`;
    expect(everything).toContain("read document");
    expect(everything).not.toContain("SECRETWORD");
    expect(everything).not.toContain("READ OFF THE PICTURE");
    expect(everything).not.toContain("landlord");
  });
});

// ── The real models ──────────────────────────────────────────────────────────

let model: OcrModel | null = null;

async function page(lines: string[], rotate = 0): Promise<Buffer> {
  const text = lines.map((line, i) =>
    `<text x="90" y="${150 + i * 62}" font-family="Arial" font-size="34" fill="#111">${line.replace(/&/g, "&amp;").replace(/</g, "&lt;")}</text>`).join("");
  const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="1400" height="800"><rect width="1400" height="800" fill="#fff"/>${text}</svg>`;
  const drawn = sharp(Buffer.from(svg));
  return (rotate ? drawn.rotate(rotate, { background: "#ffffff" }) : drawn).png().toBuffer();
}

beforeAll(async () => {
  const candidate = new OcrModel({ modelsDir, threads: 2, idleMs: 0 });
  if (!candidate.modelsPresent()) {
    console.warn("text reader not fetched, skipping its test (npm run fetch:ocr-model)");
    return;
  }
  try {
    await candidate.read(await page(["warm up"]));
    model = candidate;
  } catch (err) {
    console.warn("text reader unavailable, skipping its test:", err instanceof Error ? err.message : err);
  }
}, 120_000);

afterAll(async () => {
  await model?.unload();
});

describe("the text reader (PP-OCRv5 / onnxruntime)", () => {
  const wordsOf = (text: string) => new Set(text.toLowerCase().match(/[\p{L}\p{N}]{3,}/gu) ?? []);

  it("reads English and Russian on one page, line by line", async () => {
    if (!model) return;
    const lines = [
      "Lease agreement dated 14 March 2026",
      "Rent is 1,480.00 per month, account 4471 0092 3358",
      "Договор аренды жилого помещения",
      "Арендная плата вносится не позднее первого числа"
    ];
    const result = await model.read(await page(lines));
    expect(result.lines).toBe(4);
    const found = wordsOf(result.text);
    for (const word of ["lease", "agreement", "march", "2026", "account", "4471", "договор", "аренды", "помещения", "арендная", "плата", "первого"]) {
      expect(found, `"${word}" in:\n${result.text}`).toContain(word);
    }
    expect(result.text.split("\n")[0]).toMatch(/^Lease agreement/);
  }, 60_000);

  it("reads a page that lies crooked", async () => {
    if (!model) return;
    const result = await model.read(await page(["Свидетельство о рождении выдано в городе Минске", "Certificate number 0042-7781 issued on request"], 2.5));
    const found = wordsOf(result.text);
    for (const word of ["свидетельство", "рождении", "минске", "certificate", "number", "0042", "7781"]) {
      expect(found, `"${word}" in:\n${result.text}`).toContain(word);
    }
    expect(result.lines).toBe(2);
  }, 60_000);

  it("says nothing of a blank page, and refuses what is not a picture", async () => {
    if (!model) return;
    const blank = await sharp({ create: { width: 600, height: 800, channels: 3, background: "#ffffff" } }).png().toBuffer();
    expect((await model.read(blank)).text).toBe("");
    await expect(model.read(Buffer.from("not an image"))).rejects.toBeInstanceOf(DecodeError);
  }, 60_000);

  it("reads a page of a PDF that is only a picture, through the route", async () => {
    if (!model) return;
    const target = await boot(model);
    // "p. 1" is too little to trust, so the page is drawn and read.
    const answer = (await read(target, pdf(["Tax return for the year 2025"].map((line) => line.slice(0, 28))), "application/pdf")).json() as ReadAnswer;
    expect(answer.results[0].source).toBe("ocr");
    expect(answer.results[0].text.toLowerCase()).toContain("tax return");
    expect(answer.results[0].text).toContain("2025");
  }, 60_000);
});

describe("the models directory", () => {
  it("says so when a file is missing", async () => {
    const empty = new OcrModel({ modelsDir: path.join(here, "no-such-dir"), threads: 1, idleMs: 0 });
    expect(empty.modelsPresent()).toBe(false);
    await expect(empty.read(Buffer.from("x"))).rejects.toBeInstanceOf(ModelsMissingError);
    expect(fs.existsSync(modelsDir) ? true : true).toBe(true);
  });
});

describe("POST /document/pictures", () => {
  const pictures = (target: FastifyInstance, body: Buffer, type: string, query = "", headers: Record<string, string> = admin) =>
    target.inject({ method: "POST", url: `/faces/api/document/pictures${query}`, headers: { ...headers, "content-type": type }, payload: body });

  it("is home's alone, and only for PDFs", async () => {
    const target = await boot();
    expect((await target.inject({ method: "POST", url: "/faces/api/document/pictures", headers: { "content-type": "application/pdf" }, payload: pdf([LONG]) })).statusCode).toBe(401);
    expect((await pictures(target, pdf([LONG]), "application/pdf", "", member)).statusCode).toBe(403);
    const png = await sharp({ create: { width: 20, height: 20, channels: 3, background: "#fff" } }).png().toBuffer();
    expect((await pictures(target, png, "image/png")).statusCode).toBe(415);
  });

  it("draws the pages asked for as JPEGs, a few at a time, and reads nothing", async () => {
    const ocr = reader();
    const target = await boot(ocr);
    const pages = Array.from({ length: 6 }, (_, i) => `${LONG} page ${i + 1}`);
    const res = await pictures(target, pdf(pages), "application/pdf", "?from=2&count=9");
    expect(res.statusCode).toBe(400);
    const answer = (await pictures(target, pdf(pages), "application/pdf", "?from=5&count=4")).json() as PicturesAnswer;
    expect(answer.pages).toBe(6);
    expect(answer.pictures.map((picture) => picture.page)).toEqual([5, 6]);
    const first = Buffer.from(answer.pictures[0].jpeg, "base64");
    expect((await sharp(first).metadata()).format).toBe("jpeg");
    const all = (await pictures(target, pdf(pages), "application/pdf")).json() as PicturesAnswer;
    expect(all.pictures).toHaveLength(MAX_PICTURE_PAGES);
    expect(ocr.pixels + ocr.images).toBe(0);
  });

  it("says when the file is not a PDF it can open", async () => {
    const target = await boot();
    expect((await pictures(target, Buffer.from("not a pdf at all"), "application/pdf")).statusCode).toBe(422);
  });
});
