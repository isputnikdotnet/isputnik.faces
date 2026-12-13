// The face engine: no pages, no database. Home sends a photo, this server
// answers with the faces in it — where each is, a vector that says who it looks
// like, and a small crop for the person's avatar — and remembers nothing
// (home's docs/face-engine-plan.md). Reached only by home's server, signed with
// the shared secret; the browser never gets past home's gateway to /detect.
//
// Since 0.2.0 it also says what a photo SHOWS: /embed/image and /embed/text turn
// a picture and a typed phrase into vectors in one space, for home's search
// (home's docs/scene-search-plan.md). Same rules: signed, nothing kept.
//
// And what a DOCUMENT says: /document/read takes a PDF or a picture of a page and
// answers with its text, page by page, for home's documents library (home's
// docs/documents-plan.md). Signed, nothing kept, nothing logged of what it says.
import fastify, { type FastifyInstance, type FastifyReply, type FastifyRequest, type FastifyServerOptions } from "fastify";
import { z } from "zod";
import { BASE_PATH } from "./config.js";
import { DecodeError, FACE_EMBEDDING_MODEL, ModelsMissingError, cropFace, type DecodedImage, type DetectedFace, type EngineInfo } from "./arcface.js";
import { SCENE_DIMENSIONS, SCENE_MODEL } from "./scene.js";
import sharp from "sharp";
import { OCR_MODEL, type PageText, type Pixels } from "./ocr.js";
import { MAX_PDF_PAGES, PdfError, openPdf, textLayerIsEnough, tidyLayerText } from "./pdf.js";
import { EVENT_LEVELS, EVENT_RETENTION_DAYS, EventLog, type EventLevel } from "./events.js";
import { clientIpFrom, devIdentity, forwardedRequestId, identityFrom, rejectionReason, type Identity } from "./identity.js";
import type { LogBuffer } from "./log-buffer.js";

declare module "fastify" {
  interface FastifyRequest {
    identity: Identity | null;
    /** The browser's address as the gateway saw it; the socket's otherwise. */
    clientIp: string;
  }
}

/** What the routes need of the models: the real FaceDetector, or a stub in tests. */
export interface Detector {
  modelsPresent(): boolean;
  loaded(): boolean;
  info(): Promise<EngineInfo>;
  warm(): Promise<void>;
  detect(input: Buffer): Promise<{ image: DecodedImage; faces: DetectedFace[] }>;
}

/** What the routes need of the scene model: the real SceneModel, or a stub in tests. */
export interface SceneEmbedder {
  modelsPresent(): boolean;
  loaded(): boolean;
  embedImage(bytes: Buffer): Promise<Float32Array>;
  embedText(text: string): Promise<Float32Array>;
}

/** What the routes need of the text reader (src/ocr.ts); a test passes a stand-in. */
export interface PageReader {
  modelsPresent(): boolean;
  loaded(): boolean;
  read(bytes: Buffer): Promise<PageText>;
  readPixels(image: Pixels): Promise<PageText>;
}

export interface AppOptions {
  gatewaySecret: string | null;
  /** Used when no secret is configured — development only. */
  devUser: string | null;
  detector: Detector;
  scene: SceneEmbedder;
  /** Absent in an engine built without the reader: documents then answer 503. */
  ocr?: PageReader;
  version: string;
  stage: string | null;
  logBuffer?: LogBuffer;
  fastify?: FastifyServerOptions;
}

const API = `${BASE_PATH}/api`;

/** A photo as it came off the camera; anything bigger is not a photo to find faces in. */
export const DETECT_BODY_LIMIT = 64 * 1024 * 1024;
/** Everything else is small JSON or nothing. */
const BODY_LIMIT = 64 * 1024;
const LOG_LINES_MAX = 500;
/** Pages of a PDF read in one request. */
export const MAX_READ_PAGES = 8;
/** The long side of the picture of a page sent back for home's cards. */
const THUMBNAIL_SIDE = 480;
/** Pictures of a PDF's pages, for home to keep on a phone: big enough to read a
 *  passport's small print, a few at a time. */
export const MAX_PICTURE_PAGES = 4;
const PICTURE_SIDE = 2000;

/** What sharp opens. HEIC is left out on purpose: the prebuilt libvips has no
 *  licence to decode it, and home converts such photos before sending. */
const IMAGE_TYPES = ["image/jpeg", "image/png", "image/webp", "image/tiff", "image/gif", "image/avif", "image/bmp"];

const eventsQuerySchema = z.object({
  level: z.enum(EVENT_LEVELS as [EventLevel, ...EventLevel[]]).optional(),
  event: z.string().trim().max(64).optional(),
  page: z.coerce.number().int().min(1).default(1),
  pageSize: z.coerce.number().int().min(10).max(100).default(25)
});

const logQuerySchema = z.object({
  lines: z.coerce.number().int().min(10).max(LOG_LINES_MAX).default(200)
});

const detectQuerySchema = z.object({
  /** 0 skips the avatars, for a caller that only wants the vectors. */
  crops: z.enum(["0", "1"]).default("1")
});

const readQuerySchema = z.object({
  /** The first page to read, 1-based, and how many. Home asks for a PDF a few
   *  pages at a time, so a long one neither holds a request for minutes nor
   *  loses everything to one bad page. */
  from: z.coerce.number().int().min(1).max(MAX_PDF_PAGES).default(1),
  count: z.coerce.number().int().min(1).max(MAX_READ_PAGES).default(MAX_READ_PAGES),
  /** 1 adds a small picture of the first page asked for, as a JPEG. */
  thumb: z.enum(["0", "1"]).default("0")
});

const picturesQuerySchema = z.object({
  from: z.coerce.number().int().min(1).max(MAX_PDF_PAGES).default(1),
  count: z.coerce.number().int().min(1).max(MAX_PICTURE_PAGES).default(MAX_PICTURE_PAGES)
});

export interface PicturesAnswer {
  /** Pages in the whole PDF. */
  pages: number;
  /** Each page asked for, drawn, as a JPEG in base64. */
  pictures: { page: number; jpeg: string }[];
}

/** One page of a document, as it travels back to home. */
export interface ReadPage {
  page: number;
  /** Where the text came from: the file's own text, or read off the picture. */
  source: "layer" | "ocr";
  text: string;
}

export interface ReadAnswer {
  model: string;
  /** Pages in the whole document (1 for an image). */
  pages: number;
  results: ReadPage[];
  /** A JPEG of the first page asked for, base64; null unless asked. */
  thumbnail: string | null;
}

const embedTextSchema = z.object({
  /** What a person typed into search: a word or a short phrase. */
  text: z.string().trim().min(1).max(300)
});

/** A vector as it travels: the base64 of its float32 numbers, like a face's. */
export interface EmbedAnswer {
  model: string;
  dimensions: number;
  embedding: string;
}

export interface DetectAnswer {
  model: string;
  width: number;
  height: number;
  faces: { box: [number, number, number, number]; score: number; embedding: string; crop: string | null }[];
}

export async function buildApp(options: AppOptions): Promise<FastifyInstance> {
  const secret = options.gatewaySecret;
  const dev = options.devUser && !secret ? devIdentity(options.devUser) : null;
  const events = new EventLog();
  const { detector, scene, ocr } = options;

  const app = fastify({
    bodyLimit: BODY_LIMIT,
    trustProxy: false,
    ...options.fastify,
    // Every line names who asked and from where, and carries home's request id
    // when the request came through the gateway, so the two logs line up.
    genReqId: (raw) => forwardedRequestId(raw.headers, secret) ?? `f-${Date.now().toString(36)}-${Math.random().toString(36).slice(2, 8)}`,
    childLoggerFactory(logger, bindings, loggerOptions, raw) {
      const identity = secret ? identityFrom(raw.headers, secret) : dev;
      return logger.child({ ...bindings, user: identity?.id ?? null, ip: clientIpFrom(raw.headers, secret, raw.socket?.remoteAddress) }, loggerOptions);
    }
  });

  // The photo itself, as bytes. Only /detect and /embed/image read one: the
  // limit there is the photo's.
  for (const type of IMAGE_TYPES) {
    app.addContentTypeParser(type, { parseAs: "buffer", bodyLimit: DETECT_BODY_LIMIT }, (_request, body, done) => done(null, body));
  }
  // A document as bytes. Only /document/read takes one.
  app.addContentTypeParser("application/pdf", { parseAs: "buffer", bodyLimit: DETECT_BODY_LIMIT }, (_request, body, done) => done(null, body));
  // Anything else sent as a body is refused by the parser, not read.
  app.addContentTypeParser("*", (_request, _payload, done) => done(null, undefined));

  app.decorateRequest("identity", null);
  app.decorateRequest("clientIp", "");
  app.addHook("onRequest", async (request) => {
    request.identity = secret ? identityFrom(request.headers, secret) : dev;
    request.clientIp = clientIpFrom(request.headers, secret, request.ip);
  });

  const note = (request: FastifyRequest | null, level: EventLevel, event: string, detail: string) => {
    events.record({
      level,
      event,
      actorId: request?.identity?.id ?? null,
      actorName: request?.identity?.name ?? null,
      ip: request?.clientIp ?? null,
      requestId: request ? String(request.id) : null,
      detail
    });
  };

  const requireIdentity = async (request: FastifyRequest, reply: FastifyReply) => {
    if (request.identity) return;
    note(request, "warn", "gateway.rejected", `${request.method} ${request.url.split("?")[0]}: ${rejectionReason(request.headers, secret)}`);
    return reply.code(401).send({ error: "Not signed in" });
  };

  const requireAdmin = async (request: FastifyRequest, reply: FastifyReply) => {
    await requireIdentity(request, reply);
    if (reply.sent) return;
    if (request.identity!.role !== "admin") return reply.code(403).send({ error: "Admins only" });
  };

  // ── Health and the signed probe ─────────────────────────────────────────

  app.get(`${API}/health`, async () => {
    const loaded = detector.loaded();
    const info = loaded ? await detector.info().catch(() => null) : null;
    return {
      ok: true,
      version: options.version,
      stage: options.stage,
      model: FACE_EMBEDDING_MODEL,
      modelsPresent: detector.modelsPresent(),
      loaded,
      providers: info?.providers ?? null,
      gpu: info?.gpu ?? null,
      // The second thing this engine does (search by what a photo shows). A home
      // that only knows faces ignores it; one that wants it and finds it missing
      // here is talking to an older engine.
      scene: { model: SCENE_MODEL, dimensions: SCENE_DIMENSIONS, modelsPresent: scene.modelsPresent(), loaded: scene.loaded() },
      // The third: what a document says (home's documents library).
      ocr: { model: OCR_MODEL, modelsPresent: ocr?.modelsPresent() ?? false, loaded: ocr?.loaded() ?? false, maxPages: MAX_READ_PAGES }
    };
  });

  // Who home says this is: the signed probe the Dashboard uses to tell a wrong
  // secret from a working one.
  app.get(`${API}/me`, { preHandler: requireIdentity }, async (request) => {
    const identity = request.identity!;
    return {
      user: { id: identity.id, name: identity.name, role: identity.role },
      version: options.version,
      stage: options.stage,
      model: FACE_EMBEDDING_MODEL
    };
  });

  // ── The work ────────────────────────────────────────────────────────────

  // One photo at a time: two inferences at once compete for the same cores and
  // finish no sooner, and two sharp pipelines over one bad file have killed a
  // process outright before (home's CLAUDE.md). Callers wait their turn.
  let turn: Promise<unknown> = Promise.resolve();
  const inTurn = <T>(work: () => Promise<T>): Promise<T> => {
    const next = turn.then(work, work);
    turn = next.catch(() => undefined);
    return next;
  };

  app.post(`${API}/detect`, { onRequest: requireAdmin, bodyLimit: DETECT_BODY_LIMIT }, async (request, reply) => {
    if (!Buffer.isBuffer(request.body)) {
      return reply.code(415).send({ error: `Send the photo itself, as one of: ${IMAGE_TYPES.join(", ")}.` });
    }
    const query = detectQuerySchema.parse(request.query ?? {});
    const bytes = request.body;
    const started = performance.now();
    let result: { image: DecodedImage; faces: DetectedFace[] };
    try {
      result = await inTurn(() => detector.detect(bytes));
    } catch (err) {
      if (err instanceof ModelsMissingError) {
        note(request, "error", "engine.models-missing", err.message);
        return reply.code(503).send({ error: err.message });
      }
      if (err instanceof DecodeError) {
        note(request, "warn", "detect.undecodable", `${bytes.length} bytes: ${err.message}`);
        return reply.code(422).send({ error: `The photo could not be decoded: ${err.message}` });
      }
      note(request, "error", "detect.failed", err instanceof Error ? err.message : String(err));
      throw err;
    }
    const faces: DetectAnswer["faces"] = [];
    for (const face of result.faces) {
      const crop = query.crops === "1" ? await cropFace(result.image, face.box) : null;
      faces.push({
        box: face.box,
        score: face.score,
        embedding: Buffer.from(face.embedding.buffer, face.embedding.byteOffset, face.embedding.byteLength).toString("base64"),
        crop: crop ? crop.toString("base64") : null
      });
    }
    request.log.info({ faces: faces.length, bytes: bytes.length, ms: Math.round(performance.now() - started) }, "detected");
    const answer: DetectAnswer = { model: FACE_EMBEDDING_MODEL, width: result.image.width, height: result.image.height, faces };
    return answer;
  });

  // ── What a photo shows ──────────────────────────────────────────────────

  const vectorAnswer = (vector: Float32Array): EmbedAnswer => ({
    model: SCENE_MODEL,
    dimensions: vector.length,
    embedding: Buffer.from(vector.buffer, vector.byteOffset, vector.byteLength).toString("base64")
  });

  // A picture in, its vector out. Home sends a thumbnail: the model looks at
  // 224 × 224 pixels, so an original's megabytes would buy nothing.
  app.post(`${API}/embed/image`, { onRequest: requireAdmin, bodyLimit: DETECT_BODY_LIMIT }, async (request, reply) => {
    if (!Buffer.isBuffer(request.body)) {
      return reply.code(415).send({ error: `Send the picture itself, as one of: ${IMAGE_TYPES.join(", ")}.` });
    }
    const bytes = request.body;
    const started = performance.now();
    let vector: Float32Array;
    try {
      vector = await inTurn(() => scene.embedImage(bytes));
    } catch (err) {
      if (err instanceof ModelsMissingError) {
        note(request, "error", "engine.models-missing", err.message);
        return reply.code(503).send({ error: err.message });
      }
      if (err instanceof DecodeError) {
        note(request, "warn", "embed.undecodable", `${bytes.length} bytes: ${err.message}`);
        return reply.code(422).send({ error: `The picture could not be decoded: ${err.message}` });
      }
      note(request, "error", "embed.failed", err instanceof Error ? err.message : String(err));
      throw err;
    }
    request.log.info({ bytes: bytes.length, ms: Math.round(performance.now() - started) }, "embedded image");
    return vectorAnswer(vector);
  });

  // What a person typed, as a vector in the same space. The words themselves are
  // never logged or recorded: a search is the searcher's own business.
  app.post(`${API}/embed/text`, { onRequest: requireAdmin }, async (request, reply) => {
    const { text } = embedTextSchema.parse(request.body ?? {});
    const started = performance.now();
    let vector: Float32Array;
    try {
      vector = await inTurn(() => scene.embedText(text));
    } catch (err) {
      if (err instanceof ModelsMissingError) {
        note(request, "error", "engine.models-missing", err.message);
        return reply.code(503).send({ error: err.message });
      }
      note(request, "error", "embed.failed", err instanceof Error ? err.message : String(err));
      throw err;
    }
    request.log.info({ ms: Math.round(performance.now() - started) }, "embedded text");
    return vectorAnswer(vector);
  });

  // ── What a document says ────────────────────────────────────────────────
  //
  // A PDF or a picture of a page in, its text out, page by page. A PDF page that
  // already carries real text gives that; one that is a picture is drawn and
  // read. The text is in the answer and nowhere else: not in the log, not in the
  // events, not on disk. Home never opens a PDF itself (its documents-plan, R5).
  app.post(`${API}/document/read`, { onRequest: requireAdmin, bodyLimit: DETECT_BODY_LIMIT }, async (request, reply) => {
    if (!Buffer.isBuffer(request.body)) {
      return reply.code(415).send({ error: `Send the document itself: application/pdf, or one of ${IMAGE_TYPES.join(", ")}.` });
    }
    if (!ocr) return reply.code(503).send({ error: "This engine has no text reader." });
    const query = readQuerySchema.parse(request.query ?? {});
    const bytes = request.body;
    const isPdf = String(request.headers["content-type"] ?? "").toLowerCase().startsWith("application/pdf");
    const started = performance.now();
    const thumbnailOf = async (image: { data: Buffer; width: number; height: number } | Buffer): Promise<string> => {
      const source = Buffer.isBuffer(image)
        ? sharp(image, { failOn: "none" }).rotate().flatten({ background: "#ffffff" })
        : sharp(image.data, { raw: { width: image.width, height: image.height, channels: 3 } });
      return (await source.resize(THUMBNAIL_SIDE, THUMBNAIL_SIDE, { fit: "inside", withoutEnlargement: true }).jpeg({ quality: 78 }).toBuffer()).toString("base64");
    };

    try {
      const answer = await inTurn(async (): Promise<ReadAnswer> => {
        if (!isPdf) {
          const page = await ocr.read(bytes);
          return {
            model: OCR_MODEL,
            pages: 1,
            results: [{ page: 1, source: "ocr", text: page.text }],
            thumbnail: query.thumb === "1" ? await thumbnailOf(bytes) : null
          };
        }
        const pdf = await openPdf(bytes);
        try {
          const total = Math.min(pdf.pageCount, MAX_PDF_PAGES);
          const results: ReadPage[] = [];
          let thumbnail: string | null = null;
          const last = Math.min(total, query.from + query.count - 1);
          for (let number = query.from; number <= last; number += 1) {
            const page = pdf.page(number - 1);
            const wantsThumb = query.thumb === "1" && number === query.from;
            if (textLayerIsEnough(page.text, page.hasImage)) {
              results.push({ page: number, source: "layer", text: tidyLayerText(page.text) });
              if (wantsThumb) thumbnail = await thumbnailOf(await page.render());
              continue;
            }
            const drawn = await page.render();
            if (wantsThumb) thumbnail = await thumbnailOf(drawn);
            results.push({ page: number, source: "ocr", text: (await ocr.readPixels(drawn)).text });
          }
          return { model: OCR_MODEL, pages: total, results, thumbnail };
        } finally {
          pdf.close();
        }
      });
      // How much and how long; never what it says.
      request.log.info({
        bytes: bytes.length, pages: answer.results.length, of: answer.pages,
        read: answer.results.filter((page) => page.source === "ocr").length,
        ms: Math.round(performance.now() - started)
      }, "read document");
      return answer;
    } catch (err) {
      if (err instanceof ModelsMissingError) {
        note(request, "error", "engine.models-missing", err.message);
        return reply.code(503).send({ error: err.message });
      }
      if (err instanceof PdfError) {
        note(request, "warn", "document.unreadable", `${bytes.length} bytes: ${err.message}`);
        return reply.code(422).send({ error: err.message });
      }
      if (err instanceof DecodeError) {
        note(request, "warn", "document.undecodable", `${bytes.length} bytes: ${err.message}`);
        return reply.code(422).send({ error: `The page could not be decoded: ${err.message}` });
      }
      note(request, "error", "document.failed", err instanceof Error ? err.message : String(err));
      throw err;
    }
  });

  // ── A PDF's pages as pictures ───────────────────────────────────────────
  //
  // For a copy kept on a phone, which has no PDF viewer that works offline
  // everywhere. Nothing is read: the pages are drawn and sent back, and kept
  // nowhere. Pictures are home's own business; only PDFs come here.
  app.post(`${API}/document/pictures`, { onRequest: requireAdmin, bodyLimit: DETECT_BODY_LIMIT }, async (request, reply) => {
    const isPdf = String(request.headers["content-type"] ?? "").toLowerCase().startsWith("application/pdf");
    if (!Buffer.isBuffer(request.body) || !isPdf) return reply.code(415).send({ error: "Send the PDF itself, as application/pdf." });
    const query = picturesQuerySchema.parse(request.query ?? {});
    const bytes = request.body;
    const started = performance.now();
    try {
      const answer = await inTurn(async (): Promise<PicturesAnswer> => {
        const pdf = await openPdf(bytes);
        try {
          const total = Math.min(pdf.pageCount, MAX_PDF_PAGES);
          const pictures: PicturesAnswer["pictures"] = [];
          const last = Math.min(total, query.from + query.count - 1);
          for (let number = query.from; number <= last; number += 1) {
            const drawn = await pdf.page(number - 1).render();
            const jpeg = await sharp(drawn.data, { raw: { width: drawn.width, height: drawn.height, channels: 3 } })
              .resize(PICTURE_SIDE, PICTURE_SIDE, { fit: "inside", withoutEnlargement: true }).jpeg({ quality: 82 }).toBuffer();
            pictures.push({ page: number, jpeg: jpeg.toString("base64") });
          }
          return { pages: total, pictures };
        } finally {
          pdf.close();
        }
      });
      request.log.info({ bytes: bytes.length, pages: answer.pictures.length, of: answer.pages, ms: Math.round(performance.now() - started) }, "drew document pages");
      return answer;
    } catch (err) {
      if (err instanceof PdfError) {
        note(request, "warn", "document.unreadable", `${bytes.length} bytes: ${err.message}`);
        return reply.code(422).send({ error: err.message });
      }
      note(request, "error", "document.failed", err instanceof Error ? err.message : String(err));
      throw err;
    }
  });

  // ── The admin's window ──────────────────────────────────────────────────

  app.get(`${API}/admin/events`, { preHandler: requireAdmin }, async (request) => {
    const query = eventsQuerySchema.parse(request.query ?? {});
    return {
      ...events.list({ level: query.level ?? null, event: query.event || null, page: query.page, pageSize: query.pageSize }),
      retentionDays: EVENT_RETENTION_DAYS,
      rejected24h: events.countSince("gateway.rejected", 24)
    };
  });

  app.get(`${API}/admin/log`, { preHandler: requireAdmin }, async (request) => {
    const query = logQuerySchema.parse(request.query ?? {});
    return {
      lines: options.logBuffer?.tail(query.lines) ?? [],
      capacity: options.logBuffer?.capacity ?? 0,
      available: Boolean(options.logBuffer)
    };
  });

  // Nothing to hand over: this engine keeps no data. Home's registry knows that
  // and never asks; an older home that does gets an empty answer, not an error.
  app.get(`${API}/admin/backup`, { preHandler: requireAdmin }, async (_request, reply) => reply.code(204).send());

  app.setErrorHandler((err: unknown, request, reply) => {
    if (err instanceof z.ZodError) return reply.code(400).send({ error: "Invalid request", details: err.issues });
    const code = (err as { statusCode?: unknown }).statusCode;
    const status = typeof code === "number" && code >= 400 ? code : 500;
    if (status >= 500) request.log.error({ err }, "request failed");
    return reply.code(status).send({ error: status >= 500 ? "Something went wrong" : err instanceof Error ? err.message : String(err) });
  });

  app.decorate("events", events);
  note(null, "info", "engine.started", `Face engine ${options.version} started${secret ? "" : " without a gateway secret (development)"}.`);
  return app;
}

declare module "fastify" {
  interface FastifyInstance {
    events: EventLog;
  }
}
