// What a photo shows, as a vector: SigLIP (base, patch 16, 224 px; the 8-bit
// build) on onnxruntime-node. A photo and a phrase land in the same 768-number
// space, so "hockey" sits close to photos of hockey and home can rank its photos
// against whatever a person types (home's docs/scene-search-plan.md).
//
// Two models, loaded apart: a scan only ever needs the image side, a search only
// the text side. Both are dropped after a quiet spell, so an install that uses
// this engine for faces alone pays no memory for them.
//
// The model was picked by measurement (bench/scene): against CLIP ViT-B/32 it
// ranks visibly better and can tell "nothing matches"; the 8-bit build gives the
// same rankings as the full one in a third of the memory.
import fs from "node:fs";
import path from "node:path";
import sharp from "sharp";
import type * as ort from "onnxruntime-node";
import { Tokenizer } from "@huggingface/tokenizers";
import { DecodeError, ModelsMissingError } from "./arcface.js";

/** The id home stamps on every stored vector. It names the weights AND how the
 *  input is prepared (the resize, the prompt), so change the suffix when either
 *  does: vectors made differently do not compare. */
export const SCENE_MODEL = "siglip-base-patch16-224-q8/1";
export const SCENE_DIMENSIONS = 768;

/** The files in the models directory, as scripts/fetch-scene-model.mjs names them. */
export const SCENE_FILES = {
  vision: "vision_model_quantized.onnx",
  text: "text_model_quantized.onnx",
  tokenizer: "tokenizer.json",
  tokenizerConfig: "tokenizer_config.json"
} as const;

const SIZE = 224;
/** SigLIP reads exactly this many tokens, padded with the end-of-text token. */
const TEXT_LENGTH = 64;
const PAD_TOKEN = 1;
/** More threads than this make the 8-bit model SLOWER, not faster: its work is
 *  small, and past a few threads they mostly wait on each other. Measured on a
 *  20-thread desktop (bench/scene/threads-check.ts): 4.6 photos a second on 4
 *  threads, 1.7 on 8, 0.6 on 19. The face models keep the full budget. */
const MAX_THREADS = 4;

type OnnxRuntime = typeof import("onnxruntime-node");
let runtime: Promise<OnnxRuntime> | null = null;
function onnx(): Promise<OnnxRuntime> {
  runtime ??= import("onnxruntime-node");
  return runtime;
}

export interface SceneOptions {
  modelsDir: string;
  /** CPU threads for onnxruntime. */
  threads: number;
  /** Drop a model this long after its last use; 0 keeps it for good. */
  idleMs: number;
  log?: { warn(message: string): void; info(message: string): void };
  /** Hold no pool of memory between runs. For a model whose input changes size
   *  from one run to the next (the text reader), the pool otherwise grows to the
   *  largest page ever seen and stays there. */
  leanMemory?: boolean;
}

/** What the model was trained to read: lower case, no punctuation, single
 *  spaces — and a caption, not a bare word. "Hockey!" becomes "a photo of hockey". */
export function scenePrompt(text: string): string {
  const plain = text
    .toLowerCase()
    .replace(/[!"#$%&'()*+,\-./:;<=>?@[\\\]^_`{|}~]/g, "")
    .replace(/\s+/g, " ")
    .trim();
  return `a photo of ${plain}`;
}

function unit(data: Float32Array): Float32Array {
  let sum = 0;
  for (const v of data) sum += v * v;
  const norm = Math.sqrt(sum) || 1;
  const out = new Float32Array(data.length);
  for (let i = 0; i < data.length; i += 1) out[i] = data[i] / norm;
  return out;
}

/** One model that loads on first use and lets go when left alone. Shared with the
 *  text reader (src/ocr.ts): `label` is how the log names the model. */
export class LazySession {
  private promise: Promise<ort.InferenceSession> | null = null;
  private busy = 0;
  private timer: NodeJS.Timeout | null = null;

  constructor(private readonly file: string, private readonly label: string, private readonly options: SceneOptions) {}

  loaded(): boolean {
    return this.promise !== null;
  }

  /** Runs `work` with the session, and holds off the idle drop while it does. */
  async use<T>(work: (session: ort.InferenceSession) => Promise<T>): Promise<T> {
    this.busy += 1;
    if (this.timer) { clearTimeout(this.timer); this.timer = null; }
    try {
      return await work(await this.session());
    } finally {
      this.busy -= 1;
      this.arm();
    }
  }

  async release(): Promise<void> {
    if (this.timer) { clearTimeout(this.timer); this.timer = null; }
    const pending = this.promise;
    this.promise = null;
    if (!pending) return;
    const session = await pending.catch(() => null);
    await session?.release().catch(() => undefined);
  }

  private arm(): void {
    if (this.busy > 0 || !this.options.idleMs || !this.promise) return;
    this.timer = setTimeout(() => {
      this.timer = null;
      if (this.busy > 0) return;
      this.options.log?.info(`${this.label} model dropped after ${Math.round(this.options.idleMs / 60_000)} idle minute(s)`);
      void this.release();
    }, this.options.idleMs);
    // A waiting drop must not keep the process alive at shutdown.
    this.timer.unref();
  }

  private session(): Promise<ort.InferenceSession> {
    this.promise ??= (async () => {
      const started = performance.now();
      const { InferenceSession } = await onnx();
      // CPU only: the 8-bit operators this build is made of are what a CPU runs
      // well, and a GPU provider would send most of them back to the CPU anyway.
      const session = await InferenceSession.create(this.file, {
        graphOptimizationLevel: "all",
        logSeverityLevel: 3,
        intraOpNumThreads: Math.max(1, Math.min(this.options.threads, MAX_THREADS)),
        interOpNumThreads: 1,
        executionProviders: ["cpu"],
        ...(this.options.leanMemory ? { enableCpuMemArena: false, enableMemPattern: false } : {})
      });
      this.options.log?.info(`${this.label} model loaded in ${Math.round(performance.now() - started)} ms`);
      return session;
    })().catch((err) => { this.promise = null; throw err; });
    return this.promise;
  }
}

/** A photo's pixels as the model wants them: squashed to 224 × 224 (no crop, so
 *  nothing at the edges is lost), three channels, each value in -1..1. */
async function imageTensor(bytes: Buffer): Promise<Float32Array> {
  let data: Buffer;
  let channels: number;
  try {
    const result = await sharp(bytes).rotate()
      // A see-through picture is shown on white, not on the black its alpha hides.
      .flatten({ background: "#ffffff" })
      .toColourspace("srgb")
      .resize(SIZE, SIZE, { fit: "fill", kernel: "cubic" })
      .raw().toBuffer({ resolveWithObject: true });
    data = result.data;
    channels = result.info.channels;
  } catch (err) {
    throw new DecodeError(err instanceof Error ? err.message : String(err));
  }
  if (channels !== 3 && channels !== 1) throw new DecodeError(`Unexpected ${channels}-channel image.`);
  const plane = SIZE * SIZE;
  const input = new Float32Array(3 * plane);
  for (let i = 0; i < plane; i += 1) {
    for (let c = 0; c < 3; c += 1) {
      input[c * plane + i] = data[channels === 3 ? i * 3 + c : i] / 127.5 - 1;
    }
  }
  return input;
}

export class SceneModel {
  private readonly vision: LazySession;
  private readonly text: LazySession;
  private tokenizer: Tokenizer | null = null;

  constructor(private readonly options: SceneOptions) {
    this.vision = new LazySession(path.join(options.modelsDir, SCENE_FILES.vision), "scene image", options);
    this.text = new LazySession(path.join(options.modelsDir, SCENE_FILES.text), "scene text", options);
  }

  /** Whether every file is where it should be. */
  modelsPresent(): boolean {
    return Object.values(SCENE_FILES).every((name) => fs.existsSync(path.join(this.options.modelsDir, name)));
  }

  /** Whether either model is in memory right now. */
  loaded(): boolean {
    return this.vision.loaded() || this.text.loaded();
  }

  private requireModels(): void {
    if (!this.modelsPresent()) {
      throw new ModelsMissingError(`Scene models not found in ${this.options.modelsDir}. Run "npm run fetch:scene-model" to download them (about 200 MB).`);
    }
  }

  /** The vector for one picture: 768 numbers, length 1. */
  async embedImage(bytes: Buffer): Promise<Float32Array> {
    this.requireModels();
    const input = await imageTensor(bytes);
    return this.vision.use(async (session) => {
      const { Tensor } = await onnx();
      const out = await session.run({ pixel_values: new Tensor("float32", input, [1, 3, SIZE, SIZE]) });
      return unit(out.pooler_output.data as Float32Array);
    });
  }

  /** The vector for what a person typed, in the same space as the pictures'. */
  async embedText(text: string): Promise<Float32Array> {
    this.requireModels();
    this.tokenizer ??= new Tokenizer(
      JSON.parse(fs.readFileSync(path.join(this.options.modelsDir, SCENE_FILES.tokenizer), "utf8")),
      JSON.parse(fs.readFileSync(path.join(this.options.modelsDir, SCENE_FILES.tokenizerConfig), "utf8"))
    );
    const ids: number[] = Array.from(this.tokenizer.encode(scenePrompt(text)).ids as ArrayLike<number>).slice(0, TEXT_LENGTH);
    while (ids.length < TEXT_LENGTH) ids.push(PAD_TOKEN);
    return this.text.use(async (session) => {
      const { Tensor } = await onnx();
      const out = await session.run({ input_ids: new Tensor("int64", BigInt64Array.from(ids.map((id: number) => BigInt(id))), [1, TEXT_LENGTH]) });
      return unit(out.pooler_output.data as Float32Array);
    });
  }

  /** Lets both models go now (shutdown, tests). */
  async unload(): Promise<void> {
    await Promise.all([this.vision.release(), this.text.release()]);
  }
}
