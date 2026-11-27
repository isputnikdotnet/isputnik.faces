// The real scene model: the native onnxruntime backend and SigLIP's 8-bit build.
// Skipped when the model has not been fetched (a fresh clone, CI) or the binding
// cannot load on this platform — the route tests cover the contract without it.
//
// The vectors are checked against test/fixtures/scene-golden.json, which a
// different implementation (transformers.js, bench/scene/golden.mjs) made from
// the same weights: agreement means the tokenizer, the prompt and the pixel
// preparation here are what the model expects, not merely self-consistent.
import { afterAll, beforeAll, describe, expect, it } from "vitest";
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { DecodeError, ModelsMissingError } from "../src/arcface.js";
import { SCENE_DIMENSIONS, SceneModel, scenePrompt } from "../src/scene.js";

const here = path.dirname(fileURLToPath(import.meta.url));
const modelsDir = path.join(here, "..", "models", "scene");
const fixture = (name: string) => path.join(here, "fixtures", name);
const golden = JSON.parse(fs.readFileSync(fixture("scene-golden.json"), "utf8")) as {
  text: { typed: string; prompt: string; embedding: number[] }[];
  image: { file: string; embedding: number[] };
};

const dot = (a: ArrayLike<number>, b: ArrayLike<number>) => { let s = 0; for (let i = 0; i < a.length; i += 1) s += a[i] * b[i]; return s; };

let scene: SceneModel | null = null;

beforeAll(async () => {
  const candidate = new SceneModel({ modelsDir, threads: 2, idleMs: 0 });
  if (!candidate.modelsPresent()) {
    console.warn("scene model not fetched, skipping scene test (npm run fetch:scene-model)");
    return;
  }
  try {
    await candidate.embedText("warm up");
    scene = candidate;
  } catch (err) {
    console.warn("scene model unavailable, skipping scene test:", err instanceof Error ? err.message : err);
  }
}, 120_000);

afterAll(async () => {
  await scene?.unload();
});

describe("the prompt", () => {
  it("lower-cases, drops punctuation and wraps what was typed in a caption", () => {
    for (const { typed, prompt } of golden.text) expect(scenePrompt(typed)).toBe(prompt);
    expect(scenePrompt("ice-hockey")).toBe("a photo of icehockey");
  });
});

describe("scene vectors (SigLIP / onnxruntime)", () => {
  it("embeds text to the reference's vector", async () => {
    if (!scene) return;
    for (const { typed, embedding } of golden.text) {
      const vector = await scene.embedText(typed);
      expect(vector.length).toBe(SCENE_DIMENSIONS);
      expect(dot(vector, vector)).toBeCloseTo(1, 4);
      expect(dot(vector, embedding)).toBeGreaterThan(0.999);
    }
  }, 120_000);

  it("embeds a picture to the reference's vector", async () => {
    if (!scene) return;
    const vector = await scene.embedImage(fs.readFileSync(fixture(golden.image.file)));
    expect(vector.length).toBe(SCENE_DIMENSIONS);
    expect(dot(vector, vector)).toBeCloseTo(1, 4);
    // Not 0.999 like the text: the 8-bit image model rounds a little differently
    // from one onnxruntime version (and one graph-optimisation level) to the next.
    // Same pixels, same weights: 0.995 between runtime 1.21, which made the
    // reference, and 1.30 here. A wrong channel order or scale lands far below.
    expect(dot(vector, golden.image.embedding)).toBeGreaterThan(0.99);
  }, 120_000);

  it("puts a picture nearer to what it shows than to what it does not", async () => {
    if (!scene) return;
    // The fixture is a group of people; whatever else is in it, it is not a boat.
    const picture = await scene.embedImage(fs.readFileSync(fixture("faces-sample.jpg")));
    const people = dot(picture, await scene.embedText("people"));
    const boat = dot(picture, await scene.embedText("a boat on a lake"));
    expect(people).toBeGreaterThan(boat);
  }, 120_000);

  it("refuses bytes that are not a picture", async () => {
    if (!scene) return;
    await expect(scene.embedImage(Buffer.from("not a picture"))).rejects.toBeInstanceOf(DecodeError);
  });

  it("drops a model left idle and loads it again when asked", async () => {
    if (!scene) return;
    const brief = new SceneModel({ modelsDir, threads: 2, idleMs: 50 });
    const first = await brief.embedText("snow");
    expect(brief.loaded()).toBe(true);
    await new Promise((resolve) => setTimeout(resolve, 400));
    expect(brief.loaded()).toBe(false);
    const again = await brief.embedText("snow");
    expect(dot(first, again)).toBeCloseTo(1, 5);
    await brief.unload();
  }, 120_000);
});

describe("without the files", () => {
  it("says the models are missing rather than failing inside the runtime", async () => {
    const empty = new SceneModel({ modelsDir: path.join(here, "no-such-dir"), threads: 1, idleMs: 0 });
    expect(empty.modelsPresent()).toBe(false);
    expect(empty.loaded()).toBe(false);
    await expect(empty.embedText("snow")).rejects.toBeInstanceOf(ModelsMissingError);
    await expect(empty.embedImage(Buffer.alloc(8))).rejects.toBeInstanceOf(ModelsMissingError);
  });
});
