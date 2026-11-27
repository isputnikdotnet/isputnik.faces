// Writes test/fixtures/scene-golden.json: what transformers.js (the reference
// the benchmark ran on) makes of two phrases and one picture, for the engine's
// own implementation to be checked against in test/scene.test.ts.
//
// The picture is 224 × 224 already and its pixels are handed to the reference
// model directly, past the reference's own image processor: that processor
// resamples through an affine transform with no smoothing (and shifts even a
// same-size picture, 0.99 against the plain pixels), where the engine shrinks
// with smoothing as the model's original Python pipeline does. So this checks
// the model run and the pixel layout, and deliberately not the resize.
//
//   node golden.mjs      (after fetch.sh, from bench/scene)
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import sharp from "sharp";
import { env, AutoTokenizer, SiglipVisionModel, SiglipTextModel, Tensor } from "@huggingface/transformers";

const here = path.dirname(fileURLToPath(import.meta.url));
const fixtures = path.join(here, "..", "..", "test", "fixtures");
env.localModelPath = path.join(here, "models");
env.allowRemoteModels = false;
const repo = "Xenova/siglip-base-patch16-224";
const round = (data) => { let s = 0; for (const v of data) s += v * v; const n = Math.sqrt(s); return Array.from(data, (v) => Number((v / n).toFixed(5))); };

// `typed` is what a person types; `prompt` is what the engine must turn it into.
const phrases = [
  { typed: "Hockey!", prompt: "a photo of hockey" },
  { typed: "  the Eiffel Tower, at night ", prompt: "a photo of the eiffel tower at night" }
];
const tokenizer = await AutoTokenizer.from_pretrained(repo);
const text = await SiglipTextModel.from_pretrained(repo, { dtype: "q8" });
const out = { reference: "@huggingface/transformers, Xenova/siglip-base-patch16-224, q8", text: [] };
for (const phrase of phrases) {
  const inputs = tokenizer([phrase.prompt], { padding: "max_length", truncation: true });
  const result = await text(inputs);
  out.text.push({ ...phrase, embedding: round(result.pooler_output.data) });
}

const picture = path.join(fixtures, "scene-224.png");
if (!fs.existsSync(picture)) {
  await sharp(fs.readFileSync(path.join(fixtures, "faces-sample.jpg"))).resize(224, 224, { fit: "fill" }).png().toFile(picture);
}
const { data } = await sharp(fs.readFileSync(picture)).removeAlpha().raw().toBuffer({ resolveWithObject: true });
const plane = 224 * 224;
const pixels = new Float32Array(3 * plane);
for (let i = 0; i < plane; i += 1) for (let c = 0; c < 3; c += 1) pixels[c * plane + i] = data[i * 3 + c] / 127.5 - 1;
const vision = await SiglipVisionModel.from_pretrained(repo, { dtype: "q8" });
const result = await vision({ pixel_values: new Tensor("float32", pixels, [1, 3, 224, 224]) });
out.image = { file: "scene-224.png", embedding: round(result.pooler_output.data) };
fs.writeFileSync(path.join(fixtures, "scene-golden.json"), `${JSON.stringify(out)}\n`);
console.log("wrote scene-golden.json");
