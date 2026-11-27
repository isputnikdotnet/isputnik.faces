// How many threads should the scene model get? More is not faster: the 8-bit
// model's work is small, and past a few threads they mostly wait on each other.
//   npx tsx bench/scene/threads-check.ts
import fs from "node:fs";
import path from "node:path";
import { fileURLToPath } from "node:url";
import { SceneModel } from "../../src/scene.js";

const here = path.dirname(fileURLToPath(import.meta.url));
const thumbs = fs.readdirSync(path.join(here, "out", "thumbs")).slice(0, 24).map((name) => fs.readFileSync(path.join(here, "out", "thumbs", name)));
for (const threads of [1, 2, 3, 4, 6, 8, 12, 19]) {
  const scene = new SceneModel({ modelsDir: path.join(here, "..", "..", "models", "scene"), threads, idleMs: 0 });
  await scene.embedImage(thumbs[0]);
  const started = performance.now();
  for (const thumb of thumbs) await scene.embedImage(thumb);
  const ms = (performance.now() - started) / thumbs.length;
  console.log(`${String(threads).padStart(2)} threads: ${ms.toFixed(0)} ms per photo, ${(1000 / ms).toFixed(1)} per second`);
  await scene.unload();
}
