// Fetches the scene model (SigLIP base, patch 16, 224 px; the 8-bit ONNX build)
// and its tokenizer into models/scene/: about 200 MB in four files. It is what
// turns a photo, and a typed phrase, into vectors home can compare (src/scene.ts).
//
// Fetched rather than carried in git, during the Docker build and by developers
// running the engine from a source checkout, like the face recogniser.
//
// Pinned twice. The URL names one REVISION of the upstream repository, so the
// files cannot change under it; and each file is checked against a SHA-256
// recorded here, so a mirror, a proxy or a truncated download that hands over
// something else fails the build. A wrong model would not crash: it would
// quietly rank photos wrong, and every stored vector would be worthless.
//
// The weights are Google's SigLIP (Apache-2.0), in the ONNX export published as
// Xenova/siglip-base-patch16-224.
//
// Usage:  node scripts/fetch-scene-model.mjs [--dest <dir>] [--force]
// Env:    SCENE_MODEL_URL overrides the base URL the four files are fetched
//         from (air-gapped builds, mirrors); the files keep their names under it.

import fs from "node:fs";
import path from "node:path";
import crypto from "node:crypto";
import { pipeline } from "node:stream/promises";
import { Readable } from "node:stream";
import { fileURLToPath } from "node:url";

const REVISION = "4649052661e53c7000355844105f8a1792088239";
const DEFAULT_URL = `https://huggingface.co/Xenova/siglip-base-patch16-224/resolve/${REVISION}`;

/** Where each file sits upstream, and what it must hash to. All land flat in --dest. */
const FILES = [
  { name: "vision_model_quantized.onnx", from: "onnx/vision_model_quantized.onnx", sha256: "ef14a954f3d57e1806666432bd9785004c1dc27100aa260eee0cb0f10a5de058" },
  { name: "text_model_quantized.onnx", from: "onnx/text_model_quantized.onnx", sha256: "ad0329b1f35acc66d8953ff2559ce358da8eb0a7011794cf951523d63a4dbce2" },
  { name: "tokenizer.json", from: "tokenizer.json", sha256: "4a17c975210be5ab4c36b47d8dae4eefb866dbfb1e676e394aad85dc30a3ae08" },
  { name: "tokenizer_config.json", from: "tokenizer_config.json", sha256: "9a38d3c6b5e26fe5dcc607eda95e38d78d30d9291835bb9e8116e8174c1d4ba2" }
];

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

function parseArgs(argv) {
  const args = { dest: path.join(repoRoot, "models", "scene"), force: false };
  for (let i = 0; i < argv.length; i += 1) {
    if (argv[i] === "--dest") {
      const value = argv[i + 1];
      if (!value) throw new Error("--dest needs a directory");
      args.dest = path.resolve(value);
      i += 1;
    } else if (argv[i] === "--force") {
      args.force = true;
    } else {
      throw new Error(`unknown argument: ${argv[i]}`);
    }
  }
  return args;
}

async function sha256File(file) {
  const hash = crypto.createHash("sha256");
  await pipeline(fs.createReadStream(file), hash);
  return hash.digest("hex");
}

function human(bytes) {
  return `${(bytes / 1024 / 1024).toFixed(1)} MB`;
}

async function fetchOne(base, dest, file, force) {
  const target = path.join(dest, file.name);
  if (fs.existsSync(target) && !force) {
    // Verify rather than trust the path: a half-written file from an interrupted
    // run would otherwise fail much later, inside onnxruntime.
    const have = await sha256File(target);
    if (have === file.sha256) {
      console.log(`present and verified: ${file.name}`);
      return;
    }
    console.log(`${file.name} has unexpected digest ${have.slice(0, 12)}… — refetching`);
  }

  const url = `${base.replace(/\/+$/, "")}/${file.from}`;
  console.log(`fetching ${file.name} from ${url}`);
  const response = await fetch(url, { redirect: "follow" });
  if (!response.ok || !response.body) {
    throw new Error(`download of ${file.name} failed: ${response.status} ${response.statusText}`);
  }

  // To a sibling temp file, renamed only after the digest checks out, so an
  // interrupted or corrupted fetch never leaves something at the real path.
  const temp = `${target}.partial`;
  await pipeline(Readable.fromWeb(response.body), fs.createWriteStream(temp));
  const digest = await sha256File(temp);
  if (digest !== file.sha256) {
    fs.rmSync(temp, { force: true });
    throw new Error(`checksum mismatch for ${file.name}: expected ${file.sha256}, got ${digest}`);
  }
  fs.renameSync(temp, target);
  console.log(`ready: ${file.name} (${human(fs.statSync(target).size)}, sha256 verified)`);
}

async function main() {
  const { dest, force } = parseArgs(process.argv.slice(2));
  const base = process.env.SCENE_MODEL_URL || DEFAULT_URL;
  fs.mkdirSync(dest, { recursive: true });
  // One at a time: the two models are the bulk of it and gain nothing from racing.
  for (const file of FILES) await fetchOne(base, dest, file, force);
  console.log(`scene model ready in ${dest}`);
}

// Set exitCode rather than calling process.exit: a forced exit while the fetch
// body or file stream is still closing aborts libuv on Windows (UV_HANDLE_CLOSING
// assertion) and reports 127, hiding the real failure behind a crash.
main().catch((error) => {
  console.error(`fetch-scene-model: ${error.message}`);
  process.exitCode = 1;
});
