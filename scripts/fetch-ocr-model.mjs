// Fetches the text reader (PP-OCRv5 mobile: a detector, and the East Slavic
// recogniser with its alphabet) into models/ocr/: about 13 MB in three files. It is
// what reads a page of a document for home's documents library (src/ocr.ts).
//
// Fetched rather than carried in git, during the Docker build and by developers
// running the engine from a source checkout, like the other models.
//
// Pinned twice. Each URL names one REVISION of its upstream repository, so the
// files cannot change under it; and each file is checked against a SHA-256
// recorded here, so a mirror, a proxy or a truncated download that hands over
// something else fails the build. A wrong model would not crash: it would
// quietly misread every document.
//
// The weights are PaddlePaddle's own ONNX exports (Apache-2.0):
// PaddlePaddle/PP-OCRv5_mobile_det_onnx and PaddlePaddle/eslav_PP-OCRv5_mobile_rec_onnx.
//
// Usage:  node scripts/fetch-ocr-model.mjs [--dest <dir>] [--force]
// Env:    OCR_MODEL_URL overrides where all three files are fetched from
//         (air-gapped builds, mirrors, a GitHub release); under it they are
//         named det.onnx, rec.onnx and rec.yml.

import fs from "node:fs";
import path from "node:path";
import crypto from "node:crypto";
import { pipeline } from "node:stream/promises";
import { Readable } from "node:stream";
import { fileURLToPath } from "node:url";

const DETECTOR = "https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_det_onnx/resolve/e6f4fa85f00e168c862bc462aebca69eef9b3d3d";
const RECOGNISER = "https://huggingface.co/PaddlePaddle/eslav_PP-OCRv5_mobile_rec_onnx/resolve/9a32171fc5718746875e1a261818884517975013";

/** Where each file is upstream, and what it must hash to. All land flat in --dest. */
const FILES = [
  { name: "det.onnx", url: `${DETECTOR}/inference.onnx`, sha256: "a431985659dc921974177a95adcfbb90fd9e51989a5e04d70d0b75f597b6e61d" },
  { name: "rec.onnx", url: `${RECOGNISER}/inference.onnx`, sha256: "b3018ef2b09a0250b6e0c8e871c927098363e5fd4df890cc68e8358eb0aaf1bd" },
  { name: "rec.yml", url: `${RECOGNISER}/inference.yml`, sha256: "025039bac23eb4a308efcefa4d58eab3af440767815c6ba6938468bf6353ee5a" }
];

const repoRoot = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");

function parseArgs(argv) {
  const args = { dest: path.join(repoRoot, "models", "ocr"), force: false };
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
  return bytes > 1024 * 1024 ? `${(bytes / 1024 / 1024).toFixed(1)} MB` : `${Math.round(bytes / 1024)} KB`;
}

async function fetchOne(override, dest, file, force) {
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

  const url = override ? `${override.replace(/\/+$/, "")}/${file.name}` : file.url;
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
  fs.mkdirSync(dest, { recursive: true });
  for (const file of FILES) await fetchOne(process.env.OCR_MODEL_URL || "", dest, file, force);
  console.log(`text reader ready in ${dest}`);
}

// Set exitCode rather than calling process.exit: a forced exit while the fetch
// body or file stream is still closing aborts libuv on Windows (UV_HANDLE_CLOSING
// assertion) and reports 127, hiding the real failure behind a crash.
main().catch((error) => {
  console.error(`fetch-ocr-model: ${error.message}`);
  process.exitCode = 1;
});
