# Scene-model benchmark

How the scene model in `src/scene.ts` was chosen (isputnik.home
`docs/scene-search-plan.md`, phase S0). Not part of the engine: its own
`package.json`, nothing here is built into the image.

```
cd bench/scene
npm install
bash fetch.sh                                  # the candidates, about 2.3 GB, into models/ (ignored)
THREADS=4 node bench.mjs siglip-b16-q8 <photo-dir> [<photo-dir> …]
node golden.mjs                                # rewrites test/fixtures/scene-golden.json
npx tsx engine-check.ts                        # from the repo root: bench/scene/engine-check.ts
```

`bench.mjs` writes `out/<model>.json` (speed, memory, each query's best matches)
and `out/<model>.jpg` (a contact sheet, one row per query). `out/` is ignored:
the sheets show whatever photos were tested on.

Result, 2026-11-26, 317 photos, four threads on an i7-12700K:

| Model | Photos/s | Memory, both sides | Files |
|---|---|---|---|
| CLIP ViT-B/32 | 31 | 1.3 GB | 577 MB |
| CLIP ViT-B/32, 8-bit | 28 | 0.45 GB | 147 MB |
| CLIP ViT-B/16 | 3.9 | 1.2 GB | 571 MB |
| SigLIP base | 3.8 | 1.6 GB | 776 MB |
| **SigLIP base, 8-bit** | 6.5 | 0.53 GB | 201 MB |

SigLIP ranks visibly better than CLIP and separates "present" from "absent";
its 8-bit build ranks like the full one. MobileCLIP was not tested: its weights
carry Apple's research licence.
