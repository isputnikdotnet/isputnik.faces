# isputnik.faces

**An add-on for [isputnik.home](https://github.com/isputnikdotnet/isputnik.home):**
its face recognition engine. It finds the faces in a photo and describes each
one, behind the home server, which keeps every face, name and person and draws
every screen. It requires the isputnik.home container, is installed beside it
and is reached only through home's `/faces` gateway; this server has no pages
and **no data**: a photo goes in, its faces come out, nothing is remembered.

It also says what a photo **shows**: a picture, or a phrase someone typed, goes
in and a vector comes out, and home ranks its photos against the phrase ("hockey"
finds the hockey photos, with nobody having tagged them). Same rules: signed,
nothing kept. The design is home's `docs/scene-search-plan.md`. Since 0.2.0;
isputnik.home switches it on, under Applications › Gallery › Recognition.

And it says what a **document** says: a PDF or a picture of a page goes in and its
text comes out, page by page (English and Russian, PP-OCRv5; PDFs through PDFium).
Same rules: signed, nothing kept. The design is home's `docs/documents-plan.md`.
Since 0.3.0; isputnik.home's Documents library uses it.

Why it is a container of its own: the ONNX runtime and the two InsightFace
models are ~450 MB that change about never, and home releases every few days.
Here they are pulled once. The design is home's `docs/face-engine-plan.md`.

Status: 0.3.0, alpha. CPU only; a CUDA image is planned.

## The contract, from this side

- Reached only by home's server, signed with `GATEWAY_SECRET` in `X-Isputnik-*`
  headers (home's `docs/apps-platform-plan.md` → The contract); without the
  secret a request is anonymous. Home's gateway forwards only the admin window
  to browsers; `/detect` is called by home's own scanner.
- The model id (`buffalo_l/w600k_r50`) is the one home stamps on its face rows,
  so an install that switches from in-process recognition re-embeds nothing.
- The scene model id (`siglip-base-patch16-224-q8/1`) names the weights and how
  the input is prepared; home stamps it on every stored vector and re-embeds when
  it changes. The image model is 8-bit, and its vectors shift slightly (0.995
  alike) between onnxruntime versions: harmless for ranking, not a reason to
  change the id.
- The scene models load on first use, the image and text sides apart, and leave
  memory after ten idle minutes: an install that only finds faces never loads them.
- The engine never calls home.

| Route | Who | What |
|---|---|---|
| `GET /faces/api/health` | anyone | `{ ok, version, model, modelsPresent, loaded, providers, gpu, scene: { model, dimensions, modelsPresent, loaded } }` — the top-level fields are the face models'; `scene` is absent from an engine older than 0.2.0 |
| `GET /faces/api/me` | signed | who home says this is — the Dashboard's signed probe |
| `POST /faces/api/detect?crops=1` | admin | body: the photo's bytes (`image/jpeg`, `png`, `webp`, `tiff`, `gif`, `avif`, `bmp`; up to 64 MB). Answer: `{ model, width, height, faces: [{ box: [x, y, w, h], score, embedding, crop }] }` — boxes normalised 0..1 of the upright image, `embedding` 512 float32 as base64, `crop` a 160 px WebP as base64 (or null with `crops=0`). 415 for a body that is not an image, 422 for one that will not decode, 503 while the recogniser is missing |
| `POST /faces/api/embed/image` | admin | body: a picture's bytes, same types as `/detect` (home sends a thumbnail: the model looks at 224 × 224). Answer: `{ model, dimensions, embedding }` — 768 float32 as base64, length 1. 415, 422 and 503 as for `/detect` |
| `POST /faces/api/embed/text` | admin | body: `{ "text": "hockey" }`, 1–300 characters, English. Same answer, a vector in the same space; the dot product of the two is how well the picture fits the words. What was typed is never logged. 400 for nothing or too much, 503 while the model is missing |
| `POST /faces/api/document/read?from=1&count=8&thumb=1` | admin | body: a PDF (`application/pdf`) or a picture of a page (same types as `/detect`). Answer: `{ model, pages, results: [{ page, source: "layer" | "ocr", text }], thumbnail }` — a PDF is read `count` pages (at most 8) from `from`; `thumbnail` a JPEG of the first page read as base64 with `thumb=1`, else null. The text is never logged. 415 for another type, 422 for a PDF that will not open, 503 while the reader is missing |
| `POST /faces/api/document/pictures?from=1&count=4` | admin | body: a PDF (`application/pdf`). Answer: `{ pages, pictures: [{ page, jpeg }] }` — `count` pages (at most 4) from `from`, each drawn as a JPEG at most 2000 px on its long side, base64. Nothing is read or kept. For home's copies of documents kept on a phone. 415 for anything but a PDF, 422 for one that will not open |
| `GET /faces/api/admin/events`, `/log` | admin | the admin's window, kept in memory |
| `GET /faces/api/admin/backup` | admin | 204 — nothing to hand over |

## Running it

```
docker network create isputnik          # once, shared with isputnik.home
docker run -d --name isputnik-faces --network isputnik \
  -e GATEWAY_SECRET=<the secret from Control panel → Settings › Apps → Faces> \
  ghcr.io/isputnikdotnet/isputnik.faces:latest
```

Then in isputnik.home: Control panel → Settings › Apps → Faces, address
`http://isputnik-faces:4400` (or `http://<host IP>:4400` with the port published,
`http://<its IP>:4400` on br0 with a fixed IP), paste the same secret, **Test
connection**. The image is `ghcr.io/isputnikdotnet/isputnik.faces` and, the same
bytes, `isputnikdotnet/isputnik.faces` on Docker Hub; every release tag publishes
both.

**Unraid** — the repository carries a Community Applications template,
[`isputnik-faces.xml`](isputnik-faces.xml), listed in CA as **isputnik-faces**. It
publishes port 4400 on `bridge` (safe: without the secret every request is
answered 401), mounts nothing, and asks for the gateway secret, which is made in
home first because the field is required.

| Variable | Default | What |
|---|---|---|
| `GATEWAY_SECRET` | — | required in the image, at least 32 characters |
| `ORT_THREADS` | cores − 1 | CPU threads for the models and the decoder |
| `ORT_PROVIDERS` | `cpu` | execution providers to try first (`cuda,cpu`); CPU is always the last resort |
| `WARM` | `0` | `1` loads the face models on start |
| `SCENE_IDLE_MINUTES` | `10` | how long the scene models stay in memory unused; `0` keeps them |
| `LOG_LEVEL` | `info` | pino level |
| `PUID` / `PGID` | 1000 | who it runs as |

## Developing

```
npm install
npm run fetch:face-model     # the 167 MB recogniser, verified by SHA-256
npm run fetch:scene-model    # the scene model, about 200 MB in four files, likewise
npm run dev                  # :4400, no secret = the developer identity
npm test                     # the route tests; detection and scene vectors too once the models are there
```

To point a home checkout at it: `FACES_URL=http://127.0.0.1:4400` and the same
`FACES_GATEWAY_SECRET` / `GATEWAY_SECRET` on both.

## Licence

AGPL-3.0-only, like isputnik.home. The models are InsightFace's
(`buffalo_l`: SCRFD-500MF and the w600k_r50 ArcFace recogniser), under their
own terms. The scene model is Google's SigLIP (base, patch 16, 224 px;
Apache-2.0) in the 8-bit ONNX export published as `Xenova/siglip-base-patch16-224`;
the tokenizer is `@huggingface/tokenizers` (Apache-2.0). How the model was chosen
is in `bench/scene`.
