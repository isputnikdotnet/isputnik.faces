# OCR benchmark

How the reader in `src/ocr.ts` and the PDF renderer in `src/pdf.ts` were chosen
(isputnik.home `docs/documents-plan.md`, phase D2). Not part of the engine: its
own `package.json`, nothing here is built into the image.

```
cd bench/ocr
npm install
bash fetch.sh                       # PP-OCRv5 mobile det + East Slavic rec, 13 MB, into models/ (ignored)
node bench.mjs ppocr 1280           # detector's long side in pixels
node bench.mjs tesseract best       # or: fast
node real.mjs <file.pdf> 20 57      # real pages, both engines, written to out/real/
```

`bench.mjs` builds 24 pages with known text (`pages.mjs`: one English and one
Russian paper, in a serif, a sans and a typewriter face, each clean, as a flatbed
scan, as a phone photo and as a faint old copy) and scores each engine: character
errors against the known text, and the share of words of four or more characters
that come out exactly, which is what search needs. `out/` is ignored.

Result, 2026-11-28, four threads on an i7-12700K:

| Engine | Character errors | Words found | Phone photo, errors | s/page | Memory | Files |
|---|---|---|---|---|---|---|
| **PP-OCRv5 mobile, det 1280** | 0.2% | 99.9% | 0.2% | 2.8 | 0.6 GB | 13 MB |
| PP-OCRv5 mobile, det 960 | 0.5% | 99.8% | 1.3% | 2.4 | 0.4 GB | 13 MB |
| Tesseract 5, best data | 8.6% | 99.3% | 33.7% | 3.3 | 0.1 GB | 20 MB + 30 MB wasm |
| Tesseract 5, fast data | 8.5% | 99.3% | 33.5% | 3.3 | 0.1 GB | 6 MB + 30 MB wasm |

(The 1280 row is after the line assembly in `ppocr.mjs` was fixed; the 960 row
is from before it, when 1280 scored 0.5% and 1536 0.6%.) The generated pages do not separate the two on clean,
scanned or faint paper. Real pages do. On scanned Russian books of 1906 and 1924
(`real.mjs`, read by eye, no ground truth):

- PP-OCR reads a dense page in 1.4–2.9 s, Tesseract in 5.3–12 s.
- Tesseract with both languages loaded writes Russian words in Latin look-alikes
  ("HAC", "CTO-", "Kak"), which a search cannot find. PP-OCR's one model covers
  Russian, Ukrainian, Belarusian and English and does it far less; what is left
  is repaired by `repairScript`.
- PP-OCR's detector splits a justified line at wide word gaps, and the pieces
  read badly alone ("как" as "lbl"). Joining pieces into lines before reading
  (`mergeIntoLines`) fixed both that and the line order on a tilted page.

Chosen: PP-OCRv5 mobile detection + `eslav_PP-OCRv5_mobile_rec`, both Apache-2.0,
from PaddlePaddle's own ONNX exports, on the onnxruntime the engine already has.

Known limits: the alphabet has no pre-1918 letters (ѣ, і come out as ъ, е or i);
a two-column page is read row by row across both columns; handwriting is not read.

PDFs: `@hyzyla/pdfium` (PDFium as WebAssembly, MIT) opens a 145-page scanned book
in 13 ms and renders a page at 200 dpi in about 0.3 s. MuPDF is AGPL and was not
considered.
