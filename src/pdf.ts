// PDFs, for home's documents library: how many pages, what each already says
// (its text layer), and a picture of it for the reader when it says nothing.
//
// PDFium, the renderer Chrome uses, compiled to WebAssembly (@hyzyla/pdfium, MIT).
// That is the point of doing this HERE and not in home (home's
// docs/documents-plan.md, R5): a PDF is the most hostile file a family library
// holds, and whatever a crafted one manages to do, it does inside a WebAssembly
// sandbox, in a container with no library, no database and no way out.
//
// Nothing a document says is logged or kept.
import sharp from "sharp";
import type { PDFiumDocument, PDFiumLibrary } from "@hyzyla/pdfium";

/** Not a PDF this can open: damaged, or locked with a password. */
export class PdfError extends Error {}

/** A page is drawn at this resolution for the reader… */
const RENDER_DPI = 200;
/** …but never larger than this on its long side: a poster-sized page at 200 dpi
 *  would be a gigabyte of pixels. */
const MAX_RENDER_SIDE = 2600;
/** A PDF with more pages than this is not read past them. */
export const MAX_PDF_PAGES = 2000;

let library: Promise<PDFiumLibrary> | null = null;
function pdfium(): Promise<PDFiumLibrary> {
  library ??= import("@hyzyla/pdfium").then((module) => module.PDFiumLibrary.init())
    .catch((err) => { library = null; throw err; });
  return library;
}

export interface PdfPage {
  /** The page's own text, as the file carries it; "" when it carries none. */
  text: string;
  /** Whether the page holds a picture: a scan is one picture of a page. */
  hasImage: boolean;
  /** The page drawn, as RGB pixels. */
  render(): Promise<{ data: Buffer; width: number; height: number }>;
}

export interface OpenPdf {
  pageCount: number;
  /** `index` is 0-based. */
  page(index: number): PdfPage;
  close(): void;
}

export async function openPdf(bytes: Buffer): Promise<OpenPdf> {
  const lib = await pdfium();
  let document: PDFiumDocument;
  try {
    document = await lib.loadDocument(bytes);
  } catch (err) {
    const message = err instanceof Error ? err.message : String(err);
    throw new PdfError(/password/i.test(message) ? "The PDF is locked with a password." : "The file could not be opened as a PDF.");
  }
  const pageCount = document.getPageCount();
  return {
    pageCount,
    page(index: number): PdfPage {
      const page = document.getPage(index);
      let text = "";
      try {
        text = page.getText();
      } catch {
        text = "";
      }
      let hasImage = false;
      try {
        for (const object of page.objects()) {
          if (object.type === "image") { hasImage = true; break; }
        }
      } catch {
        // A page whose objects cannot be listed is read by picture, to be safe.
        hasImage = true;
      }
      return {
        text,
        hasImage,
        async render() {
          const size = page.getOriginalSize();
          const longSide = Math.max(size.originalWidth, size.originalHeight) || 1;
          const scale = Math.min(RENDER_DPI / 72, MAX_RENDER_SIDE / longSide);
          let out: { data: Buffer; width: number; height: number } | null = null;
          await page.render({
            scale,
            render: async (options) => {
              // RGBA from PDFium; the reader wants RGB on white.
              const { data, info } = await sharp(options.data, { raw: { width: options.width, height: options.height, channels: 4 } })
                .flatten({ background: "#ffffff" }).raw().toBuffer({ resolveWithObject: true });
              out = { data, width: info.width, height: info.height };
              return new Uint8Array(0);
            }
          });
          if (!out) throw new PdfError("The page could not be drawn.");
          return out;
        }
      };
    },
    close() {
      try {
        document.destroy();
      } catch {
        // Already gone.
      }
    }
  };
}

/** Whether a page's own text is worth taking instead of reading its picture.
 *  A scanned page often carries a few stray characters, a stamp or a library's
 *  watermark as "text"; that is not what the page says. So: a real amount of
 *  letters, and more of them when the page is also a picture. */
export function textLayerIsEnough(text: string, hasImage: boolean): boolean {
  const letters = (text.match(/\p{L}/gu) ?? []).length;
  return letters >= (hasImage ? 400 : 50);
}

/** A page's own text, tidied: lines trimmed, hyphen-less soft breaks kept as
 *  they are, runs of blank lines collapsed. */
export function tidyLayerText(text: string): string {
  return text.replace(/\r\n?/g, "\n").split("\n").map((line) => line.replace(/\s+/g, " ").trim()).join("\n").replace(/\n{3,}/g, "\n\n").trim();
}
