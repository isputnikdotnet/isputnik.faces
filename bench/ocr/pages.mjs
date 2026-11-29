// Test pages with known text: the same English and Russian paper, set in three
// faces and put through four kinds of wear. Written to out/pages/ with the text
// each one says beside it. Invented content; nothing here is a real document.
import fs from "node:fs";
import path from "node:path";
import sharp from "sharp";

const W = 1654; // A4 at 200 dpi
const H = 2339;

const TEXTS = {
  en: [
    "RESIDENTIAL LEASE AGREEMENT",
    "",
    "This agreement is made on 14 March 2026 between Northfield Property",
    "Management Ltd. (the Landlord) and Margaret O'Connor (the Tenant).",
    "",
    "1. The Landlord lets the flat at 27B Harbour Street, second floor,",
    "for a term of 12 months beginning on 1 April 2026.",
    "2. The rent is 1,480.00 per month, payable in advance on the first",
    "working day of each month to account no. 4471 0092 3358.",
    "3. A deposit of 2,960.00 is held until the end of the tenancy and is",
    "returned within 30 days, less any amounts owed under clause 7.",
    "4. The Tenant pays for electricity, gas, water and broadband; the",
    "Landlord pays the building insurance (policy HX-2026/118734).",
    "5. No alterations may be made without written consent. Minor repairs",
    "under 150.00 are the Tenant's responsibility.",
    "",
    "Meter readings at handover: electricity 48,213 kWh; gas 9,077 m3;",
    "water 1,264 m3. Keys issued: 2 front door, 1 mailbox, 1 cellar.",
    "",
    "Questions about this agreement: office@northfield-pm.example or",
    "telephone 555-0142, Monday to Friday, 9:00 to 17:30.",
    "",
    "Signed by the Landlord: ____________   Signed by the Tenant: ____________"
  ],
  ru: [
    "ДОГОВОР АРЕНДЫ ЖИЛОГО ПОМЕЩЕНИЯ",
    "",
    "Настоящий договор заключён 14 марта 2026 года между обществом",
    "«Северное поле» (Арендодатель) и Маргаритой Ильиничной Соколовой",
    "(Арендатор).",
    "",
    "1. Арендодатель передаёт во временное пользование квартиру по адресу:",
    "улица Гаванская, дом 27Б, второй этаж, сроком на 12 месяцев",
    "с 1 апреля 2026 года.",
    "2. Арендная плата составляет 1 480,00 в месяц и вносится не позднее",
    "первого рабочего дня месяца на счёт № 4471 0092 3358.",
    "3. Обеспечительный платёж в размере 2 960,00 возвращается в течение",
    "30 дней после окончания срока аренды за вычетом задолженности.",
    "4. Арендатор оплачивает электроэнергию, газ, воду и интернет;",
    "страхование здания оплачивает Арендодатель (полис НХ-2026/118734).",
    "5. Перепланировка без письменного согласия не допускается. Мелкий",
    "ремонт стоимостью до 150,00 выполняется за счёт Арендатора.",
    "",
    "Показания счётчиков при передаче: электричество 48 213 кВт·ч;",
    "газ 9 077 м3; вода 1 264 м3. Выдано ключей: 2 от входной двери,",
    "1 от почтового ящика, 1 от подвала.",
    "",
    "Справки по телефону 555-0142 с понедельника по пятницу, с 9:00",
    "до 17:30. Подпись Арендодателя: __________ Подпись Арендатора: __________"
  ]
};

const FONTS = {
  serif: "Times New Roman",
  sans: "Arial",
  typewriter: "Courier New"
};

const escapeXml = (text) => text.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");

function pageSvg(lines, font, size, ink = "#111111", paper = "#ffffff") {
  const leading = Math.round(size * 1.55);
  const body = lines.map((line, index) => line === "" ? "" :
    `<text x="150" y="${260 + index * leading}" font-family="${font}" font-size="${size}" fill="${ink}" xml:space="preserve">${escapeXml(line)}</text>`).join("");
  return `<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}"><rect width="${W}" height="${H}" fill="${paper}"/>${body}</svg>`;
}

/** Deterministic noise, so a rerun scores the same pages. */
function noise(width, height, amount, seed) {
  const data = Buffer.alloc(width * height * 3);
  let state = seed >>> 0;
  for (let i = 0; i < width * height; i += 1) {
    state = (Math.imul(state, 1664525) + 1013904223) >>> 0;
    const value = 128 + Math.round(((state >>> 8) / 0xffffff - 0.5) * amount);
    data[i * 3] = data[i * 3 + 1] = data[i * 3 + 2] = value;
  }
  return sharp(data, { raw: { width, height, channels: 3 } }).png().toBuffer();
}

const WEAR = {
  // Straight from a printer driver: what a "print to PDF" page looks like as an image.
  clean: async (svg) => sharp(Buffer.from(svg)).png().toBuffer(),
  // A flatbed scan: a little crooked, slightly soft, grey paper, grain, then JPEG.
  scan: async (svg, seed) => {
    const page = await sharp(Buffer.from(svg)).rotate(1.3, { background: "#e9e6df" }).resize(W, H, { fit: "cover" }).blur(0.7).png().toBuffer();
    return sharp(page).composite([{ input: await noise(W, H, 46, seed), blend: "soft-light" }]).jpeg({ quality: 72 }).toBuffer();
  },
  // A phone photo of the page: more tilt, uneven light, lower resolution, harder JPEG.
  phone: async (svg, seed) => {
    const light = Buffer.from(`<svg xmlns="http://www.w3.org/2000/svg" width="${W}" height="${H}"><defs><linearGradient id="g" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#fff"/><stop offset="1" stop-color="#8a8a8a"/></linearGradient></defs><rect width="${W}" height="${H}" fill="url(#g)"/></svg>`);
    const page = await sharp(Buffer.from(svg)).rotate(-3.2, { background: "#cfc9bd" }).resize(W, H, { fit: "cover" }).blur(1.0).png().toBuffer();
    const lit = await sharp(page).composite([{ input: await sharp(light).png().toBuffer(), blend: "multiply" }, { input: await noise(W, H, 60, seed), blend: "soft-light" }]).png().toBuffer();
    return sharp(lit).resize(Math.round(W * 0.7)).jpeg({ quality: 55 }).toBuffer();
  },
  // An old copy: faint grey ink on yellowed paper.
  faint: async (svg, seed) => {
    const page = await sharp(Buffer.from(svg.replace(/#111111/g, "#7d776c").replace(/#ffffff/g, "#e6dcc3"))).blur(0.5).png().toBuffer();
    return sharp(page).composite([{ input: await noise(W, H, 40, seed), blend: "soft-light" }]).jpeg({ quality: 70 }).toBuffer();
  }
};

export async function buildPages(outDir) {
  fs.mkdirSync(outDir, { recursive: true });
  const pages = [];
  let seed = 1;
  for (const [language, lines] of Object.entries(TEXTS)) {
    for (const [face, font] of Object.entries(FONTS)) {
      // A typewriter page is set a little larger, as typewriters were.
      const size = face === "typewriter" ? 31 : 30;
      const svg = pageSvg(lines, font, size);
      for (const [wear, make] of Object.entries(WEAR)) {
        seed += 1;
        const name = `${language}-${face}-${wear}`;
        const file = path.join(outDir, `${name}.${wear === "clean" ? "png" : "jpg"}`);
        fs.writeFileSync(file, await make(svg, seed));
        pages.push({ name, language, face, wear, file, truth: lines.filter((line) => line !== "").join("\n") });
      }
    }
  }
  fs.writeFileSync(path.join(outDir, "pages.json"), JSON.stringify(pages.map(({ file, ...rest }) => ({ ...rest, file: path.basename(file) })), null, 1));
  return pages;
}

if (process.argv[1] && path.resolve(process.argv[1]) === path.resolve(new URL(import.meta.url).pathname.replace(/^\/(\w:)/, "$1"))) {
  const pages = await buildPages(path.resolve("out/pages"));
  console.log(`wrote ${pages.length} pages`);
}
