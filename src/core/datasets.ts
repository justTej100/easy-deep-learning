import type { DataConfig, DatasetId, Task, Tensor } from "./types";
import type { NetContext } from "./layers";
import { GAME_SIZE } from "./play";

export type DataKind = "image" | "points" | "series" | "tokens" | "table";

export type Dataset = {
  id: DatasetId;
  name: string;
  blurb: string;
  kind: DataKind;
  task: Task;
  input: Tensor;
  /** The labels to pick from, or the moves of a game. */
  classNames: string[];
  vocab: number;
  /** Anything the user has to do before running the exported code. */
  note?: string;
};

const DIGITS = ["0", "1", "2", "3", "4", "5", "6", "7", "8", "9"];
const FASHION = ["T-shirt", "Trouser", "Pullover", "Dress", "Coat", "Sandal", "Shirt", "Sneaker", "Bag", "Ankle boot"];
const CIFAR = ["Airplane", "Automobile", "Bird", "Cat", "Deer", "Dog", "Frog", "Horse", "Ship", "Truck"];
export const WAVE_STEPS = 48;
export const REVIEW_STEPS = 12;

/** Index in this list is the word id. 0 is padding. */
export const POSITIVE = ["great", "lovely", "funny", "brilliant", "moving", "fresh", "superb", "charming"];
export const NEGATIVE = ["boring", "awful", "slow", "clumsy", "bland", "messy", "terrible", "flat"];
const FILLER = ["the", "film", "story", "acting", "was", "and", "music", "ending", "very", "plot", "it", "cast"];
export const VOCAB = ["", "not", ...POSITIVE, ...NEGATIVE, ...FILLER];

/** Line break plus the printable keyboard characters. Id 0 is the line break. */
export const CHARACTER_COUNT = 96;

type Fixed = Omit<Dataset, "id" | "input" | "classNames" | "vocab" | "task"> & Partial<Pick<Dataset, "input" | "classNames" | "vocab" | "task">>;

const BASE: Record<DatasetId, Fixed> = {
  digits: {
    name: "Handwritten digits",
    blurb: "Recognize 0 to 9 from 28×28 photos (MNIST).",
    kind: "image",
    input: { shape: [1, 28, 28] },
    classNames: DIGITS,
  },
  fashion: {
    name: "Clothing",
    blurb: "Tell shirts, shoes and bags apart (Fashion-MNIST).",
    kind: "image",
    input: { shape: [1, 28, 28] },
    classNames: FASHION,
  },
  cifar10: {
    name: "Color photos",
    blurb: "Ten kinds of animals and vehicles in color (CIFAR-10).",
    kind: "image",
    input: { shape: [3, 32, 32] },
    classNames: CIFAR,
  },
  spiral: {
    name: "Spiral",
    blurb: "Three tangled arms of dots. Generated, trains in seconds.",
    kind: "points",
    input: { shape: [2] },
    classNames: ["Arm A", "Arm B", "Arm C"],
  },
  circles: {
    name: "Circles",
    blurb: "A ring around a cluster. The simplest curved boundary.",
    kind: "points",
    input: { shape: [2] },
    classNames: ["Inside", "Ring"],
  },
  waves: {
    name: "Waveforms",
    blurb: "Sine, square, saw or noise from 48 readings.",
    kind: "series",
    input: { shape: [WAVE_STEPS, 1] },
    classNames: ["Sine", "Square", "Saw", "Noise"],
  },
  reviews: {
    name: "Tiny reviews",
    blurb: "Made-up reviews from a 30-word vocabulary. Positive or negative?",
    kind: "tokens",
    input: { shape: [REVIEW_STEPS], tokens: true },
    classNames: ["Negative", "Positive"],
    vocab: VOCAB.length,
  },
  csv: {
    name: "Your spreadsheet",
    blurb: "Pick a CSV and predict one of its columns.",
    kind: "table",
    note: "Only the column names are read here. Upload the same file to Colab as data.csv.",
  },
  images: {
    name: "Your image folder",
    blurb: "Your own pictures, one folder per class.",
    kind: "image",
    note: "Upload the pictures to Colab in data/train and data/test, with one folder per class.",
  },
  shapes: {
    name: "Find shapes",
    blurb: "Put a box around every circle, square and triangle. Generated, so nothing to download.",
    kind: "image",
    task: "detect",
    input: { shape: [3, 64, 64] },
    classNames: ["Circle", "Square", "Triangle"],
  },
  boxes: {
    name: "Your boxed photos",
    blurb: "Find objects in your own pictures, labeled in the YOLO format.",
    kind: "image",
    task: "detect",
    note: "Upload pictures to data/images/train and data/images/val, and the YOLO .txt labels to data/labels/train and data/labels/val. A Roboflow YOLO export unzipped into data works too.",
  },
  text: {
    name: "Write text",
    blurb: "Learn to write one letter at a time, from Shakespeare or your own text.",
    kind: "tokens",
    task: "write",
    vocab: CHARACTER_COUNT,
    note: "To learn from your own writing, upload it to Colab as data.txt. Otherwise it downloads a little Shakespeare.",
  },
  catch: {
    name: "Play a game",
    blurb: "Move a paddle to catch a falling ball. Nobody shows it the right move: it learns from rewards.",
    kind: "image",
    task: "play",
    input: { shape: [3, GAME_SIZE, GAME_SIZE] },
    classNames: ["Left", "Stay", "Right"],
  },
};

export const DATASET_IDS = Object.keys(BASE) as DatasetId[];

export function isDatasetId(v: unknown): v is DatasetId {
  return typeof v === "string" && Object.hasOwn(BASE, v);
}

export function resolveData(cfg: DataConfig): Dataset {
  const base = BASE[cfg.id];
  let input = base.input;
  let classNames = base.classNames;
  if (cfg.id === "csv") {
    input = { shape: [Math.max(1, cfg.columns?.length ?? 4)] };
    classNames = cfg.classNames ?? ["Class A", "Class B"];
  } else if (cfg.id === "text") {
    input = { shape: [cfg.size ?? 64], tokens: true };
    classNames = [];
  } else if (cfg.id === "images" || cfg.id === "boxes") {
    const size = cfg.size ?? (cfg.id === "boxes" ? 128 : 64);
    input = { shape: [cfg.channels ?? 3, size, size] };
    classNames = cfg.classNames ?? ["Class A", "Class B"];
  }
  return { ...base, id: cfg.id, input: input!, classNames: classNames!, vocab: base.vocab ?? 0, task: base.task ?? "classify" };
}

export const netContext = (d: Dataset): NetContext => ({
  input: d.input,
  classes: d.classNames.length,
  task: d.task,
  vocab: d.vocab,
});

/* ------------------------------------------------------------------ */
/* CSV                                                                 */

export type Table = { header: string[]; rows: string[][] };
export function parseCsv(text: string): Table {
  const firstLine = text.slice(0, text.search(/\r?\n|$/));
  const sep = [",", ";", "\t"].sort((a, b) => firstLine.split(b).length - firstLine.split(a).length)[0];
  const rows: string[][] = [];
  let row: string[] = [];
  let cell = "";
  let quoted = false;
  const src = text.replace(/^\uFEFF/, "");
  for (let i = 0; i <= src.length; i++) {
    const ch = src[i];
    if (quoted && ch !== undefined) {
      if (ch === '"' && src[i + 1] === '"') {
        cell += '"';
        i++;
      } else if (ch === '"') quoted = false;
      else cell += ch;
    } else if (ch === '"') quoted = true;
    else if (ch === sep || ch === "\n" || ch === undefined) {
      row.push(cell.trim());
      cell = "";
      if (ch !== sep) {
        if (row.some((c) => c !== "")) rows.push(row);
        row = [];
      }
    } else cell += ch;
  }
  const [header, ...body] = rows;
  if (!header || header.length < 2 || body.length < 10) {
    throw new Error("That file needs a header row, at least two columns and at least 10 rows.");
  }
  if (new Set(header).size !== header.length) throw new Error("Two columns have the same name. Rename one and try again.");
  return { header, rows: body.filter((r) => r.length === header.length) };
}

const isNumber = (s: string) => s !== "" && Number.isFinite(Number(s));

/** Work out features and classes for a chosen label column. */
export function describeTable(t: Table, labelColumn = lastOf(t.header)): DataConfig {
  const y = t.header.indexOf(labelColumn);
  if (y < 0) throw new Error("That column is not in the file.");
  const columns = t.header.filter((_, i) => {
    if (i === y) return false;
    const filled = t.rows.filter((r) => r[i] !== "");
    return filled.length > t.rows.length / 2 && filled.every((r) => isNumber(r[i]));
  });
  const classNames = [...new Set(t.rows.map((r) => r[y]).filter((v) => v !== ""))].sort();
  if (columns.length === 0) throw new Error("No numeric columns to learn from. Convert text columns to numbers first.");
  if (columns.length > 512) throw new Error("That file has more than 512 numeric columns, which is too many here.");
  if (classNames.length < 2 || classNames.length > 50) {
    throw new Error(`“${labelColumn}” has ${classNames.length} different values. Pick a column with 2 to 50 categories to predict.`);
  }
  return { id: "csv", columns, labelColumn, classNames };
}

const lastOf = (a: string[]) => a[a.length - 1];
