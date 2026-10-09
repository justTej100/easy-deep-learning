import { fmt, headsError, kerasLayer, last, n, need, num, tokensError, torchModule, type EmitContext, type Fix, type Infer, type LayerDef, type NetContext } from "./kit";
import { HEADS, SKIP, emit, shareError, turning } from "./llm";
import type { Params, Tensor } from "./types";

/** Blocks that read letter by letter and group letters on the way. Their Python is in bytelmsCode.ts. */

const SEQUENCE = "a sequence (steps×features)";
const SIZE = num("size", "Letters per patch", "How many letters go together. The number of steps has to divide by it.", 2, 64);
const PIECES = num("pieces", "Pieces per word", "How many vectors stand for one word. They are looked at separately.", 1, 8);
const width = (c: EmitContext) => last(c.ins[0].shape);

/** Patches of equal length only work out if nothing is left over. */
function evenly(label: string, t: Tensor, p: Params): Infer | null {
  const steps = t.shape[0];
  const size = n(p, "size");
  if (steps % size === 0) return null;
  let best = Math.min(size, steps);
  while (best > 1 && steps % best) best--;
  if (best < 2) for (best = 2; steps % best && best < 64; best++);
  const fix: Fix | undefined = steps % best ? undefined : { kind: "set", key: "size", value: best, label: `Use ${best}` };
  return { error: `${label} cuts ${steps} steps into patches of ${size}, and that does not come out even.`, fix };
}

/** Layers that look for spaces need the letters, next to `count` sequences. */
function withLetters(label: string, ins: Tensor[], count: number, wants: string, ctx: NetContext): Infer | null {
  const rows = ins.filter((t) => !t.tokens);
  if (ctx.task !== "write") return { error: `${label} looks for spaces between letters, so it only works with the Write text data.`, fix: { kind: "remove", label: "Remove this layer" } };
  if (!rows.length) return tokensError(label);
  for (const t of rows) {
    const bad = need(label, t, [2], SEQUENCE);
    if (bad) return bad;
  }
  if (rows.length === ins.length) return { error: `${label} also needs the letters themselves, to know where words end.`, fix: { kind: "input", label: "Connect the input" } };
  if (rows.length !== count || ins.length !== count + 1) return { error: `${label} takes ${wants}.` };
  const odd = ins.find((t) => t.shape[0] !== ins[0].shape[0]);
  return odd ? { error: `${label} needs inputs of the same length, but it is receiving ${ins.map((t) => fmt(t.shape)).join(" and ")}.` } : null;
}

const rowsOf = (ins: Tensor[]) => ins.filter((t) => !t.tokens).map((t) => last(t.shape));
/** The sequences in the order they were connected, then the letters. */
const lettersLast = (c: EmitContext) => [...c.xs.filter((_, i) => !c.ins[i].tokens), ...c.xs.filter((_, i) => c.ins[i].tokens)].join(", ");

export const BYTELMS_DEFS: LayerDef[] = [
  {
    type: "LetterPatches",
    stem: "patch",
    label: "Letter Patches",
    category: "llm",
    what: "Joins every few letters into one long vector, and moves all of them one place later.",
    why: "The layers after it handle a few patches instead of many letters, which is much less work. Moving them later keeps a patch from giving away its own letters.",
    analogy: "Packing single eggs into boxes before loading the truck.",
    fields: [SIZE],
    defaults: { size: 4 },
    infer: ([t], p) => need("Letter Patches", t, [2], SEQUENCE) ?? evenly("Letter Patches", t, p) ?? { out: { shape: [t.shape[0] / n(p, "size"), last(t.shape) * n(p, "size")] } },
    params: ([t], p) => last(t.shape) * n(p, "size"),
    summary: (p) => `${p.size} letters each`,
    torch: (c) => ({ ...torchModule(c, `LetterPatches(${width(c)}, size=${c.p.size})`), helpers: ["letter_patches"] }),
    keras: (c) => ({ ...kerasLayer(c, `letter_patches(${width(c)}, size=${c.p.size})`), helpers: ["letter_patches"] }),
  },
  {
    type: "PatchesToLetters",
    stem: "spread",
    label: "Patches to Letters",
    category: "llm",
    what: "Cuts every patch back into one piece per letter and resizes the pieces.",
    why: "Hands what the big network found out about the past to the small network that writes single letters.",
    analogy: "Unpacking the egg boxes at the kitchen table.",
    fields: [SIZE, num("features", "Features", "How many numbers each letter gets.", 1, 2048)],
    defaults: { size: 4, features: 64 },
    infer: ([t], p) =>
      need("Patches to Letters", t, [2], "a sequence of patches (patches×features)") ??
      shareError("Patches to Letters", last(t.shape), n(p, "size"), "size", "letters") ?? { out: { shape: [t.shape[0] * n(p, "size"), n(p, "features")] } },
    params: ([t], p) => (last(t.shape) / n(p, "size")) * n(p, "features"),
    summary: (p) => `${p.size} letters each`,
    torch: (c) => ({ ...torchModule(c, `PatchesToLetters(${width(c)}, ${c.p.features}, size=${c.p.size})`), helpers: ["patches_to_letters"] }),
    keras: (c) => ({ ...kerasLayer(c, `patches_to_letters(${width(c)}, ${c.p.features}, size=${c.p.size})`), helpers: ["patches_to_letters"] }),
  },
  {
    type: "PatchLocalAttention",
    stem: "local",
    label: "Attention Inside Patches",
    category: "llm",
    what: "Every letter looks back, but only as far as its own patch begins.",
    why: "Looking at 4 letters costs far less than looking at all of them. The patches are independent, so they can be worked on at the same time.",
    analogy: "Finishing one word while a colleague keeps track of the story.",
    fields: [HEADS, SIZE, SKIP],
    defaults: { heads: 4, size: 4, skip: true },
    infer: ([t], p) =>
      need("Attention Inside Patches", t, [2], SEQUENCE) ?? evenly("Attention Inside Patches", t, p) ?? headsError("Attention Inside Patches", last(t.shape), n(p, "heads")) ?? { out: { shape: t.shape } },
    params: ([t]) => 4 * last(t.shape) ** 2 + 6 * last(t.shape),
    summary: (p) => `${p.heads} heads, ${p.size} letters`,
    state: (d, p) => ({ fixed: 2 * d * n(p, "size") }),
    torch: (c) => emit(c, inside(c), ["patch_local"]).torch,
    keras: (c) => emit(c, inside(c), ["patch_local"]).keras,
  },
  {
    type: "LetterGrams",
    stem: "grams",
    label: "Letter Group Embedding",
    category: "llm",
    what: "Looks up a vector for each letter, and one for the last 3 letters, the last 4 and so on. Then it averages them.",
    why: "A single letter says very little. Together with the letters before it, a step knows right away which word it is probably in.",
    analogy: "Recognizing a song from the last few notes instead of one.",
    fields: [
      num("dim", "Vector size", "How many numbers describe each letter.", 1, 1024),
      num("longest", "Longest group", "Looks up every length from 3 letters up to this one. The paper goes up to 8.", 3, 8),
      num("rows", "Rows per table", "How many groups fit. The paper uses 500,000. Groups that share a row get mixed up.", 16, 500000),
    ],
    defaults: { dim: 64, longest: 5, rows: 1000 },
    infer: ([t], p) =>
      t.tokens
        ? { out: { shape: [t.shape[0], n(p, "dim")] } }
        : { error: "Letter Group Embedding only reads letters, so it has to come straight after a text input.", fix: { kind: "remove", label: "Remove this layer" } },
    params: ([t], p, ctx) => ((t.vocab ?? ctx.vocab) + (n(p, "longest") - 2) * n(p, "rows")) * n(p, "dim"),
    summary: (p) => `up to ${p.longest} letters`,
    state: (_d, p) => ({ fixed: n(p, "longest") - 1 }),
    torch: (c) => ({ ...torchModule(c, `LetterGrams(${grams(c)})`), helpers: ["letter_grams"] }),
    keras: (c) => ({ ...kerasLayer(c, `letter_grams(${grams(c)})`), helpers: ["letter_grams"] }),
  },
  {
    type: "WordPatches",
    stem: "words",
    label: "Letters to Words",
    category: "llm",
    multi: true,
    what: "Cuts the text after every space. Each word then asks its own letters what they say.",
    why: "Patches of different lengths follow the text better than equal ones. Attention sums up a word of any length in vectors of a fixed size.",
    analogy: "Reading word by word, although the page is printed in letters.",
    fields: [HEADS, PIECES],
    defaults: { heads: 4, pieces: 2 },
    infer: (ins, p, ctx) => {
      const bad = withLetters("Letters to Words", ins, 1, "exactly two inputs: one sequence and the letters it was made from", ctx);
      if (bad) return bad;
      const [d] = rowsOf(ins);
      return headsError("Letters to Words", d, n(p, "heads")) ?? { out: { shape: [ins[0].shape[0], d * n(p, "pieces")] } };
    },
    params: (ins, p) => {
      const [d] = rowsOf(ins);
      return (4 + n(p, "pieces")) * d * d + 2 * d;
    },
    summary: (p) => `${p.pieces} piece${p.pieces === 1 ? "" : "s"} per word`,
    torch: (c) => ({ init: [`self.${c.name} = WordPatches(${words(c)})`], forward: [`${c.out} = self.${c.name}(${lettersLast(c)})`], helpers: ["words_done", "word_patches"] }),
    keras: (c) => ({ lines: [`${c.out} = word_patches(${words(c)})(${lettersLast(c)})`], helpers: ["words_done", "word_patches"] }),
  },
  {
    type: "WordsToLetters",
    stem: "unpack",
    label: "Words to Letters",
    category: "llm",
    multi: true,
    what: "Every letter asks the last finished word what the big network found out, and adds the answer.",
    why: "Brings the big picture back to single letters. A letter never sees the word it is still part of, because that would give away the next letters.",
    analogy: "A typist who gets a note from the author after every word.",
    fields: [HEADS, PIECES],
    defaults: { heads: 4, pieces: 2 },
    infer: (ins, p, ctx) => {
      const bad = withLetters("Words to Letters", ins, 2, "three inputs: first the words, then the sequence they were made from, and the letters", ctx);
      if (bad) return bad;
      const d = rowsOf(ins)[1];
      return headsError("Words to Letters", d, n(p, "heads")) ?? { out: { shape: [ins[0].shape[0], d] } };
    },
    params: (ins, p) => {
      const [from, d] = rowsOf(ins);
      return from * d * n(p, "pieces") + 4 * d * d + 2 * d;
    },
    summary: (p) => `${p.pieces} piece${p.pieces === 1 ? "" : "s"} per word`,
    torch: (c) => ({ init: [`self.${c.name} = WordsToLetters(${rowsOf(c.ins)[0]}, ${rowsOf(c.ins)[1]}, ${c.p.heads}, pieces=${c.p.pieces})`], forward: [`${c.out} = self.${c.name}(${lettersLast(c)})`], helpers: ["words_done", "words_to_letters"] }),
    keras: (c) => ({ lines: [`${c.out} = words_to_letters(${rowsOf(c.ins)[0]}, ${rowsOf(c.ins)[1]}, ${c.p.heads}, pieces=${c.p.pieces})(${lettersLast(c)})`], helpers: ["words_done", "words_to_letters"] }),
  },
  {
    type: "DynamicChunks",
    stem: "chunks",
    label: "Dynamic Chunks",
    category: "llm",
    what: "Starts a new chunk wherever a letter differs enough from the one before. A transformer reads the first letter of each chunk, and the result goes back to all letters.",
    why: "The network learns by itself where to cut the text, so nobody has to split it into words or tokens first.",
    analogy: "Learning a language by ear, and finding out where words begin.",
    fields: [num("layers", "Layers", "How many transformer layers work on the chunks.", 1, 12), HEADS, num("inner", "Inner size", "How wide the dense parts of these layers are in the middle.", 1, 8192)],
    defaults: { layers: 2, heads: 4, inner: 256 },
    infer: ([t], p) => turning("Dynamic Chunks", t, n(p, "heads"), n(p, "heads"), SEQUENCE),
    params: ([t], p) => {
      const d = last(t.shape);
      // Two tables to compare neighbors, the shortcut with its bias, the layers and the last norm.
      return 3 * d * d + d + n(p, "layers") * (4 * d * d + 3 * d * n(p, "inner") + 2 * d) + d;
    },
    summary: (p) => `${p.layers} layer${p.layers === 1 ? "" : "s"} on chunks`,
    state: (d, p) => ({ perStep: 2 * d * n(p, "layers") }),
    torch: (c) => ({ ...torchModule(c, `DynamicChunks(${chunks(c)})`), helpers: ["rotate", "rotary", "bend", "feed_forward", "running", "dynamic_chunks"] }),
    keras: (c) => ({ ...kerasLayer(c, `dynamic_chunks(${chunks(c)})`), helpers: ["rotate", "rotary", "bend", "feed_forward", "running", "dynamic_chunks"] }),
  },
];

const inside = (c: EmitContext) => `PatchLocalAttention(${width(c)}, ${c.p.heads}, size=${c.p.size})`;
const grams = (c: EmitContext) => `${c.ins[0].vocab ?? c.ctx.vocab}, ${c.p.dim}, longest=${c.p.longest}, rows=${c.p.rows}`;
const words = (c: EmitContext) => `${rowsOf(c.ins)[0]}, ${c.p.heads}, pieces=${c.p.pieces}`;
const chunks = (c: EmitContext) => `${width(c)}, layers=${c.p.layers}, heads=${c.p.heads}, inner=${c.p.inner}`;
