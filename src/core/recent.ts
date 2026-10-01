import { convNorm, kerasLayer, last, n, need, num, tokensError, torchModule, type EmitContext, type LayerDef } from "./kit";
import { HEADS, SKIP, emit, shareError, turning } from "./llm";
import type { Params } from "./types";

/** Blocks from papers of the last two years. Their Python is in recentCode.ts. */

const SEQUENCE = "a sequence (steps×features)";
const flag = (v: unknown) => (v ? "True" : "False");
const width = (c: EmitContext) => last(c.ins[0].shape);
const llm = (call: (c: EmitContext) => string, ...helpers: string[]): Pick<LayerDef, "torch" | "keras"> => ({
  torch: (c) => emit(c, call(c), helpers).torch,
  keras: (c) => emit(c, call(c), helpers).keras,
});
/** Rotary attention with its norm, then a gated dense part with its norm. */
const pair = (d: number, inner: number) => 4 * d * d + 3 * d * inner + 2 * d;
const INNER = num("inner", "Inner size", "How wide the dense part gets in the middle.", 1, 8192);
const LAYERS = num("layers", "Layers", "How many of these blocks run in a row.", 1, 24);

/** Rows and columns of a picture that was cut into tiles. Only square ones can be told from the number of steps. */
const side = (steps: number) => Math.round(Math.sqrt(steps));

const areaHeads = (half: number) => {
  let heads = Math.max(1, Math.floor(half / 32));
  while (half % heads) heads--;
  return heads;
};
const halfOf = (p: Params) => Math.max(1, Math.floor(n(p, "filters") / 2));

export const RECENT_DEFS: LayerDef[] = [
  {
    type: "Canon",
    stem: "canon",
    label: "Canon Layer",
    category: "llm",
    what: "Adds a blend of the last few steps to every step, with its own mix for every channel.",
    why: "Attention is wasteful at passing a note to the next step. This does it for almost no weights and leaves attention free for the hard part.",
    analogy: "Whispering to your neighbor instead of calling a meeting.",
    fields: [num("kernel", "Steps read", "How many of the latest steps are blended. The paper uses 4.", 2, 16)],
    defaults: { kernel: 4 },
    infer: ([t]) => need("Canon Layer", t, [2], SEQUENCE) ?? { out: { shape: t.shape } },
    params: ([t], p) => last(t.shape) * n(p, "kernel"),
    summary: (p) => `last ${p.kernel} steps`,
    state: (d, p) => ({ fixed: d * (n(p, "kernel") - 1) }),
    torch: (c) => ({ ...torchModule(c, `Canon(${width(c)}, ${c.p.kernel})`), helpers: ["canon"] }),
    keras: (c) => ({ ...kerasLayer(c, `canon(${width(c)}, ${c.p.kernel})`), helpers: ["canon"] }),
  },
  {
    type: "Mamba3",
    stem: "mamba",
    label: "Mamba-3",
    category: "llm",
    what: "Mamba-2 with a state that can also turn, and that takes in two neighboring steps at once.",
    why: "A state that only fades cannot count or keep time. One that turns, like the hand of a clock, can.",
    analogy: "Swapping a leaking bucket for a clock.",
    fields: [HEADS, num("state", "State size", "How many numbers each channel remembers. The paper uses 128.", 4, 256), num("expand", "Widen by", "How many times wider it gets inside.", 1, 4), SKIP],
    defaults: { heads: 4, state: 16, expand: 2, skip: true },
    infer: ([t], p) => {
      const bad = need("Mamba-3", t, [2], SEQUENCE);
      if (bad) return bad;
      if (n(p, "state") % 4) {
        const near = Math.max(4, Math.floor(n(p, "state") / 4) * 4);
        return { error: `Half of the state turns in pairs, so its size has to be a multiple of 4, but it is ${p.state}.`, fix: { kind: "set", key: "state", value: near, label: `Use ${near}` } };
      }
      return shareError("Mamba-3", last(t.shape) * n(p, "expand"), n(p, "heads"), "heads", "heads") ?? { out: { shape: t.shape } };
    },
    params: ([t], p) => {
      const d = last(t.shape);
      const [i, s, h] = [d * n(p, "expand"), n(p, "state"), n(p, "heads")];
      return d + d * (2 * i + 2 * s + 3 * h + s / 4) + 2 * h + 2 * s * h + 2 * s + i * d;
    },
    summary: (p) => `${p.heads} heads, ${p.state} per channel`,
    state: (d, p) => ({ fixed: d * n(p, "expand") * (n(p, "state") + 1) + (5 * n(p, "state")) / 4 }),
    ...llm((c) => `Mamba3(${width(c)}, ${c.p.heads}, state=${c.p.state}, expand=${c.p.expand})`, "spin", "mamba3"),
  },
  {
    type: "Engram",
    stem: "engram",
    label: "Engram Memory",
    category: "llm",
    multi: true,
    what: "Looks up the last two and three letters in big tables and adds what it finds, if it fits.",
    why: "Fixed phrases do not need thinking. A lookup costs next to nothing, so the other layers can work on what is new.",
    analogy: "Checking a phrase book before translating word by word.",
    fields: [
      num("grams", "Longest phrase", "Looks up every length from 2 steps up to this one.", 2, 5),
      num("tables", "Tables per length", "Two phrases that share a row in one table rarely share it in the others.", 1, 16),
      num("rows", "Rows per table", "How many phrases fit. More rows mean fewer mix-ups.", 16, 100000),
      num("size", "Numbers per row", "How much is stored for each phrase.", 1, 256),
    ],
    defaults: { grams: 3, tables: 2, rows: 2000, size: 16 },
    infer: (ins) => {
      const ids = ins.filter((t) => t.tokens);
      const [t] = ins.filter((s) => !s.tokens);
      if (!t) return tokensError("Engram Memory");
      const bad = need("Engram Memory", t, [2], SEQUENCE);
      if (bad) return bad;
      if (!ids.length) return { error: "Engram Memory also needs the letters themselves, to know what to look up.", fix: { kind: "input", label: "Connect the input" } };
      if (ins.length !== 2) return { error: "Engram Memory takes exactly two inputs: one sequence and the letters it was made from." };
      if (ids[0].shape[0] !== t.shape[0]) return { error: `The letters and the sequence must be equally long, but they have ${ids[0].shape[0]} and ${t.shape[0]} steps.` };
      return { out: { shape: t.shape } };
    },
    params: (ins, p) => {
      const d = last(ins.find((t) => !t.tokens)!.shape);
      const found = (n(p, "grams") - 1) * n(p, "tables") * n(p, "size");
      return n(p, "rows") * found + 2 * (found * d + d) + 3 * d + 4 * d;
    },
    summary: (p) => `up to ${p.grams} steps, ${p.rows} rows`,
    state: (d, p) => ({ fixed: 3 * n(p, "grams") * d + n(p, "grams") - 1 }),
    torch: (c) => ({ init: [`self.${c.name} = Engram(${engram(c)})`], forward: [`${c.out} = self.${c.name}(${letters(c)})`], helpers: ["engram"] }),
    keras: (c) => ({ lines: [`${c.out} = engram(${engram(c)})(${letters(c)})`], helpers: ["engram"] }),
  },
  {
    type: "CompressedAttention",
    stem: "attention",
    label: "Compressed Attention",
    category: "llm",
    what: "Sees the latest steps as they are, and everything older as one summary for every few steps.",
    why: "Makes the stored history several times shorter, so very long texts fit. DeepSeek-V4 reads up to a million word pieces this way.",
    analogy: "Today's notes in full, last month's as one line a day.",
    fields: [
      HEADS,
      num("size", "Size per head", "How many numbers each head compares. One stored history serves all heads.", 2, 512),
      num("block", "Steps per summary", "DeepSeek-V4 switches between 4 and 128.", 2, 256),
      num("recent", "Seen in full", "How many of the latest steps are not summarized.", 1, 4096),
      num("query", "Question size", "Questions are squeezed to this many numbers first, which saves weights.", 1, 1024),
      { kind: "toggle", key: "overlap", label: "Overlap", help: "Every summary also covers the block before it. DeepSeek-V4 does this for its short blocks." },
      SKIP,
    ],
    defaults: { heads: 4, size: 32, block: 4, recent: 8, query: 32, overlap: true, skip: true },
    infer: ([t], p) => {
      const bad = need("Compressed Attention", t, [2], SEQUENCE);
      if (bad) return bad;
      if (n(p, "size") % 2) return { error: `Positions turn numbers in pairs, so the size per head must be even, but it is ${p.size}.`, fix: { kind: "set", key: "size", value: n(p, "size") + 1, label: `Use ${n(p, "size") + 1}` } };
      return { out: { shape: t.shape } };
    },
    params: ([t], p) => {
      const d = last(t.shape);
      const [h, s, r] = [n(p, "heads"), n(p, "size"), n(p, "query")];
      const kept = p.overlap ? 2 * s : s;
      return d + d * r + r + r * h * s + (d * s + s) + (2 * d * kept + n(p, "block") * kept + s) + h + h * s * d;
    },
    summary: (p) => `${p.heads} heads, 1 for every ${p.block}`,
    state: (_d, p) => ({ perStep: n(p, "size") / n(p, "block") }),
    ...llm((c) => `CompressedAttention(${width(c)}, ${c.p.heads}, size=${c.p.size}, block=${c.p.block}, recent=${c.p.recent}, query=${c.p.query}, overlap=${flag(c.p.overlap)})`, "spin", "compressed"),
  },
  {
    type: "HyperStreams",
    stem: "streams",
    label: "Hyper-Connections",
    category: "llm",
    what: "A stack of transformer layers with several skip connections side by side. Each layer chooses what to read from them and where to write.",
    why: "One skip connection has to carry everything at once. Several give each kind of information room, and careful mixing keeps deep stacks stable.",
    analogy: "Widening a one-lane road, with signs that keep the traffic even.",
    fields: [
      LAYERS,
      num("streams", "Streams", "How many skip connections run side by side. DeepSeek-V4 uses 4.", 2, 8),
      HEADS,
      INNER,
      { kind: "toggle", key: "mix", label: "Mix the streams", help: "Shuffles the streams between layers in a way that never makes them larger. Off keeps each one to itself, which is cheaper." },
    ],
    defaults: { layers: 2, streams: 4, heads: 4, inner: 256, mix: true },
    infer: ([t], p) => turning("Hyper-Connections", t, n(p, "heads"), n(p, "heads"), SEQUENCE),
    params: ([t], p) => {
      const d = last(t.shape);
      const s = n(p, "streams");
      const dials = p.mix ? s * s + 2 * s : 2 * s;
      const control = dials * s * d + dials + (p.mix ? 3 : 2);
      return n(p, "layers") * (pair(d, n(p, "inner")) + 2 * control) + s * s * d + s + 1;
    },
    summary: (p) => `${p.layers} layers, ${p.streams} streams`,
    state: (d, p) => ({ perStep: 2 * d * n(p, "layers") }),
    torch: (c) => ({ ...torchModule(c, `HyperStreams(${streams(c)})`), helpers: ["rotate", "rotary", "bend", "feed_forward", "streams"] }),
    keras: (c) => ({ ...kerasLayer(c, `hyper_streams(${streams(c)})`), helpers: ["rotate", "rotary", "bend", "feed_forward", "streams"] }),
  },
  {
    type: "LoopedTransformer",
    stem: "looped",
    label: "Looped Transformer",
    category: "llm",
    what: "Runs the same few transformer layers over the text again and again.",
    why: "Every extra round is another chance to think, and costs no extra weights. This is the body of Ouro.",
    analogy: "Reading a hard paragraph four times instead of asking four people.",
    fields: [num("loops", "Rounds", "How many times the same layers run. Ouro uses 4.", 1, 16), LAYERS, HEADS, INNER],
    defaults: { loops: 4, layers: 2, heads: 4, inner: 256 },
    infer: ([t], p) => turning("Looped Transformer", t, n(p, "heads"), n(p, "heads"), SEQUENCE),
    params: ([t], p) => n(p, "layers") * (pair(last(t.shape), n(p, "inner")) + 2 * last(t.shape)) + last(t.shape),
    summary: (p) => `${p.layers} layers, ${p.loops} times`,
    // Every round looks back at its own history.
    state: (d, p) => ({ perStep: 2 * d * n(p, "layers") * n(p, "loops") }),
    torch: (c) => ({ ...torchModule(c, `LoopedTransformer(${looped(c)})`), helpers: ["rotate", "rotary", "bend", "feed_forward", "looped"] }),
    keras: (c) => ({ ...kerasLayer(c, `looped_transformer(${looped(c)})`), helpers: ["rotate", "rotary", "bend", "feed_forward", "looped"] }),
  },
  {
    type: "RecursiveReasoner",
    stem: "reasoner",
    label: "Recursive Reasoner",
    category: "sequence",
    what: "One tiny network that keeps two sheets: an answer and scratch notes. It reworks the notes, updates the answer, and starts over.",
    why: "With about 7 million weights it beats far larger models at puzzles such as Sudoku, because it can keep correcting itself.",
    analogy: "Solving a crossword in pencil, one pass after another.",
    peeks: () => true,
    fields: [
      HEADS,
      INNER,
      num("think", "Notes per round", "How often the notes are reworked before the answer changes.", 1, 12),
      num("rounds", "Rounds", "How often the whole thing repeats. Only the last round is trained, which saves memory.", 1, 8),
    ],
    defaults: { heads: 4, inner: 192, think: 4, rounds: 2 },
    infer: ([t], p) => turning("Recursive Reasoner", t, n(p, "heads"), n(p, "heads"), SEQUENCE),
    params: ([t], p) => 2 * (4 * last(t.shape) ** 2 + 3 * last(t.shape) * n(p, "inner")),
    summary: (p) => `${p.rounds} rounds of ${p.think} notes`,
    torch: (c) => ({ ...torchModule(c, `RecursiveReasoner(${reasoner(c)})`), helpers: ["rotate", "reasoner"] }),
    keras: (c) => ({ ...kerasLayer(c, `recursive_reasoner(${reasoner(c)})`), helpers: ["rotate", "reasoner"] }),
  },
  {
    type: "PictureTransformer",
    stem: "vit",
    label: "Modern Vision Transformer",
    category: "sequence",
    what: "Transformer layers for picture tiles, with the improvements language models picked up since 2020.",
    why: "Tiles know their row and column, a few spare tiles hold notes about the whole picture, and new layers start out nearly silent. This is ViT-5.",
    analogy: "An old house with new wiring.",
    peeks: () => true,
    fields: [
      LAYERS,
      HEADS,
      INNER,
      num("registers", "Spare tiles", "Extra steps that belong to no part of the picture. The network uses them for notes.", 0, 16),
      {
        kind: "select",
        key: "style",
        label: "Dense part",
        help: "ViT-5 found that the plain one works better together with a quiet start. JiT uses the gated one.",
        options: [
          { value: "gelu", label: "Plain (GELU)" },
          { value: "swiglu", label: "Gated (SwiGLU)" },
        ],
      },
      { kind: "toggle", key: "quiet", label: "Quiet start", help: "Every channel gets a volume dial that starts near zero, so deep stacks train steadily (LayerScale)." },
    ],
    defaults: { layers: 2, heads: 4, inner: 384, registers: 4, style: "gelu", quiet: true },
    infer: ([t], p) => {
      const bad = need("Modern Vision Transformer", t, [2], "a sequence of picture tiles", { kind: "insert", type: "PatchEmbed", label: "Add Patches before it" });
      if (bad) return bad;
      const [steps, d] = t.shape;
      if (side(steps) ** 2 !== steps) return { error: `It has to know the row and column of every tile, so it needs a square picture, but ${steps} tiles do not make a square.` };
      const fits = (h: number) => d % (4 * h) === 0;
      if (fits(n(p, "heads"))) return { out: { shape: t.shape } };
      const best = [...Array(n(p, "heads")).keys()].reverse().find((h) => h > 0 && fits(h));
      return { error: `Rows and columns each turn pairs of numbers, so the size per head must be a multiple of 4, but ${d} features and ${p.heads} heads give ${Number((d / n(p, "heads")).toFixed(2))}.`, fix: best ? { kind: "set", key: "heads", value: best, label: `Use ${best} heads` } : undefined };
    },
    params: ([t], p) => {
      const d = last(t.shape);
      const f = n(p, "inner");
      const dense = p.style === "gelu" ? 2 * d * f + f + d : 3 * d * f;
      return n(p, "layers") * (4 * d * d + d + (2 * d) / n(p, "heads") + 2 * d + (p.quiet ? 2 * d : 0) + dense) + n(p, "registers") * d;
    },
    summary: (p) => `${p.layers} layers, ${p.heads} heads`,
    torch: (c) => ({ ...torchModule(c, `PictureTransformer(${picture(c)})`), helpers: ["spin", "bend", "picture"] }),
    keras: (c) => ({ ...kerasLayer(c, `picture_transformer(${picture(c)})`), helpers: ["spin", "bend", "picture"] }),
  },
  {
    type: "Unpatchify",
    stem: "picture",
    label: "Patches to Picture",
    category: "sequence",
    what: "Turns every step back into a square of pixels and lays the squares out as a picture.",
    why: "Undoes Patches, so a transformer can draw. Use the same patch size as at the start.",
    analogy: "Putting the tiles of a mosaic back on the wall.",
    fields: [num("size", "Patch size", "Width of each square in pixels.", 1, 64)],
    defaults: { size: 4 },
    infer: ([t], p, ctx) => {
      const bad = need("Patches to Picture", t, [2], "a sequence of picture tiles");
      if (bad) return bad;
      if (ctx.input.shape.length !== 3) return { error: "Patches to Picture only works when the data are pictures.", fix: { kind: "remove", label: "Remove this layer" } };
      const [c, h, w] = ctx.input.shape;
      const fits = (s: number) => h % s === 0 && w % s === 0 && (h / s) * (w / s) === t.shape[0];
      if (fits(n(p, "size"))) return { out: { shape: [c, h, w] } };
      const best = Array.from({ length: 64 }, (_, i) => i + 1).find(fits);
      return { error: `${t.shape[0]} tiles of ${p.size}×${p.size} do not add up to a ${h}×${w} picture.`, fix: best ? { kind: "set", key: "size", value: best, label: `Use ${best}×${best}` } : undefined };
    },
    params: ([t], p, ctx) => (last(t.shape) + 1) * n(p, "size") ** 2 * ctx.input.shape[0],
    summary: (p) => `${p.size}×${p.size} pixels each`,
    torch: (c) => ({ ...torchModule(c, `Unpatchify(${width(c)}, ${c.p.size}, (${c.outShape.join(", ")}))`), helpers: ["unpatchify"] }),
    keras: (c) => ({ ...kerasLayer(c, `unpatchify(${width(c)}, ${c.p.size}, (${c.outShape.join(", ")}))`), helpers: ["unpatchify"] }),
  },
  {
    type: "MambaVisionMixer",
    stem: "mamba_mixer",
    label: "MambaVision Mixer",
    category: "sequence",
    what: "Half of the channels go through a running state, the other half only look at their neighbors. Then both are joined.",
    why: "A running state reads in one direction, but pictures have none. The second half makes up for what the first one misses.",
    analogy: "One person reads the map aloud while another watches the road.",
    peeks: () => true,
    peekFix: { kind: "swap", type: "Mamba", label: "Use Mamba instead" },
    fields: [num("state", "State size", "How many numbers each channel remembers. MambaVision uses 8.", 1, 64), SKIP],
    defaults: { state: 8, skip: true },
    infer: ([t]) => {
      const bad = need("MambaVision Mixer", t, [2], SEQUENCE, { kind: "insert", type: "PatchEmbed", label: "Add Patches before it" });
      if (bad) return bad;
      return last(t.shape) % 2 ? { error: `It splits the features in half, so it needs an even number of them, but it is receiving ${last(t.shape)}.` } : { out: { shape: t.shape } };
    },
    params: ([t], p) => {
      const d = last(t.shape);
      const [h, s, r] = [d / 2, n(p, "state"), Math.ceil(d / 16)];
      return 2 * d + 2 * d * d + 6 * h + h * (r + 2 * s) + r * h + h + h * s + h;
    },
    summary: (p) => `${p.state} per channel`,
    ...llm((c) => `MambaVisionMixer(${width(c)}, state=${c.p.state})`, "running", "mamba_vision"),
  },
  {
    type: "AreaAttention",
    stem: "area_attention",
    label: "Area Attention",
    category: "conv",
    what: "Cuts the picture into a few wide strips and lets every spot look at all others in its strip.",
    why: "Comparing every spot with every other is slow on large pictures. Four strips need a quarter of the work and still see far. This is the block of YOLOv12.",
    analogy: "Four guards who each watch their own floor.",
    fields: [num("filters", "Filters", "How many channels come out.", 2, 2048), num("depth", "Rounds", "Every round is two attention blocks. All rounds are kept and joined at the end.", 1, 6), num("areas", "Strips", "How many parts the picture is cut into. 1 looks everywhere.", 1, 16)],
    defaults: { filters: 64, depth: 1, areas: 4 },
    infer: ([t], p) => {
      const bad = need("Area Attention", t, [3], "feature maps (channels×height×width)");
      if (bad) return bad;
      const [, h, w] = t.shape;
      if (h % n(p, "areas")) {
        const best = [...Array(n(p, "areas")).keys()].reverse().find((a) => a > 0 && h % a === 0)!;
        return { error: `A picture ${h} pixels high cannot be cut into ${p.areas} equal strips.`, fix: { kind: "set", key: "areas", value: best, label: `Use ${best}` } };
      }
      return { out: { shape: [n(p, "filters"), h, w] } };
    },
    params: ([t], p) => {
      const half = halfOf(p);
      const look = convNorm(half, 3 * half, 1) + 51 * half + convNorm(half, half, 1);
      const block = look + convNorm(half, 2 * half, 1) + convNorm(2 * half, half, 1);
      return convNorm(t.shape[0], half, 1) + convNorm((1 + n(p, "depth")) * half, n(p, "filters"), 1) + 2 * n(p, "depth") * block;
    },
    summary: (p) => `${p.areas} strip${p.areas === 1 ? "" : "s"}`,
    torch: (c) => ({ ...torchModule(c, `AreaAttention(${c.ins[0].shape[0]}, ${area(c)})`), helpers: ["squeeze", "conv_block", "area_attention"] }),
    keras: (c) => ({ ...kerasLayer(c, `area_attention(${area(c)})`), helpers: ["squeeze", "conv_block", "area_attention"] }),
  },
];

const engram = (c: EmitContext) => `${last(c.ins.find((t) => !t.tokens)!.shape)}, grams=${c.p.grams}, tables=${c.p.tables}, rows=${c.p.rows}, size=${c.p.size}`;
/** The sequence first, whichever was connected first. */
const letters = (c: EmitContext) => (c.ins[0].tokens ? [c.xs[1], c.xs[0]] : c.xs).join(", ");
const streams = (c: EmitContext) => `${width(c)}, layers=${c.p.layers}, streams=${c.p.streams}, heads=${c.p.heads}, inner=${c.p.inner}, mix=${flag(c.p.mix)}`;
const looped = (c: EmitContext) => `${width(c)}, loops=${c.p.loops}, layers=${c.p.layers}, heads=${c.p.heads}, inner=${c.p.inner}`;
const reasoner = (c: EmitContext) => `${width(c)}, ${c.p.heads}, inner=${c.p.inner}, think=${c.p.think}, rounds=${c.p.rounds}`;
const picture = (c: EmitContext) => `${width(c)}, side=${side(c.ins[0].shape[0])}, layers=${c.p.layers}, heads=${c.p.heads}, inner=${c.p.inner}, registers=${c.p.registers}, style="${c.p.style}", quiet=${flag(c.p.quiet)}`;
const area = (c: EmitContext) => `${c.p.filters}, heads=${areaHeads(halfOf(c.p))}, depth=${c.p.depth}, areas=${c.p.areas}`;
