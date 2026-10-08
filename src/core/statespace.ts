import { headsError, kerasLayer, last, n, need, num, torchModule, type EmitContext, type LayerDef } from "./kit";
import { HEADS, SKIP, emit } from "./llm";

/** Blocks of the statespace family. Their Python is in statespaceCode.ts. */

const SEQUENCE = "a sequence (steps×features)";
const width = (c: EmitContext) => last(c.ins[0].shape);

const both = (torchName: string, kerasName: string, helpers: string[], args: (c: EmitContext) => string): Pick<LayerDef, "torch" | "keras"> => ({
  torch: (c) => ({ ...torchModule(c, `${torchName}(${args(c)})`), helpers }),
  keras: (c) => ({ ...kerasLayer(c, `${kerasName}(${args(c)})`), helpers }),
});

export const STATESPACE_DEFS: LayerDef[] = [
  {
    type: "S5Block",
    stem: "s5",
    label: "S5",
    category: "llm",
    what: "All channels write into one shared state. Its numbers fade and turn, and a gate decides how much of the result passes.",
    why: "S4 gives every channel a small memory of its own. Here one memory serves them all, so channels already mix inside it.",
    analogy: "One shared notebook for the whole team instead of one per person.",
    fields: [num("state", "State size", "How many turning numbers the shared memory holds.", 1, 512)],
    defaults: { state: 64 },
    infer: ([t]) => need("S5", t, [2], SEQUENCE) ?? { out: { shape: t.shape } },
    params: ([t], p) => {
      const [d, s] = [last(t.shape), n(p, "state")];
      return d * d + 4 * d + 3 * s + 4 * s * d;
    },
    summary: (p) => `state of ${p.state}`,
    state: (_d, p) => ({ fixed: 2 * n(p, "state") }),
    ...both("S5Block", "s5_block", ["long_filter", "s5_block"], (c) => `${width(c)}, state=${c.p.state}`),
  },
  {
    type: "MegaBlock",
    stem: "mega",
    label: "Mega Attention",
    category: "llm",
    what: "Smooths the sequence with fading averages first. A single attention head then compares the smoothed steps, and gates mix the result in.",
    why: "Plain attention has no feeling for what is near. The averages supply it, so one head is enough.",
    analogy: "Reading a summary of each paragraph before deciding where to look.",
    fields: [
      num("inner", "Value size", "How many numbers attention passes on for every step. The paper uses 2 times the width for text.", 1, 4096),
      num("size", "Question size", "How many numbers questions and keys have.", 1, 1024),
      num("waves", "Averages per channel", "How many fading averages each channel keeps. The paper uses 16.", 1, 64),
    ],
    defaults: { inner: 256, size: 64, waves: 8 },
    infer: ([t]) => need("Mega Attention", t, [2], SEQUENCE) ?? { out: { shape: t.shape } },
    params: ([t], p) => {
      const [steps, d] = t.shape;
      const [v, z, h] = [n(p, "inner"), n(p, "size"), n(p, "waves")];
      const split = z + v + 2 * d;
      return 2 * d + 4 * d * h + d + (d * v + v) + (d * split + split) + (v * d + d) + 4 * z + steps;
    },
    summary: (p) => `${p.waves} averages, 1 head`,
    state: (_d, p) => ({ perStep: n(p, "inner") + n(p, "size") }),
    ...both("MegaBlock", "mega_block", ["long_filter", "mega_block"], (c) => `${width(c)}, ${c.p.inner}, size=${c.p.size}, waves=${c.p.waves}, steps=${c.ins[0].shape[0]}`),
  },
  {
    type: "FlooredMemory",
    stem: "floored",
    label: "HGRN2 Memory",
    category: "llm",
    what: "A gated memory table. A learned floor says how much of it must be kept at every step.",
    why: "With a low floor a layer follows the last few words. With a high floor it holds on to things for long. Stacking them from low to high covers both.",
    analogy: "Office trays: the top one is emptied daily, the bottom one once a year.",
    fields: [
      HEADS,
      num("floor", "Kept at least (%)", "Where the floor starts. Each channel then learns its own. 0 means no floor, as in the first layer of the paper.", 0, 95),
      SKIP,
    ],
    defaults: { heads: 8, floor: 50, skip: true },
    infer: ([t], p) => need("HGRN2 Memory", t, [2], SEQUENCE) ?? headsError("HGRN2 Memory", last(t.shape), n(p, "heads")) ?? { out: { shape: t.shape } },
    params: ([t], p) => {
      const d = last(t.shape);
      return 4 * d * d + 2 * d + (n(p, "floor") ? d : 0);
    },
    summary: (p) => `${p.heads} head${p.heads === 1 ? "" : "s"}, ${n(p, "floor") ? `keeps ${p.floor}%` : "no floor"}`,
    state: (d, p) => ({ fixed: (d * d) / n(p, "heads") }),
    torch: (c) => emit(c, `FlooredMemory(${width(c)}, ${c.p.heads}, floor=${n(c.p, "floor") / 100})`, ["running", "floored_memory"]).torch,
    keras: (c) => emit(c, `FlooredMemory(${width(c)}, ${c.p.heads}, floor=${n(c.p, "floor") / 100})`, ["running", "floored_memory"]).keras,
  },
  {
    type: "FinchBlock",
    stem: "finch",
    label: "RWKV-6 Block",
    category: "llm",
    what: "Keeps a table of facts per head. The text itself decides how fast each channel fades. A gated dense part follows.",
    why: "RWKV-4 forgets at a fixed pace. Here a word such as a full stop can clear the memory, and another can protect it. This is Finch.",
    analogy: "Deciding page by page what to erase from your notes.",
    fields: [
      HEADS,
      num("inner", "Inner size", "How wide the dense part gets in the middle. The original uses 3.5 times the width.", 1, 8192),
      num("rank", "Hint size", "How many numbers the text uses to adjust the blends. The fading gets twice as many. The original uses 32.", 1, 128),
    ],
    defaults: { heads: 8, inner: 448, rank: 16 },
    infer: ([t], p) => need("RWKV-6 Block", t, [2], SEQUENCE) ?? headsError("RWKV-6 Block", last(t.shape), n(p, "heads")) ?? { out: { shape: t.shape } },
    params: ([t], p) => {
      const d = last(t.shape);
      return 6 * d * d + 2 * d * n(p, "inner") + d * (14 * n(p, "rank") + 16);
    },
    summary: (p) => `${p.heads} head${p.heads === 1 ? "" : "s"}, ${p.inner} inside`,
    state: (d, p) => ({ fixed: (d * d) / n(p, "heads") + 2 * d }),
    ...both("FinchBlock", "finch_block", ["previous", "running", "finch_block"], (c) => `${width(c)}, ${c.p.heads}, ${c.p.inner}, rank=${c.p.rank}`),
  },
];
