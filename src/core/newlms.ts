import { last, n, need, num, tokensError, type EmitContext, type LayerDef } from "./kit";
import { HEADS, SKIP, emit, shareError, turning } from "./llm";

/** Blocks of the newlms family. Their Python is in newlmsCode.ts. */

const STEPS = "a sequence (steps×features)";
const width = (c: EmitContext) => last(c.ins[0].shape);
const flag = (v: unknown) => (v ? "True" : "False");
const both = (call: (c: EmitContext) => string, ...helpers: string[]): Pick<LayerDef, "torch" | "keras"> => ({
  torch: (c) => emit(c, call(c), helpers).torch,
  keras: (c) => emit(c, call(c), helpers).keras,
});
/** The sequence first, then the letters, whichever was connected first. */
const withLetters = (c: EmitContext) => (c.ins[0].tokens ? [c.xs[1], c.xs[0]] : c.xs).join(", ");
const letterTable = (c: EmitContext) => `${last(c.ins.find((t) => !t.tokens)!.shape)}, vocab=${c.ins.find((t) => t.tokens)!.vocab ?? c.ctx.vocab}, size=${c.p.size}`;

export const NEWLMS_DEFS: LayerDef[] = [
  {
    type: "ChunkedAttention",
    stem: "chunked_attention",
    label: "Chunked Attention",
    category: "llm",
    what: "Cuts the text into fixed pieces. Every step looks back only as far as its own piece begins.",
    why: "The work stays small however long the text is. Llama 4 uses this in three layers out of four, and the fourth sees everything.",
    analogy: "Reading a book where each chapter forgets the one before, with a summary at the end.",
    fields: [
      HEADS,
      num("groups", "Shared histories", "How many separate histories are kept. Same as Heads means no sharing.", 1, 16),
      num("chunk", "Steps per piece", "How long each piece is. Llama 4 uses 8,192.", 1, 4096),
      { kind: "toggle", key: "level", label: "Even out after turning", help: "Brings questions and keys to the same size once their positions are marked. Costs no weights. Llama 4 Scout does this, the larger Maverick does not." },
      SKIP,
    ],
    defaults: { heads: 4, groups: 2, chunk: 16, level: true, skip: true },
    infer: ([t], p) => {
      const fits = turning("Chunked Attention", t, n(p, "heads"), n(p, "heads"), STEPS);
      return "error" in fits ? fits : (shareError("Chunked Attention", n(p, "heads"), n(p, "groups"), "groups", "shared histories") ?? fits);
    },
    params: ([t], p) => {
      const d = last(t.shape);
      return d + 2 * d * d + (2 * d * n(p, "groups") * d) / n(p, "heads");
    },
    summary: (p) => `${p.heads} heads, pieces of ${p.chunk}`,
    state: (d, p) => ({ fixed: (2 * d * n(p, "groups") * n(p, "chunk")) / n(p, "heads") }),
    ...both((c) => `ChunkedAttention(${width(c)}, ${c.p.heads}, groups=${c.p.groups}, chunk=${c.p.chunk}, level=${flag(c.p.level)})`, "rotate", "chunked_attention"),
  },
  {
    type: "SharedKeyAttention",
    stem: "shared_key_attention",
    label: "Shared Key Attention",
    category: "llm",
    what: "Many heads ask different questions, but all of them search the same single history.",
    why: "Only one key and one value are stored per step, however many heads there are. Squeezing the questions first saves weights. This is the attention of Step-3.",
    analogy: "Many detectives with their own questions, sharing one case file.",
    fields: [
      num("heads", "Heads", "How many questions each step asks. Step-3 uses 64.", 1, 64),
      num("size", "Size per head", "How many numbers are compared. The one shared key is this long too. Step-3 uses 256.", 2, 512, 2),
      num("query", "Question size", "Questions are squeezed to this many numbers first. Step-3 uses 2,048.", 1, 2048),
      SKIP,
    ],
    defaults: { heads: 8, size: 32, query: 64, skip: true },
    infer: ([t], p) => {
      const bad = need("Shared Key Attention", t, [2], STEPS);
      if (bad) return bad;
      const size = n(p, "size");
      if (size % 2) return { error: `Positions turn numbers in pairs, so the size per head must be even, but it is ${size}.`, fix: { kind: "set", key: "size", value: size + 1, label: `Use ${size + 1}` } };
      return { out: { shape: t.shape } };
    },
    params: ([t], p) => {
      const d = last(t.shape);
      const [h, s, q] = [n(p, "heads"), n(p, "size"), n(p, "query")];
      return d + d * q + q + q * h * s + 2 * d * s + h * s * d;
    },
    summary: (p) => `${p.heads} heads, 1 history`,
    state: (_d, p) => ({ perStep: 2 * n(p, "size") }),
    ...both((c) => `SharedKeyAttention(${width(c)}, ${c.p.heads}, size=${c.p.size}, query=${c.p.query})`, "rotate", "shared_key"),
  },
  {
    type: "SigmoidExperts",
    stem: "sigmoid_experts",
    label: "Sigmoid Experts",
    category: "llm",
    what: "Scores every expert on its own, from 0 to 1, and lets the best few work. One shared expert always helps.",
    why: "With separate scores, one expert does not have to lose for another to win. Llama 4 and Trinity pick their experts this way.",
    analogy: "Grading each applicant by the same standard instead of ranking them against each other.",
    fields: [
      num("experts", "Experts", "How many specialists to choose from.", 2, 64),
      num("active", "Used per step", "How many of them work on each step. Llama 4 uses one, Trinity Large four.", 1, 16),
      num("inner", "Inner size", "How wide each expert gets in the middle.", 1, 2048),
      { kind: "toggle", key: "even", label: "Scores add up to one", help: "Divides the chosen scores by their sum. Trinity does this. Leave it off when only one expert works, or its score would always be one." },
      { kind: "toggle", key: "after", label: "Normalize again after", help: "A second norm on the result, before it is added back. Used in Trinity." },
      SKIP,
    ],
    defaults: { experts: 8, active: 1, inner: 64, even: false, after: false, skip: true },
    infer: ([t], p) => {
      const bad = need("Sigmoid Experts", t, [2], STEPS);
      if (bad) return bad;
      if (n(p, "active") > n(p, "experts")) return { error: `It cannot use ${p.active} experts per step when there are only ${p.experts}.`, fix: { kind: "set", key: "active", value: n(p, "experts"), label: `Use ${p.experts}` } };
      return { out: { shape: t.shape } };
    },
    params: ([t], p) => {
      const d = last(t.shape);
      return d + d * n(p, "experts") + (n(p, "experts") + 1) * 3 * d * n(p, "inner") + (p.after ? d : 0);
    },
    summary: (p) => `${p.active} of ${p.experts} experts`,
    ...both((c) => `SigmoidExperts(${width(c)}, experts=${c.p.experts}, active=${c.p.active}, inner=${c.p.inner}, even=${flag(c.p.even)}, after=${flag(c.p.after)})`, "bend", "sigmoid_experts"),
  },
  {
    type: "PerLayerInput",
    stem: "per_layer_input",
    label: "Per-Layer Embedding",
    category: "llm",
    multi: true,
    what: "Looks up each letter again in a small table of its own, and lets the sequence decide how much of it to use.",
    why: "A lookup needs no fast memory, so the table can stay in ordinary memory. Gemma 3n has one for every layer, which lets it run on phones.",
    analogy: "Checking a pocket dictionary at every step instead of memorizing it all at the start.",
    fields: [num("size", "Numbers per letter", "How much this layer's table stores for each letter. Gemma 3n uses 256.", 1, 512)],
    defaults: { size: 16 },
    infer: (ins) => {
      const ids = ins.filter((t) => t.tokens);
      const [t] = ins.filter((s) => !s.tokens);
      if (!t) return tokensError("Per-Layer Embedding");
      const bad = need("Per-Layer Embedding", t, [2], STEPS);
      if (bad) return bad;
      if (!ids.length) return { error: "Per-Layer Embedding also needs the letters themselves, to know what to look up.", fix: { kind: "input", label: "Connect the input" } };
      if (ins.length !== 2) return { error: "Per-Layer Embedding takes exactly two inputs: one sequence and the letters it was made from." };
      if (ids[0].shape[0] !== t.shape[0]) return { error: `The letters and the sequence must be equally long, but they have ${ids[0].shape[0]} and ${t.shape[0]} steps.` };
      return { out: { shape: t.shape } };
    },
    params: (ins, p, ctx) => {
      const d = last(ins.find((t) => !t.tokens)!.shape);
      const words = ins.find((t) => t.tokens)?.vocab ?? ctx.vocab;
      return words * n(p, "size") + 2 * d * n(p, "size") + d;
    },
    summary: (p) => `${p.size} per letter`,
    state: () => ({ fixed: 0 }),
    torch: (c) => ({ init: [`self.${c.name} = PerLayerInput(${letterTable(c)})`], forward: [`${c.out} = self.${c.name}(${withLetters(c)})`], helpers: ["per_layer_input"] }),
    keras: (c) => ({ lines: [`${c.out} = per_layer_input(${letterTable(c)})(${withLetters(c)})`], helpers: ["per_layer_input"] }),
  },
];
