import { kerasLayer, last, n, need, num, torchModule, type EmitContext, type LayerDef } from "./kit";
import { HEADS, SKIP, emit, shareError, turning } from "./llm";

/** Blocks from the DeepSeek and GLM model families. Their Python is in frontierCode.ts. */

const SEQUENCE = "a sequence (steps×features)";
const width = (c: EmitContext) => last(c.ins[0].shape);
const llm = (call: (c: EmitContext) => string, ...helpers: string[]): Pick<LayerDef, "torch" | "keras"> => ({
  torch: (c) => emit(c, call(c), helpers).torch,
  keras: (c) => emit(c, call(c), helpers).keras,
});
const small = (d: number) => Math.max(1, Math.floor(d / 4));

export const FRONTIER_DEFS: LayerDef[] = [
  {
    type: "RotaryLatentAttention",
    stem: "latent_attention",
    label: "Rotary Latent Attention",
    category: "llm",
    what: "Stores each step as a few numbers for its content and a few more for its place. It can also read only the steps that a quick scout picks.",
    why: "The history stays small, and with a scout the work stays small too, however long the text is. This is the attention of DeepSeek-V2, V3 and V3.2, Kimi K2 and GLM-5.",
    analogy: "A library that keeps summaries, and a librarian who hands you only the ones worth reading.",
    fields: [
      HEADS,
      num("latent", "Stored per step", "How many numbers are kept for the content of each step.", 1, 1024),
      num("size", "Size per head", "How many numbers each head compares by content.", 1, 512),
      num("turn", "Place numbers", "How many more numbers each head compares by position. They are stored once for all heads.", 2, 128, 2),
      num("query", "Question size", "Questions are squeezed to this many numbers first, which saves weights.", 1, 2048),
      num("pick", "Steps read", "A quick scout picks the most useful earlier steps, and only those are read. 0 reads all of them. DeepSeek-V3.2 reads 2,048.", 0, 4096),
      num("scouts", "Scout heads", "How many simple comparisons the scout makes. Only used when it picks steps.", 1, 64),
      SKIP,
    ],
    defaults: { heads: 4, latent: 32, size: 32, turn: 16, query: 64, pick: 0, scouts: 4, skip: true },
    infer: ([t], p) => {
      const bad = need("Rotary Latent Attention", t, [2], SEQUENCE);
      if (bad) return bad;
      const turn = n(p, "turn");
      if (turn % 2) return { error: `Positions turn numbers in pairs, so there must be an even number of them, but it is ${turn}.`, fix: { kind: "set", key: "turn", value: turn + 1, label: `Use ${turn + 1}` } };
      if (n(p, "pick") && turn > n(p, "size")) return { error: `The scout needs a size per head of at least ${turn}, but it is ${p.size}.`, fix: { kind: "set", key: "size", value: turn, label: `Use ${turn}` } };
      return { out: { shape: t.shape } };
    },
    params: ([t], p) => {
      const d = last(t.shape);
      const [h, r, s, a, q, c] = ["heads", "latent", "size", "turn", "query", "scouts"].map((k) => n(p, k));
      const scout = n(p, "pick") ? q * c * s + d * s + 2 * s + d * c : 0;
      return d + d * q + q + q * h * (s + a) + d * (r + a) + r + 2 * r * h * s + h * s * d + scout;
    },
    summary: (p) => `${p.heads} heads, ${n(p, "pick") ? `reads ${p.pick}` : `${p.latent} stored`}`,
    state: (_d, p) => ({ perStep: n(p, "latent") + n(p, "turn") + (n(p, "pick") ? n(p, "size") : 0) }),
    ...llm((c) => `RotaryLatentAttention(${width(c)}, ${c.p.heads}, latent=${c.p.latent}, size=${c.p.size}, turn=${c.p.turn}, query=${c.p.query}${n(c.p, "pick") ? `, pick=${c.p.pick}, scouts=${c.p.scouts}` : ""})`, "spin", "rotary_latent"),
  },
  {
    type: "NativeSparseAttention",
    stem: "sparse_attention",
    label: "Native Sparse Attention",
    category: "llm",
    what: "Looks back in three ways at once: at summaries of everything, at the few blocks that matter most, and at the latest steps.",
    why: "Most earlier steps do not matter for the next one. Skimming first and reading only a few blocks makes long texts much cheaper.",
    analogy: "Skim the headings, read two chapters, and keep the last page open.",
    fields: [
      HEADS,
      num("groups", "Shared histories", "How many separate histories are kept. Same as Heads means no sharing.", 1, 16),
      num("block", "Steps per block", "How many steps one summary covers. Summaries overlap by half. The paper uses 32.", 2, 128, 2),
      num("keep", "Blocks read", "How many blocks are read in full, with the first and the latest two always among them.", 1, 64),
      num("recent", "Seen in full", "How many of the latest steps are always visible. The paper uses 512.", 1, 4096),
      SKIP,
    ],
    defaults: { heads: 4, groups: 2, block: 8, keep: 4, recent: 16, skip: true },
    infer: ([t], p) => {
      const h = n(p, "heads");
      const bad = turning("Native Sparse Attention", t, h, h, SEQUENCE);
      if ("error" in bad) return bad;
      const shared = shareError("Native Sparse Attention", h, n(p, "groups"), "groups", "shared histories");
      if (shared) return shared;
      if (n(p, "block") % 2) return { error: `Blocks overlap by half, so their length must be even, but it is ${p.block}.`, fix: { kind: "set", key: "block", value: n(p, "block") + 1, label: `Use ${n(p, "block") + 1}` } };
      if (n(p, "block") > t.shape[0]) return { error: `A block of ${p.block} steps does not fit into a sequence of ${t.shape[0]}.`, fix: t.shape[0] > 1 ? { kind: "set", key: "block", value: Math.floor(t.shape[0] / 2) * 2, label: `Use ${Math.floor(t.shape[0] / 2) * 2}` } : undefined };
      return bad;
    },
    params: ([t], p) => {
      const d = last(t.shape);
      const [s, b, m] = [d / n(p, "heads"), n(p, "block"), small(d)];
      return d + 2 * d * d + 2 * d * n(p, "groups") * s + 2 * (b * s + b * s * s + s + s * s + s) + (d * m + m) + (3 * m + 3);
    },
    summary: (p) => `${p.heads} heads, ${p.keep} blocks of ${p.block}`,
    state: (d, p) => ({ perStep: (2 * d * n(p, "groups")) / n(p, "heads") }),
    ...llm((c) => `NativeSparseAttention(${width(c)}, ${c.p.heads}, groups=${c.p.groups}, block=${c.p.block}, keep=${c.p.keep}, recent=${c.p.recent})`, "spin", "native_sparse"),
  },
  {
    type: "DeepNormStack",
    stem: "deepnorm",
    label: "DeepNorm Transformer",
    category: "llm",
    what: "A stack of transformer layers that turn up the skip connection before each norm, and start with quieter weights.",
    why: "Very large models tend to blow up in the middle of training. This keeps every change small, however deep the stack is. GLM-130B trained this way.",
    analogy: "Many editors, each allowed only a light touch.",
    fields: [num("layers", "Layers", "How many of these blocks run in a row. More layers make every single change smaller.", 1, 70), HEADS, num("inner", "Inner size", "How wide the dense part gets in the middle.", 1, 8192)],
    defaults: { layers: 2, heads: 4, inner: 256 },
    infer: ([t], p) => turning("DeepNorm Transformer", t, n(p, "heads"), n(p, "heads"), SEQUENCE),
    params: ([t], p) => {
      const [d, f] = [last(t.shape), n(p, "inner")];
      return n(p, "layers") * (4 * (d * d + d) + 2 * (d * f + f) + (f * d + d) + 4 * d);
    },
    summary: (p) => `${p.layers} layers, ${p.heads} heads`,
    state: (d, p) => ({ perStep: 2 * d * n(p, "layers") }),
    torch: (c) => ({ ...torchModule(c, `DeepNormTransformer(${deep(c)})`), helpers: ["rotate", "deepnorm"] }),
    keras: (c) => ({ ...kerasLayer(c, `deepnorm_transformer(${deep(c)})`), helpers: ["rotate", "deepnorm"] }),
  },
];

const deep = (c: EmitContext) => `${width(c)}, layers=${c.p.layers}, heads=${c.p.heads}, inner=${c.p.inner}`;
