import { headsError, kerasLayer, last, n, need, num, torchModule, type EmitContext, type LayerDef } from "./kit";
import { HEADS, SKIP, emit, turning } from "./llm";

/** Blocks of the longterm family. Their Python is in longtermCode.ts. */

const SEQUENCE = "a sequence (steps×features)";
const width = (c: EmitContext) => last(c.ins[0].shape);

export const LONGTERM_DEFS: LayerDef[] = [
  {
    type: "TransformerXLBlock",
    stem: "xl",
    label: "Transformer-XL Block",
    category: "llm",
    what: "Attention that sees its own segment and the one before, followed by a dense part.",
    why: "It marks how far away a step is, not where it stands. So the same block works at any point of a long text.",
    analogy: "Reading a page with the previous page still open beside it.",
    fields: [
      HEADS,
      num("inner", "Inner size", "Width of the dense part in the middle.", 1, 4096),
      num("segment", "Segment", "How many steps are read together. The segment before stays in view.", 1, 512),
    ],
    defaults: { heads: 4, inner: 512, segment: 16 },
    infer: ([t], p) => {
      const bad = need("Transformer-XL Block", t, [2], SEQUENCE) ?? headsError("Transformer-XL Block", last(t.shape), n(p, "heads"));
      if (bad) return bad;
      if (last(t.shape) % 2) return { error: `Transformer-XL Block marks distances with pairs of waves, so it needs an even number of features, but it is receiving ${last(t.shape)}.` };
      return { out: { shape: t.shape } };
    },
    params: ([t], p) => {
      const d = last(t.shape);
      const inner = n(p, "inner");
      // Question, key, value, distance and output, two learned leanings, the dense part and two norms.
      return 5 * d * d + 2 * d + 2 * d * inner + inner + d + 4 * d;
    },
    summary: (p) => `${p.heads} heads, segments of ${p.segment}`,
    state: (d, p) => ({ fixed: 2 * d * (2 * n(p, "segment") - 1) }),
    torch: (c) => ({ ...torchModule(c, `TransformerXLBlock(${width(c)}, ${c.p.heads}, ${c.p.inner}, segment=${c.p.segment})`), helpers: ["transformer_xl"] }),
    keras: (c) => ({ ...kerasLayer(c, `transformer_xl_block(${width(c)}, ${c.p.heads}, ${c.p.inner}, segment=${c.p.segment})`), helpers: ["transformer_xl"] }),
  },
  {
    type: "InfiniAttention",
    stem: "infini",
    label: "Infini-attention",
    category: "llm",
    what: "Exact attention inside a short segment, plus a small memory of everything before it.",
    why: "The memory has a fixed size, so the cost per step stays the same however long the text gets.",
    analogy: "Rereading the current page while keeping one sheet of notes about the whole book.",
    fields: [
      HEADS,
      num("segment", "Segment", "How many steps are read exactly before they move into the memory. The paper uses 2,048.", 1, 512),
      { kind: "toggle", key: "delta", label: "Store only what is new", help: "Takes off what the memory already says before writing. The paper calls this Linear + Delta." },
      SKIP,
    ],
    defaults: { heads: 4, segment: 16, delta: true, skip: true },
    infer: ([t], p) => turning("Infini-attention", t, n(p, "heads"), n(p, "heads"), SEQUENCE),
    params: ([t], p) => {
      const d = last(t.shape);
      return 2 * d + 4 * d * d + n(p, "heads");
    },
    summary: (p) => `${p.heads} heads, segments of ${p.segment}`,
    state: (d, p) => ({ fixed: (d * d) / n(p, "heads") + d + 2 * d * n(p, "segment") }),
    torch: (c) => emit(c, `InfiniAttention(${width(c)}, ${c.p.heads}, segment=${c.p.segment}, delta=${c.p.delta ? "True" : "False"})`, ["rotate", "infini"]).torch,
    keras: (c) => emit(c, `InfiniAttention(${width(c)}, ${c.p.heads}, segment=${c.p.segment}, delta=${c.p.delta ? "True" : "False"})`, ["rotate", "infini"]).keras,
  },
  {
    type: "TestTimeLinear",
    stem: "ttt",
    label: "TTT-Linear",
    category: "llm",
    what: "Its memory is a tiny linear model that keeps training while the text is being read.",
    why: "Every step is a small exercise for the tiny model. What it learned from earlier steps shapes the answer for the current one.",
    analogy: "A student who does a short exercise after every line and never stops learning.",
    fields: [
      num("heads", "Heads", "How many tiny models learn side by side.", 1, 16),
      num("batch", "Steps per lesson", "After this many steps the corrections are written into the tiny model. The paper uses 16.", 1, 128),
      SKIP,
    ],
    defaults: { heads: 4, batch: 16, skip: true },
    infer: ([t], p) => turning("TTT-Linear", t, n(p, "heads"), n(p, "heads"), SEQUENCE),
    params: ([t], p) => {
      const d = last(t.shape);
      const h = n(p, "heads");
      // Two norms, four dense layers, the learning rate, and the tiny model with its own norm.
      return 3 * d + 4 * d * d + d * h + h + n(p, "batch") + (d * d) / h + 3 * d;
    },
    summary: (p) => `${p.heads} heads, ${p.batch} step${n(p, "batch") === 1 ? "" : "s"} per lesson`,
    state: (d, p) => ({ fixed: (d * d) / n(p, "heads") + d }),
    torch: (c) => emit(c, `TestTimeLinear(${width(c)}, ${c.p.heads}, batch=${c.p.batch})`, ["rotate", "test_time"]).torch,
    keras: (c) => emit(c, `TestTimeLinear(${width(c)}, ${c.p.heads}, batch=${c.p.batch})`, ["rotate", "test_time"]).keras,
  },
  {
    type: "MemoryHops",
    stem: "hops",
    label: "Memory Hops",
    category: "sequence",
    what: "Reads a list of the last few steps several times. Each reading decides what to look for in the next one.",
    why: "One look finds one fact. A second look can use that fact to find another.",
    analogy: "Looking up a name in the index, then using that page to find the next one.",
    fields: [
      num("size", "Size", "How many numbers each memory slot and the running answer hold.", 2, 1024),
      num("hops", "Hops", "How many times the memory is read. All readings share their weights.", 1, 12),
      num("slots", "Steps remembered", "How many of the latest steps are in the memory. The paper uses 25 to 200.", 1, 512),
    ],
    defaults: { size: 128, hops: 6, slots: 48 },
    infer: ([t], p) => need("Memory Hops", t, [2], SEQUENCE) ?? { out: { shape: [t.shape[0], n(p, "size")] } },
    params: ([t], p) => {
      const s = n(p, "size");
      return 2 * last(t.shape) * s + s * s + 2 * n(p, "slots") * s;
    },
    summary: (p) => `${p.hops} hop${n(p, "hops") === 1 ? "" : "s"}, ${p.slots} steps`,
    state: (_, p) => ({ fixed: 2 * n(p, "slots") * n(p, "size") }),
    torch: (c) => ({ ...torchModule(c, `MemoryHops(${width(c)}, ${c.p.size}, hops=${c.p.hops}, slots=${c.p.slots})`), helpers: ["memory_hops"] }),
    keras: (c) => ({ ...kerasLayer(c, `memory_hops(${c.p.size}, hops=${c.p.hops}, slots=${c.p.slots})`), helpers: ["memory_hops"] }),
  },
];
