import { last, n, need, num, py, type EmitContext, type Field, type LayerDef } from "./kit";
import { HEADS, SKIP, emit, shareError, turning } from "./llm";

/** Blocks of the efficient family. Their Python is in efficientCode.ts. */

const SEQUENCE = "a sequence (steps×features)";
const width = (c: EmitContext) => last(c.ins[0].shape);
const block = (call: (c: EmitContext) => string, ...helpers: string[]): Pick<LayerDef, "torch" | "keras"> => ({
  torch: (c) => emit(c, call(c), helpers).torch,
  keras: (c) => emit(c, call(c), helpers).keras,
});
const GROUPS = num("groups", "Shared histories", "How many separate histories are kept. Same as Heads means no sharing.", 1, 16);
const PRO: Field = { kind: "toggle", key: "pro", label: "Gated version", help: "Blends each key and value with the one before, evens things out and gates the result. The paper calls this Pro and gets its best results with it." };

export const EFFICIENT_DEFS: LayerDef[] = [
  {
    type: "MixtureOfBlocks",
    stem: "block_attention",
    label: "Mixture of Block Attention",
    category: "llm",
    what: "Cuts the past into blocks. Each step picks the few blocks that match it best and reads only those, plus its own.",
    why: "Reading everything gets slow when texts are long. This costs no extra weights, and a finished model can switch between picking blocks and reading all. Moonshot uses it in Kimi.",
    analogy: "Checking the chapter titles, then opening only two chapters.",
    fields: [
      HEADS,
      GROUPS,
      num("block", "Steps per block", "How many steps sit in one block. The paper uses 512 to 4,096.", 1, 4096),
      num("pick", "Blocks read", "How many blocks each step reads. Its own block is always one of them. The paper uses 3 to 12.", 1, 64),
      SKIP,
    ],
    defaults: { heads: 4, groups: 2, block: 8, pick: 3, skip: true },
    infer: ([t], p) => {
      const h = n(p, "heads");
      const result = turning("Mixture of Block Attention", t, h, h, SEQUENCE);
      if ("error" in result) return result;
      return shareError("Mixture of Block Attention", h, n(p, "groups"), "groups", "shared histories") ?? result;
    },
    params: ([t], p) => {
      const d = last(t.shape);
      return d + 2 * d * d + (2 * d * n(p, "groups") * d) / n(p, "heads");
    },
    summary: (p) => `${p.heads} heads, ${p.pick} blocks of ${p.block}`,
    state: (d, p) => ({ perStep: (2 * d * n(p, "groups")) / n(p, "heads") }),
    ...block((c) => `MixtureOfBlocks(${width(c)}, ${c.p.heads}, groups=${c.p.groups}, block=${c.p.block}, pick=${c.p.pick})`, "spin", "mixture_of_blocks"),
  },
  {
    type: "TensorProductAttention",
    stem: "tensor_attention",
    label: "Tensor Product Attention",
    category: "llm",
    what: "Builds the questions, keys and values of all heads by multiplying two short lists, one across the heads and one along each head.",
    why: "Only the short lists have to be stored for each step. The history gets several times smaller while every head still gets keys of its own.",
    analogy: "A times table: write down one row and one column, and the rest follows.",
    fields: [
      HEADS,
      num("ask", "Pieces per question", "How many products are added up to make the questions. More pieces can describe finer differences between heads.", 1, 64),
      num("keep", "Pieces stored", "How many products are added up for the keys, and as many again for the values. These are stored for every step.", 1, 16),
      SKIP,
    ],
    defaults: { heads: 4, ask: 4, keep: 1, skip: true },
    infer: ([t], p) => turning("Tensor Product Attention", t, n(p, "heads"), n(p, "heads"), SEQUENCE),
    params: ([t], p) => {
      const [d, h] = [last(t.shape), n(p, "heads")];
      return d + d * (n(p, "ask") + 2 * n(p, "keep")) * (h + d / h) + d * d;
    },
    summary: (p) => `${p.heads} heads, ${p.keep} stored`,
    state: (d, p) => ({ perStep: 2 * n(p, "keep") * (n(p, "heads") + d / n(p, "heads")) }),
    ...block((c) => `TensorProductAttention(${width(c)}, ${c.p.heads}, ask=${c.p.ask}, keep=${c.p.keep})`, "spin", "tensor_product"),
  },
  {
    type: "ForgettingAttention",
    stem: "forgetting",
    label: "Forgetting Attention",
    category: "llm",
    what: "Ordinary attention with a forget gate. Every step decides, for each head, how much of everything before it fades.",
    why: "Old steps fade when the text calls for it, not just because they are far away. The fading also shows the order, so no positions are needed.",
    analogy: "Wiping part of the whiteboard whenever the topic changes.",
    fields: [HEADS, PRO, SKIP],
    defaults: { heads: 4, pro: true, skip: true },
    infer: ([t], p) => {
      const bad = need("Forgetting Attention", t, [2], SEQUENCE) ?? shareError("Forgetting Attention", last(t.shape), n(p, "heads"), "heads", "heads");
      return bad ?? { out: { shape: t.shape } };
    },
    params: ([t], p) => {
      const [d, h] = [last(t.shape), n(p, "heads")];
      return d + 4 * d * d + (d * h + h) + (p.pro ? 2 * d * h + d * d + (3 * d) / h : 0);
    },
    summary: (p) => `${p.heads} heads${p.pro ? ", gated" : ""}`,
    state: (d, p) => ({ perStep: 2 * d + n(p, "heads") }),
    ...block((c) => `ForgettingAttention(${width(c)}, ${c.p.heads}, pro=${py(Boolean(c.p.pro))})`, "forgetting"),
  },
  {
    type: "PowerRetention",
    stem: "power_retention",
    label: "Power Retention",
    category: "llm",
    what: "Compares steps as attention does, but squares each match instead of using softmax. A gate lets older steps fade.",
    why: "With squares, the whole past can be folded into one table of fixed size. Writing the next word then costs the same after ten words or a million.",
    analogy: "A running total you update, instead of a pile of receipts you add up again each time.",
    fields: [HEADS, GROUPS, SKIP],
    defaults: { heads: 4, groups: 2, skip: true },
    infer: ([t], p) => {
      const h = n(p, "heads");
      const result = turning("Power Retention", t, h, h, SEQUENCE);
      if ("error" in result) return result;
      return shareError("Power Retention", h, n(p, "groups"), "groups", "shared histories") ?? result;
    },
    params: ([t], p) => {
      const [d, g] = [last(t.shape), n(p, "groups")];
      const s = d / n(p, "heads");
      return d + 2 * d * d + 2 * d * g * s + d * g + 2 * s;
    },
    summary: (p) => `${p.heads} heads, ${p.groups} kept`,
    // Per history: one column per pair of key numbers, for the values and for the total.
    state: (d, p) => {
      const s = d / n(p, "heads");
      return { fixed: ((n(p, "groups") * s * (s + 1)) / 2) * (s + 1) };
    },
    ...block((c) => `PowerRetention(${width(c)}, ${c.p.heads}, groups=${c.p.groups})`, "spin", "power_retention"),
  },
];
