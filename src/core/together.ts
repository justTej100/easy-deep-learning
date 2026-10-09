import { fmt, headsError, kerasLayer, last, n, need, num, tokensError, torchModule, type EmitContext, type LayerDef } from "./kit";

/** Blocks of the together family. Their Python is in togetherCode.ts. */

const SEQUENCE = "a sequence (steps×features)";
const HEADS = num("heads", "Heads", "Attention patterns learned side by side.", 1, 16);
const attention = (d: number) => 4 * (d * d + d);
const dense = (d: number) => 8 * d * d + 5 * d;

/** The data first, whichever was connected first. */
const dataFirst = (c: EmitContext) => (c.ins[0].captions ? [c.xs[1], c.xs[0]] : c.xs).join(", ");

export const TOGETHER_DEFS: LayerDef[] = [
  {
    type: "ProbePool",
    stem: "probe",
    label: "Probe Pooling",
    category: "sequence",
    peeks: () => true,
    what: "Sums up a sequence with one learned question. The steps that answer it best count most.",
    why: "An average treats every patch the same, also the empty sky. SigLIP lets the network learn which patches matter.",
    analogy: "A reporter who asks everyone the same question and writes one summary.",
    fields: [HEADS],
    defaults: { heads: 4 },
    infer: ([t], p) => need("Probe Pooling", t, [2], SEQUENCE) ?? headsError("Probe Pooling", last(t.shape), n(p, "heads")) ?? { out: { shape: [last(t.shape)] } },
    params: ([t]) => {
      const d = last(t.shape);
      return d + attention(d) + 2 * d + dense(d);
    },
    summary: (p) => `${p.heads} heads`,
    torch: (c) => ({ ...torchModule(c, `ProbePool(${last(c.ins[0].shape)}, heads=${c.p.heads})`), helpers: ["probe_pool"] }),
    keras: (c) => ({ ...kerasLayer(c, `probe_pool(${last(c.ins[0].shape)}, heads=${c.p.heads})`), helpers: ["learned_queries", "probe_pool"] }),
  },
  {
    type: "QueryPool",
    stem: "pooler",
    label: "Attentional Pooler",
    category: "sequence",
    peeks: () => true,
    what: "A few learned queries each take a weighted average of the whole sequence. One vector per query comes out.",
    why: "You choose how much detail to keep. CoCa takes 256 vectors to write a caption and only one to match it.",
    analogy: "Asking a witness a fixed list of questions instead of hearing the whole story.",
    fields: [num("queries", "Queries", "How many vectors come out.", 1, 256), HEADS],
    defaults: { queries: 8, heads: 4 },
    infer: ([t], p) => need("Attentional Pooler", t, [2], SEQUENCE) ?? headsError("Attentional Pooler", last(t.shape), n(p, "heads")) ?? { out: { shape: [n(p, "queries"), last(t.shape)] } },
    params: ([t], p) => (n(p, "queries") + 4) * last(t.shape) + attention(last(t.shape)),
    summary: (p) => (n(p, "queries") === 1 ? "1 query" : `${p.queries} queries`),
    torch: (c) => ({ ...torchModule(c, `QueryPool(${last(c.ins[0].shape)}, queries=${c.p.queries}, heads=${c.p.heads})`), helpers: ["query_pool"] }),
    keras: (c) => ({ ...kerasLayer(c, `query_pool(${last(c.ins[0].shape)}, queries=${c.p.queries}, heads=${c.p.heads})`), helpers: ["learned_queries", "query_pool"] }),
  },
  {
    type: "QueryFormer",
    stem: "queries",
    label: "Query Transformer",
    category: "sequence",
    peeks: () => true,
    what: "A few learned queries look at the input, talk to each other and collect what matters. Only the queries come out.",
    why: "However long the input is, the result stays short. BLIP-2 uses it as a bridge from a picture to a language model.",
    analogy: "A few journalists who study a huge exhibition, compare notes and bring back one page each.",
    fields: [
      num("queries", "Queries", "How many vectors come out. BLIP-2 uses 32.", 1, 256),
      num("layers", "Layers", "How many layers are stacked. The first, third, fifth and so on look at the input.", 1, 12),
      HEADS,
    ],
    defaults: { queries: 8, layers: 2, heads: 4 },
    infer: ([t], p) => need("Query Transformer", t, [2], SEQUENCE) ?? headsError("Query Transformer", last(t.shape), n(p, "heads")) ?? { out: { shape: [n(p, "queries"), last(t.shape)] } },
    params: ([t], p) => {
      const [d, layers] = [last(t.shape), n(p, "layers")];
      return n(p, "queries") * d + 2 * d + layers * (attention(d) + dense(d) + 4 * d) + Math.ceil(layers / 2) * (attention(d) + 2 * d);
    },
    summary: (p) => (n(p, "queries") === 1 ? "1 query" : `${p.queries} queries`),
    torch: (c) => ({ ...torchModule(c, `QueryFormer(${last(c.ins[0].shape)}, queries=${c.p.queries}, layers=${c.p.layers}, heads=${c.p.heads})`), helpers: ["query_former"] }),
    keras: (c) => ({ ...kerasLayer(c, `query_former(${last(c.ins[0].shape)}, queries=${c.p.queries}, depth=${c.p.layers}, heads=${c.p.heads})`), helpers: ["learned_queries", "query_former"] }),
  },
  {
    type: "ClosestMatch",
    stem: "closest",
    label: "Closest Match",
    category: "combine",
    multi: true,
    meets: true,
    what: "Compares every piece of the data with every letter of every caption, and scores by the pairs that fit best.",
    why: "A caption can fit one corner of a picture. One list of numbers for the whole picture would blur that away.",
    analogy: "Checking a shopping list against the shelves, item by item, instead of judging the shop at a glance.",
    fields: [
      {
        kind: "select",
        key: "keep",
        label: "Score",
        help: "BLIP-2 takes the one query that fits best. FILIP averages over all patches.",
        options: [
          { value: "best", label: "the best pair only" },
          { value: "all", label: "average over all pieces" },
        ],
      },
    ],
    defaults: { keep: "best" },
    infer: (ins, _p, ctx) => {
      const [data, captions] = [ins.filter((t) => !t.captions), ins.filter((t) => t.captions)];
      const bad = ins.find((t) => t.tokens || t.shape.length > 2);
      if (bad) return bad.tokens ? tokensError("Closest Match") : { error: `Closest Match needs a sequence or a list of numbers from each side, but it is receiving ${fmt(bad.shape)}. Cut the maps into Patches first.` };
      if (data.length === 1 && !captions.length) return { error: "Closest Match needs captions to compare with.", fix: { kind: "captions", size: last(data[0].shape), label: "Add captions" } };
      if (data.length !== 1 || captions.length !== 1) return { error: "Closest Match compares exactly two things: one branch that saw the data and one that read the captions." };
      const [seen, read] = [last(data[0].shape), last(captions[0].shape)];
      if (seen !== read) return { error: `Both sides must describe each piece with equally many numbers, but they have ${seen} and ${read}. Set the units of their last Dense layers to the same number.` };
      return { out: { shape: [ctx.classes], scores: true } };
    },
    params: () => 1,
    summary: (p) => (p.keep === "best" ? "best pair" : "piece by piece"),
    torch: (c) => ({ init: [`self.${c.name} = ClosestMatch("${c.p.keep}")`], forward: [`${c.out} = self.${c.name}(${dataFirst(c)})`], helpers: ["closest_match"] }),
    keras: (c) => ({ lines: [`${c.out} = ClosestMatch("${c.p.keep}")(${dataFirst(c)})`], helpers: ["closest_match"] }),
  },
];
