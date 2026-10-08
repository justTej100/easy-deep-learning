import { denseParams, headsError, kerasLayer, last, n, need, num, torchModule, type EmitContext, type Fix, type LayerDef } from "./kit";

/** Blocks of the speech family. Their Python is in speechCode.ts. */

const SEQUENCE = "a sequence (steps×features)";
const LOOK_BACK: Fix = { kind: "swap", type: "CausalAttention", label: "Use GPT-2 Attention instead" };

const both = (torchName: string, kerasName: string, helpers: string[], args: (c: EmitContext) => string): Pick<LayerDef, "torch" | "keras"> => ({
  torch: (c) => ({ ...torchModule(c, `${torchName}(${args(c)})`), helpers }),
  keras: (c) => ({ ...kerasLayer(c, `${kerasName}(${args(c)})`), helpers }),
});

/** Two half-strength dense networks, each with its norm. */
const macaron = (d: number, f: number) => 2 * (2 * d + denseParams(d, f) + denseParams(f, d));
/** Norm, four dense layers, one for distances, and the two learned leanings. */
const distance = (d: number) => 2 * d + 4 * denseParams(d, d) + d * d + 2 * d;

export const SPEECH_DEFS: LayerDef[] = [
  {
    type: "ConformerBlock",
    stem: "conformer",
    label: "Conformer Block",
    category: "sequence",
    what: "Attention for the whole recording, then a filter for what is close by, between two dense networks.",
    why: "Speech needs both: a sound lasts a moment, a sentence lasts seconds. One block handles the two.",
    analogy: "Following the whole story while still catching every syllable.",
    fields: [
      num("heads", "Heads", "Attention patterns learned side by side.", 1, 16),
      num("inner", "Inner size", "Width of the two dense networks. The paper uses 4 times the input.", 1, 8192),
      num("kernel", "Steps read", "How many steps the filter sees at once. The paper uses 32.", 1, 65),
    ],
    defaults: { heads: 4, inner: 256, kernel: 15 },
    peeks: () => true,
    peekFix: LOOK_BACK,
    infer: ([t], p) => need("Conformer Block", t, [2], SEQUENCE) ?? headsError("Conformer Block", last(t.shape), n(p, "heads")) ?? { out: { shape: t.shape } },
    params: ([t], p) => {
      const d = last(t.shape);
      const filter = 2 * d + denseParams(d, 2 * d) + (n(p, "kernel") + 1) * d + 2 * d + denseParams(d, d);
      return macaron(d, n(p, "inner")) + distance(d) + filter + 2 * d;
    },
    summary: (p) => `${p.heads} heads, reads ${p.kernel}`,
    ...both("ConformerBlock", "conformer_block", ["speech_parts", "conformer"], (c) => `${last(c.ins[0].shape)}, ${c.p.heads}, ${c.p.inner}, kernel=${c.p.kernel}`),
  },
  {
    type: "EBranchformerBlock",
    stem: "branchformer",
    label: "E-Branchformer Block",
    category: "sequence",
    what: "Attention and a gated filter work side by side, and another filter merges what they found.",
    why: "The far view and the near view both start from the same input, so neither has to wait for the other.",
    analogy: "Two people take notes on the same talk, one on the big picture and one on the details, then compare.",
    fields: [
      num("heads", "Heads", "Attention patterns learned side by side.", 1, 16),
      num("inner", "Inner size", "Width of the two dense networks.", 1, 8192),
      num("gate", "Gated size", "Width of the branch with the filter. Must be even, because one half decides what passes of the other.", 2, 8192),
      num("kernel", "Steps read", "How many steps the filters see at once.", 1, 65),
    ],
    defaults: { heads: 4, inner: 256, gate: 256, kernel: 15 },
    peeks: () => true,
    peekFix: LOOK_BACK,
    infer: ([t], p) => {
      const bad = need("E-Branchformer Block", t, [2], SEQUENCE) ?? headsError("E-Branchformer Block", last(t.shape), n(p, "heads"));
      if (bad) return bad;
      if (n(p, "gate") % 2) return { error: "E-Branchformer Block splits its gated size in half, so it must be even.", fix: { kind: "set", key: "gate", value: n(p, "gate") + 1, label: `Use ${n(p, "gate") + 1}` } };
      return { out: { shape: t.shape } };
    },
    params: ([t], p) => {
      const d = last(t.shape);
      const [g, k] = [n(p, "gate"), n(p, "kernel")];
      const near = 2 * d + denseParams(d, g) + g + ((k + 1) * g) / 2 + denseParams(g / 2, d);
      const merge = (k + 1) * 2 * d + denseParams(2 * d, d);
      return macaron(d, n(p, "inner")) + distance(d) + near + merge + 2 * d;
    },
    summary: (p) => `${p.heads} heads, reads ${p.kernel}`,
    ...both("EBranchformerBlock", "e_branchformer_block", ["speech_parts", "e_branchformer"], (c) => `${last(c.ins[0].shape)}, ${c.p.heads}, ${c.p.inner}, gated=${c.p.gate}, kernel=${c.p.kernel}`),
  },
  {
    type: "WhisperEncoder",
    stem: "whisper",
    label: "Whisper Encoder",
    category: "sequence",
    what: "Every step looks at every other step, then goes through a dense network 4 times as wide. Repeated a few times.",
    why: "The plainest transformer there is. Whisper showed that with enough recordings, nothing fancier is needed.",
    analogy: "Listening to the whole sentence before writing down any of it.",
    fields: [num("layers", "Layers", "How many times it repeats. Whisper has 4 in its smallest size and 32 in its largest.", 1, 12), num("heads", "Heads", "Attention patterns learned side by side.", 1, 16)],
    defaults: { layers: 2, heads: 4 },
    peeks: () => true,
    peekFix: LOOK_BACK,
    infer: ([t], p) => need("Whisper Encoder", t, [2], SEQUENCE) ?? headsError("Whisper Encoder", last(t.shape), n(p, "heads")) ?? { out: { shape: t.shape } },
    params: ([t], p) => {
      const d = last(t.shape);
      return n(p, "layers") * (3 * denseParams(d, d) + d * d + denseParams(d, 4 * d) + denseParams(4 * d, d) + 4 * d);
    },
    summary: (p) => `${p.layers} layers, ${p.heads} heads`,
    ...both("WhisperEncoder", "whisper_encoder", ["whisper_encoder"], (c) => `${last(c.ins[0].shape)}, ${c.p.heads}, depth=${c.p.layers}`),
  },
  {
    type: "SpeakerBlock",
    stem: "speaker",
    label: "Speaker Block",
    category: "sequence",
    what: "Splits the features into groups. Each group is filtered together with the result of the one before, then all are turned up or down.",
    why: "One block hears short and long patterns at once, and uses the whole recording to decide which features matter.",
    analogy: "Passing a note down a row, where everybody adds a little more.",
    fields: [
      num("dilation", "Gap", "How far apart the steps it reads are. The original uses 2, 3 and 4.", 1, 16),
      num("groups", "Groups", "How many groups the features are split into. The original uses 8.", 2, 16),
      num("kernel", "Steps read", "How many steps each filter reads at once.", 1, 15),
      num("squeeze", "Squeeze to", "Size of the small network that turns features up or down. The original uses 128.", 1, 1024),
    ],
    defaults: { dilation: 2, groups: 8, kernel: 3, squeeze: 32 },
    peeks: () => true,
    infer: ([t], p) => {
      const bad = need("Speaker Block", t, [2], SEQUENCE);
      if (bad) return bad;
      const d = last(t.shape);
      const groups = n(p, "groups");
      if (d % groups === 0) return { out: { shape: t.shape } };
      const fits = [8, 7, 6, 5, 4, 3, 2].find((g) => d % g === 0);
      return {
        error: `Speaker Block splits ${d} features into ${groups} equal groups, and ${d} does not divide by ${groups}.`,
        fix: fits ? { kind: "set", key: "groups", value: fits, label: `Use ${fits} groups` } : undefined,
      };
    },
    params: ([t], p) => {
      const d = last(t.shape);
      const [g, q] = [n(p, "groups"), n(p, "squeeze")];
      const w = d / g;
      return 2 * (denseParams(d, d) + 2 * d) + (g - 1) * (denseParams(n(p, "kernel") * w, w) + 2 * w) + denseParams(d, q) + denseParams(q, d);
    },
    summary: (p) => `gap ${p.dilation}, ${p.groups} groups`,
    ...both("SpeakerBlock", "speaker_block", ["speaker_block"], (c) => `${last(c.ins[0].shape)}, gap=${c.p.dilation}, groups=${c.p.groups}, kernel=${c.p.kernel}, squeeze=${c.p.squeeze}`),
  },
  {
    type: "StatisticsPooling",
    stem: "stats_pool",
    label: "Statistics Pooling",
    category: "pool",
    what: "Sums up a recording by the average of every feature and how much it varies. The best steps count most.",
    why: "How much a voice moves says as much about the speaker as its average. Each feature picks its own best steps.",
    analogy: "Describing a singer by their usual note and by their range.",
    fields: [num("size", "Inner size", "How many numbers the scoring works with. The original uses 128.", 1, 1024)],
    defaults: { size: 64 },
    infer: ([t]) => need("Statistics Pooling", t, [2], SEQUENCE) ?? { out: { shape: [2 * last(t.shape)] } },
    params: ([t], p) => denseParams(3 * last(t.shape), n(p, "size")) + denseParams(n(p, "size"), last(t.shape)),
    summary: () => "average and spread",
    ...both("StatisticsPooling", "statistics_pooling", ["statistics_pooling"], (c) => `${last(c.ins[0].shape)}, ${c.p.size}`),
  },
];
