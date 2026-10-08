import { last, n, need, num, type EmitContext, type Infer, type LayerDef } from "./kit";
import type { Params, Tensor } from "./types";
import { emit, HEADS, SKIP, turning } from "./llm";

/** Blocks of the chatlms family. Their Python is in chatlmsCode.ts. */

const wants = "a sequence (steps×features)";
const width = (c: EmitContext) => last(c.ins[0].shape);
const code = (call: (c: EmitContext) => string, helpers: string[]): Pick<LayerDef, "torch" | "keras"> => ({
  torch: (c) => emit(c, call(c), helpers).torch,
  keras: (c) => emit(c, call(c), helpers).keras,
});
const perHead = (label: string) => ([t]: Tensor[], p: Params): Infer => turning(label, t, n(p, "heads"), n(p, "heads"), wants);

export const CHATLMS_DEFS: LayerDef[] = [
  {
    type: "PalmBlock",
    stem: "parallel",
    label: "Parallel Block",
    category: "llm",
    what: "Looks back and thinks at the same time, from one shared norm, and adds both results.",
    why: "The two halves no longer wait for each other. PaLM trained about 15% faster this way.",
    analogy: "Two cooks working on one meal side by side instead of taking turns.",
    fields: [HEADS, num("inner", "Inner size", "How wide the dense half gets in the middle. PaLM uses 4 times the input.", 1, 8192), SKIP],
    defaults: { heads: 4, inner: 256, skip: true },
    infer: perHead("Parallel Block"),
    params: ([t], p) => {
      const d = last(t.shape);
      return d + 2 * d * d + (2 * d * d) / n(p, "heads") + 3 * d * n(p, "inner");
    },
    summary: (p) => `${p.heads} heads, ${p.inner} inside`,
    state: (d, p) => ({ perStep: (2 * d) / n(p, "heads") }),
    ...code((c) => `PalmBlock(${width(c)}, ${c.p.heads}, inner=${c.p.inner})`, ["rotate", "palm_block"]),
  },
  {
    type: "CappedAttention",
    stem: "capped_attention",
    label: "Soft-Capped Attention",
    category: "llm",
    what: "Attention whose scores can never get larger than a set limit. It normalizes before and after.",
    why: "Very large scores make training jump around. Gemma 2 bends them so that they level off at 50.",
    analogy: "A volume knob that turns ever harder near the top.",
    fields: [
      HEADS,
      num("groups", "Shared histories", "How many separate histories are kept. Same as Heads means no sharing.", 1, 16),
      num("size", "Numbers per head", "How long each question and key is. It does not have to match the input.", 2, 1024, 2),
      num("window", "Look back at most", "Only the last so many steps are visible. 0 means all of them.", 0, 4096),
      num("cap", "Largest score", "Scores level off here. Gemma 2 uses 50.", 1, 1000),
      SKIP,
    ],
    defaults: { heads: 4, groups: 2, size: 32, window: 0, cap: 50, skip: true },
    infer: ([t], p) => {
      const bad = need("Soft-Capped Attention", t, [2], wants);
      if (bad) return bad;
      const [h, g, size] = [n(p, "heads"), n(p, "groups"), n(p, "size")];
      if (h % g) {
        let fits = Math.min(g, h);
        while (h % fits) fits--;
        return { error: `${h} heads cannot be shared evenly between ${g} histories.`, fix: { kind: "set", key: "groups", value: fits, label: `Keep ${fits}` } };
      }
      if (size % 2) return { error: `Soft-Capped Attention turns numbers in pairs, so it needs an even size per head, but it is ${size}.`, fix: { kind: "set", key: "size", value: size + 1, label: `Use ${size + 1}` } };
      return { out: { shape: t.shape } };
    },
    params: ([t], p) => 2 * last(t.shape) + 2 * last(t.shape) * n(p, "size") * (n(p, "heads") + n(p, "groups")),
    summary: (p) => (p.window ? `${p.heads} heads, last ${p.window}` : `${p.heads} heads, ${p.groups} kept`),
    state: (_d, p) => {
      const perStep = 2 * n(p, "groups") * n(p, "size");
      return p.window ? { fixed: perStep * n(p, "window") } : { perStep };
    },
    ...code((c) => `CappedAttention(${width(c)}, ${c.p.heads}, groups=${c.p.groups}, size=${c.p.size}, window=${c.p.window}, cap=${c.p.cap})`, ["rotate", "capped_attention"]),
  },
  {
    type: "SwitchExperts",
    stem: "switch",
    label: "Switch Experts",
    category: "llm",
    what: "A router sends each step to just one small network, then scales the answer by how sure it was.",
    why: "The cost stays that of one network however many there are. The scaling is how the router learns.",
    analogy: "A help desk that puts you through to a single person.",
    fields: [num("experts", "Experts", "How many networks to choose from. Only one works on each step.", 2, 64), num("inner", "Inner size", "How wide each expert gets in the middle.", 1, 4096), SKIP],
    defaults: { experts: 8, inner: 96, skip: true },
    infer: ([t]) => need("Switch Experts", t, [2], wants) ?? { out: { shape: t.shape } },
    params: ([t], p) => last(t.shape) * (1 + n(p, "experts") + 2 * n(p, "experts") * n(p, "inner")),
    summary: (p) => `1 of ${p.experts} experts`,
    ...code((c) => `SwitchExperts(${width(c)}, experts=${c.p.experts}, inner=${c.p.inner})`, ["switch_experts"]),
  },
  {
    type: "DepthRouter",
    stem: "depth_router",
    label: "Depth Router",
    category: "llm",
    what: "Scores every step and lets only the best ones through attention and a dense part. The rest skip both.",
    why: "Easy words do not need every layer. This is the Mixture-of-Depths idea.",
    analogy: "A doctor's office where only some patients need to see the specialist.",
    fields: [HEADS, num("inner", "Inner size", "How wide the dense part gets in the middle.", 1, 8192), num("keep", "Steps let through, %", "The share of steps that are worked on. The paper found 12.5% works well.", 1, 100), SKIP],
    defaults: { heads: 4, inner: 256, keep: 25, skip: true },
    infer: perHead("Depth Router"),
    params: ([t], p) => {
      const d = last(t.shape);
      return 3 * d + 4 * d * d + 3 * d * n(p, "inner");
    },
    summary: (p) => `${p.keep}% let through`,
    state: (d, p) => ({ perStep: (2 * d * n(p, "keep")) / 100 }),
    ...code((c) => `DepthRouter(${width(c)}, ${c.p.heads}, inner=${c.p.inner}, keep=${c.p.keep})`, ["rotate", "depth_router"]),
  },
];
