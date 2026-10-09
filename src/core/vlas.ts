import { denseParams, kerasLayer, last, n, need, num, torchModule, type EmitContext, type Fix, type LayerDef } from "./kit";
import { HEADS, shareError, turning } from "./llm";

/** Blocks of robot models that see, read and act. Their Python is in vlasCode.ts. */

const TILES = "a sequence of picture tiles (steps×features)";
const PATCHES: Fix = { kind: "insert", type: "PatchEmbed", label: "Add Patches before it" };
const MOVES = num("moves", "Moves", "How many vectors come out. On a robot, each one is a moment of the next movement.", 1, 256);
const layers = (help: string) => num("layers", "Layers", help, 1, 24);

const experts = (c: EmitContext) => `small=${c.p.small}, heads=${c.p.heads}, inner=${c.p.inner}, small_inner=${c.p.smallInner}, moves=${c.p.moves}, layers=${c.p.layers}`;
const plan = (c: EmitContext) => `width=${c.p.dim}, moves=${c.p.moves}, heads=${c.p.heads}, inner=${c.p.inner}, layers=${c.p.layers}`;

export const VLAS_DEFS: LayerDef[] = [
  {
    type: "TwoExperts",
    stem: "experts",
    label: "Two Experts",
    category: "sequence",
    what: "A big network reads the picture while a small one plans the moves. In every layer the small one may look at what the big one sees.",
    why: "Seeing takes many weights, moving takes few. The small network can run again and again for a smooth movement, while the big one has to look only once.",
    analogy: "A driver who listens to a navigator with a big map.",
    peeks: () => true,
    peekFix: { kind: "swap", type: "GroupedAttention", label: "Use Rotary Attention instead" },
    fields: [
      MOVES,
      num("small", "Small width", "How many numbers per vector the small network uses. The big one keeps the size of its input.", 1, 2048),
      HEADS,
      num("inner", "Big inner size", "How wide the dense part of the big network gets.", 1, 16384),
      num("smallInner", "Small inner size", "How wide the dense part of the small network gets.", 1, 8192),
      layers("How many layers both networks have. They run side by side."),
    ],
    defaults: { moves: 8, small: 64, heads: 4, inner: 256, smallInner: 128, layers: 3 },
    infer: ([t], p) => {
      const bad = need("Two Experts", t, [2], TILES, PATCHES);
      if (bad) return bad;
      const fits = turning("Two Experts", t, n(p, "heads"), n(p, "heads"), TILES);
      return "error" in fits ? fits : { out: { shape: [n(p, "moves"), n(p, "small")] } };
    },
    params: ([t], p) => {
      const [d, s] = [last(t.shape), n(p, "small")];
      const history = (w: number) => w + (2 * w * d) / n(p, "heads");
      const side = (w: number, inner: number) => history(w) + 2 * w * d + w + 3 * w * inner;
      // Nobody reads the last answer of the big network, so its last layer only makes keys and values.
      return n(p, "moves") * s + (n(p, "layers") - 1) * side(d, n(p, "inner")) + history(d) + n(p, "layers") * side(s, n(p, "smallInner")) + s;
    },
    summary: (p) => `${p.moves} moves, ${p.layers} layer${p.layers === 1 ? "" : "s"}`,
    torch: (c) => ({ ...torchModule(c, `TwoExperts(${last(c.ins[0].shape)}, ${experts(c)})`), helpers: ["rotate", "two_experts"] }),
    keras: (c) => ({ ...kerasLayer(c, `two_experts(${experts(c)})`), helpers: ["rotate", "learned_start", "two_experts"] }),
  },
  {
    type: "LookThenPlan",
    stem: "plan",
    label: "Look and Plan",
    category: "sequence",
    what: "A few learned vectors become a plan. One layer lets them look at the picture, the next lets them look at each other, and so on.",
    why: "The picture is worked out once and stays as it is. Only the short plan passes through all the layers, so this part is quick.",
    analogy: "Glancing at the road, then checking that your next steps fit together.",
    peeks: () => true,
    peekFix: { kind: "swap", type: "CausalAttention", label: "Use GPT-2 Attention instead" },
    fields: [
      MOVES,
      num("dim", "Vector size", "How many numbers describe each move.", 1, 2048),
      HEADS,
      num("inner", "Inner size", "How wide the dense part gets in the middle.", 1, 8192),
      layers("Layers 1, 3, 5 look at the picture. Layers 2, 4, 6 look at the plan."),
    ],
    defaults: { moves: 16, dim: 96, heads: 4, inner: 384, layers: 4 },
    infer: ([t], p) => need("Look and Plan", t, [2], TILES, PATCHES) ?? shareError("Look and Plan", n(p, "dim"), n(p, "heads"), "heads", "heads") ?? { out: { shape: [n(p, "moves"), n(p, "dim")] } },
    params: ([t], p) => {
      const [c, d, inner] = [last(t.shape), n(p, "dim"), n(p, "inner")];
      const layer = (source: number) => 2 * denseParams(d, d) + 2 * denseParams(source, d) + denseParams(d, inner) + denseParams(inner, d) + 4 * d;
      const looks = Math.ceil(n(p, "layers") / 2);
      return n(p, "moves") * d + 2 * c + looks * layer(c) + (n(p, "layers") - looks) * layer(d) + 2 * d;
    },
    summary: (p) => `${p.moves} moves, ${p.layers} layer${p.layers === 1 ? "" : "s"}`,
    torch: (c) => ({ ...torchModule(c, `LookThenPlan(${last(c.ins[0].shape)}, ${plan(c)})`), helpers: ["look_then_plan"] }),
    keras: (c) => ({ ...kerasLayer(c, `look_then_plan(${plan(c)})`), helpers: ["attend", "learned_start", "look_then_plan"] }),
  },
];
