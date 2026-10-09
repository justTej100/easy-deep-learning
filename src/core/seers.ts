import { denseParams, headsError, kerasLayer, last, n, need, num, py, torchModule, type EmitContext, type Fix, type Infer, type LayerDef } from "./kit";
import { HEADS, shareError } from "./llm";
import type { Params, Tensor } from "./types";

/** Vision encoders that other systems build on. Their Python is in seersCode.ts. */

const TILES = "a sequence of picture tiles (steps×features)";
const MAPS = "feature maps (channels×height×width)";
const PATCHES: Fix = { kind: "insert", type: "PatchEmbed", label: "Add Patches before it" };
const LAYERS = num("layers", "Layers", "How many of these blocks run in a row.", 1, 48);
const INNER = num("inner", "Inner size", "How wide the dense part gets in the middle.", 1, 32_768);

const side = (t: Tensor) => Math.round(Math.sqrt(t.shape[0]));

/** Rows and columns each turn pairs of numbers, so the tiles must form a square and each head needs a multiple of 4. */
function turned(label: string, t: Tensor, p: Params): Infer {
  const [steps, d] = t.shape;
  if (side(t) ** 2 !== steps) return { error: `${label} has to know the row and column of every tile, so it needs a square picture, but ${steps} tiles do not make a square.` };
  const fits = (h: number) => d % (4 * h) === 0;
  if (fits(n(p, "heads"))) return { out: { shape: t.shape } };
  const best = [...Array(n(p, "heads")).keys()].reverse().find((h) => h > 0 && fits(h));
  return {
    error: `Rows and columns each turn pairs of numbers, so ${d} features must divide by 4 times the number of heads, which is ${4 * n(p, "heads")}.`,
    fix: best ? { kind: "set", key: "heads", value: best, label: `Use ${best} head${best === 1 ? "" : "s"}` } : undefined,
  };
}

const gated = (d: number, f: number) => 2 * denseParams(d, f) + denseParams(f, d);
const dino = (c: EmitContext) => `${last(c.ins[0].shape)}, side=${c.p.rotary ? side(c.ins[0]) : 0}, depth=${c.p.layers}, heads=${c.p.heads}, inner=${c.p.inner}, spare=${c.p.spare}, style="${c.p.style}"`;
const eva = (c: EmitContext) => `${last(c.ins[0].shape)}, side=${side(c.ins[0])}, depth=${c.p.layers}, heads=${c.p.heads}, inner=${c.p.inner}, level=${py(!!c.p.level)}`;
const hiera = (c: EmitContext) => `${c.p.filters}, heads=${c.p.heads}, window=${c.p.window}, shrink=${py(!!c.p.shrink)}`;
const tiled = (c: EmitContext) => `window=${c.p.window}, coarse=${c.p.coarse}`;

export const SEERS_DEFS: LayerDef[] = [
  {
    type: "SelfTaughtTransformer",
    stem: "dino",
    label: "DINO Transformer",
    category: "sequence",
    what: "Transformer layers for picture tiles, built the way DINOv2 and DINOv3 do it.",
    why: "Volume dials that start near zero keep very deep stacks steady. A few spare tiles give the network a place for notes, so the picture tiles stay clean.",
    analogy: "A sketchbook with a few blank pages at the back for notes.",
    peeks: () => true,
    peekFix: { kind: "swap", type: "CausalAttention", label: "Use GPT-2 Attention instead" },
    fields: [
      LAYERS,
      HEADS,
      INNER,
      num("spare", "Spare tiles", "Extra tiles that belong to no part of the picture. The original has one for the summary and four for notes.", 0, 16),
      {
        kind: "select",
        key: "style",
        label: "Dense part",
        help: "The smaller models use the plain one. The largest ones use the gated one.",
        options: [
          { value: "gelu", label: "Plain (GELU)" },
          { value: "swiglu", label: "Gated (SwiGLU)" },
        ],
      },
      { kind: "toggle", key: "rotary", label: "Rotary positions", help: "Turns questions and keys by row and column, as in DINOv3. Turn it off for DINOv2, and add a Learned Position before this block." },
    ],
    defaults: { layers: 2, heads: 4, inner: 384, spare: 5, style: "gelu", rotary: false },
    infer: ([t], p) => {
      const bad = need("DINO Transformer", t, [2], TILES, PATCHES);
      if (bad) return bad;
      if (p.rotary) return turned("DINO Transformer", t, p);
      return headsError("DINO Transformer", last(t.shape), n(p, "heads")) ?? { out: { shape: t.shape } };
    },
    params: ([t], p) => {
      const [d, f] = [last(t.shape), n(p, "inner")];
      // DINOv3 has no bias in its questions, keys and values.
      const look = 3 * d * d + (p.rotary ? 0 : 3 * d) + denseParams(d, d);
      const think = p.style === "gelu" ? denseParams(d, f) + denseParams(f, d) : gated(d, f);
      return n(p, "layers") * (look + think + 6 * d) + n(p, "spare") * d;
    },
    summary: (p) => `${p.layers} layer${p.layers === 1 ? "" : "s"}, ${p.heads} heads`,
    torch: (c) => ({ ...torchModule(c, `SelfTaughtTransformer(${dino(c)})`), helpers: ["spin", "quiet_start", "tile_look", "silu_gate", "self_taught"] }),
    keras: (c) => ({ ...kerasLayer(c, `self_taught_transformer(${dino(c)})`), helpers: ["spin", "quiet_start", "tile_look", "silu_gate", "self_taught"] }),
  },
  {
    type: "EvaTransformer",
    stem: "eva",
    label: "EVA-02 Transformer",
    category: "sequence",
    what: "Transformer layers for picture tiles with a gated dense part and an extra norm in the middle of it.",
    why: "Gates and rotary positions come from language models. In the paper they beat the plain dense part and learned positions alone, and the extra norm helps a little more.",
    analogy: "An old car with an engine borrowed from a newer model.",
    peeks: () => true,
    peekFix: { kind: "swap", type: "CausalAttention", label: "Use GPT-2 Attention instead" },
    fields: [LAYERS, HEADS, INNER, { kind: "toggle", key: "level", label: "Inner norm", help: "Evens out the numbers right after the gate. The two larger EVA-02 models have it." }],
    defaults: { layers: 2, heads: 4, inner: 256, level: true },
    infer: ([t], p) => need("EVA-02 Transformer", t, [2], TILES, PATCHES) ?? turned("EVA-02 Transformer", t, p),
    params: ([t], p) => {
      const [d, f] = [last(t.shape), n(p, "inner")];
      return n(p, "layers") * (4 * d * d + 3 * d + 4 * d + gated(d, f) + (p.level ? 2 * f : 0));
    },
    summary: (p) => `${p.layers} layer${p.layers === 1 ? "" : "s"}, ${p.heads} heads`,
    torch: (c) => ({ ...torchModule(c, `EvaTransformer(${eva(c)})`), helpers: ["spin", "tile_look", "silu_gate", "eva_layers"] }),
    keras: (c) => ({ ...kerasLayer(c, `eva_transformer(${eva(c)})`), helpers: ["spin", "tile_look", "silu_gate", "eva_layers"] }),
  },
  {
    type: "HieraBlock",
    stem: "hiera",
    label: "Hiera Block",
    category: "conv",
    what: "Attention inside windows or over the whole picture, then a dense part. It can halve the picture on the way.",
    why: "To halve the picture, only the questions are shrunk. They still read every spot in full detail, so less gets lost.",
    analogy: "Fewer reporters, but each one still hears every witness.",
    fields: [
      num("filters", "Filters", "How many channels come out.", 1, 2048),
      HEADS,
      num("window", "Window", "Width of each window in pixels. 0 looks at the whole picture at once.", 0, 32),
      { kind: "toggle", key: "shrink", label: "Halve the picture", help: "Keeps the strongest of every 2×2 questions. Used at the start of a new stage, usually with twice the filters." },
    ],
    defaults: { filters: 32, heads: 1, window: 4, shrink: false },
    infer: ([t], p) => {
      const bad = need("Hiera Block", t, [3], MAPS) ?? shareError("Hiera Block", n(p, "filters"), n(p, "heads"), "heads", "heads");
      if (bad) return bad;
      const [, h, w] = t.shape;
      const [size, step] = [n(p, "window"), p.shrink ? 2 : 1];
      if (h % step || w % step) return { error: `A ${h}×${w} picture cannot be halved evenly.`, fix: { kind: "set", key: "shrink", value: false, label: "Keep the size" } };
      const fits = (s: number) => h % s === 0 && w % s === 0 && s % step === 0;
      if (size > 0 && !fits(size)) {
        const best = [8, 7, 6, 5, 4, 3, 2].find((s) => s < size && fits(s)) ?? 0;
        return {
          error: `${size}×${size} windows do not work here. They have to divide ${h}×${w} maps evenly${p.shrink ? ", and be an even size to be halved" : ""}.`,
          fix: { kind: "set", key: "window", value: best, label: best ? `Use ${best}×${best} windows` : "Look at the whole picture" },
        };
      }
      return { out: { shape: [n(p, "filters"), h / step, w / step] } };
    },
    params: ([t], p) => {
      const [d, o] = [t.shape[0], n(p, "filters")];
      return 2 * d + denseParams(d, 3 * o) + denseParams(o, o) + 2 * o + denseParams(o, 4 * o) + denseParams(4 * o, o) + (d === o ? 0 : denseParams(d, o));
    },
    summary: (p) => `${p.filters} filters, ${n(p, "window") ? `${p.window}×${p.window} windows` : "whole picture"}${p.shrink ? ", halved" : ""}`,
    torch: (c) => ({ ...torchModule(c, `HieraBlock(${c.ins[0].shape[0]}, ${hiera(c)})`), helpers: ["hiera"] }),
    keras: (c) => ({ ...kerasLayer(c, `hiera_block(${hiera(c)})`), helpers: ["hiera"] }),
  },
  {
    type: "TiledPosition",
    stem: "place",
    label: "Window Position",
    category: "conv",
    slim: true,
    what: "Adds two learned maps: a coarse one stretched over the whole picture, and a small one repeated in every window.",
    why: "Windowed networks need to know both the place in the picture and the place in the window. One stretched map alone blurs the second when the picture size changes.",
    analogy: "A city name plus a house number, instead of one long number.",
    fields: [
      num("window", "Window", "Width of the small map. Use the same window as in the blocks that follow.", 1, 32),
      num("coarse", "Coarse map", "Width of the map that is stretched over the whole picture.", 1, 32),
    ],
    defaults: { window: 4, coarse: 4 },
    infer: ([t], p) => {
      const bad = need("Window Position", t, [3], MAPS);
      if (bad) return bad;
      const [, h, w] = t.shape;
      const fits = (s: number) => h % s === 0 && w % s === 0;
      if (fits(n(p, "window"))) return { out: { shape: t.shape } };
      const best = [...Array(n(p, "window")).keys()].reverse().find((s) => s > 0 && fits(s))!;
      return { error: `A small map of ${p.window}×${p.window} cannot be repeated evenly over ${h}×${w} maps.`, fix: { kind: "set", key: "window", value: best, label: `Use ${best}×${best}` } };
    },
    params: ([t], p) => t.shape[0] * (n(p, "window") ** 2 + n(p, "coarse") ** 2),
    summary: (p) => `${p.window}×${p.window} windows`,
    torch: (c) => ({ ...torchModule(c, `TiledPosition(${c.ins[0].shape[0]}, ${tiled(c)})`), helpers: ["tiled_position"] }),
    keras: (c) => ({ ...kerasLayer(c, `TiledPosition(${tiled(c)})`), helpers: ["tiled_position"] }),
  },
];
