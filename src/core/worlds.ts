import { denseParams, headsError, kerasLayer, last, n, need, num, torchModule, type EmitContext, type Fix, type Infer, type LayerDef } from "./kit";
import { HEADS } from "./llm";
import type { Tensor } from "./types";

/** Blocks for films and world models: they know which steps belong to the same frame. Their Python is in worldsCode.ts. */

const TILES = "a sequence of tiles (steps×features)";
const PATCHES: Fix = { kind: "insert", type: "PatchEmbed", label: "Add Patches before it" };
const LAYERS = num("layers", "Layers", "How many of these layers run in a row.", 1, 24);
const INNER = num("inner", "Inner size", "How wide the dense part gets in the middle.", 1, 8192);
const FRAMES = num("frames", "Frames", "How many frames the steps are split into. A single picture is cut into strips that stand in for frames.", 1, 256);

/** Largest number up to `most` that passes. */
const largest = (most: number, fits: (v: number) => boolean) => Array.from({ length: Math.max(0, most) }, (_, i) => most - i).find(fits);

function framed(label: string, t: Tensor, p: { frames: number }): Infer | null {
  const bad = need(label, t, [2], TILES, PATCHES);
  if (bad) return bad;
  const steps = t.shape[0];
  if (steps % p.frames === 0) return null;
  const best = largest(Math.min(p.frames, steps), (v) => steps % v === 0)!;
  return { error: `${label} cannot split ${steps} steps into ${p.frames} equal frames.`, fix: { kind: "set", key: "frames", value: best, label: `Use ${best} frame${best === 1 ? "" : "s"}` } };
}

const dense = (d: number, inner: number) => denseParams(d, inner) + denseParams(inner, d) + 2 * d;
const many = (count: unknown, word: string) => `${count} ${word}${Number(count) === 1 ? "" : "s"}`;
const spaceTime = (c: EmitContext) => `layers=${c.p.layers}, heads=${c.p.heads}, inner=${c.p.inner}, frames=${c.p.frames}, level=${c.p.level ? "True" : "False"}`;
const predictor = (c: EmitContext) => `layers=${c.p.layers}, heads=${c.p.heads}, size=${c.p.size}, inner=${c.p.inner}, frames=${c.p.frames}`;
const tubes = (c: EmitContext) => `layers=${c.p.layers}, heads=${c.p.heads}, inner=${c.p.inner}, frames=${c.p.frames}, columns=${c.p.columns}`;

export const WORLDS_DEFS: LayerDef[] = [
  {
    type: "SpaceTimeTransformer",
    stem: "space_time",
    label: "Space-Time Transformer",
    category: "sequence",
    what: "Tiles first look around inside their own frame, then back at the same spot in earlier frames. One dense part follows.",
    why: "If every tile looked at every tile of a film, the work would grow with the square of its length. Split in two, the part inside the frames only grows in step with it.",
    analogy: "Studying one photo at a time, then flipping through the stack to watch one corner change.",
    peeks: () => true,
    peekFix: { kind: "swap", type: "CausalAttention", label: "Use GPT-2 Attention instead" },
    fields: [LAYERS, HEADS, INNER, FRAMES, { kind: "toggle", key: "level", label: "Even out questions", help: "Brings questions and keys to the same size before comparing them. Genie does this in its largest part to keep training steady." }],
    defaults: { layers: 2, heads: 4, inner: 384, frames: 7, level: true },
    infer: ([t], p) => framed("Space-Time Transformer", t, { frames: n(p, "frames") }) ?? headsError("Space-Time Transformer", last(t.shape), n(p, "heads")) ?? { out: { shape: t.shape } },
    params: ([t], p) => {
      const d = last(t.shape);
      const look = 4 * (d * d + d) + 2 * d + (p.level ? (2 * d) / n(p, "heads") : 0);
      return n(p, "layers") * (2 * look + dense(d, n(p, "inner")));
    },
    summary: (p) => `${many(p.layers, "layer")}, ${many(p.frames, "frame")}`,
    torch: (c) => ({ ...torchModule(c, `SpaceTimeTransformer(${last(c.ins[0].shape)}, ${spaceTime(c)})`), helpers: ["space_time"] }),
    keras: (c) => ({ ...kerasLayer(c, `space_time_transformer(${spaceTime(c)})`), helpers: ["film_look", "space_time"] }),
  },
  {
    type: "FramePredictor",
    stem: "predictor",
    label: "Frame Predictor",
    category: "sequence",
    what: "Transformer layers in which a tile sees all of its own frame and all earlier frames, but never a later one.",
    why: "A frame happens all at once, so its tiles may look at each other. Later frames stay hidden, because guessing them is the job.",
    analogy: "Reading a comic page by page: you see the whole page, but not the next one.",
    peeks: () => true,
    peekFix: { kind: "swap", type: "CausalAttention", label: "Use GPT-2 Attention instead" },
    fields: [LAYERS, HEADS, num("size", "Size per head", "How many numbers each head compares. DINO-WM uses 64, however wide the steps are.", 1, 256), INNER, FRAMES],
    defaults: { layers: 2, heads: 4, size: 32, inner: 384, frames: 7 },
    infer: ([t], p) => framed("Frame Predictor", t, { frames: n(p, "frames") }) ?? { out: { shape: t.shape } },
    params: ([t], p) => {
      const [d, wide] = [last(t.shape), n(p, "heads") * n(p, "size")];
      return n(p, "layers") * (3 * d * wide + denseParams(wide, d) + 2 * d + dense(d, n(p, "inner")));
    },
    summary: (p) => `${many(p.layers, "layer")}, ${many(p.frames, "frame")}`,
    torch: (c) => ({ ...torchModule(c, `FramePredictor(${c.ins[0].shape.join(", ")}, ${predictor(c)})`), helpers: ["frame_predictor"] }),
    keras: (c) => ({ ...kerasLayer(c, `frame_predictor(${predictor(c)})`), helpers: ["film_look", "frame_predictor"] }),
  },
  {
    type: "VideoRotary",
    stem: "video",
    label: "Video Rotary Transformer",
    category: "sequence",
    what: "Transformer layers in which every tile sees every tile of the film. A third of each head turns with the frame, a third with the row and a third with the column.",
    why: "The turning shows two tiles how far apart they are in time, height and width. Nothing has to be learned for it.",
    analogy: "Giving every tile a floor, a street and a house number.",
    peeks: () => true,
    peekFix: { kind: "swap", type: "CausalAttention", label: "Use GPT-2 Attention instead" },
    fields: [LAYERS, HEADS, INNER, FRAMES, num("columns", "Tiles per row", "How many tiles sit next to each other in a frame.", 1, 256)],
    defaults: { layers: 2, heads: 4, inner: 384, frames: 1, columns: 7 },
    infer: ([t], p) => {
      const bad = framed("Video Rotary Transformer", t, { frames: n(p, "frames") });
      if (bad) return bad;
      const [steps, d] = t.shape;
      const tiles = steps / n(p, "frames");
      if (tiles % n(p, "columns")) {
        const best = largest(Math.min(tiles, n(p, "columns")), (v) => tiles % v === 0)!;
        return { error: `Each frame has ${tiles} tiles, and they do not fill rows of ${p.columns}.`, fix: { kind: "set", key: "columns", value: best, label: `Use ${best} per row` } };
      }
      const fits = (h: number) => d % (2 * h) === 0 && d / h >= 6;
      if (fits(n(p, "heads"))) return { out: { shape: t.shape } };
      const best = largest(n(p, "heads"), fits);
      return {
        error: `Time, height and width each turn at least one pair of numbers, so every head needs an even size of 6 or more. Here ${d} features and ${many(p.heads, "head")} give ${Number((d / n(p, "heads")).toFixed(2))}.`,
        fix: best ? { kind: "set", key: "heads", value: best, label: `Use ${many(best, "head")}` } : undefined,
      };
    },
    params: ([t], p) => n(p, "layers") * (4 * (last(t.shape) ** 2 + last(t.shape)) + 2 * last(t.shape) + dense(last(t.shape), n(p, "inner"))),
    summary: (p) => `${many(p.layers, "layer")}, ${many(p.frames, "frame")}`,
    torch: (c) => ({ ...torchModule(c, `VideoTransformer(${c.ins[0].shape.join(", ")}, ${tubes(c)})`), helpers: ["spin", "video_rotary"] }),
    keras: (c) => ({ ...kerasLayer(c, `video_transformer(${tubes(c)})`), helpers: ["spin", "film_look", "video_rotary"] }),
  },
];
