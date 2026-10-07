import { denseParams, kerasLayer, n, need, num, torchModule, type EmitContext, type Field, type Infer, type LayerDef } from "./kit";
import { HEADS, shareError } from "./llm";
import type { Params, Tensor } from "./types";

/** Vision transformers that work in stages: large maps first, small ones later. Their Python is in pyramidsCode.ts. */

const MAPS = "feature maps (channels×height×width)";
const FILTERS = num("filters", "Filters", "How many channels come out.", 1, 2048);
const LAYERS = num("layers", "Layers", "How many of these blocks run in a row.", 1, 24);
const STEP = num("stride", "Step", "How far the first filter moves. 2 halves the image.", 1, 8);
const sizes = (...list: number[]): Field => ({
  kind: "select",
  key: "kernel",
  label: "Filter size",
  help: "Size of the first filter. When it is larger than its step, neighboring tiles overlap.",
  options: list.map((k) => ({ value: String(k), label: `${k}×${k}` })),
});

/** Attention, its dense part and both norms, all with a bias. */
const block = (d: number, inner: number) => 4 * (d * d + d) + denseParams(d, inner) + denseParams(inner, d) + 4 * d;
/** The first filters and the norm after them. */
const shrinking = (t: Tensor, d: number, k: number) => t.shape[0] * d * k * k + d + 2 * d;
const layersOf = (p: Params) => `${p.filters} filters, ${p.layers} layer${p.layers === 1 ? "" : "s"}`;

/** Height and width after the first filters. Odd filters are padded, even ones are not. */
const after = (t: Tensor, k: number, s: number) => [t.shape[1], t.shape[2]].map((size) => (k % 2 ? Math.ceil(size / s) : Math.floor((size - k) / s) + 1));

const code = (torchName: string, kerasName: string, torch: string[], keras: string[], args: (c: EmitContext) => string, size = false): Pick<LayerDef, "torch" | "keras"> => ({
  torch: (c) => ({ ...torchModule(c, `${torchName}(${c.ins[0].shape[0]}, ${args(c)}${size ? `, size=(${c.outShape[1]}, ${c.outShape[2]})` : ""})`), helpers: torch }),
  // "layers" is the name of the Keras module there
  keras: (c) => ({ ...kerasLayer(c, `${kerasName}(${args(c).replace("layers=", "layers_in_row=")})`), helpers: ["attend", ...keras] }),
});

/** Windows and stripes must cover the maps exactly. */
function coverError(key: string, word: string, [h, w]: number[], size: number): Infer | null {
  if (h % size === 0 && w % size === 0) return null;
  let best = Math.min(size, h, w);
  while (h % best || w % best) best--;
  return { error: `The maps are ${h}×${w} here, and ${word} ${size} wide do not cover them evenly.`, fix: { kind: "set", key, value: best, label: `Use ${best}` } };
}

export const PYRAMIDS_DEFS: LayerDef[] = [
  {
    type: "PVTStage",
    stem: "pvt",
    label: "PVT Stage",
    category: "conv",
    what: "Cuts the maps into tiles, adds a learned place to each, then runs attention in which every tile looks at a smaller copy of the maps.",
    why: "A few of these in a row give maps at several sizes, like a convolution network. The smaller copy keeps attention affordable while the maps are still large.",
    analogy: "Reading a city street by street, with a small overview map in your other hand.",
    fields: [
      FILTERS,
      HEADS,
      num("shrink", "Shrink the copy by", "How many times smaller the copy is on each side. 1 looks at every tile.", 1, 16),
      LAYERS,
      num("patch", "Tile size", "Width of a tile in pixels. 2 halves the image.", 1, 16),
      num("ratio", "Expansion", "How many times wider the dense part gets in the middle.", 1, 8),
    ],
    defaults: { filters: 32, heads: 1, shrink: 4, layers: 2, patch: 2, ratio: 4 },
    infer: ([t], p) => {
      const bad = need("PVT Stage", t, [3], MAPS) ?? shareError("PVT Stage", n(p, "filters"), n(p, "heads"), "heads", "heads");
      if (bad) return bad;
      const side = Math.min(t.shape[1], t.shape[2]);
      if (n(p, "patch") > side) return { error: `A tile of ${p.patch}×${p.patch} does not fit in ${t.shape[1]}×${t.shape[2]} maps.`, fix: { kind: "set", key: "patch", value: side, label: `Use ${side}` } };
      const [h, w] = [t.shape[1], t.shape[2]].map((s) => Math.floor(s / n(p, "patch")));
      const most = Math.min(h, w);
      if (n(p, "shrink") > most) return { error: `The maps are only ${h}×${w} here, so a copy ${p.shrink} times smaller would be empty.`, fix: { kind: "set", key: "shrink", value: most, label: `Use ${most}` } };
      return { out: { shape: [n(p, "filters"), h, w] } };
    },
    params: ([t], p) => {
      const [d, s, patch] = [n(p, "filters"), n(p, "shrink"), n(p, "patch")];
      const places = d * Math.floor(t.shape[1] / patch) * Math.floor(t.shape[2] / patch);
      return shrinking(t, d, patch) + places + n(p, "layers") * (block(d, d * n(p, "ratio")) + (s > 1 ? d * d * s * s + 3 * d : 0));
    },
    summary: layersOf,
    ...code("PVTStage", "pvt_stage", ["pyramid_look", "pvt_stage"], ["learned_position", "pyramid_dense", "pvt_stage"], (c) => `${c.p.filters}, patch=${c.p.patch}, heads=${c.p.heads}, shrink=${c.p.shrink}, layers=${c.p.layers}, ratio=${c.p.ratio}`, true),
  },
  {
    type: "CvTStage",
    stem: "cvt",
    label: "CvT Stage",
    category: "conv",
    what: "Shrinks the maps with overlapping filters, then runs attention whose questions, keys and values each pass through a small filter first.",
    why: "The small filters let every spot know its neighbors before it looks around. They also tell it where it is, so no table of positions is needed.",
    analogy: "Asking your neighbors first, so that you bring a better question to the big meeting.",
    fields: [FILTERS, HEADS, LAYERS, STEP, sizes(1, 3, 5, 7), num("skip", "Thin out by", "Step of the filters that make keys and values. 2 leaves a quarter of the spots to compare with, 1 keeps them all.", 1, 4)],
    defaults: { filters: 64, heads: 1, layers: 1, stride: 2, kernel: "3", skip: 2 },
    infer: ([t], p) => {
      const bad = need("CvT Stage", t, [3], MAPS) ?? shareError("CvT Stage", n(p, "filters"), n(p, "heads"), "heads", "heads");
      return bad ?? { out: { shape: [n(p, "filters"), ...after(t, n(p, "kernel"), n(p, "stride"))] } };
    },
    params: ([t], p) => {
      const d = n(p, "filters");
      return shrinking(t, d, n(p, "kernel")) + n(p, "layers") * (block(d, 4 * d) + 3 * (9 * d + 2 * d));
    },
    summary: layersOf,
    ...code("CvTStage", "cvt_stage", ["squeeze", "pyramid_look", "cvt_stage"], ["pyramid_dense", "cvt_stage"], (c) => `${c.p.filters}, kernel=${c.p.kernel}, stride=${c.p.stride}, heads=${c.p.heads}, skip=${c.p.skip}, layers=${c.p.layers}`),
  },
  {
    type: "CSWinStage",
    stem: "cswin",
    label: "CSWin Stage",
    category: "conv",
    what: "Shrinks the maps, then runs attention inside long stripes. Half of the heads look up and down, the other half left and right.",
    why: "Together the two stripes form a cross through every spot. After two blocks, any spot can have heard from any other, without comparing everything with everything.",
    analogy: "A rook in chess: along the row and the column, any square is two moves away.",
    fields: [
      FILTERS,
      num("heads", "Heads each way", "This many heads look up and down, and as many look left and right.", 1, 16),
      num("stripe", "Stripe width", "How many pixels wide each stripe is. As wide as the maps means every spot sees every other.", 1, 16),
      LAYERS,
      STEP,
      sizes(1, 3, 5, 7),
    ],
    defaults: { filters: 64, heads: 1, stripe: 2, layers: 1, stride: 2, kernel: "3" },
    infer: ([t], p) => {
      const bad = need("CSWin Stage", t, [3], MAPS);
      if (bad) return bad;
      const [d, heads] = [n(p, "filters"), n(p, "heads")];
      if (d % 2) return { error: `CSWin Stage gives half of the channels to each direction, and ${d} is odd.`, fix: { kind: "set", key: "filters", value: d + 1, label: `Use ${d + 1} filters` } };
      const size = after(t, n(p, "kernel"), n(p, "stride"));
      return shareError("CSWin Stage", d / 2, heads, "heads", "heads each way") ?? coverError("stripe", "stripes", size, n(p, "stripe")) ?? { out: { shape: [d, ...size] } };
    },
    params: ([t], p) => {
      const d = n(p, "filters");
      return shrinking(t, d, n(p, "kernel")) + n(p, "layers") * (block(d, 4 * d) + 10 * d);
    },
    summary: (p) => `${p.filters} filters, stripes ${p.stripe} wide`,
    ...code("CSWinStage", "cswin_stage", ["pyramid_look", "pyramid_tiles", "cswin_stage"], ["pyramid_dense", "pyramid_tiles", "cswin_stage"], (c) => `${c.p.filters}, kernel=${c.p.kernel}, stride=${c.p.stride}, heads=${c.p.heads}, stripe=${c.p.stripe}, layers=${c.p.layers}`, true),
  },
  {
    type: "DaViTStage",
    stem: "davit",
    label: "DaViT Stage",
    category: "conv",
    what: "Shrinks the maps, then takes turns: first the spots inside each window look at each other, then the channels do.",
    why: "Every channel covers the whole picture. When channels compare notes, news from far away travels at once, and the cost grows only as fast as the picture.",
    analogy: "First each street meets, then the postal service, the police and the schools of the whole city do.",
    fields: [FILTERS, HEADS, num("window", "Window", "Width of each window in pixels.", 1, 16), LAYERS, STEP, sizes(2, 3, 5, 7)],
    defaults: { filters: 64, heads: 2, window: 4, layers: 1, stride: 2, kernel: "2" },
    infer: ([t], p) => {
      const bad = need("DaViT Stage", t, [3], MAPS) ?? shareError("DaViT Stage", n(p, "filters"), n(p, "heads"), "heads", "heads");
      if (bad) return bad;
      const size = after(t, n(p, "kernel"), n(p, "stride"));
      if (Math.min(...size) < 1) return { error: `The first filter does not fit in ${t.shape[1]}×${t.shape[2]} maps.`, fix: { kind: "set", key: "kernel", value: "3", label: "Use 3×3 filters" } };
      return coverError("window", "windows", size, n(p, "window")) ?? { out: { shape: [n(p, "filters"), ...size] } };
    },
    params: ([t], p) => {
      const d = n(p, "filters");
      return shrinking(t, d, n(p, "kernel")) + n(p, "layers") * 2 * (block(d, 4 * d) + 2 * 10 * d);
    },
    summary: (p) => `${p.filters} filters, ${p.window}×${p.window} windows`,
    ...code("DaViTStage", "davit_stage", ["pyramid_look", "pyramid_tiles", "davit_stage"], ["pyramid_dense", "pyramid_tiles", "davit_stage"], (c) => `${c.p.filters}, kernel=${c.p.kernel}, stride=${c.p.stride}, heads=${c.p.heads}, window=${c.p.window}, layers=${c.p.layers}`),
  },
];
