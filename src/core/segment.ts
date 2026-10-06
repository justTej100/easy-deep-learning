import { convNorm, kerasLayer, n, need, num, torchModule, type EmitContext, type LayerDef } from "./kit";

/** Blocks of networks that say what is where in a picture. Their Python is in segmentCode.ts. */

const MAPS = "feature maps (channels×height×width)";
const FILTERS = num("filters", "Filters", "How many channels come out.", 1, 2048);

const both = (torchName: string, kerasName: string, helpers: string[], args: (c: EmitContext) => string): Pick<LayerDef, "torch" | "keras"> => ({
  torch: (c) => ({ ...torchModule(c, `${torchName}(${c.ins[0].shape[0]}, ${args(c)})`), helpers }),
  keras: (c) => ({ ...kerasLayer(c, `${kerasName}(${args(c)})`), helpers }),
});
const flag = (on: unknown, name: string) => (on ? `, ${name}=True` : "");

/** A 3×3 filter with a bias, then batch norm. */
const step = (i: number, o: number) => 9 * i * o + 3 * o;

export const SEGMENT_DEFS: LayerDef[] = [
  {
    type: "AtrousPyramid",
    stem: "atrous_pyramid",
    label: "Atrous Pyramid",
    category: "conv",
    what: "Looks at every spot at five scales side by side: the spot itself, three filters with growing gaps between their pixels, and the average of the whole picture.",
    why: "A filter with gaps sees far without extra weights and without shrinking the picture. Small things and large things are each caught by the lane that fits them.",
    analogy: "Looking at a scene through several zoom lenses at once.",
    fields: [
      FILTERS,
      num("gap", "First gap", "How far apart the pixels of the first spread filter are. The other two use 2 and 3 times this gap. DeepLab uses 6 on large pictures.", 1, 64),
      { kind: "toggle", key: "light", label: "Light filters", help: "Each spread filter first works on every channel alone, then mixes the channels. DeepLabV3+ does this to save weights." },
    ],
    defaults: { filters: 64, gap: 2, light: true },
    infer: ([t], p) => need("Atrous Pyramid", t, [3], MAPS) ?? { out: { shape: [n(p, "filters"), t.shape[1], t.shape[2]] } },
    params: ([t], p) => {
      const [i, o] = [t.shape[0], n(p, "filters")];
      const spread = p.light ? 9 * i + 2 * i + convNorm(i, o, 1) : convNorm(i, o, 3);
      return 2 * convNorm(i, o, 1) + 3 * spread + convNorm(5 * o, o, 1);
    },
    summary: (p) => `${p.filters} filters, gaps ${n(p, "gap")}, ${2 * n(p, "gap")}, ${3 * n(p, "gap")}`,
    ...both("AtrousPyramid", "atrous_pyramid", ["atrous_pyramid"], (c) => `${c.p.filters}, gap=${c.p.gap}${flag(c.p.light, "light")}`),
  },
  {
    type: "NestedUBlock",
    stem: "nested_u",
    label: "Nested U Block",
    category: "conv",
    what: "A whole small U-Net used as one block. It shrinks its maps step by step, grows them back, and adds the result to where it started.",
    why: "An ordinary block only sees a few pixels around each spot. This one sees a large part of the picture and still keeps the detail, and most of its work happens on small maps.",
    analogy: "A team inside a team, with its own quick overview meeting.",
    fields: [
      FILTERS,
      num("inner", "Inner filters", "How many channels are used inside the small U.", 1, 1024),
      num("levels", "Levels", "How deep the small U goes. U²-Net uses 7 at the start and 4 near the bottom.", 2, 8),
      { kind: "toggle", key: "gaps", label: "Gaps instead of pooling", help: "Keeps the maps at one size and spreads the filters out more at every level. Used where the picture is already small." },
    ],
    defaults: { filters: 32, inner: 16, levels: 4, gaps: false },
    infer: ([t], p) => {
      const bad = need("Nested U Block", t, [3], MAPS);
      if (bad) return bad;
      const [, h, w] = t.shape;
      const most = 2 + Math.ceil(Math.log2(Math.min(h, w)));
      if (!p.gaps && n(p, "levels") > most) return { error: `A ${h}×${w} picture cannot be halved ${n(p, "levels") - 2} times.`, fix: { kind: "set", key: "levels", value: most, label: `Use ${most} levels` } };
      return { out: { shape: [n(p, "filters"), h, w] } };
    },
    params: ([t], p) => {
      const [o, m, l] = [n(p, "filters"), n(p, "inner"), n(p, "levels")];
      return step(t.shape[0], o) + step(o, m) + (l - 1) * step(m, m) + (l - 2) * step(2 * m, m) + step(2 * m, o);
    },
    summary: (p) => `${p.filters} filters, ${p.levels} levels`,
    ...both("NestedUBlock", "nested_u_block", ["nested_u"], (c) => `${c.p.filters}, inner=${c.p.inner}, levels=${c.p.levels}${flag(c.p.gaps, "gaps")}`),
  },
  {
    type: "StripAttention",
    stem: "strip_attention",
    label: "Strip Attention",
    category: "conv",
    what: "Long thin filters, up to 21 pixels, look along rows and columns at three lengths. Their sum decides how much of every spot gets through. A small dense part follows.",
    why: "It reaches as far as attention often needs to, but costs only a few filters. Thin strips also fit thin things, such as poles and people standing far away.",
    analogy: "Scanning a street with long, narrow glances up, down and across.",
    fields: [num("ratio", "Widen by", "How much wider the dense part gets in the middle. SegNeXt uses 8 in early stages and 4 later.", 1, 16)],
    defaults: { ratio: 4 },
    infer: ([t]) => need("Strip Attention", t, [3], MAPS) ?? { out: { shape: t.shape } },
    params: ([t], p) => {
      const d = t.shape[0];
      const wide = d * n(p, "ratio");
      return 6 * d + 3 * (d * d + d) + (26 + 84) * d + 2 * d * wide + 11 * wide + d;
    },
    summary: (p) => `strips of 7, 11 and 21, ${p.ratio}× wider`,
    ...both("StripAttention", "strip_attention", ["strip_attention"], (c) => `ratio=${c.p.ratio}`),
  },
];
