import { convNorm, denseParams, kerasLayer, n, need, num, torchModule, type EmitContext, type Field, type Infer, type LayerDef } from "./kit";
import type { Params, Tensor } from "./types";

/** Blocks of well-known picture networks: many sizes at once, very large filters, and cheap ways to look far. */

const MAPS = "feature maps (channels×height×width)";
const FILTERS = num("filters", "Filters", "How many channels come out.", 1, 2048);
const STRIDE = num("stride", "Step", "How far the filter moves. 2 halves the image.", 1, 4);
const sizes = (key: string, label: string, help: string, values: string[]): Field => ({ kind: "select", key, label, help, options: values.map((value) => ({ value, label: value === "0" ? "None" : `${value}×${value}` })) });

const flag = (v: unknown) => (v ? "True" : "False");
const code = (torchName: string, kerasName: string, helpers: string[], args: (c: EmitContext) => string): Pick<LayerDef, "torch" | "keras"> => ({
  torch: (c) => ({ ...torchModule(c, `${torchName}(${[c.ins[0].shape[0], args(c)].filter(Boolean).join(", ")})`), helpers }),
  keras: (c) => ({ ...kerasLayer(c, `${kerasName}(${args(c)})`), helpers }),
});

const resized = (t: Tensor, p: Params): Infer => ({ out: { shape: [n(p, "filters"), ...t.shape.slice(1).map((s) => Math.ceil(s / n(p, "stride")))] } });
const matched = (t: Tensor, p: Params) => t.shape[0] === p.filters && p.stride === 1;
/** The 1×1 filters on the shortcut, needed only when the size changes. */
const shortcut = (t: Tensor, p: Params) => (matched(t, p) ? 0 : convNorm(t.shape[0], n(p, "filters"), 1));
const sized = (p: Params) => `${p.filters} filters${p.stride === 1 ? "" : `, step ${p.stride}`}`;

/** Res2Net-50 has pieces of 26 channels when 256 come out. */
const piece = (p: Params) => Math.max(1, Math.floor((n(p, "filters") * 26) / (64 * n(p, "parts"))));
const halfOf = (p: Params) => Math.max(1, Math.floor(n(p, "filters") / 2));
const summaryOf = (p: Params) => Math.max(32, Math.floor(halfOf(p) / 16));
const quarter = (p: Params) => Math.max(1, Math.floor(n(p, "filters") / 4));
/** More channels, more neighbors. Always odd. */
const neighbors = (channels: number) => {
  const near = Math.floor((Math.log2(channels) + 1) / 2);
  return near % 2 ? near : near + 1;
};
const squeezeTo = (wide: number) => Math.max(8, Math.floor(wide / 32));

export const BACKBONES_DEFS: LayerDef[] = [
  {
    type: "Res2NetBlock",
    stem: "res2net",
    label: "Res2Net Block",
    category: "conv",
    what: "Cuts the channels into pieces and filters them one after another. Each piece also gets the result of the one before.",
    why: "The last piece has been through several filters and the first through none, so one block sees small and large things at once.",
    analogy: "A relay team where every runner adds a note to the baton.",
    fields: [FILTERS, STRIDE, num("parts", "Pieces", "How many pieces the channels are cut into. More pieces see more sizes. The paper uses 4.", 2, 8)],
    defaults: { filters: 64, stride: 1, parts: 4 },
    infer: ([t], p) => need("Res2Net Block", t, [3], MAPS) ?? resized(t, p),
    params: ([t], p) => {
      const [w, parts, o] = [piece(p), n(p, "parts"), n(p, "filters")];
      return convNorm(t.shape[0], w * parts, 1) + (parts - 1) * convNorm(w, w, 3) + convNorm(w * parts, o, 1) + shortcut(t, p);
    },
    summary: sized,
    ...code("Res2NetBlock", "res2net_block", ["squeeze", "res2net"], (c) => `${c.p.filters}, stride=${c.p.stride}, parts=${c.p.parts}, piece=${piece(c.p)}`),
  },
  {
    type: "SelectiveKernel",
    stem: "selective",
    label: "Selective Kernel",
    category: "conv",
    what: "Filters the picture at several sizes, then decides for every channel how much of each size to use.",
    why: "The best filter size depends on how large the object is. Here the picture itself decides.",
    analogy: "A photographer who picks the lens after looking at the scene.",
    fields: [FILTERS, STRIDE, num("groups", "Groups", "Splits each filter into parallel paths, which saves weights. The paper uses 32.", 1, 64), num("paths", "Filter sizes", "2 means 3×3 and 5×5. Every further one looks two pixels wider.", 2, 4)],
    defaults: { filters: 64, stride: 1, groups: 8, paths: 2 },
    infer: ([t], p) => {
      const bad = need("Selective Kernel", t, [3], MAPS);
      if (bad) return bad;
      if (halfOf(p) % n(p, "groups")) return { error: `The middle has ${halfOf(p)} channels, which cannot be split into ${p.groups} groups.`, fix: { kind: "set", key: "groups", value: 1, label: "Use one group" } };
      return resized(t, p);
    },
    params: ([t], p) => {
      const [w, small, paths, o] = [halfOf(p), summaryOf(p), n(p, "paths"), n(p, "filters")];
      return convNorm(t.shape[0], w, 1) + paths * ((9 * w * w) / n(p, "groups") + 2 * w) + convNorm(w, small, 1) + paths * denseParams(small, w) + convNorm(w, o, 1) + shortcut(t, p);
    },
    summary: sized,
    ...code("SelectiveKernel", "selective_kernel", ["squeeze", "selective"], (c) => `${c.p.filters}, stride=${c.p.stride}, groups=${c.p.groups}, paths=${c.p.paths}, small=${summaryOf(c.p)}`),
  },
  {
    type: "ECABlock",
    stem: "eca",
    label: "ECA Block",
    category: "conv",
    what: "A residual block that turns channels up or down. Each channel is set by its own average and those of a few neighbors.",
    why: "It does the job of squeeze and excite with 3 to 7 weights instead of thousands.",
    analogy: "Setting your volume by listening to the people next to you, not to the whole choir.",
    fields: [
      FILTERS,
      STRIDE,
      { kind: "select", key: "style", label: "Style", help: "Basic is used in ResNet-18. Bottleneck narrows, filters, then widens, as in ResNet-50.", options: [{ value: "basic", label: "Basic (two 3×3)" }, { value: "bottleneck", label: "Bottleneck (1×1, 3×3, 1×1)" }] },
    ],
    defaults: { filters: 32, stride: 1, style: "basic" },
    infer: ([t], p) => need("ECA Block", t, [3], MAPS) ?? resized(t, p),
    params: ([t], p) => {
      const [i, o, w] = [t.shape[0], n(p, "filters"), quarter(p)];
      const main = p.style === "bottleneck" ? convNorm(i, w, 1) + convNorm(w, w, 3) + convNorm(w, o, 1) : convNorm(i, o, 3) + convNorm(o, o, 3);
      return main + neighbors(o) + shortcut(t, p);
    },
    summary: sized,
    ...code("ECABlock", "eca_block", ["squeeze", "eca"], (c) => `${c.p.filters}, stride=${c.p.stride}, style="${c.p.style}", near=${neighbors(n(c.p, "filters"))}`),
  },
  {
    type: "CoordBlock",
    stem: "coord",
    label: "Coordinate Attention Block",
    category: "conv",
    what: "Widens, filters each channel, then turns every row and every column up or down before narrowing again.",
    why: "Squeeze and excite only knows what is in the picture. Rows and columns also tell where it is.",
    analogy: "Finding a seat by its row and number.",
    fields: [FILTERS, num("expand", "Widen by", "How many times wider it gets inside.", 2, 10), STRIDE],
    defaults: { filters: 32, expand: 6, stride: 1 },
    infer: ([t], p) => need("Coordinate Attention Block", t, [3], MAPS) ?? resized(t, p),
    params: ([t], p) => {
      const wide = t.shape[0] * n(p, "expand");
      const small = squeezeTo(wide);
      return convNorm(t.shape[0], wide, 1) + 9 * wide + 2 * wide + denseParams(wide, small) + 2 * small + 2 * denseParams(small, wide) + convNorm(wide, n(p, "filters"), 1);
    },
    summary: (p) => `${p.filters} filters, ${p.expand}× wide${p.stride === 1 ? "" : `, step ${p.stride}`}`,
    ...code("CoordBlock", "coord_block", ["squeeze", "coord"], (c) => `${c.p.filters}, expand=${c.p.expand}, stride=${c.p.stride}, small=${squeezeTo(c.ins[0].shape[0] * n(c.p, "expand"))}`),
  },
  {
    type: "RepLKBlock",
    stem: "replk",
    label: "RepLK Block",
    category: "conv",
    what: "Filters each channel with one very large square, up to 31×31, then mixes the channels.",
    why: "A few huge filters see further than a tall stack of small ones. A 5×5 filter next to it helps with training.",
    analogy: "Stepping back to see the whole painting instead of moving a magnifying glass over it.",
    fields: [sizes("kernel", "Filter size", "Width of the large square.", ["7", "9", "13", "21", "27", "29", "31"]), { kind: "toggle", key: "small", label: "Small filter alongside", help: "Adds a 5×5 filter during training. It can be merged into the large one afterwards." }],
    defaults: { kernel: "13", small: true },
    infer: ([t]) => need("RepLK Block", t, [3], MAPS) ?? { out: { shape: t.shape } },
    params: ([t], p) => {
      const d = t.shape[0];
      const filters = d * n(p, "kernel") ** 2 + 2 * d + (p.small ? 27 * d : 0);
      return 4 * d + 2 * convNorm(d, d, 1) + filters + convNorm(d, 4 * d, 1) + convNorm(4 * d, d, 1);
    },
    summary: (p) => `${p.kernel}×${p.kernel}`,
    ...code("RepLKBlock", "replk_block", ["squeeze", "replk"], (c) => `kernel=${c.p.kernel}, small=${flag(c.p.small)}`),
  },
  {
    type: "LargeKernelAttention",
    stem: "large_kernel",
    label: "Large Kernel Attention",
    category: "conv",
    what: "Gathers a 21×21 area with cheap filters, and multiplies every pixel by what it found.",
    why: "A 5×5 filter, a 7×7 filter with gaps and a 1×1 filter reach as far as one large filter, with far fewer weights.",
    analogy: "Reading every third word of a page to decide which sentence matters.",
    fields: [num("ratio", "Widen by", "How much wider the dense part gets inside. The paper uses 8 for early layers and 4 for later ones.", 1, 8)],
    defaults: { ratio: 4 },
    infer: ([t]) => need("Large Kernel Attention", t, [3], MAPS) ?? { out: { shape: t.shape } },
    params: ([t], p) => {
      const [d, wide] = [t.shape[0], t.shape[0] * n(p, "ratio")];
      return 6 * d + 3 * denseParams(d, d) + 26 * d + 50 * d + denseParams(d, wide) + 10 * wide + denseParams(wide, d);
    },
    summary: (p) => `${p.ratio}× wide`,
    ...code("LargeKernelBlock", "large_kernel_block", ["volume", "large_kernel"], (c) => `ratio=${c.p.ratio}`),
  },
  {
    type: "InceptionNeXtBlock",
    stem: "inception_next",
    label: "InceptionNeXt Block",
    category: "conv",
    what: "Gives an eighth of the channels a small square filter, an eighth a wide strip, an eighth a tall strip, and leaves the rest alone.",
    why: "Large square filters are slow on graphics cards. Two thin strips reach as far for much less work.",
    analogy: "Checking one row and one column of a crossword instead of the whole grid.",
    fields: [sizes("band", "Strip length", "How long the wide and the tall strip are. The paper uses 11.", ["7", "11", "15", "21"]), num("ratio", "Widen by", "How much wider the dense part gets inside. The paper uses 4.", 1, 8)],
    defaults: { band: "11", ratio: 4 },
    infer: ([t]) => {
      const bad = need("InceptionNeXt Block", t, [3], MAPS);
      if (bad) return bad;
      return t.shape[0] < 8 ? { error: `It gives an eighth of the channels to each filter, so it needs at least 8 channels, but it is receiving ${t.shape[0]}.` } : { out: { shape: t.shape } };
    },
    params: ([t], p) => {
      const [d, wide, part] = [t.shape[0], t.shape[0] * n(p, "ratio"), Math.floor(t.shape[0] / 8)];
      return 10 * part + 2 * part * (n(p, "band") + 1) + 2 * d + denseParams(d, wide) + denseParams(wide, d) + d;
    },
    summary: (p) => `strips of ${p.band}`,
    ...code("InceptionNeXtBlock", "inception_next_block", ["volume", "inception_next"], (c) => `band=${c.p.band}, ratio=${c.p.ratio}`),
  },
  {
    type: "UniversalBottleneck",
    stem: "universal",
    label: "Universal Bottleneck",
    category: "conv",
    what: "Widens the channels and narrows them again, with room for a filter before and a filter in the middle.",
    why: "Both filters can be left out, so one block covers four older designs. A search then picks the fastest mix for a phone.",
    analogy: "A tool handle that takes different heads.",
    fields: [
      FILTERS,
      num("expand", "Widen by", "How many times wider it gets inside.", 1, 10),
      sizes("start", "Filter at the start", "One filter per channel, before widening.", ["0", "3", "5"]),
      sizes("middle", "Filter in the middle", "One filter per channel, while wide.", ["0", "3", "5"]),
      STRIDE,
    ],
    defaults: { filters: 32, expand: 4, start: "3", middle: "3", stride: 1 },
    infer: ([t], p) => {
      const bad = need("Universal Bottleneck", t, [3], MAPS);
      if (bad) return bad;
      if (p.stride !== 1 && !n(p, "start") && !n(p, "middle")) return { error: "Only a filter can take larger steps, and both are turned off.", fix: { kind: "set", key: "middle", value: "3", label: "Add a 3×3 filter in the middle" } };
      return resized(t, p);
    },
    params: ([t], p) => {
      const [i, wide, a, b] = [t.shape[0], t.shape[0] * n(p, "expand"), n(p, "start"), n(p, "middle")];
      return (a ? i * a * a + 2 * i : 0) + convNorm(i, wide, 1) + (b ? wide * b * b + 2 * wide : 0) + convNorm(wide, n(p, "filters"), 1);
    },
    summary: (p) => `${p.filters} filters, ${p.expand}× wide${p.stride === 1 ? "" : `, step ${p.stride}`}`,
    ...code("UniversalBottleneck", "universal_bottleneck", ["squeeze", "universal"], (c) => `${c.p.filters}, expand=${c.p.expand}, start=${c.p.start}, middle=${c.p.middle}, stride=${c.p.stride}`),
  },
  {
    type: "NonLocal",
    stem: "non_local",
    label: "Non-local Block",
    category: "conv",
    what: "Compares every spot with all others and adds what it finds in similar places.",
    why: "A filter only sees its surroundings. This connects two far corners of a picture in one step.",
    analogy: "Asking the whole room instead of only the people next to you.",
    fields: [{ kind: "toggle", key: "fewer", label: "Compare with fewer spots", help: "Shrinks the picture that is looked at to half its height and width. That saves three quarters of the comparing." }],
    defaults: { fewer: true },
    infer: ([t], p) => {
      const bad = need("Non-local Block", t, [3], MAPS);
      if (bad) return bad;
      if (p.fewer && Math.min(t.shape[1], t.shape[2]) < 2) return { error: "The picture is too small to shrink it any further.", fix: { kind: "set", key: "fewer", value: false, label: "Compare with every spot" } };
      return { out: { shape: t.shape } };
    },
    params: ([t]) => {
      const [d, small] = [t.shape[0], Math.max(1, Math.floor(t.shape[0] / 2))];
      return 3 * denseParams(d, small) + denseParams(small, d) + 2 * d;
    },
    summary: (p) => (p.fewer ? "every fourth spot" : "every spot"),
    ...code("NonLocal", "non_local", ["non_local"], (c) => `fewer=${flag(c.p.fewer)}`),
  },
];
