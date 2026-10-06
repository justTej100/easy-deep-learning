import { convNorm, denseParams, fmt, kerasLayer, n, need, num, torchModule, type EmitContext, type Infer, type LayerDef } from "./kit";
import type { Params } from "./types";

/** Blocks of the classics family: filters without batch norm, several resolutions at once, and very large filters. */

const MAPS = "feature maps (channels×height×width)";
const code = (torchName: string, kerasName: string, torchHelpers: string[], kerasHelpers: string[], args: (c: EmitContext) => string): Pick<LayerDef, "torch" | "keras"> => ({
  torch: (c) => ({ ...torchModule(c, `${torchName}(${c.ins[0].shape[0]}, ${args(c)})`), helpers: torchHelpers }),
  keras: (c) => ({ ...kerasLayer(c, `${kerasName}(${args(c)})`), helpers: kerasHelpers }),
});

/** A filter with standardized weights has a bias and a volume per channel on top. */
const scaledConv = (i: number, o: number, k: number, groups = 1) => (i * o * k * k) / groups + 2 * o;
/** NFNet fixes how many channels share a group, not how many groups there are. */
const middleOf = (p: Params) => {
  const [middle, share] = [Math.max(1, Math.floor(n(p, "filters") / 2)), n(p, "share")];
  const groups = Math.max(1, Math.floor(middle / share));
  return { groups, middle: middle < share ? middle : groups * share };
};

/** One round of HRNet: every size is filtered on its own, then each gets the sum of all. */
export const exchangeParams = (width: number, count: number, blocks: number, outputs = count) => {
  const size = (j: number) => width * 2 ** j;
  let total = 0;
  for (let j = 0; j < count; j++) {
    total += 2 * blocks * convNorm(size(j), size(j), 3);
    for (let i = 0; i < outputs; i++) {
      if (j > i) total += convNorm(size(j), size(i), 1);
      if (j < i) total += (i - j - 1) * convNorm(size(j), size(j), 3) + convNorm(size(j), size(i), 3);
    }
  }
  return total;
};
/** Filters that start each new size. */
export const enterParams = (inputs: number, width: number, branches: number) => {
  let total = convNorm(inputs, width, 3);
  for (let i = 1; i < branches; i++) total += convNorm(i === 1 ? inputs : width * 2 ** (i - 1), width * 2 ** i, 3);
  return total;
};

/** Small filters with gaps that train next to the large one: [size, gap], from the official code. */
const GAPS: Record<string, Array<[number, number]>> = {
  "3": [],
  "7": [[5, 1], [3, 2], [3, 3]],
  "9": [[5, 1], [5, 2], [3, 3], [3, 4]],
  "11": [[5, 1], [5, 2], [3, 3], [3, 4], [3, 5]],
  "13": [[5, 1], [7, 2], [3, 3], [3, 4], [3, 5]],
  "15": [[5, 1], [7, 2], [3, 3], [3, 5], [3, 7]],
  "17": [[5, 1], [9, 2], [3, 4], [3, 5], [3, 7]],
};
const gapsOf = (p: Params) => GAPS[String(p.kernel)] ?? [];
const quarter = (d: number) => Math.max(1, Math.floor(d / 4));

export const CLASSICS_DEFS: LayerDef[] = [
  {
    type: "NormFreeStage",
    stem: "norm_free",
    label: "Norm-free Stage",
    category: "conv",
    what: "Residual blocks without any batch norm. The filters keep their own weights at a steady size instead.",
    why: "Batch norm makes every picture depend on the others in its batch. Here each picture is handled on its own.",
    analogy: "Tuning the instrument itself instead of turning the speaker up and down for every song.",
    fields: [
      num("filters", "Filters", "How many channels come out.", 4, 3072),
      num("layers", "Blocks", "How many blocks in a row.", 1, 24),
      num("stride", "Step", "How far the filter of the first block moves. 2 halves the image.", 1, 4),
      num("share", "Channels per group", "The 3×3 filters only mix channels within a group. The paper uses 128.", 1, 256),
    ],
    defaults: { filters: 64, layers: 2, stride: 1, share: 32 },
    infer: ([t], p) => need("Norm-free Stage", t, [3], MAPS) ?? { out: { shape: [n(p, "filters"), ...t.shape.slice(1).map((s) => Math.ceil(s / n(p, "stride")))] } },
    params: ([t], p) => {
      const o = n(p, "filters");
      const { groups, middle } = middleOf(p);
      const small = Math.floor(o / 2);
      const block = (i: number) => scaledConv(i, middle, 1) + 2 * scaledConv(middle, middle, 3, groups) + scaledConv(middle, o, 1) + denseParams(o, small) + denseParams(small, o) + 1;
      const shortcut = t.shape[0] === o && p.stride === 1 ? 0 : scaledConv(t.shape[0], o, 1);
      return block(t.shape[0]) + (n(p, "layers") - 1) * block(o) + shortcut;
    },
    summary: (p) => `${p.layers} block${p.layers === 1 ? "" : "s"}, ${p.filters} filters${p.stride === 1 ? "" : `, step ${p.stride}`}`,
    ...code("NormFreeStage", "norm_free_stage", ["norm_free"], ["norm_free"], (c) => {
      const { groups, middle } = middleOf(c.p);
      return `${c.p.filters}, depth=${c.p.layers}, stride=${c.p.stride}, middle=${middle}, groups=${groups}`;
    }),
  },
  {
    type: "HighResolution",
    stem: "high_resolution",
    label: "High-Resolution Body",
    category: "conv",
    what: "Keeps the picture at full size all the way, with smaller copies next to it. All sizes trade what they find again and again.",
    why: "Most networks shrink the picture and lose where things are. Here the sharp copy is never given up.",
    analogy: "A team where one member keeps the detailed map and others keep the overview, and they talk all the time.",
    fields: [
      num("width", "Filters at full size", "Each smaller copy has twice as many as the one before it.", 2, 128),
      num("branches", "Sizes", "How many sizes run side by side. Each is half as large as the one before it. The paper uses 4.", 2, 4),
      num("blocks", "Blocks before a trade", "How many residual blocks each size gets before they trade. The paper uses 4.", 1, 8),
      num("rounds", "Rounds", "How often this is done before the next smaller size is added.", 1, 4),
      { kind: "toggle", key: "every", label: "Give back every size", help: "Enlarges all copies and stacks them. Turned off, only the full-size one comes out, as in the first version for poses." },
    ],
    defaults: { width: 16, branches: 3, blocks: 2, rounds: 1, every: false },
    infer: ([t], p): Infer => {
      const bad = need("High-Resolution Body", t, [3], MAPS);
      if (bad) return bad;
      const [, h, w] = t.shape;
      const branches = n(p, "branches");
      const fits = (count: number) => h % 2 ** (count - 1) === 0 && w % 2 ** (count - 1) === 0;
      if (!fits(branches)) {
        let best = branches;
        while (best > 1 && !fits(best)) best--;
        return {
          error: `It halves the picture ${branches - 1 === 1 ? "once" : `${branches - 1} times`}, and ${fmt([h, w])} cannot be halved that often without a remainder.`,
          ...(best > 1 ? { fix: { kind: "set" as const, key: "branches", value: best, label: `Use ${best} sizes` } } : {}),
        };
      }
      return { out: { shape: [n(p, "width") * (p.every ? 2 ** branches - 1 : 1), h, w] } };
    },
    params: ([t], p) => {
      const [w, branches, blocks, rounds] = [n(p, "width"), n(p, "branches"), n(p, "blocks"), n(p, "rounds")];
      let total = enterParams(t.shape[0], w, branches);
      for (let count = 2; count <= branches; count++) total += rounds * exchangeParams(w, count, blocks);
      // The last trade only has to write to the full-size copy when nothing else is given back.
      return p.every ? total : total - exchangeParams(w, branches, blocks) + exchangeParams(w, branches, blocks, 1);
    },
    summary: (p) => `${p.branches} sizes, from ${p.width} filters`,
    ...code("HighResolution", "high_resolution", ["squeeze", "high_resolution"], ["squeeze", "high_resolution"], (c) => `${c.p.width}, branches=${c.p.branches}, blocks=${c.p.blocks}, rounds=${c.p.rounds}, every=${c.p.every ? "True" : "False"}`),
  },
  {
    type: "UniRepLKBlock",
    stem: "unireplk",
    label: "UniRepLK Block",
    category: "conv",
    what: "One very large filter per channel with smaller ones next to it, then channel dials and a dense part.",
    why: "The large filter sees far, so the network does not have to be deep for that. The small ones, some with gaps, pick up fine and scattered patterns.",
    analogy: "Looking at a landscape with bare eyes while others next to you use a magnifying glass.",
    fields: [{ kind: "select", key: "kernel", label: "Filter size", help: "Width of the large square. The paper mixes 13×13 with 3×3. At 3×3 there is no smaller filter next to it.", options: Object.keys(GAPS).map((value) => ({ value, label: `${value}×${value}` })) }],
    defaults: { kernel: "13" },
    infer: ([t]) => need("UniRepLK Block", t, [3], MAPS) ?? { out: { shape: t.shape } },
    params: ([t], p) => {
      const [d, small] = [t.shape[0], quarter(t.shape[0])];
      const extra = gapsOf(p).reduce((sum, [size]) => sum + d * size * size + 2 * d, 0);
      const filters = d * n(p, "kernel") ** 2 + (extra ? 2 * d : 0) + extra + 2 * d;
      return filters + denseParams(d, small) + denseParams(small, d) + denseParams(d, 4 * d) + 8 * d + 4 * d * d + 2 * d + d;
    },
    summary: (p) => `${p.kernel}×${p.kernel}`,
    ...code("UniRepLKBlock", "unireplk_block", ["squeeze", "unireplk"], ["squeeze", "convnext", "unireplk"], (c) => `kernel=${c.p.kernel}, extra=[${gapsOf(c.p).map((g) => `(${g.join(", ")})`).join(", ")}]`),
  },
];
