import { convNorm, half, headsError, kerasLayer, n, need, num, py, tokensError, torchModule, transformerLayerParams, fmt, type LayerDef } from "./kit";

/** Blocks of the realtime family. Their Python is in realtimeCode.ts. */

const MAPS = "feature maps (channels×height×width)";
const FILTERS = num("filters", "Filters", "How many channels come out.", 2, 2048);

export const REALTIME_DEFS: LayerDef[] = [
  {
    type: "MapEncoder",
    stem: "map_encoder",
    label: "Map Encoder",
    category: "conv",
    what: "One transformer layer that treats every spot of the feature maps as a word. Each spot is told its row and column first.",
    why: "Placed on the smallest maps, it relates whole objects to each other at little cost. RT-DETR calls it AIFI and uses it only there.",
    analogy: "A meeting of department heads instead of the whole company.",
    fields: [num("heads", "Heads", "How many ways of comparing run side by side.", 1, 32), num("ff", "Inner size", "How wide the dense part gets in the middle. RT-DETR uses 4 times the channels.", 1, 8192)],
    defaults: { heads: 4, ff: 256 },
    infer: ([t], p) => {
      const bad = need("Map Encoder", t, [3], MAPS);
      if (bad) return bad;
      if (t.shape[0] % 4) return { error: `Rows and columns are written into the channels in four equal parts, so their number has to be a multiple of 4, but it is ${t.shape[0]}.` };
      return headsError("Map Encoder", t.shape[0], n(p, "heads")) ?? { out: { shape: t.shape } };
    },
    params: ([t], p) => transformerLayerParams(t.shape[0], n(p, "ff")),
    summary: (p) => `${p.heads} heads`,
    torch: (c) => ({ ...torchModule(c, `MapEncoder(${c.ins[0].shape[0]}, heads=${c.p.heads}, inner=${c.p.ff})`), helpers: ["map_encoder"] }),
    keras: (c) => ({ ...kerasLayer(c, `map_encoder(heads=${c.p.heads}, inner=${c.p.ff})`), helpers: ["map_encoder"] }),
  },
  {
    type: "RepCSPBlock",
    stem: "rep_csp",
    label: "RepCSP Block",
    category: "conv",
    what: "Sends the maps down two lanes. One goes through pairs of 3×3 and 1×1 filters, the other passes by, and the two are added.",
    why: "Each pair can be folded into one 3×3 filter after training, so it runs faster than it trained. RT-DETR and its successors blend their scales with it.",
    analogy: "Practicing with two hands, then playing with one.",
    fields: [FILTERS, num("depth", "Rounds", "How many filter pairs run in a row. RT-DETR uses 3.", 1, 12), { kind: "toggle", key: "narrow", label: "Half the channels inside", help: "Works on half the channels and widens at the end. The small RT-DETR does this." }],
    defaults: { filters: 64, depth: 3, narrow: false },
    infer: ([t], p) => need("RepCSP Block", t, [3], MAPS) ?? { out: { shape: [n(p, "filters"), ...t.shape.slice(1)] } },
    params: ([t], p) => {
      const o = n(p, "filters");
      const h = p.narrow ? half(o) : o;
      return 2 * convNorm(t.shape[0], h, 1) + n(p, "depth") * (convNorm(h, h, 3) + convNorm(h, h, 1)) + (p.narrow ? convNorm(h, o, 1) : 0);
    },
    summary: (p) => `${p.filters} filters, ${p.depth} round${p.depth === 1 ? "" : "s"}`,
    torch: (c) => ({ ...torchModule(c, `RepCSPBlock(${c.ins[0].shape[0]}, ${c.p.filters}, depth=${c.p.depth}, narrow=${py(!!c.p.narrow)})`), helpers: ["squeeze", "conv_block", "rep_csp"] }),
    keras: (c) => ({ ...kerasLayer(c, `rep_csp_block(${c.p.filters}, depth=${c.p.depth}, narrow=${py(!!c.p.narrow)})`), helpers: ["squeeze", "conv_block", "rep_csp"] }),
  },
  {
    type: "CSPNeXtBlock",
    stem: "cspnext",
    label: "CSPNeXt Block",
    category: "conv",
    what: "Half the channels go through 3×3 filters and large 5×5 filters, one per channel. Then every channel is turned up or down.",
    why: "Large filters see more around each spot, and one per channel keeps them cheap. This is the main block of RTMDet.",
    analogy: "Taking a step back from the painting before judging a detail.",
    fields: [FILTERS, num("depth", "Rounds", "How many filter pairs run in a row.", 1, 12), { kind: "toggle", key: "skip", label: "Skip connections", help: "Adds the input of every round to its result. RTMDet leaves this out near the end of the network." }],
    defaults: { filters: 64, depth: 1, skip: true },
    infer: ([t], p) => need("CSPNeXt Block", t, [3], MAPS) ?? { out: { shape: [n(p, "filters"), ...t.shape.slice(1)] } },
    params: ([t], p) => {
      const [i, o, h] = [t.shape[0], n(p, "filters"), half(n(p, "filters"))];
      return 2 * convNorm(i, h, 1) + n(p, "depth") * (convNorm(h, h, 3) + 27 * h + convNorm(h, h, 1)) + 4 * h * h + 2 * h + convNorm(2 * h, o, 1);
    },
    summary: (p) => `${p.filters} filters, ${p.depth} round${p.depth === 1 ? "" : "s"}`,
    torch: (c) => ({ ...torchModule(c, `CSPNeXtBlock(${c.ins[0].shape[0]}, ${c.p.filters}, depth=${c.p.depth}, skip=${py(!!c.p.skip)})`), helpers: ["squeeze", "conv_block", "cspnext"] }),
    keras: (c) => ({ ...kerasLayer(c, `cspnext_block(${c.p.filters}, depth=${c.p.depth}, skip=${py(!!c.p.skip)})`), helpers: ["squeeze", "conv_block", "cspnext"] }),
  },
  {
    type: "HypergraphBlock",
    stem: "hypergraph",
    label: "Hypergraph Block",
    category: "conv",
    what: "Sorts all spots into a few loose groups, sums up each group, and tells every spot what its groups found. Small filters run beside it.",
    why: "Attention compares spots two at a time. A group can hold many spots at once, such as all parts of one object, and a few groups are cheap. This is the core of YOLOv13.",
    analogy: "Group chats instead of calling everyone one by one.",
    fields: [
      { ...FILTERS, help: "How many channels come out. Has to be a multiple of 32." },
      num("edges", "Groups of spots", "How many groups the spots are sorted into. The smallest YOLOv13 uses 4.", 1, 64),
      num("depth", "Local rounds", "How many small filter blocks run beside the groups.", 1, 6),
    ],
    defaults: { filters: 64, edges: 4, depth: 1 },
    infer: ([t], p) => {
      const bad = need("Hypergraph Block", t, [3], MAPS);
      if (bad) return bad;
      const o = n(p, "filters");
      if (o % 32) {
        const near = Math.max(32, Math.round(o / 32) * 32);
        return { error: `Half of the channels are compared in parts of 16, so the filters have to be a multiple of 32, but there are ${o}.`, fix: { kind: "set", key: "filters", value: near, label: `Use ${near}` } };
      }
      return { out: { shape: [o, ...t.shape.slice(1)] } };
    },
    params: ([t], p) => {
      const [o, e, d] = [n(p, "filters"), n(p, "edges"), n(p, "depth")];
      const [c, s] = [half(o), half(half(o))];
      const groups = 3 * convNorm(c, c, 1) + c * c + e * c + (2 * c + 1) * e * c + 3 * (c * c + c);
      const light = (k: number) => s * k * k + convNorm(s, s, 1);
      const local = 2 * convNorm(c, s, 1) + convNorm(2 * s, c, 1) + 2 * (light(3) + light(7));
      return convNorm(t.shape[0], 3 * c, 1) + 2 * groups + d * local + convNorm((4 + d) * c, o, 1);
    },
    summary: (p) => `${p.edges} group${p.edges === 1 ? "" : "s"} of spots`,
    torch: (c) => ({ ...torchModule(c, `HypergraphBlock(${c.ins[0].shape[0]}, ${c.p.filters}, edges=${c.p.edges}, depth=${c.p.depth})`), helpers: ["conv_block", "hypergraph"] }),
    keras: (c) => ({ ...kerasLayer(c, `hypergraph_block(${c.p.filters}, edges=${c.p.edges}, depth=${c.p.depth})`), helpers: ["conv_block", "hypergraph"] }),
  },
  {
    type: "GatedTunnel",
    stem: "tunnel",
    label: "Gated Tunnel",
    category: "combine",
    multi: true,
    what: "Adds a second branch to the first through one learned volume dial that starts at zero.",
    why: "The network begins as if the second branch were not there and turns it up only as far as it helps. YOLOv13 spreads its global view this way.",
    analogy: "Fading in a second microphone.",
    fields: [],
    defaults: {},
    infer: (ins) => {
      if (ins.some((t) => t.tokens)) return tokensError("Gated Tunnel");
      if (ins.length !== 2) return { error: "Gated Tunnel takes exactly two inputs: the main branch first, then the one to fade in." };
      if (fmt(ins[0].shape) !== fmt(ins[1].shape)) return { error: `Gated Tunnel needs matching shapes, but it is receiving ${fmt(ins[0].shape)} and ${fmt(ins[1].shape)}.` };
      return { out: { shape: ins[0].shape } };
    },
    params: () => 1,
    summary: () => "",
    torch: (c) => ({ init: [`self.${c.name} = GatedTunnel()`], forward: [`${c.out} = self.${c.name}(${c.xs.join(", ")})`], helpers: ["tunnel"] }),
    keras: (c) => ({ lines: [`${c.out} = GatedTunnel()([${c.xs.join(", ")}])`], helpers: ["tunnel"] }),
  },
];
