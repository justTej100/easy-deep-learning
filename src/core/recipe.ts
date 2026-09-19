import { resolveData } from "./datasets";
import { analyze, autoFix, layout, makeEdge, makeNode, sourcesOf } from "./graph";
import { LAYERS, cleanParams } from "./layers";
import type { DataConfig, LayerType, NetNode, Params, Project } from "./types";

/**
 * Recipes: describe a network in a line of text.
 *   conv 32 > relu > pool > dense 128 > dropout 0.3
 */

type Word = { type: LayerType; /** settings filled by plain numbers, in order */ numbers: string[]; preset?: Params };

const WORDS: Record<string, Word> = {};
const word = (names: string, type: LayerType, numbers: string[] = [], preset?: Params) => {
  for (const name of names.split(" ")) WORDS[name] = { type, numbers, preset };
};
word("conv conv2d convolution", "Conv2d", ["filters", "kernel"]);
word("convblock cbs", "ConvBlock", ["filters", "kernel", "stride"]);
word("depthwise sepconv separable", "DepthwiseConv", ["filters", "kernel", "stride"]);
word("csp c2f c3 c3k2", "CSPBlock", ["filters", "depth"]);
word("sppf spp pyramid", "PyramidPool");
word("upsample up", "Upsample", ["scale"]);
word("patches patch", "PatchEmbed", ["size", "dim"]);
word("conv1d", "Conv1d", ["filters", "kernel"]);
word("pool maxpool maxpool2d", "MaxPool2d", ["size"]);
word("avgpool avgpool2d averagepool", "AvgPool2d", ["size"]);
word("globalavg globalpool globalavgpool gap average", "GlobalAvgPool");
word("flatten", "Flatten");
word("reshape", "Reshape", ["channels", "height", "width"]);
word("dense linear fc", "Linear", ["units"]);
word("embedding embed", "Embedding", ["dim"]);
word("position positional posenc", "PositionalEncoding");
word("lstm", "LSTM", ["hidden", "layers"]);
word("bilstm", "LSTM", ["hidden", "layers"], { bidirectional: true });
word("gru", "GRU", ["hidden", "layers"]);
word("bigru", "GRU", ["hidden", "layers"], { bidirectional: true });
word("attention selfattention", "MultiheadAttention", ["heads"]);
word("transformer encoder bert", "TransformerEncoder", ["layers", "heads", "ff"]);
word("gpt decoder causal", "TransformerDecoder", ["layers", "heads", "ff"]);
word("relu", "ReLU");
word("leakyrelu leaky", "LeakyReLU", ["slope"]);
word("gelu", "GELU");
word("silu swish", "SiLU");
word("sigmoid", "Sigmoid");
word("tanh", "Tanh");
word("softmax", "Softmax");
word("dropout drop", "Dropout", ["p"]);
word("batchnorm bn norm batchnorm1d batchnorm2d", "BatchNorm");
word("layernorm ln", "LayerNorm");
word("loop", "LoopBlock", ["repeats"]);

export const RECIPE_WORDS = ["conv", "pool", "dense", "relu", "dropout", "batchnorm", "globalavg", "flatten", "lstm", "gru", "attention", "transformer", "gpt", "patches", "convblock", "csp", "sppf", "upsample", "depthwise", "loop"];

export type Recipe = { layers: Array<{ type: LayerType; params: Params }>; unknown: string[]; goal: "classify" | "rebuild" };

export function parseRecipe(text: string): Recipe {
  const layers: Recipe["layers"] = [];
  const unknown: string[] = [];
  let goal: Recipe["goal"] = "classify";
  let current: { word: Word; used: number; params: Params } | null = null;
  const close = () => {
    if (!current) return;
    const { type, preset } = current.word;
    const params = { ...LAYERS[type].defaults, ...preset, ...current.params };
    // Keep the image size unless padding was asked for.
    if ((type === "Conv2d" || type === "Conv1d") && !("padding" in current.params)) params.padding = Math.floor(Number(params.kernel) / 2);
    if ("stride" in params && type.endsWith("Pool2d") && !("stride" in current.params)) params.stride = params.size;
    layers.push({ type, params: cleanParams(type, params) });
    current = null;
  };

  const cleaned = text.toLowerCase().replace(/global (average|avg|max)( ?pool(ing)?)?/g, "globalavg").replace(/(batch|layer) norm/g, "$1norm").replace(/max pool/g, "maxpool").replace(/(average|avg) pool/g, "avgpool").replace(/leaky relu/g, "leakyrelu");
  for (const token of cleaned.split(/[\s,>→|()=]+/).filter(Boolean)) {
    const square = token.match(/^(\d+)[x×](\d+)$/);
    const keyed = token.match(/^(kernel|k|stride|s|padding|pad|p|heads|h)(\d+(?:\.\d+)?)$/);
    if (WORDS[token]) {
      close();
      current = { word: WORDS[token], used: 0, params: {} };
    } else if (token === "output" || token === "classify" || token === "input" || token === "then") {
      close();
    } else if (token === "rebuild" || token === "reconstruct") {
      close();
      goal = "rebuild";
    } else if (current && square) {
      current.params[current.word.type.endsWith("Pool2d") ? "size" : "kernel"] = Number(square[1]);
    } else if (current && keyed) {
      const key = { k: "kernel", kernel: "kernel", s: "stride", stride: "stride", p: "padding", pad: "padding", padding: "padding", h: "heads", heads: "heads" }[keyed[1]]!;
      current.params[key] = Number(keyed[2]);
    } else if (current && /^\d*\.?\d+%?$/.test(token)) {
      const key = current.word.numbers[current.used++];
      const value = token.endsWith("%") ? Number(token.slice(0, -1)) / 100 : Number(token);
      if (key) current.params[key] = value;
      else unknown.push(token);
    } else unknown.push(token);
  }
  close();
  return { layers, unknown, goal };
}

/** Wire a list of layers between an Input and an Output and repair the shapes. */
export function buildChain(
  layers: Array<{ type: LayerType; params?: Params }>,
  options: { name: string; data: DataConfig; goal?: string; training?: Partial<Project["training"]> },
): Project {
  const nodes: NetNode[] = [
    makeNode("Input", undefined, "input"),
    ...layers.map((l, i) => makeNode(l.type, l.params, `${LAYERS[l.type].stem}-${i + 1}`)),
    makeNode("Output", { goal: options.goal ?? "classify" }, "output"),
  ];
  return autoFix(
    layout({
      version: 2,
      name: options.name,
      data: options.data,
      training: { optimizer: "adam", lr: 0.002, batchSize: 32, epochs: 8, ...options.training },
      nodes,
      edges: nodes.slice(1).map((n, i) => makeEdge(nodes[i].id, n.id)),
      autoLayout: true,
    }),
  );
}

/** Shrinks the picture until each cell covers about 8 pixels, then asks every cell what it sees. */
const DETECTOR = "convblock 16 3 2 > convblock 32 3 2 > csp 32 1 > convblock 64 3 2 > csp 64 1 > sppf > convblock 64";

/** A small network that fits this data, for when the current one cannot be adapted. */
export function starterFor(p: Project): Project {
  const { input, task } = resolveData(p.data);
  const text = task === "detect" ? DETECTOR : task === "write" ? "embedding 96 > position > gpt 2 4 256 > layernorm" : input.tokens ? "embedding 32 > gru 32 > dense 32 > relu" : input.shape.length === 3 ? "conv 16 > relu > pool > conv 32 > relu > pool > dense 64 > relu" : input.shape.length === 2 ? "gru 32 > dense 32 > relu" : "dense 32 > relu > dense 32 > relu";
  return buildChain(parseRecipe(text).layers, { name: p.name, data: p.data, training: p.training });
}

/** Write a straight-line network back as a recipe. null when it branches. */
export function toRecipe(p: Project): string | null {
  const a = analyze(p);
  const byId = new Map(p.nodes.map((n) => [n.id, n]));
  const used = a.order.filter((id) => a.info.get(id)!.used).map((id) => byId.get(id)!);
  if (used.some((n) => sourcesOf(p, n.id).length > 1 || LAYERS[n.type].multi)) return null;
  const name = (n: NetNode) => {
    if (n.type === "LSTM" && n.params.bidirectional) return "bilstm";
    if (n.type === "GRU" && n.params.bidirectional) return "bigru";
    return Object.keys(WORDS).find((w) => WORDS[w].type === n.type)!;
  };
  return used
    .filter((n) => n.type !== "Input" && n.type !== "Output")
    .map((n) => {
      const w = name(n);
      if (n.type === "Conv2d" || n.type === "Conv1d") {
        const pad = n.params.padding === Math.floor(Number(n.params.kernel) / 2) ? "" : ` pad${n.params.padding}`;
        return `${w} ${n.params.filters} ${n.params.kernel}x${n.params.kernel}${n.params.stride === 1 ? "" : ` s${n.params.stride}`}${pad}`;
      }
      return [w, ...WORDS[w].numbers.map((k) => n.params[k])].join(" ");
    })
    .join(" > ");
}
