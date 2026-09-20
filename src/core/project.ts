import LZString from "lz-string";
import { isDatasetId } from "./datasets";
import { analyze, layout, makeEdge, makeNode } from "./graph";
import { cleanParams, isLayerType } from "./layers";
import type { DataConfig, LayerType, NetNode, Params, Project, TrainConfig } from "./types";

/**
 * Everything from outside (share links, files, browser storage) passes through
 * readProject. Settings end up in generated Python, so nothing is taken on trust.
 */

export const MAX_NODES = 200;
export const DEFAULT_TRAINING: TrainConfig = { optimizer: "adam", lr: 0.002, batchSize: 32, epochs: 8 };

type Obj = Record<string, unknown>;
const isObj = (v: unknown): v is Obj => typeof v === "object" && v !== null && !Array.isArray(v);
const text = (v: unknown, max = 80) => (typeof v === "string" ? v.replace(/[\u0000-\u001f\u007f\u2028\u2029]+/g, " ").trim().slice(0, max) : "");
const number = (v: unknown, min: number, max: number, fallback: number) =>
  typeof v === "number" && Number.isFinite(v) ? Math.min(max, Math.max(min, v)) : fallback;
const texts = (v: unknown, max: number) => (Array.isArray(v) ? v.slice(0, max).map((s) => text(s)).filter(Boolean) : []);

export const cleanName = (v: unknown) => text(v, 60) || "My network";

export function cleanTraining(raw: unknown): TrainConfig {
  const t = isObj(raw) ? raw : {};
  return {
    optimizer: t.optimizer === "sgd" || t.optimizer === "rmsprop" ? t.optimizer : "adam",
    lr: number(t.lr, 0.000001, 1, DEFAULT_TRAINING.lr),
    batchSize: Math.round(number(t.batchSize, 1, 512, DEFAULT_TRAINING.batchSize)),
    epochs: Math.round(number(t.epochs, 1, 500, DEFAULT_TRAINING.epochs)),
  };
}

export function cleanData(raw: unknown): DataConfig {
  const d = isObj(raw) ? raw : {};
  if (!isDatasetId(d.id)) return { id: "digits" };
  if (d.id === "text") return { id: "text", size: Math.round(number(d.size, 8, 256, 64)) };
  if (d.id !== "csv" && d.id !== "images" && d.id !== "boxes") return { id: d.id };
  const classNames = [...new Set(texts(d.classNames, 1000))];
  // A detector can look for one kind of thing; a label needs an alternative.
  const classes = classNames.length >= (d.id === "boxes" ? 1 : 2) ? classNames : ["Class A", "Class B"];
  if (d.id !== "csv") {
    return { id: d.id, channels: d.channels === 1 ? 1 : 3, size: Math.round(number(d.size, 8, 256, d.id === "boxes" ? 128 : 64)), classNames: classes };
  }
  const columns = [...new Set(texts(d.columns, 512))];
  return { id: "csv", columns: columns.length ? columns : ["feature"], labelColumn: text(d.labelColumn) || "label", classNames: classes };
}

/** Version 1 files used different names for a few layers. */
function upgradeV1(type: unknown, p: Obj): { type: unknown; params: Obj } {
  switch (type) {
    case "BatchNorm1d":
    case "BatchNorm2d":
      return { type: "BatchNorm", params: {} };
    case "AdaptiveAvgPool2d":
    case "GlobalAvgPool1d":
      return { type: "GlobalAvgPool", params: {} };
    case "Conv2d":
    case "Conv1d":
      return { type, params: { filters: p.outChannels, kernel: p.kernelSize, stride: p.stride, padding: p.padding } };
    case "MaxPool2d":
    case "AvgPool2d":
      return { type, params: { size: p.poolKernel, stride: p.poolStride } };
    case "Linear":
      return { type, params: { units: p.outFeatures } };
    case "Embedding":
      return { type, params: { dim: p.embeddingDim } };
    case "LSTM":
    case "GRU":
      return { type, params: { hidden: p.hiddenSize, layers: p.numLayers, bidirectional: p.bidirectional === 1, output: "all" } };
    case "MultiheadAttention":
    case "TransformerEncoder":
    case "TransformerDecoder":
      return { type, params: { heads: p.numHeads, ff: p.ffDim, layers: p.numLayers } };
    case "Reshape":
      return { type, params: { channels: p.reshapeChannels, height: p.reshapeHeight, width: p.reshapeWidth } };
    case "LeakyReLU":
      return { type, params: { slope: p.negativeSlope } };
    default:
      return { type, params: p };
  }
}

function v1Data(nodes: unknown[]): DataConfig {
  const input = nodes.find((n) => isObj(n) && isObj(n.data) && n.data.layerType === "Input") as Obj | undefined;
  const p = isObj(input?.data) && isObj(input.data.params) ? input.data.params : {};
  if (p.inChannels === 0) return { id: "reviews" };
  if (p.inChannels === 3) return p.width === 32 ? { id: "cifar10" } : cleanData({ id: "images", channels: 3, size: p.width });
  return { id: "fashion" };
}

export function readProject(raw: unknown): Project {
  if (!isObj(raw) || !Array.isArray(raw.nodes) || (raw.version !== 1 && raw.version !== 2)) {
    throw new Error("That is not an easy deep learning project.");
  }
  if (raw.nodes.length > MAX_NODES) throw new Error(`That project has more than ${MAX_NODES} layers.`);
  const old = raw.version === 1;
  const ids = new Map<string, string>();
  const nodes: NetNode[] = [];
  const add = (type: LayerType, params: Params, sourceId: string | null, x: number, y: number) => {
    const id = type === "Input" ? "input" : type === "Output" ? "output" : `n${nodes.length + 1}`;
    if (sourceId !== null) ids.set(sourceId, id);
    if (!nodes.some((n) => n.id === id)) nodes.push({ id, type, params, x, y });
  };
  for (const item of raw.nodes) {
    if (!isObj(item)) continue;
    const data = old && isObj(item.data) ? item.data : item;
    const params = isObj(data.params) ? data.params : {};
    const up = old ? upgradeV1(data.layerType, params) : { type: item.type, params };
    if (!isLayerType(up.type)) throw new Error("That project uses a layer this version does not know.");
    add(up.type, cleanParams(up.type, up.params), String(item.id), number(item.x, -1e5, 1e5, 0), number(item.y, -1e5, 1e5, 0));
  }
  if (!nodes.some((n) => n.type === "Input")) nodes.unshift(makeNode("Input", undefined, "input"));
  if (!nodes.some((n) => n.type === "Output")) nodes.push(makeNode("Output", undefined, "output"));

  const edges = new Map<string, ReturnType<typeof makeEdge>>();
  for (const e of Array.isArray(raw.edges) ? raw.edges.slice(0, 2000) : []) {
    if (!isObj(e)) continue;
    const source = ids.get(String(e.source));
    const target = ids.get(String(e.target));
    if (!source || !target || source === target || source === "output" || target === "input") continue;
    const edge = makeEdge(source, target);
    edges.set(edge.id, edge);
  }
  const project: Project = {
    version: 2,
    name: cleanName(raw.name),
    data: old ? v1Data(raw.nodes) : cleanData(raw.data),
    training: cleanTraining(raw.training),
    nodes,
    edges: [...edges.values()],
    autoLayout: old || raw.autoLayout !== false,
  };
  const { order, info } = analyze(project);
  const place = new Map(order.map((id, i) => [id, i]));
  if (project.edges.some((e) => place.get(e.source)! >= place.get(e.target)!) || info.size !== nodes.length) {
    throw new Error("That project has a loop in its wiring. Use a Loop block instead.");
  }
  return project.autoLayout ? layout(project) : project;
}

const PREFIX = "#p=";

export function shareHash(p: Project): string {
  const slim = {
    ...p,
    nodes: p.nodes.map(({ id, type, params, x, y }) => (p.autoLayout ? { id, type, params } : { id, type, params, x, y })),
    edges: p.edges.map(({ source, target }) => ({ source, target })),
  };
  return PREFIX + LZString.compressToEncodedURIComponent(JSON.stringify(slim));
}

/** null when the hash is not a share link; throws when it is one but unreadable. */
export function readHash(hash: string): Project | null {
  if (!hash.startsWith(PREFIX)) return null;
  let raw: unknown;
  try {
    raw = JSON.parse(LZString.decompressFromEncodedURIComponent(hash.slice(PREFIX.length)) || "null");
  } catch {
    raw = null;
  }
  if (!raw) throw new Error("That share link is incomplete. Copy the whole link and try again.");
  return readProject(raw);
}

export const fileStem = (name: string) => name.toLowerCase().replace(/[^a-z0-9]+/g, "_").replace(/^_+|_+$/g, "") || "network";
