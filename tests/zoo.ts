import { buildChain, parseRecipe } from "@/core/recipe";
import { TEMPLATES } from "@/core/templates";
import type { DatasetId, Project } from "@/core/types";
import { cleanData } from "@/core/project";

const chain = (data: DatasetId, text: string, extra: object = {}): Project => {
  const r = parseRecipe(text);
  if (r.unknown.length) throw new Error(`Unknown words: ${r.unknown}`);
  return buildChain(r.layers, { name: text.slice(0, 50), data: cleanData({ id: data, ...extra }), goal: r.goal });
};

const csv = { columns: ["age", 'he said "hi"', "c"], labelColumn: "kind", classNames: ["a", "b"] };

/** Networks that together use every layer, with awkward settings. */
export const ZOO: Record<string, Project> = {
  ...Object.fromEntries(TEMPLATES.map((t) => [`template_${t.id.replace(/-/g, "_")}`, t.build()])),
  image_odd_padding: chain("digits", "conv 6 5x5 s2 pad1 > leakyrelu 0.2 > avgpool 2 > layernorm > gelu > dropout 0.1"),
  image_loop: chain("cifar10", "conv 8 > loop 3 > sigmoid > pool > globalavg > softmax > dense 7 > batchnorm > loop 2"),
  image_reshape: chain("digits", "flatten > dense 32 > reshape 2 4 4 > conv 4"),
  series_conv: chain("waves", "conv1d 6 4x4 s2 pad1 > batchnorm > layernorm > lstm 5 2 > dense 4"),
  series_bidirectional: chain("waves", "dense 6 > bigru 5 2 > relu"),
  series_autoencoder: chain("waves", "flatten > dense 8 > rebuild"),
  text_gpt: chain("reviews", "embed 7 > position > dense 12 > gpt 2 3 16 > attention 4 > loop 2 > bilstm 4 1"),
  points_autoencoder: chain("circles", "dense 3 > rebuild"),
  csv_mlp: chain("csv", "dense 8 > relu", csv),
  detect_chain: chain("shapes", "convblock 6 5 2 > csp 5 2 > sppf > silu > depthwise 8 5 2 > upsample 2 > pool"),
  detect_folder: chain("boxes", "convblock 4 3 2 > pool 4", { channels: 1, size: 32, classNames: ["cat"] }),
  detect_autoencoder: chain("shapes", "pool 8 > flatten > dense 8 > rebuild"),
  text_gru: chain("text", "embed 6 > gru 8 2 > batchnorm", { size: 16 }),
  text_swapped: chain("text", "embed 8 > position > transformer 1 2 8 > bilstm 4 > attention 2", { size: 12 }),
  image_patches: chain("cifar10", "conv 5 > patches 5 6 > gpt 1 2 8 > flatten"),
  folder_cnn: chain("images", "conv 4 > pool 4 > globalavg", { channels: 1, size: 32, classNames: ["cat", "dog", "owl"] }),
};
