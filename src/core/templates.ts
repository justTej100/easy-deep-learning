import { autoFix, layout, makeEdge, makeNode } from "./graph";
import { FAMOUS, type About, type Famous } from "./famous";
import { buildChain, parseRecipe } from "./recipe";
import type { DataConfig, LayerType, Params, Project } from "./types";

export type Template = { id: string; name: string; blurb: string; build: () => Project; about?: About; /** The page that explains it. */ page?: string };

const fromRecipe = (id: string, name: string, blurb: string, data: DataConfig, text: string, training?: Partial<Project["training"]>): Template => ({
  id,
  name,
  blurb,
  build: () => {
    const r = parseRecipe(text);
    return buildChain(r.layers, { name, data, goal: r.goal, training });
  },
});

/** Nodes as [id, type, params], edges as "a>b>c" paths. */
export function wired(id: string, name: string, blurb: string, data: DataConfig, nodes: Array<[string, LayerType, Params?]>, paths: string[], training?: Partial<Project["training"]>, goal = "classify"): Template {
  return {
    id,
    name,
    blurb,
    build: () =>
      autoFix(
        layout({
          version: 2,
          name,
          data,
          training: { optimizer: "adam", lr: 0.002, batchSize: 32, epochs: 8, ...training },
          nodes: [makeNode("Input", undefined, "input"), ...nodes.map(([nid, type, params]) => makeNode(type, params, nid)), makeNode("Output", { goal }, "output")],
          edges: paths.flatMap((path) => {
            const ids = path.split(">");
            return ids.slice(1).map((t, i) => makeEdge(ids[i], t));
          }),
          autoLayout: true,
        }),
      ),
  };
}

const famous = (f: Famous): Template => ({
  ...("recipe" in f ? fromRecipe(f.id, f.name, f.blurb, f.data, f.recipe, f.training) : wired(f.id, f.name, f.blurb, f.data, f.nodes, f.paths, f.training, f.goal)),
  about: f.about,
  page: f.sameAs ?? f.id,
});

/** Small networks to learn from. */
export const STARTERS: Template[] = [
  fromRecipe("digit-cnn", "Digit reader", "A small conv net. The best place to start.", { id: "digits" }, "conv 8 3x3 > relu > pool > conv 16 3x3 > relu > pool > flatten > dense 32 > relu"),
  fromRecipe("clothing-cnn", "Clothing sorter", "The same idea, with dropout to stop memorizing.", { id: "fashion" }, "conv 12 3x3 > relu > pool > conv 24 3x3 > relu > pool > flatten > dense 48 > relu > dropout 0.25"),
  fromRecipe("spiral-mlp", "Spiral untangler", "Dense layers only. The fastest one to train.", { id: "spiral" }, "dense 24 > tanh > dense 24 > tanh", { lr: 0.01, epochs: 30 }),
  fromRecipe("autoencoder", "Autoencoder", "Squeezes a digit into 16 numbers, then redraws it.", { id: "digits" }, "flatten > dense 96 > relu > dense 16 > relu > dense 96 > relu > rebuild", { epochs: 12 }),
  fromRecipe("wave-gru", "Signal listener", "A GRU that names waveforms step by step.", { id: "waves" }, "conv1d 12 5x5 s2 > relu > gru 24", { lr: 0.005, epochs: 12 }),
  fromRecipe("review-transformer", "Review reader", "A tiny transformer that reads sentiment.", { id: "reviews" }, "embed 24 > position > transformer 1 2 48 > globalavg", { lr: 0.003, epochs: 20 }),
  fromRecipe("photo-cnn", "Photo classifier", "A deeper net for color photos.", { id: "cifar10" }, "conv 32 > batchnorm > relu > pool > conv 64 > batchnorm > relu > pool > conv 128 > batchnorm > relu > globalavg > dropout 0.3", { batchSize: 64, epochs: 15, lr: 0.001 }),
  fromRecipe("gpt", "Tiny GPT", "Learns to write Shakespeare one letter at a time.", { id: "text" }, "embed 128 > position > gpt 3 4 512 > layernorm", { lr: 0.001, batchSize: 64, epochs: 10 }),
  fromRecipe("play-catch", "Play Catch", "A small DQN. It learns a game from rewards alone.", { id: "catch" }, "conv 16 3x3 > relu > pool > conv 32 3x3 > relu > flatten > dense 64 > relu", { lr: 0.001, batchSize: 64, epochs: 15 }),
];

/** Real architectures, scaled down. */
export const SHOWCASE = FAMOUS.map(famous) as Array<Template & { about: About; page: string }>;

/** One page for every network. A second size of the same one shares its page. */
export const PAGES = SHOWCASE.filter((t) => t.page === t.id);

export const TEMPLATES: Template[] = [...STARTERS, ...SHOWCASE];

export const starterProject = () => STARTERS[0].build();
