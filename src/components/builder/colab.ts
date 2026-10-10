import { fileStem } from "@/core/project";
import type { Project } from "@/core/types";
import { download } from "./files";

export const COLAB_URL = "https://colab.research.google.com/";

/** The Python for every layer is large, so it is loaded after the builder has opened. */
export const loadCodegen = () => import("@/core/codegen");

/** Saves the notebook. Returns its file name, or null when the network is not finished. */
export async function saveNotebook(p: Project): Promise<string | null> {
  const { generate, toNotebook } = await loadCodegen();
  const g = generate(p, "pytorch");
  if (!g.ok) return null;
  const name = `${fileStem(p.name)}.ipynb`;
  download(name, JSON.stringify(toNotebook(p, g.sections), null, 1), "application/x-ipynb+json");
  return name;
}
