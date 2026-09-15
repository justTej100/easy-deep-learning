import { generate, toNotebook } from "@/core/codegen";
import { fileStem } from "@/core/project";
import type { Project } from "@/core/types";
import { download } from "./files";

export const COLAB_URL = "https://colab.research.google.com/";

/** Saves the notebook. Returns its file name, or null when the network is not finished. */
export function saveNotebook(p: Project): string | null {
  const g = generate(p, "pytorch");
  if (!g.ok) return null;
  const name = `${fileStem(p.name)}.ipynb`;
  download(name, JSON.stringify(toNotebook(p, g.sections), null, 1), "application/x-ipynb+json");
  return name;
}
