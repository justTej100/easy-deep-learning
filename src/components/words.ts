import type { Tensor } from "@/core/types";

/** Shapes and counts in plain words. */

export const describe = (t: Tensor): string => {
  if (t.captions) return `for each caption, ${describe({ ...t, captions: false })}`;
  if (t.tokens) return `${t.shape[0]} ids`;
  if (t.shape.length === 3) return `${t.shape[0]} map${t.shape[0] === 1 ? "" : "s"} of ${t.shape[1]}×${t.shape[2]}`;
  if (t.shape.length === 2) return `${t.shape[0]} steps of ${t.shape[1]}`;
  return `${t.shape[0].toLocaleString("en-US")} number${t.shape[0] === 1 ? "" : "s"}`;
};

export const roughly = (n: number) => (n >= 1e6 ? `${(n / 1e6).toFixed(n >= 1e7 ? 0 : 1)} million` : n >= 1e4 ? `${Math.round(n / 1e3)} thousand` : n.toLocaleString("en-US"));
