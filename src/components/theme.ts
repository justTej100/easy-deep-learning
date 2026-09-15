"use client";

import { useSyncExternalStore } from "react";
import { THEME_KEY } from "./themeScript";

const listeners = new Set<() => void>();

export type Theme = "light" | "dark";

export function useTheme(): [Theme, () => void] {
  const theme = useSyncExternalStore<Theme>(
    (fn) => {
      listeners.add(fn);
      return () => void listeners.delete(fn);
    },
    () => (document.documentElement.dataset.theme === "dark" ? "dark" : "light"),
    () => "light",
  );
  return [
    theme,
    () => {
      const next = theme === "dark" ? "light" : "dark";
      document.documentElement.dataset.theme = next;
      try {
        localStorage.setItem(THEME_KEY, next);
      } catch {
        // Private windows can refuse storage; the choice still applies here.
      }
      listeners.forEach((fn) => fn());
    },
  ];
}
