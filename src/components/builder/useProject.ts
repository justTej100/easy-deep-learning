import { useCallback, useEffect, useReducer } from "react";
import { readHash, readProject } from "@/core/project";
import { TEMPLATES, starterProject } from "@/core/templates";
import type { Project } from "@/core/types";

const KEY = "edl-project";
const LIMIT = 100;

type History = { past: Project[]; now: Project; future: Project[]; tag: string | null };
type Action = { do: "edit"; change: (p: Project) => Project; tag: string | null } | { do: "undo" } | { do: "redo" };

function reduce(h: History, a: Action): History {
  if (a.do === "undo") {
    if (!h.past.length) return h;
    return { past: h.past.slice(0, -1), now: h.past[h.past.length - 1], future: [h.now, ...h.future], tag: null };
  }
  if (a.do === "redo") {
    if (!h.future.length) return h;
    return { past: [...h.past, h.now], now: h.future[0], future: h.future.slice(1), tag: null };
  }
  const next = a.change(h.now);
  if (next === h.now) return h;
  // One drag or one run of typing is a single undo step.
  if (a.tag && a.tag === h.tag) return { ...h, now: next, future: [] };
  return { past: [...h.past, h.now].slice(-LIMIT), now: next, future: [], tag: a.tag };
}

function open(): { history: History; notice: string } {
  let saved: Project | null = null;
  try {
    const raw = localStorage.getItem(KEY);
    if (raw) saved = readProject(JSON.parse(raw));
  } catch {
    saved = null;
  }
  const start = (now: Project, past: Project[] = []): History => ({ past, now, future: [], tag: null });
  try {
    const named = window.location.hash.match(/^#open=([\w-]+)$/)?.[1];
    const template = named ? TEMPLATES.find((t) => t.id === named) : undefined;
    if (named && !template) throw new Error("There is no network with that name here.");
    const shared = template ? template.build() : readHash(window.location.hash);
    if (shared) {
      return { history: start(shared, saved ? [saved] : []), notice: saved ? "Opened the linked network. Undo brings yours back." : "" };
    }
  } catch (e) {
    return { history: start(saved ?? starterProject()), notice: e instanceof Error ? e.message : "That link could not be opened." };
  }
  return { history: start(saved ?? starterProject()), notice: "" };
}

export type Edit = (change: (p: Project) => Project, tag?: string) => void;

export function useProject(initial: ReturnType<typeof open>) {
  const [h, dispatch] = useReducer(reduce, initial.history);

  useEffect(() => {
    // The link did its job. Clearing it stops a refresh from undoing later edits.
    if (/^#(p|open)=/.test(window.location.hash)) window.history.replaceState(null, "", window.location.pathname);
  }, []);

  useEffect(() => {
    const t = setTimeout(() => {
      try {
        localStorage.setItem(KEY, JSON.stringify(h.now));
      } catch {
        // Storage can be full or blocked. The Share and Save buttons still work.
      }
    }, 300);
    return () => clearTimeout(t);
  }, [h.now]);

  const edit = useCallback<Edit>((change, tag) => dispatch({ do: "edit", change, tag: tag ?? null }), []);
  const undo = useCallback(() => dispatch({ do: "undo" }), []);
  const redo = useCallback(() => dispatch({ do: "redo" }), []);
  return { project: h.now, edit, undo, redo, canUndo: h.past.length > 0, canRedo: h.future.length > 0 };
}

export { open as openProject };
