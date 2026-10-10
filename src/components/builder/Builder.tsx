"use client";

import { Background, BackgroundVariant, Controls, ReactFlow, ReactFlowProvider, useReactFlow, type EdgeChange, type NodeChange } from "@xyflow/react";
import dynamic from "next/dynamic";
import Link from "next/link";
import { useCallback, useEffect, useMemo, useState, type DragEvent } from "react";
import { ThemeToggle } from "@/components/ThemeToggle";
import { useTheme } from "@/components/theme";
import { resolveData } from "@/core/datasets";
import {
  analyze,
  applyFix,
  autoFix,
  canConnect,
  connect,
  insertAfter,
  insertOnEdge,
  layout,
  makeNode,
  nodeSize,
  removeEdge,
  removeNodes,
  straight,
} from "@/core/graph";
import { LAYERS, fmt, isLayerType } from "@/core/layers";
import { fileStem, shareHash } from "@/core/project";
import { starterFor } from "@/core/recipe";
import { SHOWCASE } from "@/core/templates";
import type { LayerType, Project } from "@/core/types";
import { ColabDialog } from "./ColabDialog";
import { COLAB_URL, loadCodegen, saveNotebook } from "./colab";
import { copy, download } from "./files";
import { FlowEdge, type LayerFlowEdge } from "./FlowEdge";
import { FlowNode, type LayerFlowNode } from "./FlowNode";
import { LayerPanel } from "./LayerPanel";
import { DRAG_TYPE, Palette } from "./Palette";
import { SetupPanel } from "./SetupPanel";
import { StartDialog } from "./StartDialog";
import { openProject, useProject } from "./useProject";
import { Walkthrough } from "./Walkthrough";

const nodeTypes = { layer: FlowNode };
const edgeTypes = { flow: FlowEdge };
const FIT = { padding: 0.12, minZoom: 0.4, maxZoom: 1.1 };
const CodePanel = dynamic(() => import("./CodePanel").then((m) => m.CodePanel), {
  loading: () => <p className="empty">Writing the code…</p>,
});
const ANSWERS = { classify: "pick a label", detect: "find objects", write: "guess the next letter", play: "score each move" };
type Tab = "layer" | "setup" | "code";
type Sheet = "add" | "details" | null;

const typing = (t: EventTarget | null) => t instanceof HTMLElement && (t.isContentEditable || /^(INPUT|TEXTAREA|SELECT)$/.test(t.tagName));

function Workspace() {
  const [initial] = useState(openProject);
  const { project, edit, undo, redo, canUndo, canRedo } = useProject(initial);
  const analysis = useMemo(() => analyze({ nodes: project.nodes, edges: project.edges, data: project.data }), [project.nodes, project.edges, project.data]);
  const page = SHOWCASE.find((t) => t.name === project.name)?.page;
  const flow = useReactFlow();
  const [theme] = useTheme();
  const [selected, setSelected] = useState<string | null>(null);
  const [edge, setEdge] = useState<string | null>(null);
  /** The connection the next added layer goes into. */
  const [slot, setSlot] = useState<string | null>(null);
  const [tab, setTab] = useState<Tab>("setup");
  const [sheet, setSheet] = useState<Sheet>(null);
  const [starting, setStarting] = useState(false);
  const [colab, setColab] = useState<string | null>(null);
  const [step, setStep] = useState<number | null>(null);
  const [notice, setNotice] = useState(initial.notice);

  const { classNames, name: dataName, task } = useMemo(() => resolveData(project.data), [project.data]);
  const current = project.nodes.find((n) => n.id === selected) ?? null;
  const target = project.edges.some((e) => e.id === slot) ? slot : null;

  const names = useMemo(() => {
    const totals = new Map<LayerType, number>();
    for (const n of project.nodes) totals.set(n.type, (totals.get(n.type) ?? 0) + 1);
    const seen = new Map<LayerType, number>();
    const byId = new Map(project.nodes.map((n) => [n.id, n]));
    return new Map(
      analysis.order.map((id) => {
        const { type } = byId.get(id)!;
        const i = (seen.get(type) ?? 0) + 1;
        seen.set(type, i);
        return [id, totals.get(type)! > 1 ? `${LAYERS[type].label} ${i}` : LAYERS[type].label];
      }),
    );
  }, [project.nodes, analysis]);
  const nameOf = useCallback((id: string) => names.get(id) ?? "Layer", [names]);

  const steps = useMemo(() => {
    const byId = new Map(project.nodes.map((n) => [n.id, n]));
    return analysis.order.filter((id) => analysis.info.get(id)!.used).map((id) => ({ node: byId.get(id)!, info: analysis.info.get(id)! }));
  }, [project.nodes, analysis]);
  const walkingId = step !== null && analysis.ok ? steps[Math.min(step, steps.length - 1)]?.node.id : undefined;

  useEffect(() => void loadCodegen(), []); // so that Colab and the code open at once

  useEffect(() => {
    if (!notice) return;
    const t = setTimeout(() => setNotice(""), 5000);
    return () => clearTimeout(t);
  }, [notice]);

  // Keep the whole network in view when layers come and go, but not while dragging.
  const shape = `${project.nodes.length}:${project.edges.length}:${project.autoLayout}`;
  useEffect(() => {
    if (!project.autoLayout) return;
    const t = setTimeout(() => void flow.fitView({ ...FIT, duration: 250 }), 30);
    return () => clearTimeout(t);
    // eslint-disable-next-line react-hooks/exhaustive-deps -- only when the structure changes
  }, [shape, flow]);

  const select = useCallback((id: string | null) => {
    setSelected(id);
    setEdge(null);
    setSlot(null);
    if (id) {
      setTab((t) => (t === "code" ? t : "layer"));
    }
  }, []);

  const pickSlot = useCallback((id: string) => {
    setSlot((s) => (s === id ? null : id));
    setSheet("add");
  }, []);

  const add = useCallback(
    (type: LayerType, edgeId?: string | null, at?: { x: number; y: number }) => {
      const node = makeNode(type);
      const into = edgeId ?? target;
      edit((p) => {
        if (into) return insertOnEdge(p, into, node);
        if (at && !p.autoLayout) return { ...p, nodes: [...p.nodes, { ...node, ...at }] };
        return insertAfter(p, selected, node);
      });
      select(node.id);
      setSheet(null);
    },
    [edit, select, selected, target],
  );

  const duplicate = useCallback(() => {
    if (!current || current.type === "Input" || current.type === "Output") return;
    const node = makeNode(current.type, current.params);
    edit((p) => insertAfter(p, current.id, node));
    select(node.id);
  }, [current, edit, select]);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if (typing(e.target) || document.querySelector("dialog[open]")) return;
      const mod = e.ctrlKey || e.metaKey;
      const key = e.key.toLowerCase();
      if (mod && key === "z") {
        e.preventDefault();
        if (e.shiftKey) redo();
        else undo();
      } else if (mod && key === "y") {
        e.preventDefault();
        redo();
      } else if (mod && key === "d") {
        e.preventDefault();
        duplicate();
      } else if (e.key === "Delete" || e.key === "Backspace") {
        if (edge) edit((p) => removeEdge(p, edge));
        else if (selected) edit((p) => removeNodes(p, [selected]));
      } else if (e.key === "Escape") {
        select(null);
        setStep(null);
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [undo, redo, duplicate, edit, edge, selected, select]);

  const nodes = useMemo<LayerFlowNode[]>(
    () =>
      project.nodes.map((node) => {
        const info = analysis.info.get(node.id)!;
        const { w, h } = nodeSize(node.type);
        const caption = node.type === "Input" ? dataName : LAYERS[node.type].summary(node.params) || (node.type === "Output" ? ANSWERS[task] : "");
        return {
          id: node.id,
          type: "layer",
          position: { x: node.x, y: node.y },
          width: w,
          height: h,
          measured: { width: w, height: h },
          selected: node.id === selected,
          ariaLabel: `${nameOf(node.id)}. ${info.error ?? (info.out ? `Output ${fmt(info.out.shape)}` : "")}`,
          data: { node, info, classNames, caption, walking: node.id === walkingId },
        };
      }),
    [project.nodes, dataName, task, analysis, selected, classNames, nameOf, walkingId],
  );

  const edges = useMemo<LayerFlowEdge[]>(
    () =>
      project.edges.map((e) => {
        const a = analysis.info.get(e.source)!;
        const b = analysis.info.get(e.target)!;
        const from = a.out && fmt(a.out.shape);
        const before = a.ins[0] && fmt(a.ins[0].shape);
        const far = b.depth - a.depth > 1;
        const skip = far && !straight(project.nodes, project.nodes.find((n) => n.id === e.source)!, project.nodes.find((n) => n.id === e.target)!);
        return {
          id: e.id,
          type: "flow",
          source: e.source,
          target: e.target,
          selected: e.id === edge,
          // The shape is only worth repeating where it changed, and where no caption is in the way.
          data: { skip, label: from && far === skip && (from !== before || skip || !project.autoLayout) ? from : "", walking: e.target === walkingId, target: e.id === target, onInsert: pickSlot },
        };
      }),
    [project.nodes, project.edges, project.autoLayout, analysis, edge, target, walkingId, pickSlot],
  );

  const onNodesChange = useCallback(
    (changes: NodeChange<LayerFlowNode>[]) => {
      const moved = new Map(changes.flatMap((c) => (c.type === "position" && c.position && c.dragging ? [[c.id, c.position] as const] : [])));
      if (moved.size) {
        edit((p) => ({ ...p, autoLayout: false, nodes: p.nodes.map((n) => (moved.has(n.id) ? { ...n, ...moved.get(n.id)! } : n)) }), "drag");
      }
      const picked = changes.find((c) => c.type === "select" && c.selected);
      if (picked && picked.type === "select") select(picked.id);
    },
    [edit, select],
  );

  const onEdgesChange = useCallback((changes: EdgeChange<LayerFlowEdge>[]) => {
    const picked = changes.find((c) => c.type === "select" && c.selected);
    if (picked && picked.type === "select") {
      setEdge(picked.id);
      setSelected(null);
    }
  }, []);

  const onDrop = (e: DragEvent) => {
    e.preventDefault();
    const type = e.dataTransfer.getData(DRAG_TYPE);
    if (!isLayerType(type)) return;
    const at = flow.screenToFlowPosition({ x: e.clientX, y: e.clientY });
    add(type, nearestEdge(project, at), at);
  };

  const open = (next: Project, message: string) => {
    edit(() => next);
    select(null);
    setTab("setup");
    setStep(null);
    setStarting(false);
    setNotice(`${message} Undo brings back the last one.`);
    setTimeout(() => void flow.fitView({ ...FIT, duration: 250 }), 60);
  };

  const toColab = async () => {
    const name = await saveNotebook(project);
    if (!name) {
      if (analysis.problem) select(analysis.problem.id);
      setNotice("Fix the highlighted layer first, then open it in Colab.");
      return;
    }
    window.open(COLAB_URL, "_blank", "noopener");
    setColab(name);
  };

  const share = async () => {
    const link = `${window.location.origin}/builder${shareHash(project)}`;
    setNotice((await copy(link)) ? "Link copied. Anyone who opens it gets their own copy." : "Your browser blocked copying. Use Save instead.");
  };

  const problemFix = analysis.problem && analysis.info.get(analysis.problem.id)!.fix;
  const problemType = analysis.problem && project.nodes.find((n) => n.id === analysis.problem!.id)!.type;
  /** One-click fixes would not get there, usually because the data changed kind. Branches are fixed by connecting them instead. */
  const stuck = useMemo(() => problemType && !LAYERS[problemType].multi && !analyze(autoFix(project)).ok, [problemType, project]);

  return (
    <div className="builder">
      <header className="topbar">
        <Link href="/" className="brand">
          easy deep learning
        </Link>
        <input
          className="name"
          aria-label="Network name"
          value={project.name}
          maxLength={60}
          onChange={(e) => edit((p) => ({ ...p, name: e.target.value }), "name")}
          onBlur={() => !project.name.trim() && edit((p) => ({ ...p, name: "My network" }), "name")}
        />
        {page && (
          <Link href={`/networks/${page}`} className="link wide-only" prefetch={false}>
            How it works
          </Link>
        )}
        <div className="row">
          <button type="button" className="btn icon" disabled={!canUndo} onClick={undo} aria-label="Undo" title="Undo (Ctrl+Z)">
            ↶
          </button>
          <button type="button" className="btn icon" disabled={!canRedo} onClick={redo} aria-label="Redo" title="Redo (Ctrl+Y)">
            ↷
          </button>
        </div>
        <div className="row push">
          <button type="button" className="btn" onClick={() => setStarting(true)}>
            New
          </button>
          <button type="button" className="btn" onClick={() => download(`${fileStem(project.name)}.json`, JSON.stringify(project, null, 2), "application/json")}>
            Save
          </button>
          <button type="button" className="btn" onClick={() => void share()}>
            Share
          </button>
          <ThemeToggle />
          <button type="button" className="btn primary" onClick={() => void toColab()}>
            Open in Colab
          </button>
        </div>
      </header>

      <aside className={`panel left ${sheet === "add" ? "is-open" : ""}`} aria-label="Layers">
        <Palette
          where={target ? "Goes into the highlighted gap." : current && current.type !== "Output" ? `Goes after ${nameOf(current.id)}.` : "Goes at the end, before Output."}
          onCancel={target ? () => setSlot(null) : null}
          onAdd={(t) => add(t)}
        />
      </aside>

      <main className="canvas" onDragOver={(e) => e.preventDefault()} onDrop={onDrop}>
        <ReactFlow
          nodes={nodes}
          edges={edges}
          nodeTypes={nodeTypes}
          edgeTypes={edgeTypes}
          onNodesChange={onNodesChange}
          onEdgesChange={onEdgesChange}
          onConnect={(c) => edit((p) => connect(p, c.source, c.target))}
          isValidConnection={(c) => canConnect(project, c.source, c.target)}
          onPaneClick={() => {
            select(null);
            setSheet(null);
          }}
          onNodeClick={(_, n) => {
            select(n.id);
            setSheet("details");
          }}
          deleteKeyCode={null}
          selectionKeyCode={null}
          multiSelectionKeyCode={null}
          fitView
          fitViewOptions={FIT}
          minZoom={0.15}
          maxZoom={2.5}
          colorMode={theme}
        >
          <Background variant={BackgroundVariant.Dots} gap={22} size={1.2} />
          <Controls showInteractive={false} position="bottom-right" />
        </ReactFlow>

        <div className="status">
          {analysis.ok ? (
            <>
              <p>
                <strong>{analysis.totalParams.toLocaleString("en-US")}</strong> weights in <strong>{steps.length - 2}</strong> layers
              </p>
              <button type="button" className="btn small" onClick={() => setStep(step === null ? 0 : null)}>
                {step === null ? "Follow the data" : "Stop"}
              </button>
              {!project.autoLayout && (
                <button type="button" className="btn small" onClick={() => edit(layout)}>
                  Tidy up
                </button>
              )}
            </>
          ) : (
            <div className="callout is-bad" role="status">
              <p>{analysis.problem?.message ?? "Connect your layers to the output."}</p>
              {analysis.problem && (
                <div className="row">
                  {problemFix && !stuck && (
                    <button type="button" className="btn small" onClick={() => edit((p) => applyFix(p, analysis.problem!.id, problemFix))}>
                      {problemFix.label}
                    </button>
                  )}
                  {stuck && (
                    <button type="button" className="btn small" onClick={() => open(starterFor(project), "Built a network for this data.")}>
                      Build one that fits this data
                    </button>
                  )}
                  <button type="button" className="btn small" onClick={() => select(analysis.problem!.id)}>
                    Show me
                  </button>
                </div>
              )}
            </div>
          )}
        </div>
        {walkingId && step !== null && <Walkthrough steps={steps} at={Math.min(step, steps.length - 1)} onStep={setStep} onClose={() => setStep(null)} />}
        <div className="toast" role="status">
          {notice && <p>{notice}</p>}
        </div>
      </main>

      <aside className={`panel right ${sheet === "details" ? "is-open" : ""}`} aria-label="Details">
        <div className="tabs" role="tablist">
          <button type="button" role="tab" aria-selected={tab === "layer"} onClick={() => setTab("layer")}>
            Layer
          </button>
          <button type="button" role="tab" aria-selected={tab === "setup"} onClick={() => setTab("setup")}>
            Data
          </button>
          <button type="button" role="tab" aria-selected={tab === "code"} onClick={() => setTab("code")}>
            Code
          </button>
        </div>
        {tab === "code" ? (
          <CodePanel project={project} analysis={analysis} selected={selected} onSelect={select} onColab={() => void toColab()} />
        ) : tab === "setup" ? (
          <SetupPanel project={project} analysis={analysis} edit={edit} />
        ) : current ? (
          <LayerPanel key={current.id} project={project} analysis={analysis} node={current} nameOf={nameOf} edit={edit} onDuplicate={duplicate} onSetup={() => setTab("setup")} />
        ) : (
          <div className="empty">
            <p>
              <strong>Click a layer to see what it does.</strong>
            </p>
            <p>You can change its settings here, and everything after it resizes to match.</p>
          </div>
        )}
      </aside>

      <nav className="dock" aria-label="Panels">
        <button type="button" aria-pressed={sheet === "add"} onClick={() => setSheet(sheet === "add" ? null : "add")}>
          Add a layer
        </button>
        <button type="button" aria-pressed={sheet === "details"} onClick={() => setSheet(sheet === "details" ? null : "details")}>
          Details
        </button>
      </nav>

      {starting && <StartDialog project={project} onOpen={open} onClose={() => setStarting(false)} />}
      {colab && <ColabDialog project={project} file={colab} onClose={() => setColab(null)} />}
    </div>
  );
}

/** The connection a dropped layer should split, if it landed near one. */
function nearestEdge(p: Project, at: { x: number; y: number }): string | null {
  const byId = new Map(p.nodes.map((n) => [n.id, n]));
  let best: { id: string; d: number } | null = null;
  for (const e of p.edges) {
    const s = byId.get(e.source)!;
    const t = byId.get(e.target)!;
    const a = { x: s.x + nodeSize(s.type).w, y: s.y + nodeSize(s.type).anchor };
    const b = { x: t.x, y: t.y + nodeSize(t.type).anchor };
    const d = Math.hypot(at.x - (a.x + b.x) / 2, at.y - (a.y + b.y) / 2);
    if (!best || d < best.d) best = { id: e.id, d };
  }
  return best && best.d < 110 ? best.id : null;
}

export function Builder() {
  return (
    <ReactFlowProvider>
      <Workspace />
    </ReactFlowProvider>
  );
}
