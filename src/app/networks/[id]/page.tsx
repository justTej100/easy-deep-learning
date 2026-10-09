import type { Metadata } from "next";
import Link from "next/link";
import { LayerIcon } from "@/components/Glyph";
import { Inside } from "@/components/Inside";
import { NetworkSketch } from "@/components/NetworkSketch";
import { SiteHeader } from "@/components/SiteHeader";
import { describe, roughly } from "@/components/words";
import { resolveData } from "@/core/datasets";
import { EXPLAINED } from "@/core/explain";
import { analyze } from "@/core/graph";
import { insideOf, type Flow } from "@/core/inside";
import { LAYERS, fmt } from "@/core/layers";
import { PAGES, SHOWCASE } from "@/core/templates";
import type { NetNode } from "@/core/types";

export const dynamicParams = false;
export const generateStaticParams = () => PAGES.map(({ id }) => ({ id }));

const JOBS = { classify: "picks a label", detect: "finds objects and draws boxes", write: "guesses the next letter", play: "picks the next move in a game" };
const ORIGINALS: Record<string, string> = { varies: "The original came in many sizes.", "not published": "The size of the original was not published." };
const nameOf = (id: string) => PAGES.find((p) => p.id === id)!.name;

export async function generateMetadata({ params }: PageProps<"/networks/[id]">): Promise<Metadata> {
  const { id } = await params;
  const t = PAGES.find((p) => p.id === id)!;
  return { title: `How ${t.name} works | easy deep learning`, description: t.blurb };
}

function Links({ title, ids }: { title: string; ids: string[] }) {
  if (!ids.length) return null;
  return (
    <div>
      <h3>{title}</h3>
      <ul>
        {ids.map((id) => (
          <li key={id}>
            <Link className="link" href={`/networks/${id}`} prefetch={false}>
              {nameOf(id)}
            </Link>
          </li>
        ))}
      </ul>
    </div>
  );
}

export default async function NetworkPage({ params }: PageProps<"/networks/[id]">) {
  const { id } = await params;
  const at = PAGES.findIndex((p) => p.id === id);
  const t = PAGES[at];
  const { about } = t;
  const story = EXPLAINED[id];
  const project = t.build();
  const a = analyze(project);
  const data = resolveData(project.data);
  const byId = new Map(project.nodes.map((n) => [n.id, n]));
  const path = a.order.filter((n) => a.info.get(n)!.used).map((n) => byId.get(n)!);
  const versions = SHOWCASE.filter((s) => s.page === id);

  // Every kind of block once, in the order the data meets them. Different sizes of the same block count as one: the fullest is shown.
  const parts = (flow: Flow): number => flow.reduce((n, part) => n + 1 + (typeof part === "string" ? 0 : part.lanes.reduce((m, lane) => m + 1 + parts(lane), 0)), 0);
  const blocks = new Map<string, { node: NetNode; inside: Flow }>();
  const plain = new Set<NetNode["type"]>();
  for (const node of path) {
    const { ins, out } = a.info.get(node.id)!;
    const inside = insideOf(node.type, node.params, !ins[0] || !out || fmt(ins[0].shape) === fmt(out.shape));
    if (!inside) {
      if (node.type !== "Input" && node.type !== "Output") plain.add(node.type);
      continue;
    }
    const known = `${node.type} ${["shift", "grid", "fused"].filter((k) => node.params[k])}`;
    if (!blocks.has(known) || parts(blocks.get(known)!.inside) < parts(inside)) blocks.set(known, { node, inside });
  }

  return (
    <div className="landing">
      <SiteHeader>
        <Link href="/#architectures" className="btn wide-only">
          Famous networks
        </Link>
      </SiteHeader>

      <main className="explain">
        <header className="explain-head">
          <time>{about.year}</time>
          <h1>{t.name}</h1>
          <p>{t.blurb}</p>
          <div className="row">
            {versions.map((v, i) => (
              <Link key={v.id} href={`/builder#open=${v.id}`} className={`btn ${i ? "" : "primary"}`} prefetch={false}>
                {i ? "Open the original size" : "Open in the builder"}
              </Link>
            ))}
            <a className="link" href={about.source} target="_blank" rel="noreferrer">
              Read the source
            </a>
          </div>
        </header>

        <figure className="explain-picture">
          <NetworkSketch project={project} label={`Drawing of ${t.name}, layer by layer`} />
          <figcaption className="hint">
            The version you can open here has {roughly(a.totalParams)} weights and {project.nodes.some((n) => n.params.goal === "rebuild") ? "rebuilds a picture" : JOBS[data.task]}. {ORIGINALS[about.original] ?? `The original has ${about.original}.`} {about.mini}
          </figcaption>
        </figure>

        <div className="explain-story">
          <section>
            <h2>The problem</h2>
            <p>{story.problem}</p>
          </section>
          <section>
            <h2>How it works</h2>
            <ol className="steps">
              {story.idea.map((step) => (
                <li key={step}>{step}</li>
              ))}
            </ol>
          </section>
          <section>
            <h2>Why it mattered</h2>
            <p>{story.legacy}</p>
          </section>
        </div>

        {blocks.size > 0 && (
          <section>
            <h2>Inside its blocks</h2>
            <p className="explain-lead">Data enters at the top. Where a block splits, every lane gets the same input, and a bare line passes it on unchanged.</p>
            <div className="blocks">
              {[...blocks.values()].map(({ node, inside }) => {
                const def = LAYERS[node.type];
                return (
                  <article key={node.id} className="block-card" data-kind={def.category}>
                    <div>
                      <h3>
                        <LayerIcon type={node.type} size={34} />
                        {def.label}
                      </h3>
                      <p>{def.what}</p>
                      <p className="hint">{def.why}</p>
                    </div>
                    <Inside flow={inside} />
                  </article>
                );
              })}
            </div>
          </section>
        )}

        <section>
          <h2>Follow the data</h2>
          <p className="explain-lead">Each row shows what leaves that layer, and how many weights it learned to get there.</p>
          <div className="trace">
            <table>
              <thead>
                <tr>
                  <th>Layer</th>
                  <th>What comes out</th>
                  <th>Weights</th>
                </tr>
              </thead>
              <tbody>
                {path.map((node) => {
                  const { out, params: weights } = a.info.get(node.id)!;
                  const def = LAYERS[node.type];
                  const detail = def.summary(node.params);
                  return (
                    <tr key={node.id} data-kind={def.category}>
                      <th scope="row">
                        <LayerIcon type={node.type} size={22} />
                        {def.label} {detail && <small>{detail}</small>}
                      </th>
                      <td>{out && describe(out)}</td>
                      <td>{weights ? weights.toLocaleString("en-US") : ""}</td>
                    </tr>
                  );
                })}
              </tbody>
            </table>
          </div>
        </section>

        {plain.size > 0 && (
          <section>
            <h2>The simpler layers</h2>
            <dl className="glossary">
              {[...plain].map((type) => (
                <div key={type}>
                  <dt>{LAYERS[type].label}</dt>
                  <dd>{LAYERS[type].what}</dd>
                </div>
              ))}
            </dl>
          </section>
        )}

        <section>
          <h2>Try this</h2>
          <ul className="tries">
            {story.tries.map((idea) => (
              <li key={idea}>{idea}</li>
            ))}
          </ul>
        </section>

        <nav className="explain-links" aria-label="Related networks">
          <Links title="Builds on" ids={story.from ?? []} />
          <Links title="Led to" ids={PAGES.filter((p) => EXPLAINED[p.id].from?.includes(id)).map((p) => p.id)} />
          <Links title="Keep reading" ids={[PAGES[at - 1]?.id, PAGES[at + 1]?.id].filter(Boolean)} />
        </nav>
      </main>
    </div>
  );
}
