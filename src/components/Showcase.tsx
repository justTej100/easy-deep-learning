import Link from "next/link";
import { isValidElement, type ReactNode } from "react";
import { analyze } from "@/core/graph";
import { SHOWCASE } from "@/core/templates";
import { Glyph, type GlyphProps } from "./Glyph";
import { NetworkSketch, glyphsOf } from "./NetworkSketch";
import { roughly } from "./words";

const FAMILIES = [
  { family: "Vision", title: "Networks that see", text: "From a single layer in 1958 to today's image models." },
  { family: "Language", title: "Networks that read and write", text: "Most of these learn to write letter by letter. Follow them down the page to see how the LSTM led to Transformers, GPT-2 and Kimi K3." },
] as const;

const networks = SHOWCASE.map((t) => ({ t, project: t.build() }));

/** What a drawing comes down to, once every component in it has run. The drawings use no hooks, so they can simply be called. */
function drawn(node: ReactNode): unknown {
  if (Array.isArray(node)) return node.map(drawn);
  if (!isValidElement<{ children?: ReactNode }>(node)) return node || null;
  if (typeof node.type === "function") return drawn((node.type as (props: object) => ReactNode)(node.props));
  const { children, ...rest } = node.props;
  return [typeof node.type === "string" ? node.type : "", rest, drawn(children)];
}

/** The same drawings come back all the time, so each distinct one is defined once and pointed to from then on. */
const drawings = new Map<string, { id: string; glyph: GlyphProps }>();
const shared = (glyph: GlyphProps) => {
  const look = JSON.stringify(drawn(<Glyph {...glyph} />));
  if (!drawings.has(look)) drawings.set(look, { id: `g${drawings.size}`, glyph });
  return drawings.get(look)!.id;
};
for (const { project } of networks) for (const glyph of glyphsOf(project).values()) shared(glyph);

/** Rendered once at build time, so the pictures cost visitors no JavaScript. */
export function Showcase() {
  return (
    <section className="showcase" id="architectures">
      <h2>Famous networks, ready to open</h2>
      <p className="showcase-lead">Built from the same blocks as the originals and shrunk so a free Colab GPU can train them. Open one and take it apart, or read how it works.</p>
      <svg className="glyph" width={0} height={0} style={{ position: "absolute" }} aria-hidden>
        <defs>
          {[...drawings.values()].map(({ id, glyph }) => (
            <g key={id} id={id}>
              <Glyph {...glyph} />
            </g>
          ))}
        </defs>
      </svg>
      {FAMILIES.map(({ family, title, text }) => (
        <div key={family} className="era">
          <h3>{title}</h3>
          <p>{text}</p>
          <ol>
            {networks.filter(({ t }) => t.about.family === family).map(({ t, project }) => {
              const weights = analyze(project).totalParams;
              return (
                <li key={t.id} className="work">
                  <NetworkSketch project={project} label="" shared={shared} />
                  <div className="work-text">
                    <h4>
                      <Link href={`/builder#open=${t.id}`} prefetch={false}>
                        {t.name}
                      </Link>
                      <time>{t.about.year}</time>
                    </h4>
                    <p>{t.blurb}</p>
                    <p className="hint">{t.about.mini}</p>
                    <dl>
                      <div>
                        <dt>Weights here</dt>
                        <dd>{roughly(weights)}</dd>
                      </div>
                      <div>
                        <dt>Original</dt>
                        <dd>{t.about.original}</dd>
                      </div>
                      <Link className="link" href={`/networks/${t.page}`} prefetch={false}>
                        How it works<span className="sr-only">: {t.name}</span>
                      </Link>
                    </dl>
                  </div>
                </li>
              );
            })}
          </ol>
        </div>
      ))}
    </section>
  );
}
