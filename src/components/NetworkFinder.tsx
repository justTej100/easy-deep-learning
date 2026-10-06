"use client";

import Link from "next/link";
import { useId, useMemo, useState } from "react";
import { GROUPS, type GroupId, type Listed } from "@/core/groups";

/** Every famous network as a line of text, with a search box. Without `onOpen`, the names are links to the builder. */
export function NetworkFinder({ networks, onOpen }: { networks: Listed[]; onOpen?: (id: string) => void }) {
  const [text, setText] = useState("");
  const [group, setGroup] = useState<GroupId | "all">("all");
  const field = useId();
  const words = text.toLowerCase().split(/\s+/).filter(Boolean);
  const search = useMemo(() => networks.map((n) => ({ n, hay: `${n.name} ${n.id} ${n.year} ${n.blurb}`.toLowerCase() })), [networks]);
  const found = search.filter(({ n, hay }) => (group === "all" || n.group === group) && words.every((w) => hay.includes(w))).map(({ n }) => n);
  const groups = GROUPS.filter((g) => networks.some((n) => n.group === g.id));

  return (
    <div className="finder">
      <label className="sr-only" htmlFor={field}>
        Search the famous networks
      </label>
      <input id={field} type="search" className="field" placeholder="Search by name, year or idea" value={text} onChange={(e) => setText(e.target.value)} />
      <div className="chips" role="group" aria-label="Kind of network">
        <button type="button" className="chip" aria-pressed={group === "all"} onClick={() => setGroup("all")}>
          All <small>{networks.length}</small>
        </button>
        {groups.map((g) => (
          <button key={g.id} type="button" className="chip" aria-pressed={group === g.id} onClick={() => setGroup(g.id)}>
            {g.title} <small>{networks.filter((n) => n.group === g.id).length}</small>
          </button>
        ))}
      </div>
      <p className="hint" role="status">
        {found.length === 0 ? "Nothing matches. Try fewer words, or another kind." : `${found.length} network${found.length === 1 ? "" : "s"}`}
      </p>
      {groups.map((g) => {
        const own = found.filter((n) => n.group === g.id).sort((a, b) => a.year - b.year);
        if (!own.length) return null;
        return (
          <section key={g.id}>
            <h3>{g.title}</h3>
            <p className="hint">{g.text}</p>
            <ul>
              {own.map((n) => (
                <li key={n.id}>
                  <time>{n.year}</time>
                  {onOpen ? (
                    <button type="button" onClick={() => onOpen(n.id)}>
                      {n.name}
                    </button>
                  ) : (
                    <Link href={`/builder#open=${n.id}`} prefetch={false}>
                      {n.name}
                    </Link>
                  )}
                  {!onOpen && (
                    <Link className="link" href={`/networks/${n.page}`} prefetch={false}>
                      How it works<span className="sr-only">: {n.name}</span>
                    </Link>
                  )}
                  <p>{n.blurb}</p>
                </li>
              ))}
            </ul>
          </section>
        );
      })}
    </div>
  );
}
