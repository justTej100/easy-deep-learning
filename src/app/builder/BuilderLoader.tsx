"use client";

import dynamic from "next/dynamic";

/** The builder reads the link and saved work from the browser, so it only renders there. */
export const BuilderLoader = dynamic(() => import("@/components/builder/Builder").then((m) => m.Builder), {
  ssr: false,
  loading: () => <div className="loading">Opening the builder…</div>,
});
