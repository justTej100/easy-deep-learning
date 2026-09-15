import type { Metadata } from "next";
import { BuilderLoader } from "./BuilderLoader";

export const metadata: Metadata = { title: "Builder | easy deep learning" };

export default function BuilderPage() {
  return <BuilderLoader />;
}
