import Link from "next/link";
import type { ReactNode } from "react";
import { ThemeToggle } from "./ThemeToggle";

export function SiteHeader({ children }: { children?: ReactNode }) {
  return (
    <header className="landing-top">
      <Link href="/" className="brand">
        easy deep learning
      </Link>
      <div className="row push">
        {children}
        <ThemeToggle />
        <Link href="/builder" className="btn">
          Open the builder
        </Link>
      </div>
    </header>
  );
}
