"use client";

import { useTheme } from "./theme";

export function ThemeToggle() {
  const [, toggle] = useTheme();
  return (
    <button type="button" className="btn icon" onClick={toggle} aria-label="Switch between light and dark" title="Light or dark">
      <svg width="16" height="16" viewBox="0 0 16 16" aria-hidden>
        <circle cx="8" cy="8" r="6" fill="none" stroke="currentColor" strokeWidth="1.5" />
        <path d="M8 2a6 6 0 0 1 0 12z" fill="currentColor" />
      </svg>
    </button>
  );
}
