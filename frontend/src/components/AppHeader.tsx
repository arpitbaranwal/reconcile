"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { ThemeToggle } from "@/components/ThemeToggle";

const NAV_ITEMS = [
  { href: "/", label: "Review" },
  { href: "/accuracy", label: "Accuracy" },
  { href: "/filings", label: "Filings" },
];

export function AppHeader() {
  const pathname = usePathname();

  return (
    <header className="sticky top-0 z-30 h-[52px] shrink-0 border-b border-[var(--border-hairline)] bg-[var(--bg-panel)] px-4 sm:px-6">
      <div className="mx-auto flex h-full max-w-[1760px] items-center justify-between gap-4">
        <Link
          href="/"
          className="flex items-center gap-2.5 text-[var(--text-primary)] focus:outline-none"
        >
          <span
            aria-hidden="true"
            className="flex h-6 w-6 items-center justify-center rounded-[4px] border border-[var(--text-primary)]"
          >
            <svg width="12" height="12" viewBox="0 0 12 12" fill="none">
              <rect x="1.5" y="2" width="4" height="8" rx="0.5" fill="currentColor" />
              <rect
                x="6.5"
                y="2"
                width="4"
                height="8"
                rx="0.5"
                stroke="currentColor"
                strokeWidth="1.25"
              />
            </svg>
          </span>
          <span className="text-[15px] font-semibold tracking-[-0.015em]">
            Reconcile
          </span>
        </Link>

        <nav aria-label="Primary navigation" className="flex h-full items-center gap-6 sm:gap-8">
          {NAV_ITEMS.map((item) => {
            const active =
              item.href === "/" ? pathname === "/" : pathname.startsWith(item.href);
            return (
              <Link
                key={item.href}
                href={item.href}
                className={`relative flex h-full items-center text-[13px] font-medium transition-colors ${
                  active
                    ? "text-[var(--text-primary)]"
                    : "text-[var(--text-secondary)] hover:text-[var(--text-primary)]"
                }`}
              >
                {item.label}
                {active && (
                  <span className="absolute inset-x-0 bottom-0 h-[2px] bg-[var(--text-primary)]" />
                )}
              </Link>
            );
          })}
        </nav>

        <div className="flex items-center">
          <ThemeToggle />
        </div>
      </div>
    </header>
  );
}
