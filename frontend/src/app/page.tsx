import { Suspense } from "react";
import { ReviewWorkspace } from "@/components/ReviewWorkspace";

export default function HomePage() {
  return (
    <Suspense
      fallback={
        <div className="flex flex-1 items-center justify-center p-12 text-[13px] text-[var(--text-secondary)]">
          Loading presentation review workspace...
        </div>
      }
    >
      <ReviewWorkspace />
    </Suspense>
  );
}
