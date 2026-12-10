"use client";
import { useEffect, useState } from "react";
import { API_MODE, STATIC, getMetrics } from "@/lib/api";
import snapshot from "@/lib/metrics.snapshot.json";
import type { MetricsResponse } from "@/lib/types";
import { ArchFlow } from "@/components/arch/arch-flow";

export default function ArchitecturePage() {
  const [m, setM] = useState<MetricsResponse | null>(STATIC ? (snapshot as unknown as MetricsResponse) : null);
  const [err, setErr] = useState<string | null>(null);

  // This page is always dark, nav and footer included.
  useEffect(() => {
    document.documentElement.classList.add("force-dark");
    return () => document.documentElement.classList.remove("force-dark");
  }, []);

  useEffect(() => {
    if (STATIC || API_MODE === "mock") return;   // fixture numbers are not measurements; show none
    getMetrics().then(setM).catch((e) => setErr(e.message));
  }, []);

  const reason = STATIC ? undefined : API_MODE === "mock"
    ? "Mock mode: the sample numbers in mock data are not measurements, so none are shown. Run the live API to see real ones."
    : err ? `Could not load /metrics (${err}). Start the API with \`make api\` and reload.` : undefined;

  return (
    <div className="flex h-full flex-col">
      <div className="shrink-0 px-4 pb-3 pt-6 sm:px-6">
        <div className="mx-auto max-w-6xl">
          <h1 className="font-serif text-[28px] font-semibold leading-tight tracking-[-0.01em]">How an answer is made</h1>
          <p className="mt-1.5 max-w-prose text-sm text-muted">
            Nine stages, left to right. Click one to see what it does, where it lives in the code, and what the evals measured for it.
          </p>
        </div>
      </div>
      <div className="min-h-0 flex-1">
        <ArchFlow metrics={m} unavailableReason={reason} />
      </div>
    </div>
  );
}
