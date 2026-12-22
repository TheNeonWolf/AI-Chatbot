"use client";

import { useState } from "react";
import { ChevronDown, Cpu } from "lucide-react";
import { MODEL_FACTS } from "@/lib/constants";
import type { HealthResponse } from "@/lib/types";

export default function ModelPanel({
  health,
  backendDown,
}: {
  health: HealthResponse | null;
  backendDown: boolean;
}) {
  const [open, setOpen] = useState(false);
  const status = backendDown
    ? { label: "Backend offline", color: "bg-red-400" }
    : health?.model_loaded
      ? health.model_status && health.model_status !== "fresh"
        ? { label: "Model loaded (out of date)", color: "bg-amber-400" }
        : { label: "Model loaded", color: "bg-emerald-400" }
      : health
        ? { label: "Model not loaded", color: "bg-amber-400" }
        : { label: "Connecting…", color: "bg-zinc-500" };

  return (
    <div className="rounded-xl border border-white/10 bg-white/[0.03]">
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        aria-expanded={open}
        className="flex w-full items-center gap-2 px-3 py-2.5 text-sm text-zinc-300 hover:text-white"
      >
        <Cpu className="h-4 w-4 text-indigo-300" />
        <span className="flex-1 text-left">Model information</span>
        <ChevronDown
          className={`h-4 w-4 transition-transform ${open ? "rotate-180" : ""}`}
        />
      </button>
      {open && (
        <div className="space-y-2 border-t border-white/10 px-3 py-3 text-xs">
          <p className="flex items-center gap-2 text-zinc-300">
            <span className={`h-2 w-2 rounded-full ${status.color}`} />
            {status.label}
          </p>
          {health?.detail && (
            <p className="rounded-lg bg-amber-500/10 p-2 leading-relaxed text-amber-200/90">
              {health.detail}
            </p>
          )}
          <dl className="space-y-1.5">
            {MODEL_FACTS.map(([k, v]) => (
              <div key={k} className="flex justify-between gap-2">
                <dt className="text-zinc-500">{k}</dt>
                <dd className="text-right text-zinc-200">{v}</dd>
              </div>
            ))}
            <div className="flex justify-between gap-2">
              <dt className="text-zinc-500">Supported intents</dt>
              <dd className="text-zinc-200">
                {health?.model_loaded ? health.intent_count : "—"}
              </dd>
            </div>
            <div className="flex justify-between gap-2">
              <dt className="text-zinc-500">Confidence threshold</dt>
              <dd className="text-zinc-200">
                {health?.confidence_threshold ?? "—"}
              </dd>
            </div>
          </dl>
          <p className="pt-1 leading-relaxed text-zinc-500">
            A custom network trained on intents.json. Replies are chosen from
            the predicted intent — no external LLM is used.
          </p>
        </div>
      )}
    </div>
  );
}
