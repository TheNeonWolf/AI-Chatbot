"use client";

import { Sparkles } from "lucide-react";
import { SUGGESTED_PROMPTS } from "@/lib/constants";

export default function Welcome({
  onPick,
  disabled,
}: {
  onPick: (prompt: string) => void;
  disabled: boolean;
}) {
  return (
    <div className="mx-auto flex h-full max-w-2xl flex-col items-center justify-center px-4 text-center">
      <div className="mb-5 flex h-12 w-12 items-center justify-center rounded-2xl bg-gradient-to-br from-indigo-500 to-violet-600 shadow-lg shadow-indigo-900/40">
        <Sparkles className="h-6 w-6" />
      </div>
      <h1 className="text-3xl font-semibold tracking-tight sm:text-4xl">
        Your AI Learning Assistant
      </h1>
      <p className="mt-3 text-zinc-400">
        Explore programming, machine learning, deep learning and AI.
      </p>
      <div className="mt-8 grid w-full grid-cols-1 gap-2.5 sm:grid-cols-2">
        {SUGGESTED_PROMPTS.map((p) => (
          <button
            key={p}
            type="button"
            disabled={disabled}
            onClick={() => onPick(p)}
            className="rounded-xl border border-white/10 bg-white/[0.03] px-4 py-3 text-left text-sm text-zinc-300 transition-all hover:-translate-y-0.5 hover:border-indigo-400/40 hover:bg-white/[0.06] disabled:opacity-50"
          >
            {p}
          </button>
        ))}
      </div>
    </div>
  );
}
