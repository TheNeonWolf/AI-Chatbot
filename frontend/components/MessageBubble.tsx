"use client";

import { useState } from "react";
import { AlertTriangle, Bot, ChevronDown, User } from "lucide-react";
import type { Message } from "@/lib/types";

function PredictionDetails({ meta }: { meta: NonNullable<Message["meta"]> }) {
  const [open, setOpen] = useState(false);
  const pct = meta.confidence != null ? Math.round(meta.confidence * 100) : null;
  const intent = meta.intent ?? meta.rejectedIntent;

  return (
    <div className="mt-2 text-xs">
      <button
        type="button"
        onClick={() => setOpen((o) => !o)}
        aria-expanded={open}
        className="flex items-center gap-1 text-zinc-500 transition-colors hover:text-zinc-300"
      >
        <ChevronDown
          className={`h-3 w-3 transition-transform ${open ? "rotate-180" : ""}`}
        />
        Prediction details
      </button>
      {open && (
        <div
          data-testid="prediction-details"
          className="mt-2 space-y-2 rounded-xl border border-white/10 bg-black/30 p-3 font-mono"
        >
          <div className="flex justify-between gap-4">
            <span className="text-zinc-500">
              {meta.recognized ? "Predicted intent" : "Rejected intent"}
            </span>
            <span className="text-indigo-200">{intent ?? "none"}</span>
          </div>
          <div>
            <div className="flex justify-between">
              <span className="text-zinc-500">Confidence</span>
              <span className="text-zinc-200">
                {pct != null ? `${(meta.confidence! * 100).toFixed(1)}%` : "n/a"}
              </span>
            </div>
            {pct != null && (
              <div className="mt-1 h-1.5 overflow-hidden rounded-full bg-white/10">
                <div
                  className={`h-full rounded-full ${meta.recognized ? "bg-indigo-400" : "bg-amber-400"}`}
                  style={{ width: `${pct}%` }}
                />
              </div>
            )}
          </div>
          {!meta.recognized && (
            <p className="font-sans text-amber-300/80">
              {meta.confidence != null
                ? "Below the confidence threshold, so the fallback reply was used."
                : "No known words in the message; the model was not run."}
            </p>
          )}
          <p className="font-sans leading-relaxed text-zinc-500">
            Confidence is the model&apos;s softmax score for the top intent. It
            is not a guarantee that the answer is correct.
          </p>
        </div>
      )}
    </div>
  );
}

export default function MessageBubble({ message }: { message: Message }) {
  const isUser = message.role === "user";
  return (
    <div
      className={`msg-in flex gap-3 ${isUser ? "flex-row-reverse" : ""}`}
      data-testid={`message-${message.role}`}
    >
      <div
        className={`mt-1 flex h-8 w-8 shrink-0 items-center justify-center rounded-full ${
          isUser ? "bg-zinc-700" : "bg-gradient-to-br from-indigo-500 to-violet-600"
        }`}
      >
        {isUser ? <User className="h-4 w-4" /> : <Bot className="h-4 w-4" />}
      </div>
      <div className={`max-w-[85%] sm:max-w-[75%] ${isUser ? "items-end" : ""}`}>
        <div
          className={`whitespace-pre-wrap break-words rounded-2xl px-4 py-2.5 text-[15px] leading-relaxed ${
            isUser
              ? "rounded-tr-md bg-indigo-600 text-white"
              : message.error
                ? "rounded-tl-md border border-red-500/30 bg-red-500/10 text-red-100"
                : "rounded-tl-md border border-white/10 bg-white/[0.05] text-zinc-100"
          }`}
        >
          {message.error && (
            <AlertTriangle className="mr-2 inline h-4 w-4 -translate-y-px text-red-300" />
          )}
          {message.content}
        </div>
        {!isUser && message.meta && <PredictionDetails meta={message.meta} />}
      </div>
    </div>
  );
}

export function TypingIndicator() {
  return (
    <div className="msg-in flex gap-3" role="status" aria-label="Assistant is typing">
      <div className="mt-1 flex h-8 w-8 shrink-0 items-center justify-center rounded-full bg-gradient-to-br from-indigo-500 to-violet-600">
        <Bot className="h-4 w-4" />
      </div>
      <div className="flex items-center gap-1.5 rounded-2xl rounded-tl-md border border-white/10 bg-white/[0.05] px-4 py-3.5">
        {[0, 1, 2].map((i) => (
          <span
            key={i}
            className="typing-dot h-1.5 w-1.5 rounded-full bg-zinc-300"
            style={{ animationDelay: `${i * 0.15}s` }}
          />
        ))}
      </div>
    </div>
  );
}
