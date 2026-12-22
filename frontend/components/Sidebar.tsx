"use client";

import { Bot, MessageSquare, PanelLeftClose, Plus, Trash2, X } from "lucide-react";
import ModelPanel from "./ModelPanel";
import type { Conversation, HealthResponse } from "@/lib/types";

interface Props {
  conversations: Conversation[];
  activeId: string | null;
  open: boolean;
  health: HealthResponse | null;
  backendDown: boolean;
  onNew: () => void;
  onSelect: (id: string) => void;
  onDelete: (id: string) => void;
  onClearAll: () => void;
  onClose: () => void;
}

export default function Sidebar({
  conversations,
  activeId,
  open,
  health,
  backendDown,
  onNew,
  onSelect,
  onDelete,
  onClearAll,
  onClose,
}: Props) {
  const sorted = [...conversations].sort((a, b) => b.updatedAt - a.updatedAt);
  return (
    <>
      {open && (
        <div
          className="fixed inset-0 z-30 bg-black/60 md:hidden"
          onClick={onClose}
          aria-hidden
        />
      )}
      <aside
        aria-label="Sidebar"
        className={`fixed inset-y-0 left-0 z-40 flex w-72 flex-col border-r border-white/10 bg-[#0d1017] p-3 transition-transform duration-300 md:static md:z-auto ${
          open ? "translate-x-0" : "-translate-x-full md:hidden"
        }`}
      >
        <div className="flex items-center gap-2 px-1 pb-3">
          <div className="flex h-8 w-8 items-center justify-center rounded-lg bg-gradient-to-br from-indigo-500 to-violet-600">
            <Bot className="h-4 w-4" />
          </div>
          <span className="flex-1 font-semibold tracking-tight">NeonBot</span>
          <button
            type="button"
            onClick={onClose}
            aria-label="Collapse sidebar"
            className="rounded-md p-1.5 text-zinc-400 hover:bg-white/10 hover:text-white"
          >
            <PanelLeftClose className="hidden h-4 w-4 md:block" />
            <X className="h-4 w-4 md:hidden" />
          </button>
        </div>

        <button
          type="button"
          onClick={onNew}
          className="mb-3 flex items-center gap-2 rounded-xl border border-white/10 bg-white/[0.04] px-3 py-2.5 text-sm font-medium transition-colors hover:bg-white/10"
        >
          <Plus className="h-4 w-4" /> New chat
        </button>

        <p className="px-1 pb-1 text-[11px] font-medium uppercase tracking-wider text-zinc-500">
          History
        </p>
        <nav className="-mx-1 flex-1 space-y-0.5 overflow-y-auto px-1" aria-label="Conversation history">
          {sorted.length === 0 && (
            <p className="px-2 py-3 text-xs text-zinc-600">No conversations yet.</p>
          )}
          {sorted.map((c) => (
            <div
              key={c.id}
              className={`group flex items-center rounded-lg ${
                c.id === activeId ? "bg-white/10" : "hover:bg-white/5"
              }`}
            >
              <button
                type="button"
                onClick={() => onSelect(c.id)}
                className="flex min-w-0 flex-1 items-center gap-2 px-2.5 py-2 text-left text-sm text-zinc-300"
              >
                <MessageSquare className="h-3.5 w-3.5 shrink-0 text-zinc-500" />
                <span className="truncate">{c.title}</span>
              </button>
              <button
                type="button"
                onClick={() => onDelete(c.id)}
                aria-label={`Delete conversation ${c.title}`}
                className="mr-1 rounded-md p-1.5 text-zinc-500 opacity-100 hover:text-red-300 md:opacity-0 md:group-hover:opacity-100"
              >
                <Trash2 className="h-3.5 w-3.5" />
              </button>
            </div>
          ))}
        </nav>

        <div className="space-y-2 pt-3">
          {conversations.length > 0 && (
            <button
              type="button"
              onClick={onClearAll}
              className="flex w-full items-center gap-2 rounded-lg px-3 py-2 text-xs text-zinc-400 hover:bg-white/5 hover:text-red-300"
            >
              <Trash2 className="h-3.5 w-3.5" /> Clear history
            </button>
          )}
          <ModelPanel health={health} backendDown={backendDown} />
        </div>
      </aside>
    </>
  );
}
