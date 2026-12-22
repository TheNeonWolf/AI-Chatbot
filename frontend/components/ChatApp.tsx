"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { Eraser, PanelLeftOpen } from "lucide-react";
import Sidebar from "./Sidebar";
import Welcome from "./Welcome";
import Composer from "./Composer";
import MessageBubble, { TypingIndicator } from "./MessageBubble";
import { getHealth, sendChatMessage } from "@/lib/api";
import {
  loadConversations,
  newId,
  saveConversations,
  titleFrom,
} from "@/lib/storage";
import type { Conversation, HealthResponse, Message } from "@/lib/types";

export default function ChatApp() {
  const [conversations, setConversations] = useState<Conversation[]>([]);
  const [activeId, setActiveId] = useState<string | null>(null);
  const [loading, setLoading] = useState(false);
  const [hydrated, setHydrated] = useState(false);
  const [sidebarOpen, setSidebarOpen] = useState(true);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [backendDown, setBackendDown] = useState(false);
  const bottomRef = useRef<HTMLDivElement>(null);

  // Load history from localStorage on the client only.
  useEffect(() => {
    // eslint-disable-next-line react-hooks/set-state-in-effect
    setConversations(loadConversations());
    setHydrated(true);
    if (window.innerWidth < 768) setSidebarOpen(false);
  }, []);

  useEffect(() => {
    if (hydrated) saveConversations(conversations);
  }, [conversations, hydrated]);

  useEffect(() => {
    getHealth()
      .then((h) => {
        setHealth(h);
        setBackendDown(false);
      })
      .catch(() => setBackendDown(true));
  }, []);

  const active = conversations.find((c) => c.id === activeId) ?? null;

  useEffect(() => {
    bottomRef.current?.scrollIntoView?.({ behavior: "smooth", block: "end" });
  }, [active?.messages.length, loading]);

  const updateConversation = useCallback(
    (id: string, fn: (c: Conversation) => Conversation) =>
      setConversations((prev) => prev.map((c) => (c.id === id ? fn(c) : c))),
    []
  );

  const send = useCallback(
    async (text: string) => {
      if (loading) return;
      const now = Date.now();
      const userMsg: Message = {
        id: newId(),
        role: "user",
        content: text,
        createdAt: now,
      };

      let convId = activeId;
      if (!convId || !conversations.some((c) => c.id === convId)) {
        convId = newId();
        const conv: Conversation = {
          id: convId,
          title: titleFrom(text),
          createdAt: now,
          updatedAt: now,
          messages: [userMsg],
        };
        setConversations((prev) => [conv, ...prev]);
        setActiveId(convId);
      } else {
        updateConversation(convId, (c) => ({
          ...c,
          updatedAt: now,
          messages: [...c.messages, userMsg],
        }));
      }

      setLoading(true);
      const id = convId;
      let reply: Message;
      try {
        const res = await sendChatMessage(text);
        setBackendDown(false);
        reply = {
          id: newId(),
          role: "assistant",
          content: res.response,
          createdAt: Date.now(),
          meta: {
            intent: res.intent,
            confidence: res.confidence,
            recognized: res.recognized,
            rejectedIntent: res.rejected_intent ?? null,
          },
        };
      } catch (err) {
        setBackendDown(true);
        reply = {
          id: newId(),
          role: "assistant",
          error: true,
          createdAt: Date.now(),
          content:
            err instanceof Error
              ? err.message
              : "Something went wrong. Please try again.",
        };
      }
      updateConversation(id, (c) => ({
        ...c,
        updatedAt: Date.now(),
        messages: [...c.messages, reply],
      }));
      setLoading(false);
    },
    [activeId, conversations, loading, updateConversation]
  );

  const newChat = () => {
    setActiveId(null);
    if (window.innerWidth < 768) setSidebarOpen(false);
  };

  const clearConversation = () => {
    if (!active) return;
    updateConversation(active.id, (c) => ({ ...c, messages: [] }));
  };

  const deleteConversation = (id: string) => {
    setConversations((prev) => prev.filter((c) => c.id !== id));
    if (id === activeId) setActiveId(null);
  };

  const clearAll = () => {
    if (!window.confirm("Delete all conversations?")) return;
    setConversations([]);
    setActiveId(null);
  };

  const messages = active?.messages ?? [];

  return (
    <div className="flex h-dvh overflow-hidden bg-background text-foreground">
      <Sidebar
        conversations={conversations}
        activeId={activeId}
        open={sidebarOpen}
        health={health}
        backendDown={backendDown}
        onNew={newChat}
        onSelect={(id) => {
          setActiveId(id);
          if (window.innerWidth < 768) setSidebarOpen(false);
        }}
        onDelete={deleteConversation}
        onClearAll={clearAll}
        onClose={() => setSidebarOpen(false)}
      />

      <main className="relative flex min-w-0 flex-1 flex-col bg-[radial-gradient(60%_40%_at_50%_0%,rgba(99,102,241,0.08),transparent)]">
        <header className="flex h-14 shrink-0 items-center gap-2 border-b border-white/10 px-3">
          {!sidebarOpen && (
            <button
              type="button"
              onClick={() => setSidebarOpen(true)}
              aria-label="Open sidebar"
              className="rounded-md p-2 text-zinc-400 hover:bg-white/10 hover:text-white"
            >
              <PanelLeftOpen className="h-4 w-4" />
            </button>
          )}
          <h2 className="flex-1 truncate text-sm font-medium text-zinc-300">
            {active?.title ?? "New chat"}
          </h2>
          {backendDown && (
            <span className="rounded-full bg-red-500/15 px-2.5 py-1 text-xs text-red-300">
              Backend offline
            </span>
          )}
          {messages.length > 0 && (
            <button
              type="button"
              onClick={clearConversation}
              className="flex items-center gap-1.5 rounded-lg px-2.5 py-1.5 text-xs text-zinc-400 hover:bg-white/10 hover:text-white"
            >
              <Eraser className="h-3.5 w-3.5" /> Clear chat
            </button>
          )}
        </header>

        <div className="flex-1 overflow-y-auto" role="log" aria-live="polite">
          {messages.length === 0 && !loading ? (
            <Welcome onPick={send} disabled={loading} />
          ) : (
            <div className="mx-auto max-w-3xl space-y-5 px-4 py-6">
              {messages.map((m) => (
                <MessageBubble key={m.id} message={m} />
              ))}
              {loading && <TypingIndicator />}
              <div ref={bottomRef} />
            </div>
          )}
        </div>

        <Composer onSend={send} loading={loading} />
      </main>
    </div>
  );
}
