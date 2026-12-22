import { render, screen, waitFor } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { beforeEach, describe, expect, it, vi } from "vitest";
import ChatApp from "@/components/ChatApp";
import { STORAGE_KEY } from "@/lib/storage";

const HEALTH = {
  status: "ok",
  model_loaded: true,
  intent_count: 14,
  confidence_threshold: 0.65,
};

const ML_REPLY = {
  response: "ML is a branch of AI.",
  intent: "machine_learning",
  confidence: 0.87,
  recognized: true,
  rejected_intent: null,
};

type Handler = (body: { message: string }) => Response | Promise<Response>;

function json(data: unknown, status = 200) {
  return new Response(JSON.stringify(data), {
    status,
    headers: { "Content-Type": "application/json" },
  });
}

// The tests stub the network layer only; the app itself never mocks responses.
function stubBackend(chat: Handler) {
  const fetchMock = vi.fn(async (url: string, init?: RequestInit) => {
    if (url.endsWith("/api/health")) return json(HEALTH);
    if (url.endsWith("/api/chat")) return chat(JSON.parse(String(init?.body)));
    return json({ detail: "not found" }, 404);
  });
  vi.stubGlobal("fetch", fetchMock);
  return fetchMock;
}

beforeEach(() => {
  vi.unstubAllGlobals();
});

describe("ChatApp", () => {
  it("renders the welcome screen, prompts and composer", async () => {
    stubBackend(() => json(ML_REPLY));
    render(<ChatApp />);
    expect(screen.getByText("Your AI Learning Assistant")).toBeInTheDocument();
    expect(
      screen.getByText(
        "Explore programming, machine learning, deep learning and AI."
      )
    ).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "What is machine learning?" })).toBeInTheDocument();
    expect(screen.getByLabelText("Message")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Send message" })).toBeDisabled();
  });

  it("submits a message, shows loading, then the response with details", async () => {
    let release!: () => void;
    const gate = new Promise<void>((r) => (release = r));
    const fetchMock = stubBackend(async () => {
      await gate;
      return json(ML_REPLY);
    });
    const user = userEvent.setup();
    render(<ChatApp />);

    await user.type(screen.getByLabelText("Message"), "What is machine learning?{Enter}");

    expect(screen.getByText("What is machine learning?", { selector: "div" })).toBeInTheDocument();
    expect(screen.getByRole("status", { name: /typing/i })).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Send message" })).toBeDisabled();

    release();
    expect(await screen.findByText("ML is a branch of AI.")).toBeInTheDocument();
    expect(screen.queryByRole("status", { name: /typing/i })).not.toBeInTheDocument();

    const chatCall = fetchMock.mock.calls.find(([u]) => String(u).endsWith("/api/chat"))!;
    expect(JSON.parse(String(chatCall[1]?.body))).toEqual({
      message: "What is machine learning?",
    });

    await user.click(screen.getByText("Prediction details"));
    const details = screen.getByTestId("prediction-details");
    expect(details).toHaveTextContent("machine_learning");
    expect(details).toHaveTextContent("87.0%");
    expect(details).toHaveTextContent(/not a guarantee/i);
  });

  it("Shift+Enter inserts a new line instead of sending", async () => {
    const fetchMock = stubBackend(() => json(ML_REPLY));
    const user = userEvent.setup();
    render(<ChatApp />);
    const box = screen.getByLabelText("Message");
    await user.type(box, "line one{Shift>}{Enter}{/Shift}line two");
    expect(box).toHaveValue("line one\nline two");
    expect(fetchMock.mock.calls.some(([u]) => String(u).endsWith("/api/chat"))).toBe(false);
  });

  it("shows fallback replies with the rejected confidence", async () => {
    stubBackend(() =>
      json({
        response: "Sorry, I'm not sure I understand that question.",
        intent: null,
        confidence: 0.41,
        recognized: false,
        rejected_intent: "greeting",
      })
    );
    const user = userEvent.setup();
    render(<ChatApp />);
    await user.type(screen.getByLabelText("Message"), "hmm{Enter}");
    expect(await screen.findByText(/not sure I understand/)).toBeInTheDocument();
    await user.click(screen.getByText("Prediction details"));
    const details = screen.getByTestId("prediction-details");
    expect(details).toHaveTextContent("Rejected intent");
    expect(details).toHaveTextContent("41.0%");
    expect(details).toHaveTextContent(/below the confidence threshold/i);
  });

  it("shows a friendly error when the API fails", async () => {
    stubBackend(() => json({ detail: "Failed to process the message." }, 500));
    const user = userEvent.setup();
    render(<ChatApp />);
    await user.type(screen.getByLabelText("Message"), "hello{Enter}");
    expect(await screen.findByText("Failed to process the message.")).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Send message" })).toBeDisabled(); // empty input
  });

  it("handles an unreachable backend", async () => {
    vi.stubGlobal("fetch", vi.fn(async () => { throw new TypeError("network"); }));
    const user = userEvent.setup();
    render(<ChatApp />);
    await user.type(screen.getByLabelText("Message"), "hello{Enter}");
    expect(await screen.findByText(/Cannot reach the chatbot backend/)).toBeInTheDocument();
  });

  it("persists conversation history and restores it from localStorage", async () => {
    stubBackend(() => json(ML_REPLY));
    const user = userEvent.setup();
    const first = render(<ChatApp />);
    await user.click(screen.getByRole("button", { name: "What is machine learning?" }));
    await screen.findByText("ML is a branch of AI.");

    const saved = JSON.parse(window.localStorage.getItem(STORAGE_KEY)!);
    expect(saved).toHaveLength(1);
    expect(saved[0].messages).toHaveLength(2);

    first.unmount();
    render(<ChatApp />);
    const history = await screen.findByRole("navigation", { name: "Conversation history" });
    expect(history).toHaveTextContent("What is machine learning?");
  });

  it("starts a new chat and keeps the old one in history", async () => {
    stubBackend(() => json(ML_REPLY));
    const user = userEvent.setup();
    render(<ChatApp />);
    await user.click(screen.getByRole("button", { name: "What is machine learning?" }));
    await screen.findByText("ML is a branch of AI.");
    await user.click(screen.getByRole("button", { name: /New chat/ }));
    expect(screen.getByText("Your AI Learning Assistant")).toBeInTheDocument();
    expect(screen.getByRole("navigation", { name: "Conversation history" })).toHaveTextContent(
      "What is machine learning?"
    );
  });

  it("clears the current conversation and all history", async () => {
    stubBackend(() => json(ML_REPLY));
    vi.spyOn(window, "confirm").mockReturnValue(true);
    const user = userEvent.setup();
    render(<ChatApp />);
    await user.click(screen.getByRole("button", { name: "What is machine learning?" }));
    await screen.findByText("ML is a branch of AI.");

    await user.click(screen.getByRole("button", { name: /Clear chat/ }));
    expect(screen.queryByText("ML is a branch of AI.")).not.toBeInTheDocument();
    expect(screen.getByText("Your AI Learning Assistant")).toBeInTheDocument();

    await user.click(screen.getByRole("button", { name: /Clear history/ }));
    await waitFor(() =>
      expect(JSON.parse(window.localStorage.getItem(STORAGE_KEY)!)).toEqual([])
    );
    expect(screen.getByText("No conversations yet.")).toBeInTheDocument();
  });

  it("shows model information from the backend health endpoint", async () => {
    stubBackend(() => json(ML_REPLY));
    const user = userEvent.setup();
    render(<ChatApp />);
    await user.click(screen.getByRole("button", { name: /Model information/ }));
    expect(await screen.findByText("Model loaded")).toBeInTheDocument();
    expect(screen.getByText("Feedforward Neural Network")).toBeInTheDocument();
    expect(screen.getByText("14")).toBeInTheDocument();
  });
});
