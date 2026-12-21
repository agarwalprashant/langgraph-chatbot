"use client";

import { ChangeEvent, FormEvent, useCallback, useEffect, useRef, useState } from "react";

type Role = "user" | "assistant";
type ChatMessage = { role: Role; content: string };
type DocumentSummary = { filename?: string; documents?: number; chunks?: number };

const THREAD_KEY = "langgraph-thread-id";
// Next.js truncates proxied request bodies at 10 MB, so stop larger files here.
const MAX_PDF_BYTES = 10_000_000;
const SESSION_EXPIRED = "Session khatam ho gaya hai. Please dobara log in karein.";

/** The API explains rate-limit and spending-cap refusals; show its message as is. */
async function limitMessage(response: Response) {
  if (response.status !== 429 && response.status !== 503) return null;
  const data: { detail?: unknown } = await response.json().catch(() => ({}));
  return typeof data.detail === "string" ? data.detail : null;
}

export default function ChatPage() {
  const [threadId, setThreadId] = useState("");
  const [threads, setThreads] = useState<string[]>([]);
  const [messages, setMessages] = useState<ChatMessage[]>([]);
  const [input, setInput] = useState("");
  const [isStreaming, setIsStreaming] = useState(false);
  const [isUploading, setIsUploading] = useState(false);
  const [document, setDocument] = useState<DocumentSummary | null>(null);
  const [error, setError] = useState("");
  const isBusy = isStreaming || isUploading;
  const fileInputRef = useRef<HTMLInputElement>(null);

  const loadThreads = useCallback(async () => {
    try {
      const response = await fetch("/api/threads");
      if (!response.ok) return;
      const data: { thread_ids: string[] } = await response.json();
      setThreads(data.thread_ids);
    } catch {
      // The chat itself will show a useful error if the API is unavailable.
    }
  }, []);

  const resetChat = useCallback(() => {
    setThreadId("");
    localStorage.removeItem(THREAD_KEY);
    setMessages([]);
    setDocument(null);
    setError("");
  }, []);

  const loadConversation = useCallback(async (nextThreadId: string) => {
    setError("");
    setThreadId(nextThreadId);
    localStorage.setItem(THREAD_KEY, nextThreadId);
    try {
      const response = await fetch(`/api/threads/${encodeURIComponent(nextThreadId)}/messages`);
      if (response.status === 404) {
        // A stale ID, or one saved by another user of this browser.
        resetChat();
        return;
      }
      if (!response.ok) throw new Error();
      const data: { messages: ChatMessage[]; document: DocumentSummary } = await response.json();
      setMessages(data.messages);
      setDocument(data.document.filename ? data.document : null);
    } catch {
      setMessages([]);
      setDocument(null);
      setError("Conversation load nahi ho saka. API server check karein.");
    }
  }, [resetChat]);

  useEffect(() => {
    const savedThreadId = localStorage.getItem(THREAD_KEY);
    if (savedThreadId) void loadConversation(savedThreadId);
    void loadThreads();
  }, [loadConversation, loadThreads]);

  function startNewChat() {
    if (!isBusy) resetChat();
  }

  /** The API creates thread IDs, so every conversation has a recorded owner. */
  async function ensureThread() {
    if (threadId) return threadId;
    const response = await fetch("/api/threads", { method: "POST" });
    if (response.status === 401) throw new Error(SESSION_EXPIRED);
    if (!response.ok) throw new Error((await limitMessage(response)) ?? "Nayi conversation nahi ban saki.");
    const data: { thread_id: string } = await response.json();
    setThreadId(data.thread_id);
    localStorage.setItem(THREAD_KEY, data.thread_id);
    return data.thread_id;
  }

  async function sendMessage(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    const message = input.trim();
    if (!message || isBusy) return;

    setInput("");
    setError("");
    setIsStreaming(true);
    setMessages((current) => [...current, { role: "user", content: message }, { role: "assistant", content: "" }]);

    try {
      const activeThreadId = await ensureThread();
      const response = await fetch("/api/chat/stream", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ message, thread_id: activeThreadId }),
      });
      if (response.status === 401) throw new Error(SESSION_EXPIRED);
      if (!response.ok || !response.body) throw new Error((await limitMessage(response)) ?? "Assistant se connection nahi ho saka. Python API server running hai ya nahi, check karein.");

      const reader = response.body.getReader();
      const decoder = new TextDecoder();
      let buffer = "";

      while (true) {
        const { value, done } = await reader.read();
        if (done) break;
        buffer += decoder.decode(value, { stream: true });
        const events = buffer.split("\n\n");
        buffer = events.pop() ?? "";

        for (const eventText of events) {
          const event = eventText.match(/^event: (.+)$/m)?.[1];
          const dataText = eventText.match(/^data: (.+)$/m)?.[1];
          if (!event || !dataText) continue;
          const data = JSON.parse(dataText) as { content?: string; message?: string; request_id?: string };

          if (event === "token" && data.content) {
            setMessages((current) => {
              // Build a new object: React may run this updater twice, so it must not mutate.
              const last = current.at(-1);
              if (last?.role !== "assistant") return current;
              return [...current.slice(0, -1), { ...last, content: last.content + data.content }];
            });
          }
          if (event === "error") {
            const errorId = data.request_id ? ` (Error ID: ${data.request_id})` : "";
            setError((data.message ?? "Response complete nahi ho saka.") + errorId);
          }
        }
      }
      await loadThreads();
    } catch (sendError) {
      setError(sendError instanceof Error ? sendError.message : "Assistant se connection nahi ho saka.");
    } finally {
      setIsStreaming(false);
    }
  }

  async function uploadPdf(event: ChangeEvent<HTMLInputElement>) {
    const file = event.target.files?.[0];
    if (!file || isBusy) return;
    if (file.type !== "application/pdf") {
      setError("Sirf PDF file upload karein.");
      return;
    }
    if (file.size > MAX_PDF_BYTES) {
      setError("PDF 10 MB se chhoti honi chahiye.");
      return;
    }

    setError("");
    setIsUploading(true);
    try {
      const activeThreadId = await ensureThread();
      const formData = new FormData();
      formData.append("file", file);
      const response = await fetch(`/api/threads/${encodeURIComponent(activeThreadId)}/documents`, {
        method: "POST",
        body: formData,
      });
      const data: { document?: DocumentSummary; detail?: string } = await response.json();
      if (!response.ok) throw new Error(data.detail);
      setDocument(data.document ?? null);
    } catch (uploadError) {
      setError(uploadError instanceof Error ? uploadError.message : "PDF upload nahi ho saka.");
    } finally {
      setIsUploading(false);
      if (fileInputRef.current) fileInputRef.current.value = "";
    }
  }

  return (
    <main className="app-shell">
      <aside className="sidebar">
        <div>
          <p className="eyebrow">NEXT.JS + LANGGRAPH</p>
          <h1>Assistant</h1>
        </div>
        <button className="new-chat" onClick={startNewChat} disabled={isBusy}>+ New chat</button>
        <nav aria-label="Conversations">
          <p className="section-label">CONVERSATIONS</p>
          {threads.length === 0 ? (
            <p className="empty-state">Abhi koi saved chat nahi hai.</p>
          ) : threads.map((id) => (
            <button
              key={id}
              className={id === threadId ? "thread active" : "thread"}
              onClick={() => void loadConversation(id)}
              disabled={isBusy}
              title={id}
            >
              {id.slice(0, 8)}
            </button>
          ))}
        </nav>
        <div className="upload-area">
          <input ref={fileInputRef} id="pdf-upload" type="file" accept="application/pdf" onChange={uploadPdf} disabled={isBusy} hidden />
          <label className={isBusy ? "upload disabled" : "upload"} htmlFor="pdf-upload">
            {isUploading ? "PDF indexing..." : "Upload PDF"}
          </label>
          {document?.filename && <p className="document-name">{document.filename}<br />{document.chunks} chunks indexed</p>}
        </div>
      </aside>

      <section className="chat-panel">
        <header>
          <div>
            <p className="eyebrow">CONVERSATION</p>
            <h2>How can I help?</h2>
          </div>
          <span className="status"><i /> API connected</span>
        </header>

        <div className="messages" aria-live="polite">
          {messages.length === 0 && (
            <div className="welcome">
              <span>✦</span>
              <h3>Start a conversation</h3>
              <p>Ask about weather, news, calculations, jobs, or an uploaded PDF.</p>
            </div>
          )}
          {messages.map((message, index) => (
            <article className={`message ${message.role}`} key={`${message.role}-${index}`}>
              <p className="message-role">{message.role === "user" ? "YOU" : "ASSISTANT"}</p>
              <p>{message.content || (isStreaming && index === messages.length - 1 ? "Thinking..." : "")}</p>
            </article>
          ))}
        </div>

        {error && <p className="error" role="alert">{error}</p>}
        <form className="composer" onSubmit={sendMessage}>
          <input value={input} onChange={(event) => setInput(event.target.value)} placeholder="Message the assistant..." disabled={isStreaming} />
          <button type="submit" disabled={isBusy || !input.trim()}>{isStreaming ? "..." : "Send"}</button>
        </form>
      </section>
    </main>
  );
}
