import { callBackend } from "../../../../lib/backend";

export async function POST(request: Request) {
  return callBackend("/chat/stream", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: await request.text(),
    signal: request.signal,
  });
}
