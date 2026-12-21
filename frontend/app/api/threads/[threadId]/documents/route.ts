import { callBackend } from "../../../../../lib/backend";

export async function POST(request: Request, { params }: { params: Promise<{ threadId: string }> }) {
  const { threadId } = await params;
  return callBackend(`/threads/${encodeURIComponent(threadId)}/documents`, {
    method: "POST",
    // Keep the original header: it carries the multipart boundary.
    headers: { "Content-Type": request.headers.get("Content-Type") ?? "" },
    body: await request.arrayBuffer(),
  });
}
