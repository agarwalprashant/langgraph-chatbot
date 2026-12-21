import { callBackend } from "../../../../../lib/backend";

export async function GET(_request: Request, { params }: { params: Promise<{ threadId: string }> }) {
  const { threadId } = await params;
  return callBackend(`/threads/${encodeURIComponent(threadId)}/messages`);
}
