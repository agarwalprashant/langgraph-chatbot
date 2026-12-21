import { callBackend } from "../../../lib/backend";

export async function POST() {
  return callBackend("/threads", { method: "POST" });
}

export async function GET() {
  return callBackend("/threads");
}
