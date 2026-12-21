import { auth0 } from "./auth0";

const API_BASE_URL = (process.env.API_BASE_URL ?? "http://127.0.0.1:8000").replace(/\/+$/, "");

/** Call FastAPI as the logged-in user. The access token never reaches the browser. */
export async function callBackend(path: string, init: RequestInit = {}): Promise<Response> {
  let token: string;
  try {
    ({ token } = await auth0.getAccessToken());
  } catch {
    return Response.json({ detail: "Please log in again." }, { status: 401 });
  }

  const headers = new Headers(init.headers);
  headers.set("Authorization", `Bearer ${token}`);

  try {
    const response = await fetch(`${API_BASE_URL}${path}`, { ...init, headers, cache: "no-store" });
    return new Response(response.body, {
      status: response.status,
      headers: {
        "Content-Type": response.headers.get("Content-Type") ?? "application/json",
        "Cache-Control": "no-store, no-transform",
        "X-Accel-Buffering": "no",
        "X-Request-ID": response.headers.get("X-Request-ID") ?? "",
      },
    });
  } catch (error) {
    // Only the error's name: details could include the request itself.
    const name = error instanceof Error ? error.name : "unknown";
    if (name !== "AbortError") console.error(JSON.stringify({ level: "ERROR", message: "api_unreachable", error_type: name }));
    return Response.json({ detail: "The API is unavailable." }, { status: 502 });
  }
}
