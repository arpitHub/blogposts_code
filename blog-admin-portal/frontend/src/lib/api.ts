export type PostStatus = "draft" | "published";

export interface Post {
  id: number;
  title: string;
  body: string;
  tags: string;
  status: PostStatus;
  created_at: string;
  updated_at: string;
}

export interface PostInput {
  title: string;
  body: string;
  tags: string;
  status: PostStatus;
}

// In dev, Vite proxies /api/* to localhost:8000 (see vite.config.ts).
// In prod (e.g. on Vercel), set VITE_API_BASE_URL to your backend origin,
// e.g. https://blog-admin-portal-api.fly.dev
const BASE = (import.meta.env.VITE_API_BASE_URL as string | undefined) ?? "/api";

// The backend requires an X-API-Key header that matches its ADMIN_API_KEY.
// The key is asked for once and kept in this browser's localStorage; it is
// never built into the bundle, so a deployed frontend holds no secret.
const KEY_STORAGE = "blog-admin-api-key";

function storedKey(): string | null {
  try {
    return window.localStorage.getItem(KEY_STORAGE);
  } catch {
    return null;
  }
}

function apiKey(): string {
  let key = storedKey();
  if (!key) {
    key = (window.prompt("Admin API key") ?? "").trim();
    if (key) {
      try {
        window.localStorage.setItem(KEY_STORAGE, key);
      } catch {
        /* localStorage may be unavailable; the key is used for this call only */
      }
    }
  }
  return key ?? "";
}

function forgetKeyIfRejected(response: Response) {
  if (response.status === 401) {
    try {
      window.localStorage.removeItem(KEY_STORAGE);
    } catch {
      /* nothing stored */
    }
  }
}

function authHeaders(): Record<string, string> {
  return { "Content-Type": "application/json", "X-API-Key": apiKey() };
}

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${BASE}${path}`, {
    ...init,
    headers: authHeaders(),
  });
  forgetKeyIfRejected(response);
  if (!response.ok) {
    const text = await response.text().catch(() => "");
    throw new Error(`${response.status} ${response.statusText}: ${text}`);
  }
  if (response.status === 204) return undefined as T;
  return (await response.json()) as T;
}

export const api = {
  listPosts: () => request<Post[]>("/posts"),
  getPost: (id: number) => request<Post>(`/posts/${id}`),
  createPost: (data: PostInput) =>
    request<Post>("/posts", { method: "POST", body: JSON.stringify(data) }),
  updatePost: (id: number, data: PostInput) =>
    request<Post>(`/posts/${id}`, {
      method: "PUT",
      body: JSON.stringify(data),
    }),
  deletePost: (id: number) =>
    request<void>(`/posts/${id}`, { method: "DELETE" }),
};

export async function streamSuggestion(
  body: string,
  onChunk: (text: string) => void,
  signal?: AbortSignal,
) {
  const response = await fetch(`${BASE}/ai/suggest`, {
    method: "POST",
    headers: authHeaders(),
    body: JSON.stringify({ body }),
    signal,
  });
  forgetKeyIfRejected(response);
  if (!response.ok || !response.body) {
    const text = await response.text().catch(() => "");
    throw new Error(`Suggest failed: ${response.status} ${text}`);
  }
  const reader = response.body.getReader();
  const decoder = new TextDecoder();
  while (true) {
    const { value, done } = await reader.read();
    if (done) break;
    const chunk = decoder.decode(value, { stream: true });
    if (chunk) onChunk(chunk);
  }
  const tail = decoder.decode();
  if (tail) onChunk(tail);
}
