import type {
  HealthResponse,
  JobStatus,
  SegmentJob,
  SegmentJobCreated,
  SegmentJobListResponse,
} from "@/lib/types";

const API_BASE =
  process.env.NEXT_PUBLIC_API_URL?.replace(/\/$/, "") ??
  "http://127.0.0.1:8000";

async function apiFetch<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    ...init,
    ...(typeof window === "undefined" ? { cache: "no-store" as RequestCache } : {}),
    headers: {
      ...(init?.headers ?? {}),
    },
  });

  if (!res.ok) {
    let detail = res.statusText;
    try {
      const body = await res.json();
      detail = body.detail ?? body.message ?? detail;
      if (Array.isArray(detail)) {
        detail = detail.map((d) => d.msg ?? String(d)).join(", ");
      }
    } catch {
      /* ignore */
    }
    throw new Error(typeof detail === "string" ? detail : "Request failed");
  }

  return res.json() as Promise<T>;
}

export function getApiBaseUrl(): string {
  return API_BASE;
}

export function resolveOutputUrl(path: string): string {
  if (path.startsWith("http")) return path;
  return `${API_BASE}${path.startsWith("/") ? path : `/${path}`}`;
}

export async function fetchHealth(): Promise<HealthResponse> {
  return apiFetch<HealthResponse>("/health");
}

export async function listJobs(options?: {
  status?: JobStatus;
  limit?: number;
  offset?: number;
}): Promise<SegmentJobListResponse> {
  const params = new URLSearchParams();
  if (options?.status) params.set("status", options.status);
  if (options?.limit != null) params.set("limit", String(options.limit));
  if (options?.offset != null) params.set("offset", String(options.offset));
  const qs = params.toString();
  return apiFetch<SegmentJobListResponse>(`/api/v1/jobs${qs ? `?${qs}` : ""}`);
}

export async function getJob(jobId: string): Promise<SegmentJob> {
  return apiFetch<SegmentJob>(`/api/v1/jobs/${jobId}`);
}

export async function createSegmentationJob(
  formData: FormData,
): Promise<SegmentJobCreated> {
  return apiFetch<SegmentJobCreated>("/api/v1/segment", {
    method: "POST",
    body: formData,
  });
}
