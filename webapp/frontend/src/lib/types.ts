export type JobStatus = "queued" | "running" | "completed" | "failed";

export interface HealthResponse {
  status: string;
  models_loaded: boolean;
  device: string | null;
  support_cases: number;
}

export interface SegmentJob {
  job_id: string;
  case_name: string | null;
  case_id: string | null;
  status: JobStatus;
  progress: string | null;
  error: string | null;
  created_at: string | null;
  completed_at: string | null;
  outputs: Record<string, string>;
  summary: Record<string, unknown>;
}

export interface SegmentJobListResponse {
  total: number;
  limit: number;
  offset: number;
  jobs: SegmentJob[];
}

export interface SegmentJobCreated {
  job_id: string;
  case_name: string | null;
  status: JobStatus;
  message: string;
}
