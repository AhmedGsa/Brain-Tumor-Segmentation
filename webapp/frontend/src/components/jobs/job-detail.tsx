"use client";

import { useCallback, useEffect, useState } from "react";
import { ArrowLeft, Download, RefreshCw } from "lucide-react";

import { JobStatusBadge } from "@/components/jobs/job-status-badge";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { ButtonAnchor, ButtonLink } from "@/components/ui/button-link";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Progress } from "@/components/ui/progress";
import { Separator } from "@/components/ui/separator";
import { SliceViewer } from "@/components/viewer/slice-viewer";
import { getJob, resolveOutputUrl } from "@/lib/api";
import { formatDateTime } from "@/lib/format";
import type { SegmentJob } from "@/lib/types";

const OUTPUT_LABELS: Record<string, string> = {
  reference_mri: "Reference MRI (FLAIR)",
  segmentation: "Segmentation mask",
  whole_tumour_probability: "Whole tumour probability",
  necrosis_probability: "Necrosis probability",
  edema_probability: "Edema probability",
  enhancing_probability: "Enhancing tumour probability",
};

function progressValue(status: SegmentJob["status"]): number {
  switch (status) {
    case "queued":
      return 15;
    case "running":
      return 55;
    case "completed":
      return 100;
    case "failed":
      return 100;
    default:
      return 0;
  }
}

export function JobDetailView({ jobId }: { jobId: string }) {
  const [job, setJob] = useState<SegmentJob | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [loading, setLoading] = useState(true);

  const refresh = useCallback(async () => {
    try {
      const data = await getJob(jobId);
      setJob(data);
      setError(null);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load job");
    } finally {
      setLoading(false);
    }
  }, [jobId]);

  useEffect(() => {
    refresh();
  }, [refresh]);

  useEffect(() => {
    if (!job || job.status === "completed" || job.status === "failed") {
      return;
    }
    const timer = setInterval(refresh, 3000);
    return () => clearInterval(timer);
  }, [job, refresh]);

  if (loading && !job) {
    return (
      <div className="flex min-h-[240px] items-center justify-center text-sm text-muted-foreground">
        Loading job…
      </div>
    );
  }

  if (error && !job) {
    return (
      <Alert variant="destructive">
        <AlertTitle>Could not load job</AlertTitle>
        <AlertDescription>{error}</AlertDescription>
      </Alert>
    );
  }

  if (!job) return null;

  const summary = job.summary as {
    original_shape?: number[];
    label_counts?: Record<string, number>;
  };

  return (
    <div className="space-y-6">
      <div className="flex flex-col gap-4 sm:flex-row sm:items-start sm:justify-between">
        <div>
          <ButtonLink href="/jobs" variant="ghost" size="sm" className="-ml-2 mb-2">
            <ArrowLeft className="size-4" />
            All jobs
          </ButtonLink>
          <h1 className="text-2xl font-semibold tracking-tight text-foreground">
            {job.case_name ?? job.case_id ?? "Segmentation job"}
          </h1>
          <p className="mt-1 font-mono text-xs text-muted-foreground">
            {job.job_id}
          </p>
        </div>
        <div className="flex items-center gap-2">
          <JobStatusBadge status={job.status} />
          <Button variant="outline" size="sm" onClick={refresh}>
            <RefreshCw className="size-4" />
            Refresh
          </Button>
        </div>
      </div>

      <Card className="border-border/80 shadow-sm">
        <CardHeader className="pb-3">
          <CardTitle className="text-base">Pipeline status</CardTitle>
          <CardDescription>{job.progress ?? "Waiting to start"}</CardDescription>
        </CardHeader>
        <CardContent className="space-y-4">
          <Progress value={progressValue(job.status)} className="h-2" />
          <div className="grid gap-4 text-sm sm:grid-cols-2">
            <div>
              <span className="text-muted-foreground">Created</span>
              <p className="font-medium">{formatDateTime(job.created_at)}</p>
            </div>
            <div>
              <span className="text-muted-foreground">Completed</span>
              <p className="font-medium">{formatDateTime(job.completed_at)}</p>
            </div>
          </div>
        </CardContent>
      </Card>

      {job.status === "failed" && job.error && (
        <Alert variant="destructive">
          <AlertTitle>Segmentation failed</AlertTitle>
          <AlertDescription className="font-mono text-xs">{job.error}</AlertDescription>
        </Alert>
      )}

      {job.status === "completed" && (
        <>
          {job.outputs.segmentation && (
            <SliceViewer
              jobId={job.job_id}
              mriOutputs={Object.fromEntries(
                Object.entries(job.outputs).filter(([k]) => k.startsWith("mri_")),
              )}
              segmentationUrl={job.outputs.segmentation}
              wtProbabilityUrl={job.outputs.whole_tumour_probability ?? null}
              defaultModality="flair"
            />
          )}

          <Card className="border-border/80 shadow-sm">
            <CardHeader>
              <CardTitle className="text-base">Downloads</CardTitle>
              <CardDescription>
                NIfTI outputs in patient space — label map and probability maps.
              </CardDescription>
            </CardHeader>
            <CardContent className="grid gap-2">
              {Object.entries(job.outputs)
                .filter(
                  ([key]) =>
                    key !== "reference_mri" && !key.startsWith("mri_"),
                )
                .map(([key, path]) => (
                <ButtonAnchor
                  key={key}
                  href={resolveOutputUrl(path)}
                  download
                  target="_blank"
                  rel="noreferrer"
                  variant="outline"
                  className="h-auto justify-between px-4 py-3"
                >
                  <span className="text-left">
                    <span className="block text-sm font-medium">
                      {OUTPUT_LABELS[key] ?? key}
                    </span>
                    <span className="block text-xs text-muted-foreground">
                      {path.split("/").pop()}
                    </span>
                  </span>
                  <Download className="size-4 shrink-0" />
                </ButtonAnchor>
              ))}
            </CardContent>
          </Card>

          {summary.label_counts && (
            <Card className="border-border/80 shadow-sm">
              <CardHeader>
                <CardTitle className="text-base">Summary</CardTitle>
                <CardDescription>
                  Voxel counts in the output label volume
                  {summary.original_shape
                    ? ` · shape ${summary.original_shape.join(" × ")}`
                    : ""}
                </CardDescription>
              </CardHeader>
              <CardContent>
                <div className="grid grid-cols-2 gap-3 sm:grid-cols-4">
                  {Object.entries(summary.label_counts).map(([label, count]) => (
                    <div
                      key={label}
                      className="rounded-lg border border-border bg-muted/30 px-3 py-2"
                    >
                      <div className="text-xs text-muted-foreground">
                        Label {label}
                      </div>
                      <div className="mt-0.5 font-mono text-sm font-medium">
                        {Number(count).toLocaleString()}
                      </div>
                    </div>
                  ))}
                </div>
              </CardContent>
            </Card>
          )}
        </>
      )}

      <Separator />

      <p className="text-xs text-muted-foreground">
        Whole tumour and subregion segmentation via UniverSeg in-context learning.
        Outputs: necrosis (1), edema (2), enhancing (3).
      </p>
    </div>
  );
}
