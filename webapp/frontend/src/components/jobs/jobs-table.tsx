import { ArrowRight, Download } from "lucide-react";

import { JobStatusBadge } from "@/components/jobs/job-status-badge";
import { ButtonAnchor, ButtonLink } from "@/components/ui/button-link";
import {
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { resolveOutputUrl } from "@/lib/api";
import { formatDateTime, formatRelativeTime } from "@/lib/format";
import type { SegmentJob } from "@/lib/types";

export function JobsTable({ jobs }: { jobs: SegmentJob[] }) {
  if (jobs.length === 0) {
    return (
      <div className="flex flex-col items-center justify-center rounded-xl border border-dashed border-border bg-card/50 px-6 py-16 text-center">
        <p className="text-sm font-medium text-foreground">No segmentation jobs yet</p>
        <p className="mt-1 max-w-sm text-sm text-muted-foreground">
          Upload T1, T2, T1ce, and FLAIR sequences to run the UniverSeg pipeline.
        </p>
        <ButtonLink href="/new" className="mt-6" size="sm">
          New segmentation
        </ButtonLink>
      </div>
    );
  }

  return (
    <div className="overflow-hidden rounded-xl border border-border bg-card shadow-sm">
      <Table>
        <TableHeader>
          <TableRow className="bg-muted/40 hover:bg-muted/40">
            <TableHead>Case</TableHead>
            <TableHead>Status</TableHead>
            <TableHead className="hidden md:table-cell">Progress</TableHead>
            <TableHead className="hidden sm:table-cell">Created</TableHead>
            <TableHead className="text-right">Actions</TableHead>
          </TableRow>
        </TableHeader>
        <TableBody>
          {jobs.map((job) => {
            const segUrl = job.outputs.segmentation;
            return (
              <TableRow key={job.job_id}>
                <TableCell>
                  <div className="font-medium text-foreground">
                    {job.case_name ?? job.case_id ?? "Unnamed case"}
                  </div>
                  <div className="mt-0.5 font-mono text-xs text-muted-foreground">
                    {job.job_id.slice(0, 12)}…
                  </div>
                </TableCell>
                <TableCell>
                  <JobStatusBadge status={job.status} />
                </TableCell>
                <TableCell className="hidden max-w-[200px] truncate text-sm text-muted-foreground md:table-cell">
                  {job.progress ?? "—"}
                </TableCell>
                <TableCell className="hidden sm:table-cell">
                  <div className="text-sm">{formatDateTime(job.created_at)}</div>
                  <div className="text-xs text-muted-foreground">
                    {formatRelativeTime(job.created_at)}
                  </div>
                </TableCell>
                <TableCell className="text-right">
                  <div className="flex items-center justify-end gap-2">
                    {job.status === "completed" && segUrl && (
                      <ButtonAnchor
                        href={resolveOutputUrl(segUrl)}
                        download
                        target="_blank"
                        rel="noreferrer"
                        variant="outline"
                        size="sm"
                      >
                        <Download className="size-3.5" />
                        <span className="sr-only sm:not-sr-only sm:ml-1.5">
                          NIfTI
                        </span>
                      </ButtonAnchor>
                    )}
                    <ButtonLink href={`/jobs/${job.job_id}`} variant="ghost" size="sm">
                      View
                      <ArrowRight className="size-3.5" />
                    </ButtonLink>
                  </div>
                </TableCell>
              </TableRow>
            );
          })}
        </TableBody>
      </Table>
    </div>
  );
}
