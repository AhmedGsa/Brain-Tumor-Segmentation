"use client";

import { useCallback, useEffect, useState } from "react";
import { RefreshCw } from "lucide-react";

import { JobsTable } from "@/components/jobs/jobs-table";
import { Button } from "@/components/ui/button";
import { listJobs } from "@/lib/api";
import type { SegmentJob } from "@/lib/types";

export function JobsListClient({
  initialJobs,
  limit = 100,
  showRefreshButton = true,
}: {
  initialJobs: SegmentJob[];
  limit?: number;
  showRefreshButton?: boolean;
}) {
  const [jobs, setJobs] = useState(initialJobs);
  const [refreshing, setRefreshing] = useState(false);

  const refresh = useCallback(async () => {
    setRefreshing(true);
    try {
      const data = await listJobs({ limit });
      setJobs(data.jobs);
    } catch {
      /* keep current list */
    } finally {
      setRefreshing(false);
    }
  }, [limit]);

  useEffect(() => {
    void refresh();
  }, [refresh]);

  useEffect(() => {
    const hasActive = jobs.some(
      (j) => j.status === "queued" || j.status === "running",
    );
    if (!hasActive) return;
    const timer = setInterval(refresh, 5000);
    return () => clearInterval(timer);
  }, [jobs, refresh]);

  return (
    <div className="space-y-4">
      {showRefreshButton && (
        <div className="flex justify-end">
          <Button variant="outline" size="sm" onClick={refresh} disabled={refreshing}>
            <RefreshCw className={refreshing ? "size-4 animate-spin" : "size-4"} />
            Refresh
          </Button>
        </div>
      )}
      <JobsTable jobs={jobs} />
    </div>
  );
}
