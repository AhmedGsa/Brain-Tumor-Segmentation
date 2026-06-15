import { AppShell } from "@/components/layout/app-shell";
import { JobsListClient } from "@/components/jobs/jobs-list-client";
import { listJobs } from "@/lib/api";

export default async function JobsPage() {
  let jobs: Awaited<ReturnType<typeof listJobs>>["jobs"] = [];

  try {
    ({ jobs } = await listJobs({ limit: 100 }));
  } catch {
    /* client refresh may recover */
  }

  return (
    <AppShell activePath="/jobs">
      <div className="space-y-6">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight">Segmentation jobs</h1>
          <p className="mt-1 text-sm text-muted-foreground">
            Track MRI studies through the UniverSeg pipeline.
          </p>
        </div>
        <JobsListClient initialJobs={jobs} />
      </div>
    </AppShell>
  );
}
