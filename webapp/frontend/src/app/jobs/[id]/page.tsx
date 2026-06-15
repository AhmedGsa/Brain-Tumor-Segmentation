import { AppShell } from "@/components/layout/app-shell";
import { JobDetailView } from "@/components/jobs/job-detail";

export default async function JobDetailPage({
  params,
}: {
  params: Promise<{ id: string }>;
}) {
  const { id } = await params;

  return (
    <AppShell activePath="/jobs">
      <JobDetailView jobId={id} />
    </AppShell>
  );
}
