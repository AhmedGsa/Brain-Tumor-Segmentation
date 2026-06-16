import { Cpu, Layers, PlusCircle, Scan } from "lucide-react";

import { JobsListClient } from "@/components/jobs/jobs-list-client";
import { AppShell } from "@/components/layout/app-shell";
import { ButtonLink } from "@/components/ui/button-link";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { fetchHealth, listJobs } from "@/lib/api";

export default async function DashboardPage() {
  let health = null;
  let jobs: Awaited<ReturnType<typeof listJobs>>["jobs"] = [];
  let apiError: string | null = null;

  try {
    [health, { jobs }] = await Promise.all([
      fetchHealth(),
      listJobs({ limit: 8 }),
    ]);
  } catch (err) {
    apiError = err instanceof Error ? err.message : "API unavailable";
  }

  const running = jobs.filter((j) => j.status === "running").length;
  const completed = jobs.filter((j) => j.status === "completed").length;

  return (
    <AppShell activePath="/">
      <div className="space-y-8">
        <section className="relative overflow-hidden rounded-2xl border border-primary/15 bg-gradient-to-br from-primary/10 via-card to-card p-6 shadow-sm sm:p-8">
          <div className="relative z-10 max-w-2xl">
            <p className="text-xs font-semibold uppercase tracking-widest text-primary">
              Clinical workflow
            </p>
            <h1 className="mt-2 text-3xl font-semibold tracking-tight text-foreground sm:text-4xl">
              Multimodal brain tumour segmentation
            </h1>
            <p className="mt-3 text-sm leading-relaxed text-muted-foreground sm:text-base">
              Upload T1, T2, T1ce, and FLAIR MRI volumes to run the UniverSeg
              pipeline — whole tumour plus necrosis, edema, and enhancing regions.
            </p>
            <ButtonLink href="/new" className="mt-6" size="lg">
              <PlusCircle className="size-4" />
              New segmentation
            </ButtonLink>
          </div>
          <Scan className="pointer-events-none absolute -right-6 -bottom-6 size-48 text-primary/10" />
        </section>

        {apiError && (
          <Card className="border-destructive/30 bg-destructive/5">
            <CardHeader className="pb-2">
              <CardTitle className="text-base text-destructive">
                API not reachable
              </CardTitle>
              <CardDescription>
                Ensure the FastAPI server is running, then rebuild the frontend if you
                changed API URLs (<code className="text-xs">npm run build</code>).
              </CardDescription>
            </CardHeader>
            <CardContent className="font-mono text-xs text-muted-foreground">
              {apiError}
            </CardContent>
          </Card>
        )}

        <div className="grid gap-4 sm:grid-cols-3">
          <Card className="border-border/80 shadow-sm">
            <CardHeader className="flex flex-row items-center justify-between pb-2">
              <CardTitle className="text-sm font-medium text-muted-foreground">
                Models
              </CardTitle>
              <Cpu className="size-4 text-primary" />
            </CardHeader>
            <CardContent>
              <p className="text-2xl font-semibold">
                {health?.models_loaded ? "Ready" : "Idle"}
              </p>
              <p className="mt-1 text-xs text-muted-foreground">
                {health?.device ?? "—"} · {health?.support_cases ?? 0} support cases
              </p>
            </CardContent>
          </Card>

          <Card className="border-border/80 shadow-sm">
            <CardHeader className="flex flex-row items-center justify-between pb-2">
              <CardTitle className="text-sm font-medium text-muted-foreground">
                Running
              </CardTitle>
              <Layers className="size-4 text-amber-600" />
            </CardHeader>
            <CardContent>
              <p className="text-2xl font-semibold">{running}</p>
              <p className="mt-1 text-xs text-muted-foreground">Active jobs</p>
            </CardContent>
          </Card>

          <Card className="border-border/80 shadow-sm">
            <CardHeader className="flex flex-row items-center justify-between pb-2">
              <CardTitle className="text-sm font-medium text-muted-foreground">
                Completed
              </CardTitle>
              <Scan className="size-4 text-emerald-600" />
            </CardHeader>
            <CardContent>
              <p className="text-2xl font-semibold">{completed}</p>
              <p className="mt-1 text-xs text-muted-foreground">In recent list</p>
            </CardContent>
          </Card>
        </div>

        <section className="space-y-4">
          <div className="flex items-center justify-between">
            <div>
              <h2 className="text-lg font-semibold">Recent jobs</h2>
              <p className="text-sm text-muted-foreground">
                Latest segmentation studies
              </p>
            </div>
            <ButtonLink href="/jobs" variant="ghost" size="sm">
              View all
            </ButtonLink>
          </div>
          <JobsListClient
            initialJobs={jobs}
            limit={8}
            showRefreshButton={false}
          />
        </section>
      </div>
    </AppShell>
  );
}
