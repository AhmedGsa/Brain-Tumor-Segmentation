import { AppShell } from "@/components/layout/app-shell";
import { SegmentationForm } from "@/components/upload/segmentation-form";

export default function NewSegmentationPage() {
  return (
    <AppShell activePath="/new">
      <div className="mx-auto max-w-3xl space-y-6">
        <div>
          <h1 className="text-2xl font-semibold tracking-tight">New segmentation</h1>
          <p className="mt-1 text-sm text-muted-foreground">
            Upload four co-registered NIfTI sequences to segment whole tumour and
            subregions.
          </p>
        </div>
        <SegmentationForm />
      </div>
    </AppShell>
  );
}
