"use client";

import { useRef, useState } from "react";
import { useRouter } from "next/navigation";
import { FileImage, Loader2, Upload } from "lucide-react";
import { toast } from "sonner";

import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import { Label } from "@/components/ui/label";
import { createSegmentationJob } from "@/lib/api";
import { cn } from "@/lib/utils";

const MODALITIES = [
  {
    key: "t1",
    label: "T1",
    description: "Native T1-weighted",
  },
  {
    key: "t2",
    label: "T2",
    description: "T2-weighted",
  },
  {
    key: "t1ce",
    label: "T1ce",
    description: "Post-contrast T1",
  },
  {
    key: "flair",
    label: "FLAIR",
    description: "Fluid-attenuated inversion recovery",
  },
] as const;

type ModalityKey = (typeof MODALITIES)[number]["key"];

function ModalityUpload({
  id,
  label,
  description,
  file,
  onChange,
}: {
  id: ModalityKey;
  label: string;
  description: string;
  file: File | null;
  onChange: (file: File | null) => void;
}) {
  const inputRef = useRef<HTMLInputElement>(null);

  return (
    <div
      className={cn(
        "group relative rounded-xl border border-dashed p-4 transition-colors",
        file
          ? "border-primary/40 bg-primary/5"
          : "border-border bg-muted/20 hover:border-primary/30 hover:bg-muted/40",
      )}
    >
      <div className="flex items-start gap-3">
        <div
          className={cn(
            "flex size-10 shrink-0 items-center justify-center rounded-lg",
            file ? "bg-primary/15 text-primary" : "bg-muted text-muted-foreground",
          )}
        >
          <FileImage className="size-5" />
        </div>
        <div className="min-w-0 flex-1">
          <Label htmlFor={id} className="text-sm font-semibold">
            {label}
          </Label>
          <p className="mt-0.5 text-xs text-muted-foreground">{description}</p>
          {file ? (
            <p className="mt-2 truncate text-xs font-medium text-foreground">
              {file.name}
            </p>
          ) : (
            <p className="mt-2 text-xs text-muted-foreground">
              .nii or .nii.gz
            </p>
          )}
        </div>
        <Button
          type="button"
          variant="outline"
          size="sm"
          onClick={() => inputRef.current?.click()}
        >
          {file ? "Change" : "Browse"}
        </Button>
      </div>
      <input
        ref={inputRef}
        id={id}
        type="file"
        accept=".nii,.gz,application/gzip"
        className="sr-only"
        onChange={(e) => onChange(e.target.files?.[0] ?? null)}
      />
    </div>
  );
}

export function SegmentationForm() {
  const router = useRouter();
  const [caseName, setCaseName] = useState("");
  const [files, setFiles] = useState<Partial<Record<ModalityKey, File>>>({});
  const [submitting, setSubmitting] = useState(false);

  const allFilesSelected = MODALITIES.every((m) => files[m.key]);

  async function handleSubmit(e: React.FormEvent) {
    e.preventDefault();

    if (!allFilesSelected) {
      toast.error("Please upload all four MRI sequences.");
      return;
    }

    const formData = new FormData();
    if (caseName.trim()) {
      formData.append("case_name", caseName.trim());
    }
    for (const { key } of MODALITIES) {
      const file = files[key];
      if (file) formData.append(key, file);
    }

    setSubmitting(true);
    try {
      const created = await createSegmentationJob(formData);
      toast.success("Segmentation job queued", {
        description: created.case_name ?? created.job_id,
      });
      router.push(`/jobs/${created.job_id}`);
    } catch (err) {
      toast.error(err instanceof Error ? err.message : "Failed to create job");
    } finally {
      setSubmitting(false);
    }
  }

  return (
    <form onSubmit={handleSubmit} className="space-y-6">
      <Card className="border-border/80 shadow-sm">
        <CardHeader>
          <CardTitle>Case information</CardTitle>
          <CardDescription>
            Give this study a recognizable name for your jobs list.
          </CardDescription>
        </CardHeader>
        <CardContent>
          <div className="grid gap-2">
            <Label htmlFor="case_name">Case name</Label>
            <Input
              id="case_name"
              placeholder="e.g. BraTS2021_00063 or Patient-042"
              value={caseName}
              onChange={(e) => setCaseName(e.target.value)}
              maxLength={128}
            />
          </div>
        </CardContent>
      </Card>

      <Card className="border-border/80 shadow-sm">
        <CardHeader>
          <CardTitle>MRI sequences</CardTitle>
          <CardDescription>
            Upload co-registered NIfTI volumes for all four BraTS modalities.
          </CardDescription>
        </CardHeader>
        <CardContent className="grid gap-3 sm:grid-cols-2">
          {MODALITIES.map((mod) => (
            <ModalityUpload
              key={mod.key}
              id={mod.key}
              label={mod.label}
              description={mod.description}
              file={files[mod.key] ?? null}
              onChange={(file) =>
                setFiles((prev) => ({ ...prev, [mod.key]: file ?? undefined }))
              }
            />
          ))}
        </CardContent>
      </Card>

      <div className="flex flex-col-reverse gap-3 sm:flex-row sm:justify-end">
        <Button
          type="button"
          variant="outline"
          onClick={() => router.push("/jobs")}
          disabled={submitting}
        >
          Cancel
        </Button>
        <Button type="submit" disabled={submitting || !allFilesSelected}>
          {submitting ? (
            <>
              <Loader2 className="size-4 animate-spin" />
              Uploading…
            </>
          ) : (
            <>
              <Upload className="size-4" />
              Run segmentation
            </>
          )}
        </Button>
      </div>
    </form>
  );
}
