"use client";

import { useCallback, useEffect, useRef, useState } from "react";
import { Layers, Loader2 } from "lucide-react";

import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import {
  Card,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Label } from "@/components/ui/label";
import { Slider } from "@/components/ui/slider";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { resolveOutputUrl } from "@/lib/api";
import {
  getAxialSlice,
  LABEL_RGBA,
  loadNiftiFromUrl,
  percentile,
  resampleAxialSlice,
  wtProbabilityColor,
  type NiftiVolume,
} from "@/lib/nifti";
import { cn } from "@/lib/utils";

type OverlayMode = "labels" | "whole_tumour";

function sliderAt(values: number | readonly number[]): number {
  return Array.isArray(values) ? Number(values[0]) : Number(values);
}

interface SliceViewerProps {
  mriUrl: string | null;
  segmentationUrl: string;
  wtProbabilityUrl?: string | null;
  className?: string;
}

function drawBaseLayer(
  canvas: HTMLCanvasElement,
  slice: Float32Array | null,
  nx: number,
  ny: number,
) {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  canvas.width = nx;
  canvas.height = ny;
  const image = ctx.createImageData(nx, ny);

  let lo = 0;
  let hi = 1;
  if (slice) {
    lo = percentile(slice, 1);
    hi = percentile(slice, 99);
    if (hi <= lo) hi = lo + 1;
  }

  for (let y = 0; y < ny; y++) {
    for (let x = 0; x < nx; x++) {
      const si = y * nx + x;
      const o = si * 4;

      if (slice) {
        const norm = Math.max(0, Math.min(1, (slice[si] - lo) / (hi - lo)));
        const g = Math.round(norm * 255);
        image.data[o] = g;
        image.data[o + 1] = g;
        image.data[o + 2] = g;
        image.data[o + 3] = 255;
      } else {
        image.data[o] = 18;
        image.data[o + 1] = 24;
        image.data[o + 2] = 32;
        image.data[o + 3] = 255;
      }
    }
  }

  ctx.putImageData(image, 0, 0);
}

function drawOverlayLayer(
  canvas: HTMLCanvasElement,
  slice: Float32Array,
  nx: number,
  ny: number,
  overlayMode: OverlayMode,
  overlayOpacity: number,
) {
  const ctx = canvas.getContext("2d");
  if (!ctx) return;

  canvas.width = nx;
  canvas.height = ny;
  const image = ctx.createImageData(nx, ny);

  for (let y = 0; y < ny; y++) {
    for (let x = 0; x < nx; x++) {
      const si = y * nx + x;
      const o = si * 4;
      const v = slice[si];

      image.data[o] = 0;
      image.data[o + 1] = 0;
      image.data[o + 2] = 0;
      image.data[o + 3] = 0;

      if (overlayOpacity <= 0) continue;

      if (overlayMode === "labels") {
        const lab = Math.round(v);
        const rgb = LABEL_RGBA[lab];
        if (rgb) {
          const a = Math.round(255 * overlayOpacity);
          image.data[o] = rgb[0];
          image.data[o + 1] = rgb[1];
          image.data[o + 2] = rgb[2];
          image.data[o + 3] = a;
        }
      } else if (overlayMode === "whole_tumour" && v > 0.05) {
        const [r, g, b] = wtProbabilityColor(v);
        const a = Math.round(Math.min(1, v) * 220 * overlayOpacity);
        image.data[o] = r;
        image.data[o + 1] = g;
        image.data[o + 2] = b;
        image.data[o + 3] = a;
      }
    }
  }

  ctx.putImageData(image, 0, 0);
}

function pickSlice(
  volume: NiftiVolume,
  z: number,
  outNx: number,
  outNy: number,
): Float32Array {
  const [nx, ny] = volume.dims;
  if (nx === outNx && ny === outNy) {
    return getAxialSlice(volume, z);
  }
  return resampleAxialSlice(volume, z, outNx, outNy);
}

export function SliceViewer({
  mriUrl,
  segmentationUrl,
  wtProbabilityUrl,
  className,
}: SliceViewerProps) {
  const baseCanvasRef = useRef<HTMLCanvasElement>(null);
  const overlayCanvasRef = useRef<HTMLCanvasElement>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);
  const [mriVol, setMriVol] = useState<NiftiVolume | null>(null);
  const [segVol, setSegVol] = useState<NiftiVolume | null>(null);
  const [wtVol, setWtVol] = useState<NiftiVolume | null>(null);
  const [zIndex, setZIndex] = useState(0);
  const [overlayOpacity, setOverlayOpacity] = useState(0.55);
  const [overlayMode, setOverlayMode] = useState<OverlayMode>("labels");

  useEffect(() => {
    let cancelled = false;

    async function load() {
      setLoading(true);
      setError(null);
      try {
        const seg = await loadNiftiFromUrl(resolveOutputUrl(segmentationUrl));
        let mri: NiftiVolume | null = null;
        if (mriUrl) {
          try {
            mri = await loadNiftiFromUrl(resolveOutputUrl(mriUrl));
          } catch {
            mri = null;
          }
        }
        let wt: NiftiVolume | null = null;
        if (wtProbabilityUrl) {
          try {
            wt = await loadNiftiFromUrl(resolveOutputUrl(wtProbabilityUrl));
          } catch {
            wt = null;
          }
        }

        if (cancelled) return;

        setSegVol(seg);
        setMriVol(mri);
        setWtVol(wt);
        setZIndex(Math.floor(seg.dims[2] / 2));
      } catch (err) {
        if (!cancelled) {
          setError(err instanceof Error ? err.message : "Failed to load volumes");
        }
      } finally {
        if (!cancelled) setLoading(false);
      }
    }

    load();
    return () => {
      cancelled = true;
    };
  }, [mriUrl, segmentationUrl, wtProbabilityUrl]);

  const render = useCallback(() => {
    if (!segVol || !baseCanvasRef.current || !overlayCanvasRef.current) return;

    const [nx, ny, nz] = segVol.dims;
    const z = Math.max(0, Math.min(nz - 1, zIndex));

    const mriSlice = mriVol ? pickSlice(mriVol, z, nx, ny) : null;
    const overlaySource =
      overlayMode === "whole_tumour" && wtVol ? wtVol : segVol;
    const overlaySlice = pickSlice(overlaySource, z, nx, ny);

    drawBaseLayer(baseCanvasRef.current, mriSlice, nx, ny);
    drawOverlayLayer(
      overlayCanvasRef.current,
      overlaySlice,
      nx,
      ny,
      overlayMode,
      overlayOpacity,
    );
  }, [segVol, mriVol, wtVol, zIndex, overlayMode, overlayOpacity]);

  useEffect(() => {
    render();
  }, [render]);

  const nz = segVol?.dims[2] ?? 1;

  return (
    <Card className={cn("border-border/80 shadow-sm", className)}>
      <CardHeader>
        <CardTitle className="flex items-center gap-2 text-base">
          <Layers className="size-4 text-primary" />
          Slice viewer
        </CardTitle>
        <CardDescription>
          One axial slice with segmentation overlaid on the reference MRI.
        </CardDescription>
      </CardHeader>
      <CardContent className="space-y-5">
        {loading && (
          <div className="flex min-h-[280px] items-center justify-center gap-2 text-sm text-muted-foreground">
            <Loader2 className="size-4 animate-spin" />
            Loading NIfTI volumes…
          </div>
        )}

        {error && (
          <Alert variant="destructive">
            <AlertTitle>Viewer error</AlertTitle>
            <AlertDescription>{error}</AlertDescription>
          </Alert>
        )}

        {!loading && !error && segVol && (
          <>
            <div className="flex justify-center overflow-hidden rounded-xl border border-border bg-[#121820] p-2">
              <div className="relative inline-block leading-none">
                <canvas
                  ref={baseCanvasRef}
                  className="block max-h-[min(70vh,560px)] max-w-full"
                />
                <canvas
                  ref={overlayCanvasRef}
                  className="pointer-events-none absolute inset-0 block h-full w-full"
                />
              </div>
            </div>

            <div className="space-y-2">
              <div className="flex items-center justify-between text-sm">
                <Label>Slice (axial)</Label>
                <span className="font-mono text-muted-foreground">
                  {zIndex + 1} / {nz}
                </span>
              </div>
              <Slider
                min={0}
                max={Math.max(0, nz - 1)}
                step={1}
                value={[zIndex]}
                onValueChange={(values) => setZIndex(sliderAt(values))}
              />
            </div>

            <div className="space-y-2">
              <div className="flex items-center justify-between text-sm">
                <Label>Overlay opacity</Label>
                <span className="font-mono text-muted-foreground">
                  {Math.round(overlayOpacity * 100)}%
                </span>
              </div>
              <Slider
                min={0}
                max={1}
                step={0.05}
                value={[overlayOpacity]}
                onValueChange={(values) => setOverlayOpacity(sliderAt(values))}
              />
            </div>

            <Tabs
              value={overlayMode}
              onValueChange={(v) => setOverlayMode(v as OverlayMode)}
            >
              <TabsList>
                <TabsTrigger value="labels">Subregions</TabsTrigger>
                {wtVol && (
                  <TabsTrigger value="whole_tumour">Whole tumour</TabsTrigger>
                )}
              </TabsList>
              <TabsContent value="labels" className="mt-3">
                <div className="flex flex-wrap gap-4 text-xs">
                  <LegendSwatch color="#d24646" label="Necrosis (1)" />
                  <LegendSwatch color="#46b978" label="Edema (2)" />
                  <LegendSwatch color="#ebc33c" label="Enhancing (3)" />
                </div>
                {!mriVol && (
                  <p className="mt-2 text-xs text-muted-foreground">
                    Reference MRI unavailable — showing overlay on a dark background.
                  </p>
                )}
              </TabsContent>
              {wtVol && (
                <TabsContent value="whole_tumour" className="mt-3">
                  <p className="text-xs text-muted-foreground">
                    Whole-tumour probability heatmap over{" "}
                    {mriVol ? "FLAIR" : "background"}.
                  </p>
                </TabsContent>
              )}
            </Tabs>
          </>
        )}
      </CardContent>
    </Card>
  );
}

function LegendSwatch({ color, label }: { color: string; label: string }) {
  return (
    <span className="inline-flex items-center gap-1.5">
      <span
        className="size-3 rounded-sm border border-white/20"
        style={{ backgroundColor: color }}
      />
      {label}
    </span>
  );
}
