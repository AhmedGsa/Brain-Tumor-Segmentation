import * as nifti from "nifti-reader-js";
import { inflate } from "pako";

export interface NiftiVolume {
  data: Float32Array;
  dims: [number, number, number];
}

function voxelIndex(nx: number, ny: number, x: number, y: number, z: number): number {
  return x + y * nx + z * nx * ny;
}

function spatialVoxelCount(header: nifti.NIFTI1 | nifti.NIFTI2): number {
  const nx = header.dims[1];
  const ny = header.dims[2];
  const nz = header.dims[3];
  return nx * ny * nz;
}

function totalVoxelCount(header: nifti.NIFTI1 | nifti.NIFTI2): number {
  const ndim = Math.min(Math.max(header.dims[0], 3), 7);
  let n = 1;
  for (let d = 1; d <= ndim; d++) {
    const dim = header.dims[d];
    if (dim > 0) n *= dim;
  }
  return n;
}

function readTypedVoxels(
  header: nifti.NIFTI1 | nifti.NIFTI2,
  image: ArrayBuffer,
): ArrayLike<number> {
  const code = header.datatypeCode;
  const total = totalVoxelCount(header);
  const bytesPerVoxel = Math.max(1, header.numBitsPerVoxel / 8);
  const expectedBytes = total * bytesPerVoxel;

  if (image.byteLength < expectedBytes) {
    throw new Error(
      `NIfTI image buffer too small (${image.byteLength} bytes, expected ${expectedBytes})`,
    );
  }

  switch (code) {
    case 2: // DT_UNSIGNED_CHAR
      return new Uint8Array(image, 0, total);
    case 256: // DT_INT8
      return new Int8Array(image, 0, total);
    case 4: // DT_INT16
      return new Int16Array(image, 0, total);
    case 512: // DT_UINT16
      return new Uint16Array(image, 0, total);
    case 8: // DT_INT32
      return new Int32Array(image, 0, total);
    case 768: // DT_UINT32
      return new Uint32Array(image, 0, total);
    case 16: // DT_FLOAT32
      return new Float32Array(image, 0, total);
    case 64: // DT_FLOAT64
      return new Float64Array(image, 0, total);
    default:
      // Fallback from buffer size
      if (image.byteLength === total) {
        return new Uint8Array(image, 0, total);
      }
      if (image.byteLength === total * 2) {
        return new Int16Array(image, 0, total);
      }
      if (image.byteLength === total * 4) {
        return new Float32Array(image, 0, total);
      }
      throw new Error(`Unsupported NIfTI datatype code: ${code}`);
  }
}

function toFloat32Volume(
  header: nifti.NIFTI1 | nifti.NIFTI2,
  image: ArrayBuffer,
): NiftiVolume {
  const nx = header.dims[1];
  const ny = header.dims[2];
  const nz = header.dims[3];
  const spatial = spatialVoxelCount(header);

  const src = readTypedVoxels(header, image);
  const slope = header.scl_slope === 0 ? 1 : header.scl_slope || 1;
  const inter = header.scl_inter || 0;

  const out = new Float32Array(spatial);
  const count = Math.min(spatial, src.length);
  for (let i = 0; i < count; i++) {
    out[i] = Number(src[i]) * slope + inter;
  }

  return { data: out, dims: [nx, ny, nz] };
}

export async function loadNiftiFromUrl(url: string): Promise<NiftiVolume> {
  const response = await fetch(url);
  if (!response.ok) {
    throw new Error(`Failed to load volume (${response.status})`);
  }

  let buffer: ArrayBuffer = await response.arrayBuffer();

  if (nifti.isCompressed(buffer)) {
    buffer = inflate(new Uint8Array(buffer)).buffer;
  }

  if (!nifti.isNIFTI(buffer)) {
    throw new Error("File is not a valid NIfTI volume");
  }

  const header = nifti.readHeader(buffer);
  const image = nifti.readImage(header, buffer);
  return toFloat32Volume(header, image);
}

/** Axial slice at z — NIfTI layout: x fastest, then y, then z. */
export function getAxialSlice(volume: NiftiVolume, z: number): Float32Array {
  const [nx, ny, nz] = volume.dims;
  const zi = Math.max(0, Math.min(nz - 1, z));
  const slice = new Float32Array(nx * ny);

  for (let y = 0; y < ny; y++) {
    for (let x = 0; x < nx; x++) {
      slice[y * nx + x] = volume.data[voxelIndex(nx, ny, x, y, zi)];
    }
  }

  return slice;
}

/** Resample an axial slice to match another volume's in-plane size (for MRI/seg alignment). */
export function resampleAxialSlice(
  volume: NiftiVolume,
  z: number,
  outNx: number,
  outNy: number,
): Float32Array {
  const [nx, ny, nz] = volume.dims;
  const zi = Math.max(0, Math.min(nz - 1, z));
  const out = new Float32Array(outNx * outNy);

  for (let y = 0; y < outNy; y++) {
    for (let x = 0; x < outNx; x++) {
      const sx = Math.min(nx - 1, Math.round((x / Math.max(1, outNx - 1)) * (nx - 1)));
      const sy = Math.min(ny - 1, Math.round((y / Math.max(1, outNy - 1)) * (ny - 1)));
      out[y * outNx + x] = volume.data[voxelIndex(nx, ny, sx, sy, zi)];
    }
  }

  return out;
}

export function percentile(slice: Float32Array, p: number): number {
  if (slice.length === 0) return 0;
  const sorted = Array.from(slice).sort((a, b) => a - b);
  const idx = Math.floor((p / 100) * (sorted.length - 1));
  return sorted[idx];
}

/** BraTS-style label colors: necrosis, edema, enhancing */
export const LABEL_RGBA: Record<number, [number, number, number]> = {
  1: [210, 70, 70],
  2: [70, 185, 120],
  3: [235, 195, 60],
};

export function wtProbabilityColor(v: number): [number, number, number] {
  const t = Math.max(0, Math.min(1, v));
  return [
    Math.round(40 + t * 200),
    Math.round(120 + t * 60),
    Math.round(160 - t * 120),
  ];
}
