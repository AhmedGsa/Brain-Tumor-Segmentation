"""Post-processing refinement for 2D slice probability maps (dense CRF or fallback)."""

from __future__ import annotations

import warnings

import numpy as np

_PYDENSECRF_AVAILABLE: bool | None = None


def pydensecrf_available() -> bool:
    """Return True if pydensecrf can be imported (may fail to compile on some systems)."""
    global _PYDENSECRF_AVAILABLE
    if _PYDENSECRF_AVAILABLE is None:
        try:
            import pydensecrf.densecrf  # noqa: F401
            _PYDENSECRF_AVAILABLE = True
        except ImportError:
            _PYDENSECRF_AVAILABLE = False
    return _PYDENSECRF_AVAILABLE


def resolve_crf_backend(requested: str = "auto") -> str:
    """
    Choose backend: 'pydensecrf', 'bilateral', or 'auto' (try pydensecrf, else bilateral).
    """
    req = (requested or "auto").strip().lower()
    if req == "auto":
        return "pydensecrf" if pydensecrf_available() else "bilateral"
    if req == "pydensecrf":
        if not pydensecrf_available():
            raise ImportError(
                "crf_backend=pydensecrf but pydensecrf is not installed. "
                "Use crf_backend: bilateral in config, or install via conda:\n"
                "  conda install -c conda-forge pydensecrf"
            )
        return "pydensecrf"
    if req == "bilateral":
        return "bilateral"
    raise ValueError(f"Unknown crf_backend: {requested!r}. Use auto, pydensecrf, or bilateral.")


def gray_slice_to_rgb(image: np.ndarray) -> np.ndarray:
    """H×W grayscale [0,1] -> H×W×3 uint8 for pydensecrf bilateral term."""
    img = np.asarray(image, dtype=np.float32)
    if img.ndim == 3:
        if img.shape[-1] >= 3:
            return (np.clip(img[..., :3], 0.0, 1.0) * 255.0).astype(np.uint8)
        if img.shape[0] in (1, 3):
            img = np.transpose(img, (1, 2, 0))
            if img.shape[-1] >= 3:
                return (np.clip(img[..., :3], 0.0, 1.0) * 255.0).astype(np.uint8)
    img = np.clip(img, 0.0, 1.0)
    u8 = (img * 255.0).astype(np.uint8)
    return np.stack([u8, u8, u8], axis=-1)


def crf_refine_binary_slice_pydensecrf(
    prob_fg: np.ndarray,
    image_gray: np.ndarray,
    *,
    n_iter: int = 5,
    gaussian_sxy: int = 3,
    gaussian_compat: int = 3,
    bilateral_sxy: int = 60,
    bilateral_srgb: int = 5,
    bilateral_compat: int = 10,
) -> np.ndarray:
    import pydensecrf.densecrf as dcrf

    prob_fg = np.asarray(prob_fg, dtype=np.float32)
    h, w = prob_fg.shape
    prob_bg = 1.0 - prob_fg
    probs = np.clip(np.stack([prob_bg, prob_fg], axis=0), 1e-5, 1.0)
    unary = -np.log(probs).reshape(2, -1)

    d = dcrf.DenseCRF2D(w, h, 2)
    d.setUnaryEnergy(unary.astype(np.float32))
    d.addPairwiseGaussian(sxy=gaussian_sxy, compat=gaussian_compat)
    rgb = gray_slice_to_rgb(image_gray)
    d.addPairwiseBilateral(
        sxy=bilateral_sxy,
        srgb=bilateral_srgb,
        rgbim=rgb,
        compat=bilateral_compat,
    )
    q = np.array(d.inference(int(n_iter)), dtype=np.float32)
    return np.clip(q[1].reshape(h, w), 0.0, 1.0)


def crf_refine_binary_slice_bilateral(
    prob_fg: np.ndarray,
    image_gray: np.ndarray,
    *,
    n_iter: int = 5,
    gaussian_sxy: int = 3,
    bilateral_sxy: int = 60,
    bilateral_srgb: int = 5,
    unary_mix: float = 0.35,
    **_kwargs,
) -> np.ndarray:
    """
    Edge-aware refinement without pydensecrf (OpenCV only).

    Joint bilateral filtering on [MRI guide, probability] plus Gaussian smoothing,
    blended with the original unary map each iteration. Approximates dense CRF behaviour
    when pydensecrf cannot be compiled.
    """
    import cv2

    p0 = np.asarray(prob_fg, dtype=np.float32).clip(0.0, 1.0)
    g = (np.asarray(image_gray, dtype=np.float32).clip(0.0, 1.0) * 255.0).astype(np.uint8)
    d = max(3, int(bilateral_sxy // 4) | 1)
    sc = max(5.0, float(bilateral_srgb) * 15.0)
    ss = max(5.0, float(bilateral_sxy) * 0.5)
    gs = max(3, int(gaussian_sxy) | 1)
    mix = float(np.clip(unary_mix, 0.0, 1.0))

    p = p0.copy()
    for _ in range(int(n_iter)):
        p_u8 = (p * 255.0).astype(np.uint8)
        # OpenCV bilateralFilter requires CV_8UC1 or CV_8UC3 (not 2 channels).
        stack = cv2.merge([g, p_u8, g])
        bf = cv2.bilateralFilter(stack, d, sc, ss)
        p_joint = bf[:, :, 1].astype(np.float32) / 255.0
        p_spatial = cv2.bilateralFilter(p_u8, d, sc, ss).astype(np.float32) / 255.0
        p_g = cv2.GaussianBlur(p, (gs, gs), 0)
        p = (1.0 - mix) * (0.4 * p_joint + 0.3 * p_spatial + 0.3 * p_g) + mix * p0
        p = np.clip(p, 0.0, 1.0)
    return p


def crf_refine_binary_slice(
    prob_fg: np.ndarray,
    image_gray: np.ndarray,
    *,
    backend: str = "auto",
    **params,
) -> np.ndarray:
    """Refine one slice; backend resolved via resolve_crf_backend."""
    b = resolve_crf_backend(backend)
    if b == "pydensecrf":
        return crf_refine_binary_slice_pydensecrf(prob_fg, image_gray, **params)
    return crf_refine_binary_slice_bilateral(prob_fg, image_gray, **params)


def crf_refine_volume_slices(
    pred_128: np.ndarray,
    images: list,
    *,
    crf_params: dict | None = None,
    backend: str = "auto",
) -> np.ndarray:
    """
    Apply per-slice refinement along the last axis of pred_128.

    pred_128 : (H, W, Z)
    images : list of Z grayscale slices aligned with pred_128
    backend : auto | pydensecrf | bilateral
    """
    crf_params = dict(crf_params or {})
    requested = str(crf_params.pop("backend", backend))
    b = resolve_crf_backend(requested)
    if (
        b == "bilateral"
        and requested.strip().lower() == "auto"
        and not pydensecrf_available()
    ):
        warnings.warn(
            "pydensecrf not available; using OpenCV bilateral edge-aware refinement. "
            "Set crf_backend: bilateral in config to silence this.",
            stacklevel=2,
        )

    pred = np.asarray(pred_128, dtype=np.float32)
    n = pred.shape[2]
    if len(images) != n:
        raise ValueError(f"Expected {n} images, got {len(images)}")

    if b == "pydensecrf":
        slice_keys = {
            "n_iter", "gaussian_sxy", "gaussian_compat",
            "bilateral_sxy", "bilateral_srgb", "bilateral_compat",
        }
    else:
        slice_keys = {"n_iter", "gaussian_sxy", "bilateral_sxy", "bilateral_srgb", "unary_mix"}
    kw = {k: v for k, v in crf_params.items() if k in slice_keys}

    out = np.zeros_like(pred)
    for i in range(n):
        out[:, :, i] = crf_refine_binary_slice(
            pred[:, :, i],
            np.asarray(images[i], dtype=np.float32),
            backend=b,
            **kw,
        )
    return out
