"""Dense CRF post-processing for 2D slice probability maps."""

from __future__ import annotations

import numpy as np


def _import_densecrf():
    try:
        import pydensecrf.densecrf as dcrf
    except ImportError as e:
        raise ImportError(
            "pydensecrf is required for CRF post-processing. Install with:\n"
            "  pip install pydensecrf"
        ) from e
    return dcrf


def gray_slice_to_rgb(image: np.ndarray) -> np.ndarray:
    """H×W grayscale [0,1] -> H×W×3 uint8 for bilateral term."""
    img = np.asarray(image, dtype=np.float32)
    if img.ndim == 3:
        if img.shape[0] in (1, 3) and img.shape[0] < img.shape[-1]:
            img = np.transpose(img, (1, 2, 0))
        if img.shape[-1] == 1:
            img = img[..., 0]
        elif img.shape[-1] >= 3:
            rgb = img[..., :3]
            rgb = (np.clip(rgb, 0.0, 1.0) * 255.0).astype(np.uint8)
            return rgb
    img = np.clip(img, 0.0, 1.0)
    u8 = (img * 255.0).astype(np.uint8)
    return np.stack([u8, u8, u8], axis=-1)


def crf_refine_binary_slice(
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
    """
    Refine a single-slice foreground probability map with a 2-class dense CRF.

    Parameters
    ----------
    prob_fg : (H, W) float in [0, 1]
    image_gray : (H, W) float in [0, 1], used for bilateral pairwise term

    Returns
    -------
    refined_fg : (H, W) float in [0, 1]
    """
    dcrf = _import_densecrf()

    prob_fg = np.asarray(prob_fg, dtype=np.float32)
    h, w = prob_fg.shape
    prob_bg = 1.0 - prob_fg
    probs = np.stack([prob_bg, prob_fg], axis=0)
    probs = np.clip(probs, 1e-5, 1.0)
    unary = -np.log(probs)
    unary = unary.reshape(2, -1)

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
    refined_fg = q[1].reshape(h, w)
    return np.clip(refined_fg, 0.0, 1.0)


def crf_refine_volume_slices(
    pred_128: np.ndarray,
    images: list,
    *,
    crf_params: dict | None = None,
) -> np.ndarray:
    """
    Apply CRF per slice along the last axis of pred_128.

    pred_128 : (H, W, Z)
    images : list of Z grayscale slices aligned with pred_128
    """
    crf_params = crf_params or {}
    pred = np.asarray(pred_128, dtype=np.float32)
    n = pred.shape[2]
    if len(images) != n:
        raise ValueError(f"Expected {n} images, got {len(images)}")

    out = np.zeros_like(pred)
    for i in range(n):
        out[:, :, i] = crf_refine_binary_slice(
            pred[:, :, i],
            np.asarray(images[i], dtype=np.float32),
            **crf_params,
        )
    return out
