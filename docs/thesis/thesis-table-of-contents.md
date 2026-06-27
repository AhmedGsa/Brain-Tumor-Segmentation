# Final year project — thesis table of contents (aligned with the UniverSeg / BraTS work)

This outline matches the **actual project scope**: few-shot **inference** with a **frozen UniVerSeg** checkpoint, **YAML-driven notebooks**, **multimodal 2D slice pipelines**, **embedding-based support selection** (ResNet and MedSigLIP), **diversity / clustering strategies**, **region-aware support pooling**, **challenge-oriented NIfTI submission**, and **evaluation / visualization** (including **nnU-Net** used as a **strong baseline or proxy reference**, not as hidden BraTS test ground truth).

---

## General introduction

- Clinical context: glioma segmentation and BraTS-style tasks (whole tumor vs sub-regions).
- Why few-shot segmentation matters in low-label or heterogeneous clinical settings.
- Problem statement: adapting a universal few-shot segmenter (**UniVerSeg**) to BraTS-like MRI **2D slices** under realistic engineering constraints.
- Objectives: reproducible pipeline, systematic comparison of **support construction / selection**, embedding backends, multimodal strategies, submission-ready outputs, and quantitative / qualitative analysis.
- Contributions (enumerate explicitly in the thesis body): multimodal slicing; ResNet vs **MedSigLIP** embeddings; **embed-diverse** vs **pool-cluster** support selection; **region-aware** (`min_visible_ratio`) pooling for parts; **mask-aware** embeddings and **WT-proxy** query masking where implemented; BraTS **submission** pipeline (whole tumor, parts, label remapping); evaluation notebooks (Dice, lesion-wise metrics where applicable, nnU-Net-derived WT proxy, visualization).

---

## Chapter 1 — Medical image segmentation background (MRI + BraTS)

1.1 Introduction  

1.2 Brain tumors and segmentation targets  
- Gliomas, imaging role, BraTS-style targets (ET, tumor core, whole tumor).  
- Relation to **internal part labels** used in the project (e.g. masks for necrosis / edema / ET) and how they map to challenge-oriented outputs where relevant.  

1.3 MRI modalities (**T1**, **T1ce**, **T2**, **FLAIR**) and what each sequence emphasizes  

1.4 Segmentation fundamentals and evaluation metrics  
- **Dice** (primary in notebooks).  
- Optional: **IoU**, **Hausdorff / lesion-wise** metrics if you report Synapse-style CSVs.  

1.5 Deep learning segmentation baselines  
- Encoder–decoder CNNs, **U-Net** family.  
- **nnU-Net** as a strong fully supervised baseline and as a **proxy reference** in some analyses.  

1.6 Limits of classical supervised training in low-data or rapidly shifting acquisition settings  

1.7 Conclusion  

---

## Chapter 2 — Few-shot segmentation and UniVerSeg

2.1 Introduction  

2.2 Few-shot learning concepts applied to segmentation  
- **Support set** vs **query set**, K-shot intuition.  
- Difference between “meta-training” and what this project does: **fixed checkpoint + inference-time support selection**.  

2.3 Problem formulation for this project  
- Slice-based few-shot inference, flat support pools, per-task masks (whole tumor or tumor parts).  

2.4 Universal / task-conditioned segmentation  
- Conditioning on support **image–mask** pairs; task variability across patients and modalities.  

2.5 **UniVerSeg**  
- High-level architecture and mechanism of support–query interaction **as used in your pipeline** (not necessarily full original training details unless you re-derived them).  

2.6 Related work  
- Few-shot segmentation families; medical few-shot segmentation (concise survey).  

2.7 Research gap (project-specific)  
- Multimodal support retrieval, embedding choice (generic CNN vs medical vision-language), diversity of supports, region visibility, practical challenge submission constraints.  

2.8 Conclusion  

---

## Chapter 3 — Materials, data, and experimental framework

3.1 Introduction  

3.2 **Dataset and task definition**  
- BraTS-style cases, directory layout, which splits / case lists were used for **support** vs **query**.  

3.3 **Multimodal slice pipeline**  
- From NIfTI (or prepared volumes) to **2D `.npz`** stacks; per-modality folders (`slices_flair`, `slices_t1ce`, …).  
- Metadata: **`z_indices`**, **`original_shape`**, affines when relevant for **NIfTI submission**.  

3.4 **Preprocessing**  
- Intensity scaling / clipping assumptions, resizing to model working resolution, mask binarization thresholds where used.  

3.5 **Few-shot inference protocol with UniVerSeg**  
- 3.5.1 Use of a **frozen** checkpoint; what is **not** trained in the main notebooks.  
- 3.5.2 **Support pool construction**: whole-tumor pools vs **per-part** pools (`masks_1`, `masks_2`, `masks_4`).  
- 3.5.3 **Query processing** and optional temporal / previous-prediction support (if `n_previous` was used).  

3.6 **Proposed methodological extensions (core technical contributions)**  
- 3.6.1 **Embedding-based support retrieval** (ResNet-18 embeddings; cosine similarity; candidate shortlists).  
- 3.6.2 **Diversity selection**  
  - **Embed-diverse**: k-means on embeddings of top-M candidates per query slice.  
  - **Pool-cluster** (MedSigLIP WT path): cluster the **entire pool once**, then pick representatives per query.  
- 3.6.3 **MedSigLIP** as embedding backend (gated Hugging Face model, token / license constraints).  
- 3.6.4 **Multimodal strategy**  
  - Per-part **preferred modality** routing.  
  - Optional **T1+T2 stack** for necrosis (`np.stack([t1, t2], axis=0)`) and how it interfaces with single-channel inference if applicable.  
- 3.6.5 **Region-aware / visibility-aware** support filtering (`min_visible_ratio` per part).  
- 3.6.6 **Mask-aware embeddings** and **WT-proxy** query masking (where implemented): support masked by part mask; query masked by predicted whole tumor for embedding only.  
- 3.6.7 **Whole-tumor-first workflows** for parts / submission (predict WT, intersect or constrain parts, label priority rules).  

3.7 **Challenge-oriented submission pipeline**  
- Output label convention (ET, NETC, SNFH, RC placeholder, internal remapping).  
- NIfTI writing, manifests, batch case lists in config.  

3.8 **Implementation**  
- PyTorch, nibabel, scikit-learn, Hugging Face `transformers`, notebook + YAML configuration pattern, hardware notes.  

3.9 Conclusion  

---

## Chapter 4 — Experiments, results, and discussion

4.1 Introduction  

4.2 **Experimental setup**  
- Case lists, support size (`n_closest`), diversity parameters (`diversity_candidate_count`, k-means settings), thresholds (`max_cosine_distance`, `min_tumor_ratio`, `min_tumor_pixels`, `min_visible_ratio` where used).  
- Reproducibility: configs committed, seeds, paths.  

4.3 **Quantitative results**  
- Per-part / per-region **Dice** from evaluation notebooks.  
- Whole-tumor Dice vs **nnU-Net-derived WT** where that experiment was run (state clearly: **proxy reference**, not official hidden test labels).  
- Optional: lesion-wise / Hausdorff tables if included in your score CSV workflow.  

4.4 **Qualitative results**  
- Slice overlays, support panel visualizations, best/worst cases.  

4.5 **Ablations and controlled comparisons** (only what you actually ran)  
- ResNet vs MedSigLIP for support ranking / clustering.  
- Embed-diverse vs pool-cluster (where both exist).  
- Modality routing vs stacked necrosis input.  
- Effect of region-aware filtering and of WT-proxy / mask-aware embeddings.  

4.6 **Baselines**  
- nnU-Net predictions: role as **supervised baseline** and/or **pseudo-GT** for specific analyses.  
- Contrast with “train U-Net from scratch on full dataset” if you want a classical framing (even if not re-run).  

4.7 **Discussion**  
- Strengths, failure modes (domain shift, embedding mismatch, gated-model access, 2D vs 3D).  

4.8 Conclusion  

---

## General conclusion and perspectives

- Summary of contributions tied to **artifacts** (configs + notebooks + submission folders + result CSVs).  
- Limitations: 2D slice pipeline, proxy evaluations, compute, dependency on gated models.  
- Future work: true multi-channel UniVerSeg if retrained, 3D context, self-supervised or domain-specific encoders, clinical validation.

---

## Optional appendix (recommended)

- **A.** Mapping sections → repository paths (`configs/*.yaml`, `notebooks/*.ipynb`, `results/`).  
- **B.** Full hyperparameter tables (per experiment config).  
- **C.** Extended qualitative figures.
