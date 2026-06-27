# Results

Stored experiment outputs from the PFE submission and baseline comparison.

## Contents

| Path | Description |
|------|-------------|
| `WT_submission/` | 219 whole-tumor / final submission NIfTIs (`BraTS2021_*.nii.gz`) |
| `nnUnet_predictions/` | 219 nnU-Net baseline predictions (`case_*.nii.gz`) + metadata |
| `wt_submission_all_cases_dice_table.csv` | Per-case Dice summary |
| `wt_submission_vs_nnunet_whole_gt_dice.csv` | Submission vs nnU-Net comparison |
| `submission_prediction_visualization_summary.csv` | Label statistics per case |

## Note on git

New `*.nii.gz` files are gitignored. Historical NIfTIs may still be tracked from the PFE period. For a lean repo, consider moving large artifacts to shared storage and running:

```bash
git rm -r --cached results/
```

## Regenerating

Run `notebooks/04-submission/universeg-brats-submission.ipynb` and `notebooks/05-evaluation/evaluate-wt-submission-vs-nnunet-gt.ipynb`.
