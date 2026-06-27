# Checkpoints

## Required file

```
universeg_v1_nf64_ss64_STA.pt
```

Frozen UniverSeg weights used by all notebooks and the web application.

## Obtaining weights

1. [Upstream UniverSeg GitHub release](https://github.com/JJGO/UniverSeg/releases/tag/weights)
2. Project shared storage / supervisor

## Note on git

`*.pt` files are gitignored for new commits. The checkpoint may still be tracked in git history from the PFE period.

## Usage

Referenced in `configs/config-brats-submission.yaml` and `webapp/config.yaml`:

```yaml
checkpoint: "checkpoints/universeg_v1_nf64_ss64_STA.pt"
```

Paths are resolved relative to the repository root.
