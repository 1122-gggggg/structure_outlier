# Frozen-bank shortlist screening

## Scope

Post-hoc, exploratory screening on the existing development data. Every rule receives the same 400 raw poses and a 20-pose budget. No new fitting, snapping, or refinement is performed. Ground truth is read only after ranking and pose selection.

- `coverage`: at least one acceptable pose exists in the shortlisted bank.
- `soft_pose`: select the shortlisted raw pose with the largest correspondence score.
- `logdet_pose`: select the shortlisted raw pose with the largest LogDet score.
- Values below are unweighted scene-macro percentages. They are not final registration recall after refinement.

Reproduce with:

```bash
python3 audit/shortlist_screen.py eth
python3 audit/shortlist_screen.py projective
python3 audit/shortlist_screen.py signed
```

The indoor runs require the public 3DMatch/3DLoMatch evaluation metadata. Full per-pair comparisons and paired statistics are in `audit/out/shortlist_screen_*.json`.

## Results

| Data | Coverage, LogDet → discounted | Soft pose, LogDet → discounted | Coverage, LogDet → balance_seed | Soft pose, LogDet → balance_seed |
|---|---:|---:|---:|---:|
| ETH Top-1 | 91.34 → **93.56** | 63.62 → 63.15 | 91.34 → **93.16** | 63.62 → **65.03** |
| ETH Top-k | 92.63 → **95.48** | 62.68 → **64.31** | 92.63 → **94.41** | 62.68 → **64.05** |
| Signed 3DMatch | 90.80 → 89.66 | 84.61 → 84.04 | 90.80 → 90.60 | 84.61 → **84.98** |
| Signed 3DLoMatch | 61.48 → 58.79 | 52.99 → 51.31 | 61.48 → **62.11** | 52.99 → 52.89 |
| Projective 3DMatch | 86.99 → 86.92 | 80.77 → 80.76 | 86.99 → **87.65** | 80.77 → 80.70 |
| Projective 3DLoMatch | 52.24 → 50.00 | 41.18 → 40.87 | 52.24 → **52.83** | 41.18 → **41.43** |

The printed macro values hide some paired micro differences. The JSON therefore retains all wins, losses, and paired deltas. Pair-iid p-values are exploratory only because pairs share scans and scenes.

## Decisions

### Discounted shortlist: stop as a general mainline

Its ETH coverage improvement does not transfer to the indoor low-overlap sets. Relative to LogDet, discounted has:

- Signed 3DLoMatch coverage: 6 wins, 61 losses, **-3.19 pp** micro.
- Projective 3DLoMatch coverage: 6 wins, 60 losses, **-3.13 pp** micro.
- Signed 3DLoMatch soft-pose selection: 22 wins, 57 losses, **-2.03 pp** micro.
- Projective 3DLoMatch soft-pose selection: 29 wins, 48 losses, **-1.10 pp** micro.

It remains an ETH-specific exploratory observation, not a proposed general method.

### Soft shortlist: stop as a general mainline

The existing refined ETH control already rejects it: `soft_tcd` succeeds on 595/713 Top-1 and 591/713 Top-k pairs, versus 641/713 and 648/713 for the LogDet pipeline with Static rarity. The small signed-3DMatch raw-pose gains do not justify making it the mainline.

### Balanced degree/rarity seeding: one final GPU screening candidate

`balance_seed` improves ETH raw-pose selection and gives smaller, less consistent indoor changes. It is the only shortlist currently worth comparing against LogDet in a final refinement run. This is a go/no-go candidate, not a claimed improvement.

The next run must use the same raw bank, final-20 budget, snapping, NMS, and Static rarity-plus-contradiction scorer for both methods. Report raw/pre/post-snap/post-NMS coverage, final recall, paired deltas, runtime, and memory.

## Scorer implication

No result in this screening changes the earlier scorer decision: retain Static rarity plus contradiction penalty as the main scorer. Do not reintroduce the full pairwise GP/Condorcet narrative unless it beats that simpler scorer on frozen final pools in untouched scenes.
