# Top-conference research plan and claims ledger

## Research boundary

The original Day-1 report is a historical development result, not a submission-ready claim. ETH, 3DMatch, 3DLoMatch, and the existing synthetic suites have all participated in development and are treated as development data. A final method requires untouched scenes before evaluation.

The working research question is:

> Can diverse SE(3) proposals and simple uniqueness/contradiction evidence distinguish identifiable registrations from structural aliases, returning multiple poses or abstaining when the observations do not support a unique pose?

## Claims ledger

| Item | Status | Required treatment |
|---|---|---|
| Diverse multi-mode proposal generation | Keep as a candidate contribution | Report raw/pre/snap/NMS/final coverage at a fixed budget |
| Static rarity plus contradiction penalty | Strongest current scorer evidence | Make it the main scorer; compare against RegScorer and official end-to-end methods |
| Discounted shortlist | Rejected as a general mainline | ETH-only observation; see `results/SHORTLIST_SCREEN_REPORT.md` |
| Soft shortlist | Rejected as a general mainline | Existing refined ETH results are substantially worse |
| Balanced degree/rarity seeding | Pending final GPU screening | No improvement claim until final-20 refined evaluation passes |
| Full pairwise Condorcet-GP | Not supported for removal from the mainline | Reintroduce only if it beats the simpler scorer on frozen pools in untouched scenes |
| GP conditional variance | Rename | Use inverse kernel-density weighting unless a real posterior is derived |
| Identifiability certificate | Retract | Use pool-relative separation score; no uniqueness or safety guarantee |
| HodgeRank | Remove from the method name | Row-mean is only a curl diagnostic, not the selector |
| Entropy-Gated Top-k | Rename | Ratio-Gated Top-k; the legacy Python function name is retained for compatibility |
| End-to-end Origin-Free | Retract for current ETH/synthetic pipeline | Initial FPFH still uses sensor-origin normal orientation |
| Oracle@20 | Correct the label | Original implementation is post-refinement, post-NMS Oracle at no more than 16 poses |
| HighAlias_Top25 | Exploratory subset only | It is not independent structural-alias ground truth |
| End-to-end runtime | Recompute | Include all candidate generation and refinement costs; report cached and uncached variants |

## Completed in this branch

1. Added `audit/shortlist_screen.py` for matched-budget raw-pose screening on ETH and both indoor frontends.
2. Added `audit/out/shortlist_screen_*.json` and `results/SHORTLIST_SCREEN_REPORT.md`.
3. Rejected discounted and soft shortlists as general mainlines; retained only balanced seeding for final GPU screening.
4. Fixed Ratio-Gated Top-k so exact descriptor ties are retained. The legacy function name remains unchanged to avoid breaking archived experiments.
5. Added regression tests in `audit/test_research.py`.
6. Added `audit/refine_shortlist.py` for the final matched LogDet-versus-balanced-seeding run. It reuses frozen banks, fixes the final-20 budget and scorer, supports resumable per-scene outputs, and evaluates GT only after inference.

## Next experiments in order

### A. Final balanced-seeding screen

Compare LogDet and `balance_seed` only. Freeze all other choices: same 400 raw poses, 20-pose budget, snapping, NMS, Static rarity plus contradiction, and random seed.

Pass criterion: balanced seeding improves final scene-macro recall and does not merely increase raw or 400-pose Oracle coverage. Report paired per-scene deltas and complete runtime. Otherwise remove it.

### B. Frozen-pool scorer screen

Compare Static rarity, rarity plus penalty, pairwise mean, no attenuation, Full maximin, and RegScorer on identical final pools.

Pass criterion for Full: a consistent positive effect over Static rarity plus penalty across development scene splits. Otherwise delete Full from the proposed method.

### C. Counterfactual ambiguity screen

Evaluate winner stability under region removal, density perturbation, and scale perturbation. Include identifiable cases, self-consistent wrong aliases, pools without a correct pose, non-overlap pairs, singleton pools, and empty pools.

Pass criterion: better risk-coverage and false-accept behavior than support, TCD, and agreement. Otherwise do not claim calibrated confidence; return multiple modes without a uniqueness claim.

### D. External confirmation only after A–C

Freeze code and parameters before evaluating untouched scenes. Add official SC2-PCR++, MAC, MHopReg, Hunter, KISS-Matcher, and RegScorer as appropriate. Separate official end-to-end comparisons from shared-pool controls.

## Reproduction checks

```bash
python3 -m pip install -r requirements-dev.txt
python3 -m pytest -q audit/test_research.py audit/test_revised.py audit/test_audit.py
python3 audit/shortlist_screen.py eth
python3 audit/shortlist_screen.py projective
python3 audit/shortlist_screen.py signed
```

Install a PyTorch build appropriate for the machine first. Original generation/refinement experiments require CUDA and the public datasets. The raw-pose screening uses the archived candidate banks; indoor evaluation additionally requires the public evaluation metadata.
