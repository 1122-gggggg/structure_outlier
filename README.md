# structure_outlier

Training-free, multi-hypothesis 3D point-cloud registration experiments for repetitive structures and coherent outliers.

## Research status

`results/DAY1_MVP_REPORT.md` is a historical development report, not a submission-ready result. Later audits do not support its strongest GP, Condorcet, Origin-Free, and identifiability-certificate claims.

The current research plan and claim-by-claim status are in [`TOP_CONF_RESEARCH_PLAN.md`](TOP_CONF_RESEARCH_PLAN.md). The first new shortlist go/no-go analysis is in [`results/SHORTLIST_SCREEN_REPORT.md`](results/SHORTLIST_SCREEN_REPORT.md).

The strongest current evidence supports diverse candidate generation and Static rarity plus contradiction scoring. It does not yet establish a general advantage for the full pairwise Stage 2.

## Development checks

Use Python 3.11 or newer and install a PyTorch build suitable for the machine. Then run:

```bash
python3 -m pip install -r requirements-dev.txt
python3 -m pytest -q audit/test_research.py audit/test_revised.py audit/test_audit.py
```

Screen the archived raw-pose shortlist rules with:

```bash
python3 audit/shortlist_screen.py eth
python3 audit/shortlist_screen.py projective
python3 audit/shortlist_screen.py signed
```

After the raw-pose screen, run the remaining balanced-seeding candidate on a CUDA machine with the original ETH scans:

```bash
python3 audit/refine_shortlist.py --device cuda
```

Use `--scenes gazebo_summer --limit 4 --output /tmp/refine_smoke` for a small resumable smoke run.

ETH screening uses the archived banks and does not need the original scans. Indoor screening additionally needs the public evaluation metadata under `data/3DMatch`; full generation and refinement experiments require CUDA and the complete public datasets.

## Repository layout

- `src/`: features, correspondence construction, proposal generation, refinement, and scoring.
- `scripts/`: original synthetic and ETH development benchmarks.
- `audit/`: frozen-pool controls, independent replay, reference-method controls, and tests.
- `results/`: historical reports and new screening reports.
- `audit/out/`: archived per-pair outputs and generated summaries.

The public datasets are not tracked. Download scripts are `scripts/download_eth.py`, `audit/get_3dmatch.py`, and `audit/get_lomatch.py`.
