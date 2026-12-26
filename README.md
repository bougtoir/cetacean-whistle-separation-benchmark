# Conditions and Limits of Acoustic Source Separation for Overlapping Cetacean Whistles

CPU-only, fail-closed reproduction package for the manuscript:

> **Conditions and limits of acoustic source separation for overlapping cetacean whistles: A comparative benchmark across synthetic and field recordings**  
> Onishi Tatsuki (ORCID: `0000-0001-7261-9062`)

---

## Scope & Frozen Protocol

This repository reproduces the frozen **Gate 2E** and **Gate 2E.1** engineering benchmarks across three evaluation tiers (0 GPU, CPU-only):

1. **Experiment A (Synthetic 96 kHz FM mixtures):** 54-cell factorial grid (1,620 trials; primary contrasts `n = 360`), native 96 kHz + zero-phase 4th-order Butterworth `0.5–7.5 kHz` band-limitation ablation (`n = 30`), exact WDO vs. PSD overlap decomposition, calibrated `5.000 dB` noise stress, and paired 2×2 phase-randomized surrogates.
2. **Experiment B (Azores single-day near-field archive):** 5-fold parent-recording-disjoint CV (`K = 10` target parents, `56` directed mixtures), budget-matched low-energy 80 ms background controls (with `160/207` residual-whistle QC audit), and clean-FM counterfactual stress.
3. **Experiment C1 & C2 (DCLDE 2011 open-ocean PAM):**
   - **C1 (Task T2 waveform stress):** 100% candidate observation-group coverage (`SoCal` `n = 25` cross-group pairs; `Palmyra` `n = 14` cross-group pairs).
   - **C2 (Task T4 natural contour tracking):** All `246 × 10 s` official evaluation windows (`229` active, `17` no-eligible-annotation = `170 s`; `K = 17` disjoint observation groups; 3 shared official Palmyra groups excluded from training; strict matching `≥0.15 s`, `≥30%` relative overlap, `≤1500 Hz`).

---

## Public Data Acquisition (Not Redistributed Here)

Third-party audio (`.wav`) and annotation (`.ann`) files are **not** included in this repository. Acquire them directly from the official public archives and verify SHA-256 checksums:

| Dataset | Official DOI / Source | License | Acquisition Date (UTC) | Verification |
|---|---|---|---|---|
| **Azores Dolphin Whistle Clips** | `10.5281/zenodo.23927414` (`bottlenose_dolphin_Azores.zip`: `33,645,096 B`, SHA-256 `e3e8bd975cab713a77949b9372adfed5fd457737037a6b554e607ee040575eeb`; `rissos_dolphin_Azores.zip`: `11,310,486 B`, SHA-256 `4e29f2fa83b0aff09c15b9ea84d94ac71410f7622823fdc74c73294a1a8e2bf2`) | CC-BY-4.0 | `2026-12-22T15:16Z` | Verified by `scripts/acquire_public_data.py` |
| **DCLDE 2011 Annotated Odontocete Whistles** | `10.25921/wsnc-js16` (NOAA NCEI / GCS: 61 WAVs `6,073,607,504 B` + 61 Silbido `.ann` files) | Public Domain / US Govt | `2026-12-24` | All 122 file URLs & SHA-256 checksums logged in `docs/GATE2E_DCLDE2011_ACQUISITION_LOG.csv` |

---

## End-to-End Reproduction (CPU-Only)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Acquire & SHA-256-verify public datasets
PYTHONPATH=. python3 scripts/acquire_public_data.py --download

# 2. Build local DCLDE 2011 contour index from acquired .ann files (not redistributed in repo)
PYTHONPATH=. python3 scripts/curate_gate2e_dclde2011.py
#    (Optional) Regenerate Gate 2E.1 manifests if auditing manifest construction:
#    PYTHONPATH=. python3 scripts/build_gate2e_1_manifests.py

# 3. Re-run frozen Gate 2E (~9 min CPU) and Gate 2E.1 (~41 min CPU) benchmarks
#    Both enforce fail-closed freeze receipt, config/manifest SHA-256, and provenance code hash checks.
PYTHONPATH=. python3 scripts/run_gate2e_benchmark.py
PYTHONPATH=. python3 scripts/run_gate2e_1_benchmark.py

# 4. Rebuild canonical numbers, 300 DPI figures, and manuscript DOCX package
PYTHONPATH=. python3 scripts/build_manuscript_canonical_numbers.py
PYTHONPATH=. python3 scripts/generate_manuscript_figures.py
PYTHONPATH=. python3 scripts/build_manuscript_docx.py

# 5. Verify exact numerical invariance against frozen reference_results/ (1,321 scientific fields)
PYTHONPATH=. python3 scripts/verify_reproduction.py

# 6. Run automated unit & manuscript QC tests
PYTHONPATH=. pytest -v tests/
```

---

## Frozen Reference vs. Regenerated Output Separation

Read-only frozen aggregate reference JSONs are tracked under `reference_results/`. All locally regenerated outputs (`results/*.json`, `figures/`, `manuscript/`, `.venv/`) are gitignored so consecutive runs of `run_gate2e_benchmark.py` and `run_gate2e_1_benchmark.py` keep the git working tree strictly clean without disabling any fail-closed guard.

## Freeze Provenance & Fail-Closed Guard

Original development freeze receipts (`docs/GATE2E_FREEZE_RECEIPT.json` at `2419c3bfe877b9907ec67d743a4efede99096c31` and `docs/GATE2E_1_FREEZE_RECEIPT.json` at `6c20370a467311f3bbe1c58801507d0a9aa87609`) are preserved verbatim alongside `docs/PUBLIC_RELEASE_PROVENANCE.json`, which binds each frozen core computation file to its exact SHA-256 digest. Preflight guards (`src/gate2e_guard.py`, `src/gate2e_1_guard.py`) remain enabled and fail-closed on any config, manifest, dirty-tree, or core-code hash mismatch.

## Code License

Third-party public dataset licenses are listed in the table above (Azores: CC-BY-4.0; DCLDE 2011: Public Domain / US Govt). The open-source license file for the original benchmark code in this repository is pending final author confirmation.
