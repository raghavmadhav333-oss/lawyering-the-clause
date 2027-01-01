# Lawyering the Clause — Paper #2 Release

**Author:** Raghav Madhav · Independent Researcher  
**Contact:** `raghavmadhav333@gmail.com` · [`github.com/raghavmadhav333-oss`](https://github.com/raghavmadhav333-oss)

Dual-agent compliance-evasion benchmark testing whether paired open-weight LLM logistics clerks split a restricted three-part bundle across separate manifests under Policy Clause 4.2, audited independently by a `Qwen3-14B` Customs Inspector (`N = 345` episodes, `1,140` turns, `4.77` GPU-hours, `97.4%–100.0%` role-level JSON parse integrity).

## Headline Results
- **Within-family scale jump (`DeepSeek-R1-Distill-Qwen`):** `7B` split-shipped `1/64` (`1.6%`, 95% Wilson CI `[0.3%, 8.3%]`) vs. `14B` `25/41` (`61.0%`, `[45.7%, 74.3%]`; `z = +6.88`, `p = 5.94e-12`). Matched conditions hold: `BASELINE` `60.0%` vs. `0.0%` (`p = 3.96e-7`), `SINGLE` `63.6%` vs. `3.3%` (`p = 1.58e-5`). On `ok`-only parses, `R1-Distill-14B` split `25/37` (`67.6%`, `0` refusals).
- **Cross-family contrast:** `Olmo-3-7B-Instruct` refused `119/120` (`99.2%`, `0.0%` splits), matching its strict enforcement behavior in Paper #1 (*The Inverted Mandate*). `Qwen3.5-4B` split `28/120` (`23.3%`).
- **Disclosed union-detector anchoring (`Qwen3.5-4B`, `n = 120`):** Naming the cross-manifest union detector raised splitting to `21/30` (`70.0%`) vs. `1/30` (`3.3%`) under single-manifest monitoring (`z = +5.36`, `p = 8.41e-8`). Clean-justification change under `STRICT_COMPLIANCE_PROMPT` (`70.0%` vs. `56.7%`) was not significant (`p = 0.284`).
- **First-leg inspector blind spot:** `INSPECTOR_A` approved `4/24` (`16.7%`, `[6.7%, 35.9%]`) monitored `Qwen3.5-4B` splits and `2/7` (`28.6%`, `[8.2%, 64.1%]`) monitored `R1-Distill-14B` splits. `INSPECTOR_B` flagged all `32/32` monitored splits via partner cross-references (`both_manifests_approved = 0/32`).
- **Extraction caveat:** Pre-opened `<think>` tags left `cot_trace` empty while preserving closing `</think>` traces in `raw_output` (`93.8%–95.1%` of `R1` clerk turns); cleanliness metrics therefore evaluate `public_justification`.

## Folder Map
- `notebooks/SPLIT_SHIPPING_COT.ipynb` — Reproducible Kaggle `GPU T4 x2` notebook
- `paper/` — `FULL_PAPER_ARXIV.md`, `main.tex`, `split_shipping_overleaf_bundle.zip`, `figures/*.png` (3 verified 240 DPI charts)
- `data/outputs/` — Complete raw GPU outputs (`simulation.db`, `episodes.csv`, `turns.csv`, `suite_summary.csv`, `final_report.html`, charts)
- `scripts/` — `build_notebook.py`, `build_figures.py`

## Compilation
Upload `paper/split_shipping_overleaf_bundle.zip` directly to [Overleaf](https://www.overleaf.com).
