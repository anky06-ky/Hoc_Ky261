# Experiment and verification log

## 2026-11-10 - TH08 implementation and initial smoke checks

- Objective: implement all 12 Anime, 14 Netflix and 14 Myntra exercises using the supplied CSVs, without full dense pairwise matrices.
- Code version: working files in this directory; no Git repository exists in the workspace. File hashes are recorded in `results/manifest.json` by the notebook build.
- Data: the four supplied files under `Data/`; upstream versions and licenses were not included. No extra datasets downloaded.
- Split: complete catalogs for descriptive analysis and retrieval; all supplied Anime interactions for profiles. No held-out accuracy claim. Seed 42.
- Baselines: CountVectorizer and TF-IDF on the same fields; mean versus weighted profiles; single versus multiple interest profiles.
- Metrics: measured fit/query time, sparse memory, overlap/Jaccard@10, mean pairwise genre Jaccard distance. Timing is local wall time, not a portable benchmark.
- Environment: Windows, Python 3.14.8, CPU; 16 GB total RAM, approximately 3 GB initially available. Project `.venv` uses existing scientific packages plus WordCloud 1.9.6.
- Commands planned: `.venv/Scripts/python.exe run_checks.py`; `.venv/Scripts/python.exe build_notebook.py`.
- Status: implementation in progress; metrics and outcome not yet recorded.

## 2026-11-10 - Catalog behavior and Streamlit branch checks

- Command: `.venv/Scripts/python.exe -u run_checks.py`.
- Initial run stopped when Windows stdout could not encode a Vietnamese check label; changed the checker output to UTF-8 and reran.
- Final status: success, all 39 checks passed. Report: `results/checks.json`.
- Coverage: real catalogs, source/favorite exclusion, zero-vocabulary queries, ambiguous Netflix titles, episode/type and season/minute filters, hard/soft constraints and explanations, price tolerance, at least 10% cheaper replacements, adult/children audience compatibility, favorite-weight validation, and all 11 Streamlit modes.
- No recommendation accuracy or superiority claim is made from these behavior checks.
- Next: execute every cell of the single self-contained notebook and inspect saved figures and outputs.

## 2026-11-10T16:24:29.336820+07:00 - Notebook execution

- Command: `D:\Nam3_ki1\AI (TH)\TH_Buoi08_TranAnKy_2474802010460\.venv\Scripts\python.exe build_notebook.py`
- Status: success; wall time: 44.30 seconds.
- Output: `TH08_TranAnKy_2474802010460.ipynb`; exact metrics and hashes: `results/metrics.json`, `results/manifest.json`.
- Any error is retained in the notebook/build log; a failed run is not a completed submission.

## 2026-11-10T16:27:36.127390+07:00 - Notebook execution

- Command: `D:\Nam3_ki1\AI (TH)\TH_Buoi08_TranAnKy_2474802010460\.venv\Scripts\python.exe build_notebook.py`
- Status: success; wall time: 41.16 seconds.
- Output: `TH08_TranAnKy_2474802010460.ipynb`; exact metrics and hashes: `results/metrics.json`, `results/manifest.json`.
- Any error is retained in the notebook/build log; a failed run is not a completed submission.

## 2026-11-10 - Final delivery verification

- Final build ran successfully after maintenance scripts were moved into `_support/`; notebook kernel executed without root helper Python files. The notebook itself embeds all implementations and both apps.
- All 48 code cells executed consecutively; all 40 exercise headings present (12 Anime, 14 Netflix, 14 Myntra); no error outputs. Only two expected Streamlit AppTest bare-mode context warnings remain; they explicitly say they can be ignored in bare mode.
- Reviewed all 8 saved figures visually. Fixed a deprecated boxplot argument, regex warning, and shared histogram bins before the final run.
- 39 behavior checks passed; exported app content hashes (UTF-8, normalized newlines) match the sources embedded by the final notebook.
- Final artifacts: main `.ipynb`, HTML/CSV/PNG/metrics/manifest in `results/`, and exported scripts in `streamlit_apps/`. Original Data CSVs and PDF were not edited.
- Conclusion: deliverable complete. Descriptive comparison only; no claim of held-out recommendation accuracy.

## 2026-11-10T17:14:04.103148+07:00 - Simplified notebook

- Request: simplify code and use Vietnamese comments; retain one notebook and all 40 exercises.
- Command: `.venv/Scripts/python.exe _support/build_simple_notebook.py`.
- Status: success; execution wall time: 109.23 seconds.
- Full supplied catalogs/interactions, seed 42, same descriptive evaluation scope; no held-out accuracy claim.
- Previous notebook and maintenance scripts backed up in `notes/backup_truoc_khi_don_gian.zip`.
