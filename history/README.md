# TabArena historical Average Rank audit

TabArena added EXAONE-Tabular-1.5 and three Hyperbox presets in consecutive public updates. I compared the IID board in both releases around each addition. The EXAONE comparison uses models only. The Hyperbox comparison includes open systems. Both use all datasets, tasks, and splits and exclude imputation. Average Rank is a published sortable column. The site's default order uses Elo. [Official release history](https://huggingface.co/spaces/TabArena/leaderboard/commits/main) · [EXAONE integration](https://github.com/autogluon/tabarena/pull/798) · [Hyperbox integration](https://github.com/autogluon/tabarena/pull/795)

| Release | UTC commit time | Published page archive | SHA-256 |
| --- | --- | --- | --- |
| v0.1.9.33 | 2026-12-17 22:40:11 | [pages.sqlite](https://huggingface.co/spaces/TabArena/leaderboard/resolve/bafe50c95afbd3f260cb4f81cca01470cdd6c10b/data/pages.sqlite) | fa1fa64835da87c45e0c2fed292590f13de13adb3180e2734aa26b0b41809e8d |
| v0.1.9.34 | 2026-12-18 03:12:46 | [pages.sqlite](https://huggingface.co/spaces/TabArena/leaderboard/resolve/76f6d82621dffc714630345ab160e078d917d7ad/data/pages.sqlite) | f43c3c3614395b5fb1e7e5219d0cce665dac21b3bd08f40f36689011ade68ffc |
| v0.1.9.35 | 2026-12-18 06:39:11 | [pages.sqlite](https://huggingface.co/spaces/TabArena/leaderboard/resolve/4a2be1c43c316f8d5ea87bb3fb8a983abad0adbf/data/pages.sqlite) | 83b1f57417ff71c78fee386bf2e05a4652f3fb8697393cb59632d48cb471cafd |

## Verification

The scoring code assigns lower ranks to smaller test errors within each split, averages occupied positions for tied errors, averages split ranks within a dataset, then weights each of the 51 datasets equally. Each dataset had 9 or 30 splits, 816 total, and the archived dataset metadata and split counts agreed across revisions. [Tie rule](https://github.com/autogluon/tabarena/blob/ec45fbc38bd3a6a895ace3e70f7e344bd2e4ead2/packages/bencheval/src/bencheval/metrics.py#L27-L38) · [Dataset explorer aggregation](https://github.com/autogluon/tabarena/blob/ec45fbc38bd3a6a895ace3e70f7e344bd2e4ead2/packages/tabarena/src/tabarena/plot/interactive/per_dataset_explorer.py#L227-L249) · [Overall aggregation](https://github.com/autogluon/tabarena/blob/ec45fbc38bd3a6a895ace3e70f7e344bd2e4ead2/packages/bencheval/src/bencheval/evaluator.py#L1223-L1241)

The archive rounds split-averaged ranks to two decimals. With s splits and possible ties a dataset rank is a multiple of 1/(2s). The lattice spacing is at least 1/60, which uniquely identifies the exact value from its printed rank. Every reconstructed rank agreed within 0.004445 with the dataset archive. Each dataset’s rank sum was N(N+1)/2, and every reconstructed mean agreed within 0.005 with the archived leaderboard table. At the table’s two-decimal precision alone, a difference must clear a 0.01 guard to certify its sign under rounding.

All 440 published Average Rank values in the four packed leaderboard tables also agree exactly with the separately published CSV values. [EXAONE before](https://huggingface.co/spaces/TabArena/leaderboard/resolve/bafe50c95afbd3f260cb4f81cca01470cdd6c10b/data/entrants_models/imputation_no/splits_all/tasks_all/datasets_all/website_leaderboard.csv) · [EXAONE after](https://huggingface.co/spaces/TabArena/leaderboard/resolve/76f6d82621dffc714630345ab160e078d917d7ad/data/entrants_models/imputation_no/splits_all/tasks_all/datasets_all/website_leaderboard.csv) · [Hyperbox before](https://huggingface.co/spaces/TabArena/leaderboard/resolve/76f6d82621dffc714630345ab160e078d917d7ad/data/entrants_open/imputation_no/splits_all/tasks_all/datasets_all/website_leaderboard.csv) · [Hyperbox after](https://huggingface.co/spaces/TabArena/leaderboard/resolve/4a2be1c43c316f8d5ea87bb3fb8a983abad0adbf/data/entrants_open/imputation_no/splits_all/tasks_all/datasets_all/website_leaderboard.csv)

The archival comparison matched mean test error and its split standard deviation at the published precision for every shared entrant–dataset cell, 5,355 for EXAONE and 5,763 for Hyperbox. Individual split errors are absent from the two archived leaderboard views. TabArena generates a local per-split results CSV from hosted results artifacts. Its exporter describes the CSV as unhosted. The archive audit identifies exact aggregate signs and public score equality but leaves exact split-error equality unverified. [Per-split export](https://github.com/autogluon/tabarena/blob/ec45fbc38bd3a6a895ace3e70f7e344bd2e4ead2/examples/plots/run_export_results_per_split.py)

## Observed additions

| Entrant addition | Roster size | Qualifying at τ = 0.25 | Strict reversals at τ = 0.25 | Qualifying at τ = 0.10 | Strict reversals at τ = 0.10 | Strict reversals among all prior leads | Largest initial lead reversed |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| EXAONE-Tabular-1.5 | 105 → 106 | 5,433 | 0 | 5,446 | 0 | 4 of 5,460 | 0.053704 |
| Hyperbox best, standard, fast | 113 → 116 | 6,288 | 0 | 6,306 | 1 | 4 of 6,328 | 0.108279 |

No initial leader became exactly tied. EXAONE’s strongest affected pair changed from a 0.053704 lead for Kumo-Tabular-Small (default) over TabFM (default) to a 0.137037 lead for TabFM. Hyperbox’s largest reversed initial lead was 0.108279 for XGBoost (default) over FastaiMLP (tuned + ensembled). The largest erosion of a lead qualifying at τ = 0.25 was 0.139216 for EXAONE and 0.258061 for Hyperbox, and both eroded leads stayed positive. The JSON reports also give reciprocal readouts that use the larger table as the initial roster, corresponding to a retrospective withdrawal contrast.

## Reproduce

Download the three linked SQLite files and name them before.sqlite, after-exaone.sqlite, and after-hyperbox.sqlite respectively. Python 3.9+ and its standard library suffice.

~~~sh
python3 audit_historical.py before.sqlite after-exaone.sqlite > historical_exaone.json
python3 audit_historical.py after-exaone.sqlite after-hyperbox.sqlite --scope open > historical_hyperbox.json
~~~

## scFoundry revision screening

The Jan 7 preprint reported SCimilarity first and PCA second in its aggregate across metrics, while the Sep 2 revision reported a 20-representation biologically focused aggregate with SCimilarity, scFoundation, and PCA first through third. The revised headline uses three renormalized families with original weights 0.325, 0.10, 0.325 and summarizes batch mixing separately. The two preprints therefore compare different aggregation targets. The scFoundry website uses a separate four-family score with weights 0.325, 0.10, 0.325, 0.25. Its two score CSVs have no roster change in the public history from first results publication in Aug 2026 through the Sept 8 documentation commit. [January version](https://pmc.ncbi.nlm.nih.gov/articles/PMC12803055/pdf/#page=6) · [September version](https://www.biorxiv.org/content/10.64898/2026.01.06.698060v2.full) · [scFoundry website rule](https://svvord.github.io/scFoundry-docs/reproducing/metrics.html) · [Score-file history](https://github.com/Svvord/scFoundry-docs/commits/main/benchmarks/tabula_sapiens_v2/)
