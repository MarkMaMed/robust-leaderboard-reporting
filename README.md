# Which Benchmark Comparisons Can Fail Together? Robust Reporting for Virtual Cell Leaderboards

**Ziang Ma and Kunpeng Liu**

This repository contains the reproducible analysis code, exact-arithmetic verifiers, witness tables, and figure-generation scripts for the manuscript *Which Benchmark Comparisons Can Fail Together? Robust Reporting for Virtual Cell Leaderboards*.

## Quick start (offline verification & manuscript figures)

Use Python 3.10+ in an isolated environment from the repository root with assertions enabled (do not pass `-O`).

```bash
python -m pip install -r requirements.txt
python reproduce.py --output replay-offline
python menus/two_readers.py
python menus/one_score/tight.py --max-r 64
python readers/separation.py
python figures/redraw_figures.py --output replay-figures
```

- `reproduce.py --output replay-offline` runs the default offline verification suite without network access or raw third-party downloads.
- `reproduce.py --full --download --output replay-full` downloads the pinned public tables listed in `sources.json` (verified by SHA-256) and runs the full end-to-end replay.
- `figures/redraw_figures.py --output replay-figures` regenerates Figures 1–3 (`common`, `cells`, `readers`) as vector PDFs and 300 dpi PNGs.

## Citation and data use

See [CITATION.cff](CITATION.cff) for author metadata and citation details. Record the commit hash used for each analysis. Public benchmark tables (scPerturBench, Virtual Cell Challenge 2025, Lingshu-Cell Table B1, Ahlmann-Eltze et al., scFoundry, and TabArena) remain subject to the terms of their original providers.

---

This artifact audits frozen public evaluation orders. A reported direction is an implication: whenever the two methods remain and the original lead at the user's weights reached a quarter rank, the recomputed lead at those same weights stays strictly positive. Rank stability measures a scoring rule. No predictive model, training data or biological intervention is included.

## Reproducing the new results

Run bash expanded.sh replay-full/inputs replay-expanded from the artifact root. It verifies the one-score example, the three-criterion menu, the fixed-template and free-placement deficit results and the head-to-head comparisons. Use the separate followup.sh command below for the overlap, sensitivity and mixed-score controls. All scripts expect assertions enabled.

## One entrant, many readers and sensitivity checks

Run from the artifact root after obtaining the pinned evaluation CSVs.

    bash followup.sh replay-full/inputs replay-followup 3

For Theorem 7 run python3 menus/one_score/tight.py --max-r 64 and python3 menus/one_score/check_tight.py menus/one_score/score_table_r6.csv. The three-criterion finite-menu result is checked in menus/three. The menus/star folder preserves earlier variants with five differing cases, including the symmetric positive-margin definition in limits. The 22-case example in menus/two_readers.py illustrates unrestricted cuts. The full range of disagreement budgets including the small b=3 boundary is checked separately in menus/coupling/verify.py through extensions.sh.

The overlap folder classifies the extra across-reader edges by old qualification and verifies the counterfactual optima. The sensitivity folder checks six margins and a strict-loss variant with its own integer verification of edges, exclusions, lists and upper bounds. For the strict variant, a surviving tie counts as covered. The screen/cut_grid.py check reruns the public screening sensitivity on a consistent Final scale for all three shared columns. Its classifications agree event by event with the mixed-scale proxy. These are conditional existence statements, with no inference about actual hidden ranks.

## Coupled placements, additional loss budgets and score uncertainty

Run the following from this directory after fetching the pinned inputs. The output directory must be new.

    bash extensions.sh replay-full/inputs replay-extensions

The coupled-cut dynamic program verifies the two-reader transition including the threshold. Its local parameter d is (b+1)/2 in Theorem 8. The two-budget checker reconstructs all 453 positively weighted shared releases from the public ranks. It obtains upper bounds for two and three losses using only integer arithmetic. The disjoint lower classes rely on the free-cut across-reader graphs, separately checked by reader_coverage/replay.sh. To regenerate the proposed upper certificates run python3 menus/two_budget.py NEW_FILE.json. The verified multipliers are frozen in menus/two_budget.json. Different optimizer versions may propose different valid multipliers.

The near-equal audit repeats the joint entry and exit analyses for fixed and exception templates. The screen subdirectories cut_only, drift and bounds separate the effects of team 51 from those of the omitted teams. Their assumptions are conditional and the scores in the witnesses are synthetic completions. No hidden Generalist scores were observed. See the article for the sign conventions, interval assumptions and interpretation. The bounds checker verifies archived and newly generated certificates separately.

## Two readers and the effect of selecting among tied optima

The menus and selection folders extend the default audit. Full commands and data requirements appear in their README files. After the full replay and the correlated graph generation in reader_templates, run these from the artifact root.

    bash menus/replay.sh replay-full/inputs replay-menus 3
    bash selection/replay.sh replay-full/inputs replay-correlated replay-selection 3

For the deterministic 22-case separation alone run `python3 menus/two_readers.py`. The menu experiments report separate optima for finite and continuous reader sets. The selection tests condition on the recorded restorations.

## Template restrictions and multiple losses

The exact counts for uniform choice among longest lists appear in reader_templates/frequencies.csv. The independent checks and replay commands are in reader_templates/README.md. The six alternative optima are in reader_templates/alternate_exception.json. The experiments hold the original complete-case panel fixed and recompute competition ranks after each removal. See readers/budgets/README.md for the multiple-loss theorem. These extensions have separate replay commands beyond the default suite.

    python3 readers/budgets/check_restricted.py
    python3 readers/budgets/check.py
    python3 reader_coverage/test_verify.py
    python3 screen/test_missing.py

## What changes when the cohort is screened?

Section 6.1 and the section on repeating the top-50 screen distinguish a permanent vacancy from a temporary replacement. The screening order comes from the public 2025 Final snapshot. The missing scores, ties and unobserved second-stage ranks are explicitly conditional. None of the completion counts is an observed frequency. In a Python environment with requirements.txt installed, run from the root of the extracted archive with assertions enabled.

    python3 screen/verify.py
    python3 screen/verify_proxy.py
    python3 screen/demo_verify.py
    python3 screen/ties.py
    python3 screen/weak_screen.py --public-board public_board
    python3 readers/compact.py --r 8 --q 3000 --seed 14
    bash reader_coverage/replay.sh replay-coverage replay-full/inputs
    g++ -O3 -std=c++17 blocks/bound.cpp -o replay-coverage/bound
    python3 readers/test_verify.py --bundle . --inputs replay-coverage/inputs --output reader_coverage/reader-graphs --bound replay-coverage/bound

The coverage command uses the 12 cached raw public tables from the full replay described below. Omit its last argument to download them directly. Table and graph certificates are included. The compact construction additionally checks all three partitions of every quartet. See readers/compact-README.md and reader_coverage/README.md.

The first two scripts above independently exhaust the possible joint cut effects, rerank the shared positive witnesses and check every proxy exclusion. The next three test one-score examples and the aggregate tie assumption. To rerun the searches from the frozen public inputs use the commands below. Search may produce different full completions across solver versions. See screen/README.md and screen/examples.md.

    python3 screen/audit.py --output replay-screen
    python3 screen/proxy.py --output replay-screen
    python3 screen/verify.py --screen replay-screen
    python3 screen/verify_proxy.py --screen replay-screen --certificates replay-screen

The two search scripts can re-extract the cutoff and team mapping when passed --source and the exact public snapshot whose digest they check. They otherwise read screen/boundary.json. The small public inputs and their source are documented in public_board/.

## Reporting to different readers and replaying held-out rows

These checks use archived public rank orders. Review readers/README.md for the 365 versus 218 distinction. One uniform reader and a free choice of reader are different quantifiers. The two criteria in the constructive separation are synthetic. Recreate the diagram in the paper with python3 readers/figure.py readers.pdf. Run python3 readers/separation.py to check the explicit orders, including the 256-comparison construction. Run python3 correlated/check_dag.py to check how coupling affects the rounding bound. Seven random draws with no admissible path are now treated as invalid inputs and tested separately.

The following commands use the directory generated by the documented full replay. Run them from the artifact root on Linux with g++, NumPy and the packages in requirements.txt. Directory names after the input path should be new. The integer checks rely on assertions.

    python3 -B readers/exhaustive.py
    python3 -B budget/run.py --bundle . --inputs replay-full/inputs --output budget/output --verify
    python3 -B budget/run.py --bundle . --inputs replay-full/inputs --output budget/enriched --verify
    bash readers/replay.sh . replay-full/inputs replay-readers 4
    bash holdout/replay.sh . replay-full/inputs replay-holdout 4
    python3 -B capture/run.py --inputs replay-full/inputs --output replay-capture --reference reentry/updates.csv --verify
    for f in capture/output/*; do cmp "$f" "replay-capture/$(basename "$f")"; done
    python3 -B path_cost/scale.py replay-full/inputs replay-path-cost --deep

See budget/ENRICHED.md for the tightest verified bounds and budget/README.md for the original bounds on larger loss budgets. Its saved groups are witnessed at common weights and common placements. The path cost deep tests may use several GB of memory. Exact counts and timings should be compared separately. See path_cost/README.md for the scope of timing and early stops. The scripts remain separate from the default replay. The reader graph verifier needs a directory with the basename inputs. The holdout checker builds all policies before scoring the withheld positions. It uses the archive to establish case completeness. Coverage of observed pair events and exposure of proposed lists have different denominators. See capture/README.md and holdout/README.md.

The most direct entry points for numerical checks are readers/totals.csv, capture/output/summary.csv, holdout/evaluate.csv and path_cost/output/deep_growth.csv. Trial hashes are in holdout/freeze.csv. Raw historical controls and their restrictions are documented separately below.

## Start here

* The comparison of reader rules in the abstract is in readers/totals.csv. The per-reader placement comparison is in entrant/relaxed_totals.csv. The exact graph uses one common entrant. The separate comparator gives each comparison its own adverse placement. The strict reversal analysis is in entrant_strict/. The nonuniform solver is in entrant/projected.py. The near-uniform hardness checks are in entrant/verify_perturbation_no_margin.py.
* The full replay checks both list feasibility and matching upper bounds for 96 entry optima. It also checks the extra edges in the separate-position graph and the maximum worst surviving counts at equal weights over all admissible entry lists. The withdrawal-only coverage policies in explore/release.html use stored solutions from live/.

## Interactive replay of observed score profiles

Open explore/restore.html in a modern browser. No network connection or server is needed. Select one of the 142 measured rows to restore, optionally remove one incumbent, and vary the margin, tie rule and metric weights. The initial example shows the two strict reversals in the introduction. This counterfactual replay reuses published positions. It does not reconstruct a submission calendar.

After the full replay, the following commands compare 7,208 equal-weight update rows and 1,136 roster summaries against the independent reentry experiment and rebuild the page.

    python3 explore/build_restore.py --inputs replay-full/inputs --output replay-full/restore.html --frozen reentry --qa-report replay-full/qa_equal.json
    cmp explore/restore.html replay-full/restore.html
    cmp explore/qa_equal.json replay-full/qa_equal.json

## Coupled placements and full verification

* Start with correlated/README.md and run python3 correlated/check_dag.py for the explicit path model, strict support examples and sharp bounds. The script compares the dynamic program with exhaustive path tests.
* See blocks/README.md for an entry-only stress test with one dataset-specific exception. The 14,102 labeled profiles use complete metric vectors. The exact maximum summed over the twelve views is 639. Both endpoints and how to check the optimal lists are described there.
* For a full replay of 104,040 single-case optima, run the independent verifier in loss_rule/README.md with --compare. It recomputes both methods and compares all edge identities. The shorter 24-case audit remains available separately.
* Several historical experiments on retained reference sets are included to document the scope of our checks. Their policy objectives differ from the one-loss report and their costs are not part of the main results. Scripts not listed in the main replay have their own instructions.

## Observed entrants and sensitivity

* Start with reentry/README.md for the example in the opening paragraph. Replaying each observed row by itself gives one simultaneous pair at equal weights across 142 starting rosters. A second method verifies these results from the original public CSV files. The replay order is hypothetical.
* To check the bound and both single-case examples with exact arithmetic, run python3 loss_rule/check_placement_bound.py from this directory. Append --inputs replay-full/inputs to check the original ranks too.
* The full replay verifies the complete pooled fractional and integral graphs at the quarter-rank margin. See full_graph/README.md. To test all six qualification thresholds and the exceptional half-rank edge use entrant_margin/README.md.
* The loss-rule experiment uses a fixed qualification threshold and varies the size of the subsequent loss. See loss_rule/README.md. It includes a separate 24-case verifier using rational active boundaries. For exact reproduction of all case results use the census and loss-rule scripts on raw inputs. These two computations run separately from the ordinary replay.
* Use scratch copies for commands that regenerate results. The mathematical definitions and the distinction between pooled and single-case analyses are in the accompanying manuscript.

## Quick verification of the central result

After obtaining the raw tables with the full replay below, use Python with NumPy from this directory. Leave assertions enabled. If the original performance CSVs are already available, replace replay-full/inputs with their directory.

    python3 entrant_certificate/check.py --inputs replay-full/inputs --output replay-certified-lists.csv
    cmp entrant_certificate/summary.csv replay-certified-lists.csv

The two relevant rows of entrant_certificate/README.md give 404 versus 364 for entry alone and 365 versus 333 with an optional exit, summed across the 12 full-simplex views. The small verifier starts with raw rankings and checks each lower and upper proof without a graph optimizer. See entrant/README.md for the distinction between proving these optima and reconstructing whole graphs.

## Case-level census and other analyses

* See census/README.md for a separate entry-only replay of 8,670 case occurrences. It reconstructs 34,680 lists and checks their lengths against exact upper bounds. The fractional comparison here shares a placement distribution, distinct from independent adverse placements. The two reporting units must be kept separate.
* See slices/README.md for the 82 first cases and worked witnesses. See crosscheck/README.md for a further independent check of 24 other cases. The full replay includes the slice verifier. The complete census and additional 24-case reconstruction have their own commands.
* In entrant/, equal_live.py and verify_live.py independently bound and check live coverage recorded in live.json. The entry and optional exit calculation at equal weights gives 183 versus 178 when optimizing coverage without a length requirement. When maximum length is required, longest_live.py and verify_longest.py give 173 versus 168.

* Open `explore/index.html` directly in a browser. It contains 1,456 conditional directions in 16 views and needs no server. The default example shows how to reproduce a failure. The controls change the view, endpoints and certificate status. A direction has its own qualifying weight region. Opposite directions can therefore both appear.
* For one feasible roster change at a time, see `results/correction.json` and `results/joint.json`. Integer weights in those files must be divided by their sum. The former is a counterfactual reweighting of a documented removal. The latter uses the cleaned views and covers exactly one or exactly two withdrawals. `results/shared.csv` combines smaller changes with the two-withdrawal cap.

* Open `explore/release.html` offline to choose a view, list, weight vector and up to two withdrawals. Export the applicable, unavailable and failed directions as CSV. The two coverage policies use saved lists from live/solutions.json. Inspect their minimizing withdrawals at equal weights with Show these withdrawals. Counts refer to one view. The conditional lists are counted across views in the paper.
* The ordinary replay regenerates the exact reader-coverage objectives in `results/applicable.json`, reproduces the release explorer and checks all seven rank-completion pairs in `public_board/`. The supplementary checks below have separate commands and dependencies. Keep a pristine copy before rerunning any scripts that write in place.
* See `applicability/README.md` for an independent check on raw orders and the Sobol diagnostics, `graph_margin/README.md` for strict reversals and four thresholds, and `weighted/README.md` for scFoundry, a separate benchmark with published weights.

* The default replay also checks the post-hoc 25-to-26 comparison, all 72 weighted list upper bounds, and the full-list hardness construction. See `public_board/visible_insertion.py`, `applicability/verify_utility.py` and `full_list/proof.md`.
* The one-entrant solver needs the original within-case orders. After the full replay, run `bash entrant/replay.sh . replay-full/inputs` on Linux, using a working copy. See `entrant/README.md` for the slower reconstruction of every conflict and for the separate-position comparator. Run `python3 entrant/frontier_check.py` from the same working directory as `inputs/` with an absolute path to the script if needed. This last test checks the grouped computation against the ordinal unit-step rule.

* The default replay verifies the support-four projection test against full enumeration, the four-criterion tight witness and the normalized-integer Partition reduction. It also runs the 12-snapshot TabArena audit from compact public extracts in `calendar/`. The two adjacent updates have an additional source-level check under `history/`.
* To optimize actual remaining coverage with a common report and up to two withdrawals, run `bash live/replay.sh . replay-full/inputs` once the full replay exists. The solver-independent upper-bound proof and raw rank check are included. This output separately counts absent methods and lost signs.
* Rebuild the common-entrant figure with `python3 src/draw_common.py`. The default and full Python commands do not rerun the separate, slower compiled and entrant searches. Their commands and inputs are documented in the respective directories.

## Reproduction

Use Python 3.12 in an isolated environment. The tested package versions are recorded in requirements.txt. Numerical libraries and solver times can vary by system.

```sh
python3 -m pip install -r requirements.txt
python3 reproduce.py --output replay-offline
python3 reproduce.py --full --download --output replay-full
```

The default run needs no network or raw inputs. It replays the retained-set calculations from integer comparison tensors, checks all 132,736 masks in the 16 small tables, audits both bounded and unlimited policies and checks proof fixtures. It reuses archived joint counts, simulations and downstream statistics. The full run also rebuilds the tensors, draws, direct rerankings, joint depth searches, independent optimization checks and figures. It reads 12 performance CSV files, three additional score CSV files, two workbooks and three TSV files from pinned repositories using the SHA-256 checksums and URLs in sources.json. Published source tables are not redistributed. With those files already present, use `--full --cache /path/to/parent` where the parent contains `inputs/`. The output directory must be new. Detailed run output appears under its `logs/` directory. Avoid Python's -O option, which disables verification assertions.

Use `--stress` for the optional time-limited full-protection solver experiments. The selective solver experiments use Linux resource accounting. Run the following commands in a fresh working copy.

```sh
export PYTHONPATH="$PWD/src"
python3 scaling/preliminary_run.py
python3 scaling/preliminary_run.py --correlated
python3 scaling/run.py --correlated --sizes 10 64 128
```

The first implementation records all four independent-case sizes and the 10- and 32-method repeated-case results quoted in the paper. Its original repeated-case 64-method solver call exceeded the nominal time setting. This run was interrupted and no result from that solver call is used for a scientific claim. The replay restricts this version to the completed repeated-case sizes. The compact implementation groups duplicate failure patterns, packs pair flags, and skips the solver on large instances. Its additional 64- and 128-method repeated-case results are feasible solutions and analytic upper bounds, with substantial remaining gaps. An effective sample of four distinct cases deliberately stresses repeated observations. It does not estimate real benchmark variation.

The files in checkpoints/ contain output from the full and offline replays and selected verification summaries. Exact feasibility is checked against integers. Incumbents, dual bounds and timings for time-limited searches can change. The archived scale measurements are separate from the deterministic counts.

## What to verify

| Files | Meaning |
|---|---|
| protocol.md | Original study scope. The selective, joint, transfer, scaling and policy extensions are exploratory. |
| src/data.py, src/core.py | Raw parser, competition and midrank conventions, clipped weights and integer cover. |
| results/VIEW.npz | C has shape (criteria, methods, methods). C[l,i,k] counts cases where k beat i. V and rhs are nontrivial full-protection constraints. X is one minimum mask. feasible and good index masks by bit order. |
| results/VIEW.json | Names in bit order, criteria, forced models, one optimum and minimum-withdrawal witnesses. |
| results/policy_VIEW.json | Anchor choice maximizing conditional coverage at half budget with unrestricted weights. Each minimum has an exact signed fraction, a weight vector and a surviving roster. |
| results/audit.csv, coverage.csv, endpoint.csv, revoke.csv | Per-view summaries, all budgets, survival guarantees and one-anchor revocation. |
| results/frontier.csv, paths.csv, sweep.csv, transfer.csv | Margins, budget paths, weight-radius sensitivity and changes in scoring protocol. |
| bounded/, verify/ | Small-cap enumeration, independent reverse clipping, cohort and solver checks. The complete-policy audit has 132,224 primary masks plus 512 secondary masks. |
| results/large.csv | BenchBench task-table exercise. Cap 0 here denotes the unbounded setting. First record per method name, unweighted cases and one rank criterion. |
| checks/, proofs/, incidence/ | Independent archive and proof checks, matched simulations and ray examples. |

For the primary totals, sum only the twelve non-AE views. A model used in two views counts twice. The secondary views overlap some underlying settings, and observations across feature lists are dependent. Uniform, near and simplex correspond to radii 0, 1/4 and 1. In sweep.csv, negative radius codes represent margin percentages of the full rank range. The external exercises do not estimate the reliability of a biological claim or the probability of future roster changes.

## Independent boundary replay and shared releases

The full Python replay checks integer witnesses and independent mixed-integer programs. The separate verifier in vertices/ rebuilds the inequalities and uses a C++17 compiler with signed 128-bit integers to enumerate supports and active constraints. In a full replay output, run the commands in vertices/README.md after copying vertices/ there. No program binary is redistributed. The reference summary is vertices/summary_g46.json. The 1,956 cases consist of 1,944 clean scenarios and 12 exercises with the documented removal. Counts of tested boundary tuples are implementation diagnostics and can change under a different order of early termination.

* results/limits.csv contains the three optimized loss measures and the anchor costs under limits of 0, 1, 2, 3 and 5. The U, I and J half-budget columns are separate optima. The additive summaries allow distinct choices per view.
* coupled/ enforces common exits and common anchors across each pair of feature list sizes. The names differ in context IID, so five settings are included. The verification program independently checks the resulting loss thresholds and the raw order witnesses.
* results/downstream.csv distinguishes out-of-range numerical labels from ordinal disagreements. Only a reconstructed competition ranking is evaluated after withdrawals. No claim is made about the meaning of the original out-of-range numbers.
* results/sparse.csv records an active-set exercise on four-criterion synthetic tables. The saved times are measurements, not thresholds for passing. results/sparse_witnesses.json records the integer witnesses. Repeated-case results are much less favorable. See scaling/ for both tests.
* results/revoke.csv includes the effect of tie choices, best-of-all single and pair starts for greedy selection, and the original lexicographic greedy. The same-weight guarantee remains conditional on endpoint survival.

## Policy and protocol checks

* fixed_panel/ compares projection onto a fixed half panel with reranking every active model. The offline and full runs both test all masks. For another check, run python3 fixed_panel/run.py --raw-root /path/to/parent --output new_folder with the original 12 public performance files under inputs/.
* results/depth_greedy.csv compares direct, sorted-loss greedy policies and all single starts. results/depth_proofs.json contains upper sets and matching or branching proofs that a smaller maximum is impossible. Indices refer to each view's sorted method names. The verifier checks the proofs against the public release-depth data.
* margins/ repeats the two-withdrawal optimization for four positive thresholds, counting surviving ties as failures or as successes. The full replay compares all 7,776 release and threshold evaluations via the exact witness files.
* src/linked.py joins the three public genetic score files to the four summary files. It checks the case keys and the observed zero floor on one column. It makes no inference about why the files differ. For missing keys the hypothetical floor retains the summary zero. The primary audit continues to use the published rank columns.
* results/block.csv, block_events.json and block_policy.csv apply separate policies and one shared policy across three case blocks. The block identifier is the archive suffix, cross-checked against seed. Block membership also changes the case list. src/block_policy.py minimizes maximum additive regret, then total regret, then the mask. No target block enters the held-out selection.
* All twenty files have fixed hashes. The downloader alternates the pinned raw GitHub URL with its jsDelivr mirror after errors and requires the same SHA-256 digest in both cases.

## Exact four-group line sweep

The optional large_joint/ exercise requires a compiler with C++17 and 128-bit integers, in addition to a full replay. Copy large_joint/ into the full replay output, change into that output directory and follow large_joint/REPORT.md. All the reported results and proofs are included. Timings are diagnostic. Individual rows are drawn from public score matrices with deterministic folds. The exercise does not evaluate biological predictors.

## Reporting without guaranteed retention

The standard replay computes the 24 conflict graphs in src/one_correction.py. Every direction in the full eligible set other than a direction in exclude is reported. All comparisons are conditional on endpoint survival and the original lead threshold. Up to one failure is allowed per view for each fixed release and common weighting, with one or two departures. For exclude_all_readers, weight choices can differ across comparisons. Every shared edge in results/one_correction.json stores two direction indices, the removed names and a homogeneous vector on the generating simplex. With near weights convert to criterion weights using 3/(4g) + w_i/(4 sum(w)). On the unrestricted simplex divide w by its sum.

## Additional public records

The public_board directory holds extracted ranking data, construction programs and independently checkable mathematical witnesses. See public_board/README.md for the independent replay, provenance and assumptions. The two HTML sources are public web pages that may change. Their hashes record the retrieved versions. The two completion worlds are mathematical possibilities only.

For the optional row-choice sensitivity after the standard full replay run python3 row_choice/row_choice.py --input replay-full/inputs/bb/mmlu.tsv --out replay-full/row_choice and compare its four JSON outputs to row_choice/ with REFERENCE.sha256 from that directory. This requires C++17 as in large_joint/.

Use list_verifier/README.md for the optional independent C++ and Python conflict-graph audit. It verifies each upper and lower bound independently of solver presolve. The complete one-correction guarantee is computed separately per view.

## Additional template, strict-reversal, and full-list checks

- See templates/README.md for the shared template restriction, which links all cases and metrics through one incumbent. Compile the included C++17 solver and verify the shared-template optima of 520 and 694 under joint changes. The independent-template optima are 333 and 561.
- Run bash entrant_strict/replay.sh . replay-full/inputs from the root of a scratch copy to regenerate the strict-reversal edge witnesses, clique bounds and tie-only exclusions. See entrant_strict/README.md.
- Run python3 full_list/verify_strict_full.py for both expanded strict full-list examples. It uses the included construction verifier.
- Run python3 entrant/greedy.py to reconstruct the polynomial clique covers, greedy lists and bounds, saved in entrant/greedy.json. For withdrawal-only graphs, safe directions follow the indexed risky directions and are isolated. For entry graphs the numbering uses all eligible directions.
- Run python3 entrant/forced.py to force the sparse fallback on 600 fixtures. In the primary entrant run each search has a cap of 256 boxes before switching to the support algorithm. The 24 compressed records store 71,550 searches, 71,543 single-box terminations and zero fallbacks. The largest per-record max_boxes was 189. These statistics describe pair tests after pre-screening. They exclude list optimization. The separate strict-reversal sensitivity check has its own uncapped solver.
