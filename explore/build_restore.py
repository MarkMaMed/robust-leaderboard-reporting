#!/usr/bin/env python3
"""Build the offline scPerturBench reentry explorer with the Python standard library."""

import argparse
from collections import defaultdict
from fractions import Fraction
from hashlib import sha256
from itertools import combinations, permutations
import json
from pathlib import Path
import csv


def load_view(source):
    cases = defaultdict(dict)
    methods = set()
    with source.open(encoding="utf-8-sig", newline="") as stream:
        rows = csv.DictReader(stream)
        metrics = [key for key in rows.fieldnames if key.startswith("Rank_")]
        for row in rows:
            case = cases[row["DataSet"], row["op"]]
            method = row["method"]
            if method in case:
                raise ValueError(f"{source.name} has a duplicate row for {method}")
            case[method] = tuple(int(Fraction(row[metric])) for metric in metrics)
            methods.add(method)

    complete = [case for case in cases.values() if case.keys() == methods]
    view = source.stem.replace("_performance_top", "_")
    if view.startswith("genetic"):
        methods.remove("CPA")
    methods = sorted(methods)
    if not complete or not metrics or len(methods) < 3:
        raise ValueError(f"{source.name} has no usable rank panel")

    # Count strictly better competitors using the released weak orders. Omitting
    # one method subtracts its strictly-ahead count from each surviving rank sum.
    size = len(methods)
    ahead = [[[0] * size for _ in methods] for _ in metrics]
    for case in complete:
        panel = [case[method] for method in methods]
        for criterion, ranks in enumerate(zip(*panel)):
            ordered = sorted(range(size), key=ranks.__getitem__)
            counts = ahead[criterion]
            group_start = 0
            for index, method in enumerate(ordered):
                if index and ranks[method] != ranks[ordered[index - 1]]:
                    group_start = index
                for competitor in ordered[:group_start]:
                    counts[method][competitor] += 1

    full = [[len(complete) + sum(criterion[method]) for criterion in ahead]
            for method in range(size)]
    without = [[None if method == omit else
                [full[method][criterion] - ahead[criterion][method][omit]
                 for criterion in range(len(metrics))]
                for method in range(size)] for omit in range(size)]
    return {"id": view, "file": source.name, "cases": len(complete),
            "metrics": metrics, "methods": methods, "full": full, "without": without}


def read_equal_rows(path, fields):
    result = {}
    with path.open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["space"] == "equal":
                key = tuple(row[field] for field in fields)
                if key in result:
                    raise ValueError(f"{path.name} has a duplicate row for {key}")
                result[key] = row
    return result


def combinations_count(size):
    return size * (size - 1) // 2


def decision_hash(directions, pairs):
    payload = [sorted(directions), sorted(sorted(pair) for pair in pairs)]
    return sha256(json.dumps(payload, separators=(",", ":")).encode()).hexdigest()


def check_row(row, values, key):
    for column, expected in values.items():
        if row[column] != str(expected):
            raise ValueError(f"{key}, {column}: frozen {row[column]}, recomputed {expected}")


def compare_frozen(views, frozen):
    index = ("view", "entrant", "space", "margin", "rule")
    updates = read_equal_rows(frozen / "updates.csv", index + ("exit",))
    rosters = read_equal_rows(frozen / "rosters.csv", index + ("update_cap",))
    report = {"views": len(views), "reentry_replays": sum(len(view["methods"]) for view in views),
              "matched_update_rows": len(updates), "matched_roster_rows": len(rosters),
              "equal_weight_totals": {},
              "default_replay_losses": {}}

    for view in views:
        names, raw_cases, metrics = (view[key] for key in ("methods", "cases", "metrics"))
        # At equal weights the mean has this common denominator at both stages.
        scale = raw_cases * len(metrics)
        full = list(map(sum, view["full"]))
        omitted = [{method: sum(row) for method, row in enumerate(panel) if row is not None}
                   for panel in view["without"]]
        for entrant, name in enumerate(names):
            before = omitted[entrant]
            directions = list(permutations(before, 2))
            for margin in (4, 10):
                eligible = [pair for pair in directions
                            if margin * (before[pair[1]] - before[pair[0]]) >= scale]
                for rule in ("strict", "weak"):
                    prefix = (view["id"], name, "equal", f"1/{margin}", rule)
                    total = report["equal_weight_totals"].setdefault(
                        f"1/{margin} {rule}", {"replays_with_entry_only_pair": 0,
                                              "entry_only_pairs": 0,
                                              "up_to_one_exit_pairs": 0})
                    loss_union = set()
                    pair_union = set()
                    sums = defaultdict(int)
                    for number, exit_ in enumerate((None, *before), start=1):
                        after = full if exit_ is None else omitted[exit_]
                        survivors = [(a, b) for a, b in eligible if exit_ not in (a, b)]
                        losses = {(a, b) for a, b in survivors
                                  if after[b] - after[a] < int(rule == "weak")}
                        pairs = set(combinations(sorted(losses), 2))
                        counts = {"eligible_direction_checks": len(survivors),
                                  "jointly_eligible_pair_checks": combinations_count(len(survivors)),
                                  "marginal_update_checks": len(losses),
                                  "simultaneous_update_checks": len(pairs)}
                        key = (*prefix, "" if exit_ is None else names[exit_])
                        dimensions = {"cases": raw_cases, "criteria": len(metrics),
                                      "old_methods": len(before)}
                        check_row(updates.pop(key), {**dimensions, **counts,
                                  "decisions_sha256": decision_hash(losses, pairs)}, key)

                        for column, value in counts.items():
                            sums[column] += value
                        loss_union.update(losses)
                        pair_union.update(pairs)
                        if exit_ is None:
                            total["replays_with_entry_only_pair"] += bool(pairs)
                            total["entry_only_pairs"] += len(pairs)
                            if prefix == ("genetic_single_5000", "baseMLP", "equal", "1/4", "strict"):
                                report["default_replay_losses"] = {
                                    f"{names[a]} over {names[b]}": [
                                        str(Fraction(before[b] - before[a], scale)),
                                        str(Fraction(after[b] - after[a], scale))]
                                    for a, b in sorted(losses)}
                        if exit_ is None or number == len(names):
                            cap = "entry_only" if exit_ is None else "entry_up_to_one_exit"
                            key = (*prefix, cap)
                            check_row(rosters.pop(key), {**dimensions, **sums,
                                      "directed_candidates": len(directions),
                                      "eligible_directions": len(eligible),
                                      "eligible_direction_pairs": combinations_count(len(eligible)),
                                      "jointly_eligible_direction_pairs": combinations_count(len(eligible)),
                                      "updates": number, "marginal_losses": len(loss_union),
                                      "simultaneous_pairs": len(pair_union),
                                      "rosters_with_loss": int(bool(loss_union)),
                                      "rosters_with_pair": int(bool(pair_union)),
                                      "union_sha256": decision_hash(loss_union, pair_union)}, key)
                            if exit_ is not None:
                                total["up_to_one_exit_pairs"] += len(pair_union)
    if updates or rosters:
        raise ValueError("Some equal-weight frozen rows were not replayed")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, required=True,
                        help="Directory containing the *_performance_top*.csv tables")
    parser.add_argument("--output", type=Path, required=True, help="Output HTML file")
    parser.add_argument("--frozen", type=Path,
                        help="Optional directory containing updates.csv and rosters.csv for QA")
    parser.add_argument("--qa-report", type=Path, help="Optional JSON report path (with --frozen)")
    args = parser.parse_args()
    if args.qa_report and not args.frozen:
        parser.error("--qa-report requires --frozen")
    paths = sorted(args.inputs.glob("*_performance_top*.csv"))
    if not paths:
        parser.error("no *_performance_top*.csv files found in --inputs")
    views = [load_view(path) for path in paths]
    if args.frozen:
        result = compare_frozen(views, args.frozen)
        report = json.dumps(result, indent=2) + "\n"
        print(report, end="")
        if args.qa_report:
            args.qa_report.write_text(report, encoding="utf-8")
    payload = json.dumps(views, separators=(",", ":")).replace("<", "\\u003c")
    args.output.write_text(HTML_TEMPLATE.replace("__REPLAY_DATA__", payload), encoding="utf-8")
    print(f"Wrote {args.output.name} with {len(views)} views and "
          f"{sum(len(view['methods']) for view in views)} replays.")


HTML_TEMPLATE = r'''
<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; script-src 'unsafe-inline'; style-src 'unsafe-inline'; base-uri 'none'; form-action 'none'">
<title>What changes when a model returns? | Benchmark evidence</title>
<style>
:root {
  color-scheme: light;
  --ink: #192d2a;
  --subtle: #4c625c;
  --rule: #cad3c9;
  --field: #fffefa;
  --paper: #f4f3eb;
  --accent: #165940;
  --danger: #9d3824;
  --dark: #153630;
  --pale: #e6eee4;
  --mono: ui-monospace, "Cascadia Mono", Consolas, monospace;
  --serif: Iowan Old Style, Palatino Linotype, Georgia, serif;
  --body: "Trebuchet MS", Calibri, sans-serif;
}
*, *::before, *::after { box-sizing: border-box; }
body { margin: 0; background: var(--paper); color: var(--ink); font: 1rem/1.55 var(--body); }
button, input, select { font: inherit; }
[hidden] { display: none !important; }
:focus-visible { outline: 3px solid #ac602c; outline-offset: 3px; }
h1, h2, h3, p { margin: 0; }
.page { max-width: 1320px; padding: 0 clamp(18px, 4vw, 58px); margin: auto; }
header { background: var(--dark); color: #fbfbf1; border-top: 5px solid #dcb681; }
.masthead { padding-block: clamp(32px, 6vw, 68px) clamp(38px, 6vw, 70px); }
.kicker { font: 600 .75rem/1.3 var(--mono); text-transform: uppercase; letter-spacing: .12em; color: #d4e7d2; }
h1 { font: 500 clamp(2.7rem, 6vw, 5.5rem)/.99 var(--serif); letter-spacing: -.055em; margin-block: 15px 20px; text-wrap: balance; max-width: 17ch; }
.deck { max-width: 43rem; color: #e1ede4; font-size: clamp(1.02rem, 2vw, 1.23rem); }
.layout { display: grid; grid-template-columns: minmax(240px, 290px) minmax(0, 1fr); align-items: start; gap: clamp(24px, 4vw, 54px); margin-block: clamp(26px, 4vw, 48px); }
.panel { background: var(--field); border: 1px solid var(--rule); padding: clamp(16px, 2vw, 24px); border-top: 3px solid var(--accent); }
.controls { display: grid; gap: 14px; }
h2 { font: 500 clamp(1.45rem, 3vw, 2rem)/1.13 var(--serif); letter-spacing: -.025em; }
h3 { font: 600 1.16rem/1.2 var(--serif); }
label, legend { display: block; font-size: .86rem; font-weight: bold; }
select, input { width: 100%; min-height: 41px; border: 1px solid #9bb0a4; border-radius: 4px; padding: 7px 9px; background: var(--field); color: var(--ink); }
select { padding-right: 22px; overflow: hidden; text-overflow: ellipsis; }
.controls label > select, .controls label > input { display: block; margin-top: 4px; }
fieldset { margin: 0; padding: 13px 0 0; border: 0; border-top: 1px solid var(--rule); min-width: 0; }
legend { padding: 0 5px 0 0; }
.metric-fields { display: grid; grid-template-columns: repeat(2, minmax(0,1fr)); gap: 9px; }
.metric-fields input { font-family: var(--mono); }
.hint { font-size: .83rem; color: var(--subtle); margin-top: 8px; }
button { border: 1px solid var(--accent); background: transparent; color: var(--accent); border-radius: 4px; min-height: 38px; padding: 5px 12px; font-weight: bold; cursor: pointer; }
button:hover { background: var(--pale); }
#reset { margin-top: 11px; }
#weight-error { color: var(--danger); font-size: .9rem; margin-top: 8px; font-weight: bold; }
.replay { border-bottom: 1px solid var(--rule); padding-bottom: 17px; }
.context { color: var(--subtle); margin-top: 6px; font-size: .92rem; }
.stats { display: grid; grid-template-columns: repeat(3, minmax(0,1fr)); border-bottom: 1px solid var(--rule); margin-bottom: clamp(20px, 4vw, 32px); }
.stat { min-width: 0; padding: clamp(10px, 2vw, 20px); border-left: 1px solid var(--rule); line-height: 1.2; }
.stat:first-child { border-left: 0; padding-left: 0; }
.stat strong { display: block; font: 500 clamp(2rem, 5vw, 3.35rem)/1 var(--serif); color: var(--accent); }
.stat span { display: block; margin-top: 6px; font-size: .88rem; color: var(--subtle); }
.stat span:first-of-type { font-weight: bold; color: var(--ink); }
.result-heading { margin-bottom: 8px; }
.result-text { margin-bottom: 14px; color: var(--subtle); }
.data { border-collapse: collapse; width: 100%; table-layout: fixed; }
.data thead { background: var(--pale); color: var(--ink); }
.data :is(th, td) { text-align: left; padding: 10px clamp(7px, 1.4vw, 16px); border-bottom: 1px solid var(--rule); vertical-align: top; }
.data tr th:first-child { width: 45%; }
.data th { font-size: .85rem; line-height: 1.27; }
.data td { overflow-wrap: anywhere; }
.direction { font-weight: bold; }
.verb { font-weight: normal; color: var(--subtle); }
.gap { display: block; color: var(--accent); font: 700 clamp(.92rem, 2.1vw, 1.25rem)/1.16 var(--mono); font-variant-numeric: tabular-nums; }
.after-loss .gap { color: var(--danger); }
.fraction { display: block; margin-top: 3px; font: .77rem/1.3 var(--mono); color: var(--subtle); }
#losses-table { background: var(--field); border-top: 2px solid var(--accent); }
#empty-losses { border-left: 3px solid var(--accent); padding: 12px 14px; background: var(--field); }
details { border-bottom: 1px solid var(--rule); margin-top: 10px; }
summary { cursor: pointer; padding: 11px 2px; color: var(--accent); font-weight: bold; overflow-wrap: anywhere; }
summary:hover { text-decoration: underline; }
.details-body { padding: 3px 0 15px; color: var(--subtle); }
.details-body .data { margin-top: 11px; color: var(--ink); }
.reference { border-top: 2px solid var(--accent); padding-top: 20px; margin-bottom: 34px; }
.reference > p { color: var(--subtle); margin-top: 8px; max-width: 76ch; }
.overview-summary { margin-bottom: 10px; }
.overview-scroll { max-height: 34rem; overflow: auto; }
.overview-scroll thead { position: sticky; top: 0; z-index: 1; }
.overview-scroll td:first-child button { text-align: left; overflow-wrap: anywhere; }
#overview-table { background: var(--field); }
#overview-table td small { color: var(--subtle); display: block; margin-top: 4px; }
#overview-table .has-pair { background: #f6ebd9; }
footer { border-top: 1px solid var(--rule); color: var(--subtle); padding-block: 22px 30px; }
footer p { max-width: 82ch; margin-top: 8px; }
footer strong { color: var(--ink); }
code { font: .87em var(--mono); overflow-wrap: anywhere; }
@media (max-width: 760px) {
  .layout { grid-template-columns: 1fr; }
  .controls { grid-template-columns: repeat(2, minmax(0,1fr)); column-gap: 12px; }
  .controls > h2, .controls label[for="view"], .controls fieldset { grid-column: 1 / -1; }
  .metric-fields { grid-template-columns: repeat(3, minmax(0,1fr)); }
  .metric-fields > label { display: flex; flex-direction: column; justify-content: space-between; }
}
@media (max-width: 360px) {
  .page { padding-inline: 12px; }
  .controls { grid-template-columns: 1fr; }
}
@media print {
  header { background: white; color: black; }
  header :is(.kicker, .deck) { color: black; }
  .layout { display: block; }
  .panel { margin-bottom: 18px; }
}
</style>
</head>
<body>
<header>
  <div class="page masthead">
    <p class="kicker">Benchmark evidence · scPerturBench</p>
    <h1>What changes when a model returns?</h1>
    <p class="deck">Hold out a model, rerank the remaining models, then restore it at its recorded positions. Explore which incumbent leads fail together under the same update and metric weights.</p>
  </div>
</header>
<main class="page">
  <div class="layout">
    <aside class="panel controls" aria-labelledby="controls-title">
      <h2 id="controls-title">Replay settings</h2>
      <label for="view">Benchmark view<select id="view"></select></label>
      <label for="entrant">Model restored<select id="entrant"></select></label>
      <label for="exit">Incumbent withdrawn<select id="exit"></select></label>
      <label for="margin">Minimum original lead
        <select id="margin"><option value="4">¼ mean rank</option><option value="10">⅒ mean rank</option></select>
      </label>
      <label for="rule">What counts as a loss
        <select id="rule"><option value="strict">Strict reversal</option><option value="weak">Reversal or tie</option></select>
      </label>
      <fieldset>
        <legend>Relative metric weights</legend>
        <div id="weights" class="metric-fields"></div>
        <p id="weight-hint" class="hint">Use nonnegative integers, with at least one positive value. Each weight is divided by their total.</p>
        <p id="weight-error" role="alert" hidden></p>
        <button id="reset" type="button">Reset equal weights</button>
      </fieldset>
    </aside>

    <section aria-labelledby="replay-title" id="result">
      <div class="replay">
        <h2 id="replay-title" tabindex="-1"></h2>
        <p id="context" class="context"></p>
      </div>
      <div id="results-content">
        <div id="stats" class="stats" aria-live="polite" aria-atomic="true"></div>
        <h3 id="loss-title" class="result-heading">Lost incumbent leads</h3>
        <p id="loss-description" class="result-text"></p>
        <p id="empty-losses" hidden>No eligible surviving lead met the selected loss rule.</p>
        <table class="data" id="losses-table" aria-labelledby="loss-title">
          <thead><tr><th scope="col">Original comparison</th><th scope="col">Before</th><th scope="col">After</th></tr></thead>
          <tbody id="losses"></tbody>
        </table>
        <details id="exclusion-details">
          <summary id="exclusions-toggle">Endpoint exclusions</summary>
          <div class="details-body">
            <p id="exclusion-description"></p>
            <table class="data" id="exclusions-table" aria-labelledby="exclusions-toggle">
              <thead><tr><th scope="col">Original comparison</th><th scope="col">Before</th><th scope="col">After</th></tr></thead>
              <tbody id="excluded"></tbody>
            </table>
          </div>
        </details>
        <details>
          <summary id="remaining-toggle">Eligible leads that survive the update</summary>
          <div class="details-body">
            <p id="remaining-description"></p>
            <table class="data" id="remaining-table" aria-labelledby="remaining-toggle">
              <thead><tr><th scope="col">Original comparison</th><th scope="col">Before</th><th scope="col">After</th></tr></thead>
              <tbody id="remaining"></tbody>
            </table>
          </div>
        </details>
      </div>
    </section>
  </div>

  <section class="reference" aria-labelledby="reference-title">
    <h2 id="reference-title">Equal-weight reference</h2>
    <p id="reference-summary"></p>
    <details id="overview">
      <summary id="overview-toggle">Browse the entry-only replays</summary>
      <div class="details-body">
        <p class="overview-summary">The table uses the selected margin and loss rule. Choose a model to open its reentry with equal weights and no withdrawal.</p>
        <div class="overview-scroll" tabindex="0" role="region" aria-label="Entry-only replays">
          <table class="data" id="overview-table" aria-label="Entry-only replays at equal weights">
            <thead><tr><th scope="col">Replay</th><th scope="col">Eligible leads</th><th scope="col">Lost leads</th></tr></thead>
            <tbody id="overview-rows"></tbody>
          </table>
        </div>
      </div>
    </details>
  </section>
</main>
<footer class="page" aria-labelledby="method-title">
  <h2 id="method-title">How to read the replay</h2>
  <p><strong>Lead.</strong> For a claim that A leads B, the gap is B’s weighted mean rank minus A’s. Positive values favor A. Before the update the held-out model is absent. After the update it is restored and any selected incumbent is withdrawn. Competition ranks use one plus the number of strictly better models. The retained cases and the weights stay the same.</p>
  <p><strong>Eligibility and loss.</strong> An original lead qualifies if it meets or exceeds the selected margin. Its after-gap must be strictly negative for a reversal. The tie-inclusive rule also counts zero. An eligible comparison with a withdrawn endpoint has no after-gap. The page uses exact integer rank sums and compares fractions before rounding the displayed decimals.</p>
  <p><strong>Scope.</strong> This retrospective replay uses the recorded metric orders from the twelve scPerturBench rank tables at revision <code>63fd9b95</code>, after retaining complete cases within each view and excluding CPA from the genetic panels. It depicts hypothetical roster stages, without release dates. Cases and models can recur across views, and the counts do not estimate future failure probabilities. An update with a withdrawal can include withdrawal-driven changes. Each result concerns the fixed recorded cases and metric orders.</p>
</footer>
<noscript><p class="page">JavaScript is required to operate the offline replay.</p></noscript>
<script type="application/json" id="rank-data">__REPLAY_DATA__</script>
<script>
"use strict";

const byId = (id) => document.getElementById(id);
const views = JSON.parse(byId("rank-data").textContent);
const fields = {
  view: byId("view"), entrant: byId("entrant"), exit: byId("exit"),
  margin: byId("margin"), rule: byId("rule")
};

const metricNames = {
  Rank_pcc: "Correlation", Rank_edistance: "Energy distance", Rank_mse: "MSE",
  Rank_deg: "DE overlap", Rank_was: "Wasserstein", Rank_sym: "Divergence"
};
const viewNames = {
  cellular_iid: "Cellular · IID", cellular_ood: "Cellular · OOD",
  chemical_combo: "Chemical · combination", chemical_single: "Chemical · single",
  genetic_combo: "Genetic · combination", genetic_single: "Genetic · single"
};
const number = (n) => n.toLocaleString("en-US");
const noun = (n, singular, plural = singular + "s") => n === 1 ? singular : plural;
const span = (text, className) => {
  const el = document.createElement("span");
  el.className = className;
  el.textContent = text;
  return el;
};
const appendCell = (row, ...content) => row.insertCell().append(...content);
const option = (value, label) => new Option(label, value);

function viewLabel(view) {
  const split = view.id.lastIndexOf("_");
  const family = view.id.slice(0, split);
  return (viewNames[family] || family) + " · top " + number(Number(view.id.slice(split + 1)));
}

function readWeights() {
  const inputs = Array.from(byId("weights").querySelectorAll("input"));
  const integers = inputs.every((item) => /^\d{1,30}$/.test(item.value.trim()));
  const weights = integers ? inputs.map((item) => BigInt(item.value.trim())) : [];
  const valid = integers && weights.some((weight) => weight > 0n);
  for (const item of inputs) {
    const invalid = !valid && (integers || !/^\d{1,30}$/.test(item.value.trim()));
    item.setAttribute("aria-invalid", String(invalid));
  }
  return valid ? weights : null;
}

function classify(view, entrant, exit, weights, margin, rule) {
  const total = weights.reduce((sum, weight) => sum + weight, 0n);
  const scale = BigInt(view.cases) * total;
  const record = (panel) => panel.map((vector) => vector && vector.reduce(
    (sum, value, criterion) => sum + BigInt(value) * weights[criterion], 0n));
  const before = record(view.without[entrant]);
  const after = record(exit === null ? view.full : view.without[exit]);
  const losses = [], retained = [], excluded = [];

  for (let a = 0; a < before.length; a += 1) {
    for (let b = 0; b < before.length; b += 1) {
      if (a === b || a === entrant || b === entrant) continue;
      const old = before[b] - before[a];
      if (margin * old < scale) continue;
      const entry = { a, b, old, next: null };
      if (a === exit || b === exit) {
        excluded.push(entry);
        continue;
      }
      entry.next = after[b] - after[a];
      const lost = entry.next < 0n || (rule === "weak" && entry.next === 0n);
      (lost ? losses : retained).push(entry);
    }
  }
  return { losses, retained, excluded, scale };
}

function gcd(a, b) {
  while (b !== 0n) [a, b] = [b, a % b];
  return a;
}

function drawGap(value, scale) {
  const abs = value < 0n ? -value : value;
  const sign = value < 0n ? "−" : value > 0n ? "+" : "";
  const places = 1000n;
  const rounded = (places * abs + scale / 2n) / scale;
  const decimal = sign + String(rounded / places) + "." + String(rounded % places).padStart(3, "0");
  const common = gcd(abs, scale);
  const fraction = sign + String(abs / common) + (scale === common ? "" : "/" + String(scale / common));
  return [span(decimal, "gap"), span(fraction, "fraction")];
}

function drawTable(id, rows, view, scale, losses = false) {
  const elements = document.createDocumentFragment();
  for (const item of rows) {
    const row = document.createElement("tr");
    const direction = span("", "direction");
    direction.append(view.methods[item.a], span(" over ", "verb"), view.methods[item.b]);
    appendCell(row, direction);
    appendCell(row, ...drawGap(item.old, scale));
    if (item.next === null) {
      appendCell(row, "Endpoint withdrawn");
    } else {
      const cell = row.insertCell();
      if (losses) cell.className = "after-loss";
      cell.append(...drawGap(item.next, scale));
    }
    elements.append(row);
  }
  byId(id).replaceChildren(elements);
}

function drawWeightInputs(view) {
  byId("weights").replaceChildren(...view.metrics.map((metric, index) => {
    const label = document.createElement("label");
    const input = document.createElement("input");
    input.id = "weight-" + index;
    input.type = "text";
    input.inputMode = "numeric";
    input.maxLength = 30;
    input.value = "1";
    input.autocomplete = "off";
    input.setAttribute("aria-describedby", "weight-hint weight-error");
    input.addEventListener("input", renderReplay);
    label.htmlFor = input.id;
    label.append(metricNames[metric] || metric.slice(5), input);
    return label;
  }));
}

function chooseView(viewIndex, entrantIndex) {
  fields.view.value = viewIndex;
  const view = views[viewIndex];
  fields.entrant.replaceChildren(...view.methods.map((name, index) => option(index, name)));
  fields.entrant.value = entrantIndex;
  drawWeightInputs(view);
  chooseEntrant();
}

function chooseEntrant() {
  const view = views[Number(fields.view.value)];
  const entrant = Number(fields.entrant.value);
  const exits = view.methods.flatMap((name, index) => index === entrant ? [] : [option(index, name)]);
  fields.exit.replaceChildren(option("", "No withdrawal"), ...exits);
  renderReplay();
}

function stat(value, label, detail) {
  const element = document.createElement("div");
  element.className = "stat";
  const count = document.createElement("strong");
  count.textContent = number(value);
  element.append(count, span(label, ""), span(detail, ""));
  return element;
}

function renderReplay() {
  const view = views[Number(fields.view.value)];
  const entrant = Number(fields.entrant.value);
  const exit = fields.exit.value === "" ? null : Number(fields.exit.value);
  const weights = readWeights();
  const error = byId("weight-error");
  error.hidden = Boolean(weights);
  error.textContent = weights ? "" : "Enter integers of up to 30 digits, with at least one positive weight.";
  byId("results-content").hidden = !weights;

  byId("replay-title").textContent = view.methods[entrant] + " reenters" +
    (exit === null ? "" : " · " + view.methods[exit] + " withdraws");
  const oldRoster = view.methods.length - 1;
  const newRoster = view.methods.length - Number(exit !== null);
  byId("context").textContent = viewLabel(view) + " · " + number(view.cases) + " cases · " +
    view.metrics.length + " metrics · " + oldRoster + " → " + newRoster + " models";
  if (!weights) return;

  const rule = fields.rule.value;
  const { losses, retained, excluded, scale } =
    classify(view, entrant, exit, weights, BigInt(fields.margin.value), rule);
  const eligible = losses.length + retained.length + excluded.length;
  const surviving = losses.length + retained.length;
  const pairCount = losses.length * (losses.length - 1) / 2;

  byId("stats").replaceChildren(
    stat(losses.length, rule === "strict" ? "Strict reversals" : "Reversals or ties",
      number(pairCount) + " simultaneous " + noun(pairCount, "pair")),
    stat(eligible, "Eligible before", number(surviving) + " retain both endpoints"),
    stat(excluded.length, "Endpoint exclusions", exit === null ? "All incumbents remain" : "Eligible leads affected")
  );
  byId("loss-description").textContent = losses.length >= 2
    ? "Every lead below fails under this same update and weighting."
    : "The sign of the after-gap determines whether a qualifying lead fails.";
  byId("empty-losses").hidden = losses.length !== 0;
  byId("losses-table").hidden = losses.length === 0;
  drawTable("losses", losses, view, scale, true);

  byId("exclusions-toggle").textContent = "Endpoint exclusions (" + excluded.length + ")";
  byId("exclusions-table").hidden = excluded.length === 0;
  byId("exclusion-description").textContent = exit === null
    ? "Every incumbent remains in the updated roster."
    : excluded.length
      ? "The withdrawn model is an endpoint of each original eligible lead shown here."
      : "The withdrawn model was absent from every original eligible lead at these weights.";
  drawTable("excluded", excluded, view, scale);

  byId("remaining-toggle").textContent = "Other eligible leads with both endpoints (" + retained.length + ")";
  byId("remaining-table").hidden = retained.length === 0;
  byId("remaining-description").textContent = retained.length
    ? "These original eligible leads retain both endpoints and pass the selected loss rule."
    : "The current update has no other eligible leads with both endpoints present.";
  drawTable("remaining", retained, view, scale);
}

function renderReference() {
  const margin = BigInt(fields.margin.value);
  const rule = fields.rule.value;
  const examples = views.flatMap((view, viewIndex) => {
    const even = view.metrics.map(() => 1n);
    return view.methods.map((name, entrant) => {
      const { losses, retained } = classify(view, entrant, null, even, margin, rule);
      return { view, viewIndex, name, entrant, loses: losses.length, eligible: losses.length + retained.length };
    });
  });
  const many = examples.filter((entry) => entry.loses >= 2);
  const threshold = fields.margin.value === "4" ? "quarter-rank" : "tenth-rank";
  const criterion = rule === "strict" ? "strict reversals" : "reversals or ties";
  const subject = number(many.length) + " of " + number(examples.length) + " reentry " +
    noun(examples.length, "replay");
  byId("reference-summary").textContent = "At equal weights and the " + threshold + " threshold, " +
    subject + (many.length === 1 ? " has " : " have ") + "multiple " + criterion + " without a withdrawal.";
  byId("overview-toggle").textContent = "Browse all " + number(examples.length) + " entry-only replays";

  if (!byId("overview").open) return;
  const rows = document.createDocumentFragment();
  for (const entry of examples) {
    const row = document.createElement("tr");
    if (entry.loses >= 2) row.className = "has-pair";
    const selectReplay = document.createElement("button");
    selectReplay.type = "button";
    selectReplay.textContent = entry.name;
    selectReplay.setAttribute("aria-label", "Open " + entry.name + " · " + viewLabel(entry.view));
    selectReplay.addEventListener("click", () => {
      chooseView(entry.viewIndex, entry.entrant);
      byId("replay-title").focus();
    });
    const viewCaption = document.createElement("small");
    viewCaption.textContent = viewLabel(entry.view);
    appendCell(row, selectReplay, viewCaption);
    appendCell(row, number(entry.eligible));
    appendCell(row, number(entry.loses));
    rows.append(row);
  }
  byId("overview-rows").replaceChildren(rows);
}

fields.view.replaceChildren(...views.map((view, index) => option(index, viewLabel(view))));
fields.view.addEventListener("change", () => chooseView(Number(fields.view.value), 0));
fields.entrant.addEventListener("change", chooseEntrant);
fields.exit.addEventListener("change", renderReplay);
for (const field of [fields.margin, fields.rule]) {
  field.addEventListener("change", () => {
    renderReplay();
    renderReference();
  });
}
byId("reset").addEventListener("click", () => {
  for (const input of byId("weights").querySelectorAll("input")) input.value = "1";
  renderReplay();
});
byId("overview").addEventListener("toggle", () => {
  if (byId("overview").open) renderReference();
});

const defaultView = Math.max(0, views.findIndex((view) => view.id === "genetic_single_5000"));
const defaultEntrant = Math.max(0, views[defaultView].methods.indexOf("baseMLP"));
chooseView(defaultView, defaultEntrant);
renderReference();
</script>
</body>
</html>
'''


if __name__ == "__main__":
    main()
