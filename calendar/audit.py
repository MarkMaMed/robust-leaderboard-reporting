"""Audit pinned TabArena release CSVs and available packed explorer pages."""
from collections import Counter
from csv import DictReader
from fractions import Fraction as F
from functools import cache
from hashlib import sha256
from itertools import combinations
from pathlib import Path
from statistics import mean
import json
import lzma
import re
import sqlite3

ROOT = Path(__file__).resolve().parent
DOWNLOADS = ROOT / "downloads"
import gzip
DATA = "imputation_no/splits_all/tasks_all/datasets_all"
VIEWS = ("models", "open")
MARGINS = (F(1, 4), F(1, 10), F(0))
ROUNDING = F(1, 200)
RELEASES = [line.split("\t", 2) for line in (ROOT / "snapshots.tsv").read_text().splitlines()]
RANK = "Rank [⬇️]"
ELO = "Elo [⬆️]"


PACK_SHA256 = {
    sha: digest for sha, digest, _ in (
        line.split("\t") for line in (ROOT / "packs.tsv").read_text().splitlines()[1:]
    )
}


def pack_etag(sha):
    return PACK_SHA256[sha]


@cache
def get_table(sha, view):
    with (DOWNLOADS / f"{sha}_{view}.csv").open(newline="", encoding="utf-8") as source:
        rows = list(DictReader(source))
    table = {}
    for row in rows:
        name = re.fullmatch(r"\[(.*)\]\(.*\)", row["Model"])
        key = name[1] if name else row["Model"]
        key = key.removesuffix(" (tuned + ensembled)") + " (tuned + ensemble)" if key.endswith(" (tuned + ensembled)") else key
        assert key not in table
        assert row["Imputed"] == "False"
        table[key] = row
    return table


@cache
def available_packs():
    return {
        sha256(path.read_bytes()).hexdigest(): path
        for folder in (DOWNLOADS,)
        for path in folder.glob("iid_*.sqlite")
    }


def pages(path, view):
    folder = f"entrants_{view}/{DATA}"
    names = ("leaderboard_table.html", "per_dataset_explorer.html")
    with sqlite3.connect(f"{path.as_uri()}?mode=ro&immutable=1", uri=True) as db:
        ids = dict(db.execute("SELECT path, chunks FROM page WHERE path IN (?,?)",
                              tuple(f"{folder}/{name}" for name in names)))
        parts = {}
        streams = {}
        for name in names:
            chunk_ids = list(map(int, ids[f"{folder}/{name}"].split()))
            for chunk in set(chunk_ids) - parts.keys():
                parts[chunk] = db.execute("SELECT stream, start, length FROM chunk WHERE id=?",
                                          (chunk,)).fetchone()
            content = []
            for chunk in chunk_ids:
                stream, start, length = parts[chunk]
                if stream not in streams:
                    blob = db.execute("SELECT data FROM stream WHERE id=?", (stream,)).fetchone()[0]
                    streams[stream] = lzma.decompress(blob)
                content.append(streams[stream][start:start + length])
            yield b"".join(content).decode()


def decode(html, key):
    return json.JSONDecoder().raw_decode(html.split(f"const {key} = ", 1)[1])[0]


@cache
def get_exact(sha, view):
    blob = pack_etag(sha)
    path = available_packs().get(blob)
    table = get_table(sha, view)
    if path is None:
        f = DOWNLOADS / f"{blob}_{view}.json.gz"
        if not f.exists():
            if blob in {pack_etag(sha) for sha, *_ in RELEASES[-5:]}:raise FileNotFoundError(f)
            return None
        with gzip.open(f,"rt",encoding="utf-8") as fh:cfg=json.load(fh)
        assert cfg["digest"]==blob and cfg["view"]==view
        display=cfg["display"]
        points=cfg["points"]
    else:
        summary, explorer = pages(path, view)
        cfg = decode(explorer, "CONFIG")
        display = decode(summary, "POINTS")
        points = decode(explorer, "POINTS")
    ds = cfg["datasets"]
    assert len({d["key"] for d in ds}) == len(ds)
    splits = {d["key"]: d["splits"] for d in ds}
    method_keys = {(m["base"], m["variant"]): m["name"] for m in cfg["methods"]}
    assert len(method_keys) == len(cfg["methods"]) == len(set(method_keys.values()))
    shown = {
        method_keys[(entry["method"], entry["variant"])]: F(str(entry["rank"]))
        for entry in display
    }
    assert shown == {k: F(v[RANK]) for k, v in table.items()}
    ranks = {}
    raw = {}
    for point in points:
        d = ds[point["d"]]["key"]
        k = cfg["methods"][point["m"]]["name"]
        key = (d, k)
        assert key not in raw
        raw[key] = point
        rounded = F(str(point["r"]))
        denominator = 2 * splits[d]
        assert F(1, denominator) > 2 * ROUNDING
        rank = F(round(rounded * denominator), denominator)
        assert abs(rank - rounded) <= ROUNDING
        ranks[key] = rank
    assert set(ranks) == {(d, k) for d in splits for k in table}
    n = len(table)
    for d in splits:
        assert sum(ranks[d, k] for k in table) == F(n * (n + 1), 2)
    overall = {k: mean(ranks[d, k] for d in splits) for k in table}
    assert sum(overall.values()) == F(n * (n + 1), 2)
    assert all(abs(value - shown[k]) <= ROUNDING for k, value in overall.items())
    return overall, splits, raw


def classify(before, after, margin, published=None):
    """Return counts in assured non-strict/strict/tie, possible non-strict/strict/tie order."""
    before_lo, before_hi = before
    after_lo, after_hi = after
    # Strictly positive pre-lead at zero. Display rounding is monotone.
    if margin == 0:
        possible_lead = before_hi > 0
        assured_lead = before_lo > 0 or (published is not None and published[0] > 0)
    else:
        possible_lead = before_hi >= margin
        assured_lead = before_lo >= margin
    distinct = published is not None and published[1] != 0
    assured_loss = after_hi <= 0
    assured_strict = after_hi < 0 or (distinct and after_hi == 0)
    possible_loss = after_lo <= 0 and not (distinct and after_lo == 0)
    possible_strict = after_lo < 0
    assured_tie = after_lo == after_hi == 0
    possible_tie = after_lo <= 0 <= after_hi and not distinct
    return (assured_lead and assured_loss, assured_lead and assured_strict,
            assured_lead and assured_tie, possible_lead and possible_loss,
            possible_lead and possible_strict, possible_lead and possible_tie)


def pair_audit(a, b, common, interval=False, exact_before=None, exact_after=None):
    delta = {margin: [0] * 6 for margin in MARGINS}
    examples = []
    for k1, k2 in combinations(sorted(common), 2):
        observed = {margin: [False] * 6 for margin in MARGINS}
        old, new = a[k2] - a[k1], b[k2] - b[k1]
        for sign in (1, -1):
            before, after = sign * old, sign * new
            if interval:
                lo_old, hi_old = ((before - 2 * ROUNDING, before + 2 * ROUNDING)
                                  if exact_before is None else (before, before))
                lo_new, hi_new = ((after - 2 * ROUNDING, after + 2 * ROUNDING)
                                  if exact_after is None else (after, after))
                # Monotone-rounding refinement applies only to rounded endpoints.
                published = (before if exact_before is None else F(0),
                             after if exact_after is None else F(0))
            else:
                lo_old = hi_old = before
                lo_new = hi_new = after
                published = None
            for margin in MARGINS:
                flags = classify((lo_old, hi_old), (lo_new, hi_new), margin, published)
                observed[margin] = [either or flag for either, flag in zip(observed[margin], flags)]
            if flags[0]:
                names = (k1, k2) if sign == 1 else (k2, k1)
                examples.append([*names, str(before), str(after),
                                 round(float(before), 6), round(float(after), 6)])
        for margin in MARGINS:
            delta[margin] = [count + flag for count, flag in zip(delta[margin], observed[margin])]
    return delta, examples


def prior_eligible(rank, common, rounded=False):
    """Bounds for unique pairs with an eligible positive initial lead."""
    lower = Counter()
    upper = Counter()
    width = 2 * ROUNDING if rounded else F(0)
    for first, second in combinations(sorted(common), 2):
        gap = abs(rank[first] - rank[second])
        for margin in MARGINS:
            if margin == 0:
                lower[margin] += gap > 0
                upper[margin] += gap + width > 0
            else:
                lower[margin] += gap - width >= margin
                upper[margin] += gap + width >= margin
    return {margin: [lower[margin], upper[margin]] for margin in MARGINS}


def losses(a, b, common):
    d = [b[k] - a[k] for k in common]
    return {str(m): sum(x > m for x in d) for m in MARGINS} | {
        "ties": sum(x == 0 for x in d),
        "min": float(min(d)),
        "max": float(max(d)),
    }


def cols(a, b, common):
    return {
        col: n
        for col in next(iter(a.values()))
        if col != "#" and (n := sum(a[k][col] != b[k][col] for k in common))
    }


def view_audit(sha1, sha2, view):
    t1, t2 = get_table(sha1, view), get_table(sha2, view)
    common = t1.keys() & t2.keys()
    half1, half2 = get_exact(sha1, view), get_exact(sha2, view)
    page_equal = pack_etag(sha1) == pack_etag(sha2)
    a = {k: F(v[RANK]) for k, v in t1.items()}
    b = {k: F(v[RANK]) for k, v in t2.items()}
    ea = {k: -F(v[ELO]) for k, v in t1.items()}
    eb = {k: -F(v[ELO]) for k, v in t2.items()}
    output = {
        "view": view, "eligible_before": len(t1), "eligible_after": len(t2),
        "common": len(common), "pair_opportunities": len(common) * (len(common) - 1) // 2,
        "added": sorted(t2.keys() - t1.keys()), "removed": sorted(t1.keys() - t2.keys()),
        "same_pages_blob": page_equal, "changed_csv_fields": cols(t1, t2, common),
        "published_pair_counts": pair_audit(a, b, common)[0],
        "published_prior_eligible_pairs": prior_eligible(a, common),
        "published_elo_counts": pair_audit(ea, eb, common)[0],
        "published_method_losses": losses(a, b, common),
    }
    if half1 and half2:
        ra, ds1, raw1 = half1
        rb, ds2, raw2 = half2
        assert set(ds1) == set(ds2)
        changed_splits = sorted(d for d in ds1 if ds1[d] != ds2[d])
        common_points = raw1.keys() & raw2.keys()
        changed_columns = {
            col: sum(raw1[key].get(col) != raw2[key].get(col) for key in common_points)
            for col in ("e", "s", "t", "it", "r", "i", "b")
        }
        changed_score = {k for d, k in common_points
                         if any(raw1[d, k].get(col) != raw2[d, k].get(col) for col in ("e", "s"))}
        stable = common - changed_score if not changed_splits else set()
        exact_all, _ = pair_audit(ra, rb, common)
        exact_audited, examples = pair_audit(ra, rb, stable)
        output |= {
            "rank_evidence": "exact half-midrank reconstruction",
            "exact_all_pair_counts": exact_all,
            "exact_audited_pair_counts": exact_audited,
            "exact_audited_examples": examples,
            "audited_prior_eligible_pairs": prior_eligible(ra, stable),
            "exact_method_losses": losses(ra, rb, common),
            "dataset_count": len(ds1), "split_count": sum(ds1.values()),
            "changed_split_counts": changed_splits,
            "common_explorer_points": len(common_points), "changed_explorer_fields": changed_columns,
            "changed_published_score_incumbents": sorted(changed_score),
            "audited_incumbents": len(stable),
        }
    elif page_equal:
        assert a == b
        output |= {"rank_evidence": "same pinned page pack", "audited_incumbents": len(common),
                   "exact_audited_pair_counts": {m: [0]*6 for m in MARGINS},
                   "audited_prior_eligible_pairs": prior_eligible(a, common, rounded=True)}
    else:
        ra, rb = (half1[0] if half1 else a), (half2[0] if half2 else b)
        rounding_counts, examples = pair_audit(ra, rb, common, interval=True,
                                                exact_before=half1, exact_after=half2)
        output |= {"rank_evidence": "rounding bounds; score/split controls unavailable",
                   "rounding_pair_counts": rounding_counts,
                   "bound_prior_eligible_pairs": prior_eligible(ra, common, rounded=half1 is None),
                   "assured_examples": examples}
    return output


def jsonable(value):
    if isinstance(value, dict):
        return {str(k): jsonable(v) for k, v in value.items()}
    if isinstance(value, list):
        return [jsonable(x) for x in value]
    return value


def main():
    result = []
    for before, after in zip(RELEASES, RELEASES[1:]):
        sha1, sha2 = before[0], after[0]
        data = {}
        for view in VIEWS:
            cell = f"entrants_{view}/{DATA}"
            data[view] = [json.loads((DOWNLOADS / f"{sha}.datasets.json").read_bytes())[cell]
                          for sha in (sha1, sha2)]
        result.append({
            "before": before, "after": after, "dataset_counts": data,
            "page_pack_sha256s": [pack_etag(sha) for sha in (sha1, sha2)],
            "views": [view_audit(sha1, sha2, view) for view in VIEWS],
        })
    (ROOT / "audit.json").write_text(json.dumps(jsonable(result), indent=2) + "\n")
    print("before, after, view, common, evidence, published non-strict/strict "
          "(.25 .1 sign), exact/rounding counts")
    for row in result:
        for v in row["views"]:
            pub = [v["published_pair_counts"][m][:2] for m in MARGINS]
            tight = v.get("exact_audited_pair_counts", v.get("rounding_pair_counts"))
            print(row["before"][0][:7], row["after"][0][:7], v["view"], v["common"],
                  v["rank_evidence"], pub, list(tight.values()))


if __name__ == "__main__":
    main()
