import csv
import html
import json
import pathlib
import re
from decimal import Decimal

ROOT = pathlib.Path(__file__).resolve().parent
METRICS = ("DES", "PDS", "MAE", "spearman_deg", "spearman_lfc", "AUPRC", "pearson_delta")
OFFICIAL_KEYS = ("deScore", "pertScore", "maeScore", "deSpearmanSig", "deSpearmanLfcSig", "prAuc", "pearsonDelta")
PAPER_HEADINGS = [heading for metric in METRICS for heading in (metric, f"{metric}_rank")]


def write_csv(filename, header, rows):
    with (ROOT / filename).open("w", encoding="utf-8", newline="") as output:
        writer = csv.writer(output)
        writer.writerow(header)
        writer.writerows(rows)


official_source = (ROOT / "arc_vcc_2025_shell.html").read_text(encoding="utf-8")
for chunk in re.findall(r"self\.__next_f\.push\((.*?)\)</script>", official_source, flags=re.S):
    if "generalistEntries" in chunk:
        payload = json.loads(chunk)[1]
        official_rows, _ = json.JSONDecoder(parse_float=Decimal).raw_decode(
            payload.split('"generalistEntries":', 1)[1]
        )
        break
else:
    raise ValueError("Could not locate official Generalist entries")

assert len(official_rows) == len({record["teamName"] for record in official_rows}) == 25
assert sorted(record["rank"] for record in official_rows) == list(range(1, 26))
assert all(
    isinstance(record[key], (int, Decimal)) or (key == "deSpearmanSig" and record[key] is None)
    for record in official_rows
    for key in OFFICIAL_KEYS
)
write_csv(
    "arc_vcc_2025_generalist_published_25.csv",
    ["team", "official_placement", *METRICS],
    [[record["teamName"], record["rank"], *(record[key] for key in OFFICIAL_KEYS)] for record in official_rows],
)

paper_source = (ROOT / "lingshu_cell_arxiv_v1.html").read_text(encoding="utf-8")
paper_table = re.search(r'<table id="A2\.T1\.5".*?</table>', paper_source, flags=re.S).group()
paper_rows = []
for row in re.findall(r"<tr\b.*?</tr>", paper_table, flags=re.S)[2:]:
    values = re.findall(r"<td[^>]*>(.*?)</td>", row, flags=re.S)
    cells = [html.unescape(re.sub(r"<[^>]+>", "", value)).strip() for value in values]
    if any(cells):
        paper_rows.append(cells)
assert len(paper_rows) == 26 and all(len(row) == 16 for row in paper_rows)
official_names = {record["teamName"] for record in official_rows}
paper_names = {row[0] for row in paper_rows} - {"Lingshu-Cell"}
print("Official names absent verbatim from preprint", sorted(official_names - paper_names))
print("Preprint names absent verbatim from official entries", sorted(paper_names - official_names))
assert all(Decimal(value).is_finite() for row in paper_rows for value in row[1:])
write_csv(
    "lingshu_cell_arxiv_v1_table_b1_26.csv",
    ["team", "reported_average_rank", *PAPER_HEADINGS],
    paper_rows,
)


# Retain only placement and public scores. The team identifier is a join key only.
for chunk in re.findall(r"self\.__next_f\.push\((.*?)\)</script>", official_source, flags=re.S):
    if "finalEntries" in chunk:
        payload = json.loads(chunk)[1]
        final, _ = json.JSONDecoder().raw_decode(payload.split('"finalEntries":',1)[1])
        break
seen={e['teamId']:e['rank'] for e in official_rows}
assert len(seen)==25
final=sorted(final, key=lambda r: r['rank'])[:50]
assert len({e['teamId'] for e in final})==50 and set(seen)<={e['teamId'] for e in final}
write_csv('final50.csv',['final_position','shown','DES','PDS','MAE'],
          [[e['rank'],seen.get(e['teamId'],0),*[e[c] for c in OFFICIAL_KEYS[:3]]] for e in final])
