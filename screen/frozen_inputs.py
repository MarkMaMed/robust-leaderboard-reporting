"""Load the pinned public board and verify the displayed-to-Final mapping."""

import csv
import hashlib
import io
import json
import re
from decimal import Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parent
GENERALIST = ROOT.parent / "public_board/arc_vcc_2025_generalist_published_25.csv"
FINAL = ROOT.parent / "public_board/final50.csv"
BOUNDARY = ROOT / "boundary.json"
FINAL_KEYS = ("deScore", "pertScore", "maeScore")
SNAPSHOT_SHA = "771df591b9d1b37a5d3af3a7ad0f4862fab0a8ac86284e97dfb93f66f1b353ac"
PINNED_SHA = {
    GENERALIST: "f1639bf3411f06f226c766712096456269f9190aae773467f3691ff15ade752c",
    FINAL: "fb149fc519704ead5bf40691feb4a09d4b86fd93fc291ae8e9dc7f1bc8323f05",
    BOUNDARY: "af1518685909bd95abb8b29797e17bd001b9310ed87bede6c9ea70f6e6ab0ece",
}


def pinned_text(path, expected=None):
    content = path.read_bytes()
    if hashlib.sha256(content).hexdigest() != (expected or PINNED_SHA[path]):
        raise ValueError(f"SHA-256 differs for {path.name}")
    return content.decode("utf-8")


def final_rows():
    return list(csv.DictReader(io.StringIO(pinned_text(FINAL), newline="")))


def visible_positions(rows):
    positions = [int(row["final_position"]) for row in rows]
    shown = [int(row["shown"]) for row in rows]
    if positions != list(range(1, 51)) or sorted(i for i in shown if i) != list(range(1, 26)):
        raise ValueError("Final prefix placements or displayed-team indices differ")
    return [positions[shown.index(i)] for i in range(1, 26)]


def load_boundary():
    pinned_text(GENERALIST)
    rows = final_rows()
    board = json.loads(pinned_text(BOUNDARY))
    if visible_positions(rows) != board["visible_final_positions"]:
        raise ValueError("Final prefix displayed-team mapping differs from cutoff metadata")
    return board


def extract(path):
    board = load_boundary()
    source = pinned_text(path, SNAPSHOT_SHA)
    payloads = re.findall(r"self\.__next_f\.push\((.*?)\)</script>", source, flags=re.S)

    def entries(tag):
        key = f'"{tag}":'
        for payload in payloads:
            if tag in payload:
                data = json.loads(payload)[1]
                if key in data:
                    return json.JSONDecoder(parse_float=Decimal).raw_decode(data.split(key, 1)[1])[0]
        raise ValueError(f"Missing leaderboard entries for {tag}")

    generalist = entries("generalistEntries")
    final = entries("finalEntries")
    if [entry["rank"] for entry in generalist] != list(range(1, 26)):
        raise ValueError("Snapshot Generalist placements differ")
    if [entry["rank"] for entry in final] != list(range(1, 101)):
        raise ValueError("Snapshot Final placements differ")
    final_by_id = {entry["teamId"]: entry for entry in final}
    if len(final_by_id) != 100:
        raise ValueError("Snapshot Final team IDs are repeated")
    if any(first["scoreAvg"] < second["scoreAvg"] for first, second in zip(final, final[1:])):
        raise ValueError("Snapshot Final scores are out of order")
    positions = [final_by_id[entry["teamId"]]["rank"] for entry in generalist]
    scores = [entry["scoreAvg"] for entry in final[49:52]]
    if not scores[0] > scores[1] > scores[2]:
        raise ValueError("Snapshot cutoff scores are not strict")
    extracted = {
        "visible_final_positions": positions,
        "cutoff_scores": list(map(str, scores)),
        "boundary_scores": [str(final[50][key]) for key in FINAL_KEYS],
    }
    if extracted != board:
        raise ValueError("Snapshot cutoff or displayed-team mapping differs from pinned inputs")
    return extracted
