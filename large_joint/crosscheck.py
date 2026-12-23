"""Cross-check selected event depths using the archive's exact polytope search."""
import json
from pathlib import Path

import numpy as np

from joint import depth
from stress import TABLES, load

BASE = Path('large_joint')

for tag in ('mmlu', 'bbh'):
    data = json.loads((BASE / f'{tag}_cap2_depth.json').read_text())
    names, _, folds, n, counts = load(Path('inputs/bb') / (tag + '.tsv'), TABLES[tag])
    # Tile the recorded cases enough times to give each fold the same n; these
    # are paired solely for the archive's cases-by-criteria input convention.
    rank_input = -np.stack([np.tile(fold, (n // len(fold), 1)) for fold in folds], axis=1)
    checked = []
    for cap in (1, 2):
        choices = [e for e in data['events'] if len(e['drop']) == cap and e['I'] <= 24]
        choices.sort(key=lambda e: (e['I'], e['drop']))
        sampled = np.linspace(0, len(choices)-1, 6, dtype=int)
        for i in sorted(set(sampled)):
            stored = choices[i]
            event = depth(rank_input, names, stored['drop'], 'simplex', tag, counts)
            assert (event['individual'], event['joint']) == (stored['I'], stored['J'])
            checked.append(dict(drop=stored['drop'], I=stored['I'], J=stored['J']))
    print(tag, 'checked', len(checked), 'selected releases')
    (BASE / f'{tag}_archive_crosscheck.json').write_text(json.dumps(checked, indent=2))
