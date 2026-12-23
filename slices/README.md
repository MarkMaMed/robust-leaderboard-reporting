# Shared fractional entry on single-case slices

The sample consists of the first complete case within each dataset in each of the twelve cleaned public views, using the frozen dataset and operation sort order. There are 82 view–dataset cases. The selection rule was fixed before evaluating the graphs. Each test permits one entrant, uses common criterion weights and requires a quarter-rank original lead for both directions. Post-entry ties count as losses.

The integral graph uses one shared entrant position in each criterion. The shared fractional graph permits a weighted mixture of the possible shared effects within each criterion. Both directions face the same mixture. Thus the fractional graph can add edges even while preserving the shared placement constraint at each component of the mixture. These are ordinal stress tests. Their counts describe the fixed slices and the pooled primary results retain their original scope.

| Weight domain | Eligible pairs | Integral edges | Shared fractional edges | Fractional-only edges | Cases with extra edges | Integral list sum | Fractional list sum | Cases with shorter fractional list |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Full simplex | 894,628 | 251,634 | 276,904 | 25,270 | 81/82 | 4,084 | 4,017 | 52/82 |
| Near equal | 445,047 | 28,343 | 29,891 | 1,548 | 81/82 | 5,805 | 5,768 | 32/82 |

Edge and list counts sum across the 82 slices within each domain. All 328 graph optimization bounds closed. The chemical combination top-5000 slice for sciplex3_comb was the only case without any fractional-only edge in either domain. It had three edges and maximum length 17 for the full simplex, and one edge and maximum length 15 near equal.

## A worked real-order example

The genetic single top-5000 slice for Replogle_K562essential at AARS2_3 has this four-endpoint restriction. These are competition ranks in the full cleaned case, including the influence of its other incumbents.

| Incumbent | PCC | Energy distance | MSE | Symmetry |
| --- | ---: | ---: | ---: | ---: |
| linearModel | 7 | 6 | 7 | 3 |
| trainMean | 6 | 7 | 9 | 4 |
| scELMo | 11 | 3 | 2 | 5 |
| GEARS | 9 | 5 | 5 | 7 |

Consider linearModel over trainMean and scELMo over GEARS. The original gap vectors are `(-1, 1, 2, 1)` and `(-2, 2, 3, 2)`. At weights `(2, 1, 1, 0)/4`, both original leads are one quarter. In PCC, inserting after rank 6 and before rank 7 lowers only the first lead by one. Inserting after rank 9 and before rank 11 lowers only the second by one. A half-mixture of these two shared positions reduces both weighted leads by one quarter, tying both. In each other criterion the entrant can only preserve or raise each gap. Any integral PCC position therefore leaves at least one gap unchanged or raised, so the corresponding qualifying lead stays positive at any weights. The near-equal example in examples.json has weights `(7, 3, 3, 3)/16`. That file gives published scores as well as cleaned ranks and exact integer separations for all nondominated integral choices in both examples.

## Reproduction

The input is the original twelve public performance CSVs, obtained through the bundle’s documented full replay. Commands below run from the artifact root with the bundle requirements and a GNU C++17 compiler.

```sh
mkdir -p replay-slices
g++ -O3 -std=c++17 templates/independent.cpp -o replay-slices/independent
python3 slices/run.py --inputs replay-full/inputs --solver replay-slices/independent \
  --output replay-slices
python3 slices/verify.py --inputs replay-full/inputs
for f in cases.csv views.csv totals.csv lists.json.gz fractional_only.json.gz; do
  cmp "slices/$f" "replay-slices/$f"
done
```

The graph and list replay took about 37 seconds. The verifier took about seven seconds. It independently recovers the 82 case keys and reranks with pandas. It checks all 26,818 extra edges from four endpoint ranks, verifying their fractional witness and excluding 109,348 integral cut assignments through the four original qualification and post-entry loss inequalities. The two worked examples also have stand-alone integer separating combinations.

For a criterion, the effects from all legal entrant cuts are enumerated directly from the four endpoint ranks. A dominated effect cannot help lose either lead. The nondominated effects are a singleton or two points separated by `(1,-1)`. For the fractional graph, the two individual minimum gaps and the minimum summed gap give the exact feasibility check: the fractional mass shifted between the two gaps ranges over a closed interval. The integral graph tests the finite product of nondominated choices with exact homogeneous weight intersections. The template audit’s integer graph solver bounds each maximum independent set using clique partitions and exact vertex reductions.

The compressed ledger fractional_only.json.gz records every extra edge’s view, dataset and operation, the four endpoints and published scores, cleaned ranks, homogeneous weights, within-criterion fractional cut masses and exact lead values. The file lists.json.gz records the selected direction IDs from both graphs for every comparison. Cases with equal graphs, and cases with edges added but no change to maximum list length, are retained in views.csv.
