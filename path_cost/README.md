# Scaling the constrained-placement state propagation

This microbenchmark measures the two-direction signed-gap dynamic program on six
archived scPerturBench ranking views and one fixed pair of directions per view.
The pairs are archived one-exception witnesses from the companion block
experiment. The views span 217–2,181 complete cases, 3–12 datasets, and 4–6
criteria. The sample targets known constrained-placement instances.

## Profile family

One entrant ties a chosen incumbent on every criterion and case of a dataset.
An exception may use any other incumbent for its dataset. For a budget of
K exceptions, a path first chooses a default incumbent, then passes through
dataset blocks in lexicographic order. The node records the default and number
of exceptions used. The final block connects to one common sink. The number
of labeled paths is m times the sum of binomial(d, k) times (m - 1)^k over
k = 0, ..., min(K, d), with m incumbents and d datasets. When two default labels
can describe the same assignment, both are counted as paths. K = 1 matches the
companion experiment's placement family for these six views. K = 2 and K = 3
are controlled relaxations. In the unrestricted dataset-template run the DAG
allows any template independently for each dataset, giving m^d paths. Each
dataset still uses one template across all its cases and criteria.

We use complete original cases keyed by (DataSet, op), then omit CPA from the
genetic views. There are no withdrawals. The script checks the archived CSV
hashes, cleaned dimensions and exact original and post-entry witness gaps.
For every case, criterion, direction and template, it also compares the
signed indicator difference to explicit competition reranking with the tied
entrant.

## Counts and timing

For each node and support, the DP merges identical attainable labels using a
hash set. The paper mode stores one two-component signed gap per supported
criterion plus the summed two-component gap across all other criteria.
The simplex mode for rho = 1 omits the off-support sum because its coefficient
is zero. The uniform mode for rho = 0 stores only the aggregate. Four-criterion
stress runs use the first four recorded criteria in each view. The
one-exception sweep measures every nonempty support of size at most four,
giving 15 supports in four-criterion views and 56 in six-criterion views.

State records count one record per distinct (node, label), including the
source and sink. Transition attempts count each extension of a current
record across an arc, including extensions that merge. The largest
fully completed layer counts records across all its nodes. This implementation
discards layers after propagation. A count of cumulative records therefore
measures work, while layer width measures the number of records kept at that
stage. The run cap checks cumulative records and attempts. Capped rows report
the records and attempts observed before stopping, the largest completed
layer, and records seen in the partially processed layer. They have blank sink
counts. Layers include the source and, for a bounded budget, a separate layer
after the default choice.

The comparator precomputes block totals, starts from each constant profile, and
substitutes one block total per selected exception. Its timed operation visits
all labeled profiles and deduplicates the same projected sink labels. When
the labeled path count is within the comparator
budget, the harness compares the two complete sink sets exactly. It verifies
all 254 support-level one-exception runs and both deep three-exception runs.
The published one-exception experiment uses direct profile enumeration in a
separate conflict-graph solver.

Each completed timing is the median of three repetitions in a single process
per condition. Capped timings are one measurement up to the cap. The run used
Python 3.12.3 and GCC 13.3.0 with C++17 and -O3 on one AMD EPYC 9575F CPU thread.
Propagation timing starts with a prepared DAG and projected arc labels and
includes the hash-set work. The enumeration timing uses the same prepared
block labels. Data parsing, reranking, DAG construction, sink feasibility,
predecessor storage, and conflict-graph construction fall outside the timing
interval. The all-support totals sum the support-wise median propagation times
for one pair per view. Larger-state runs use one support per pair.

## Results

For K = 1, the six pairs have 225–2,198 sink records per support. Exhausting the
15 or 56 supports for one pair takes 26,208–804,831 transition attempts and
1.45–40.40 ms of propagation. Direct block substitution takes 0.61–5.60 ms
across the same support sweeps. The path sets are small and almost every
labeled path generates a distinct sink state, so using the full DP adds work.

| View | Exceptions | Labeled paths | Sink records | Total records | Transition attempts | Propagation |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Cellular IID top-100, 217 cases in 12 datasets | 1 | 2,198 | 2,198 | 14,379 | 14,378 | 0.76 ms |
| | 2 | 158,354 | 158,354 | 691,055 | 691,054 | 41.18 ms |
| | 3 | 6,925,114 | 6,925,114 | 22,683,025 | 22,683,024 | 6.19 s |
| Genetic single top-100, 2,181 cases in 9 datasets | 1 | 1,652 | 1,652 | 8,331 | 8,330 | 0.41 ms |
| | 2 | 86,828 | 86,828 | 292,251 | 292,250 | 21.10 ms |
| | 3 | 2,670,500 | 2,670,500 | 6,751,431 | 6,751,430 | 1.54 s |

The table uses a single four-criterion support. For the same K = 3 sink-set
task the direct comparator takes 3.20 s and 0.88 s, respectively.
At K = 2, omitting the off-support sum under rho = 1 shrinks the cellular
sink count from 158,354 to 156,336 and leaves the genetic count at 86,828.
Under uniform weights the sink counts are 76,362 and 84,078, respectively.
With independent per-dataset template choices both paper-mode runs reach
1,000,000 cumulative records just after completing five dataset blocks.
These DAGs have 168 and 126 arcs, respectively. The cutoff is a lower bound
on reachable records explored by complete propagation.

## Replay

Use Python 3.10 or newer and a C++17 compiler. Supply the directory containing
the six original rank CSVs from the archived scPerturBench revision listed in
the parent artifact. The script opens the input directory read-only and builds
the executable and CSVs under the output argument.

    python3 scale.py /path/to/rank-csvs ./replayed --deep

Omit the deep flag to run the capped growth sweep and one-exception verification
alone. The normal sweep caps each propagation at 1,000,000 cumulative records
or 10,000,000 transition attempts. The deep flag additionally handles two
specified K = 3 runs with caps of 25,000,000 records and 35,000,000 transitions.
The normal replay verifies profile enumeration through 250,000 labeled paths
per run. The deep runs compare full sink sets for up to 7,000,000 profiles
and can use several GB of memory. Set the compiler executable with the --cxx
option. Times vary by machine and load. Exact completed counts are independent
of hash iteration order. Counters at a partial layer can vary across C++
standard-library implementations.

The archived CSVs have the following roles.

- **one_exception_summary.csv** gives all-support totals and extrema per pair.
- **one_exception_supports.csv** gives exact per-support counts for K = 1.
- **growth.csv** compares a fixed four-criterion support, its simplex projection,
  and the single aggregate at uniform weights across K and the unrestricted
  dataset-template policy.
- **layers.csv** gives per-layer widths for the completed stages of these runs.
- **deep_growth.csv** gives the two completed K = 3 runs at the higher caps.
