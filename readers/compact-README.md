# Finite check of the compact reader separation

Run the standalone checker with Python 3.10 or newer and NumPy. The recorded example used NumPy 2.2.6.

```bash
python3 compact.py --r 8 --q 3000 --seed 14
```

The random generator specifies a candidate table. Acceptance depends on exhaustive integer checks of that table. For the recorded run, 25,500 random reversal blocks and 9,000 signal cases produce 60,000 total cases on 49 methods. The checker visits all 211,876 unordered sets of four endpoints. For each it checks all three complementary winner and loser partitions. For each of the three direction matchings, the two other partitions give its two possible winner classes up to simultaneously reversing both directions. This covers 635,628 distinct adjacency counts and 2,542,512 directed disjoint pairs.

The smallest count is 16,646 adjacent blocks. The target is 16,500, leaving 146 blocks of slack. The three partition-specific minima are 16,687, 16,646 and 16,649. The checker independently obtains these three counts by sorting relative positions for the extremal four-sets. The packed-bitset test determines circular nonadjacency by checking whether exactly one of the two losers is strictly between the winners in the linear order.

The checker enumerates all cut pairs on each of the 24 relative endpoint orders and recovers all proper circular intervals. Each of the three adjacency targets succeeds on 16 of the 24 orders. The analytic tail uses a threshold fraction of 11/17 against a mean of 2/3, giving deviation 1/51. With 17q/2 independent trials, Hoeffding gives exp(−q/153) for one partition. The natural logarithm of the union bound is about −4.04056 at the recorded parameters.

Exact rational arithmetic verifies that all 1,176 eligible directions can attain an original lead of 0.30. The eight nominated failure windows are disjoint, with minimum separation 67/8379. For a disjoint pair, 16,500 blocks decrease both leads by one rank, and 4,500 further blocks per direction decrease one each. This yields a decrease of 0.35 for both directions. The recorded JSON contains the windows and the new leads for the one explicit entrant inserted just after b everywhere.

The reversal-block generator uses NumPy PCG64 with seed 14. The sequence of original orders has SHA-256 digest `2068f2708de4cd2664cd52f7ff0d1b008ac41176c4ed53f4aeab98c39427dd08` when encoded as row-major little-endian unsigned 16-bit integers. The full result is in compact-r8.json.
