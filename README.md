# 0/1 Knapsack Blitz — Exact Answers at Core-Reduction Speed

**Every case exact, every shape fast: fix what the bound proves, then solve only the small core that is left.**

[![make.fun](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)
[![Rank](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/doms99999/knapsack-blitz/rank.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)
[![Reward](https://make.fun/badge/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313/doms99999/knapsack-blitz/reward.svg)](https://make.fun/bounty/u-hamsyh-0-1-knapsack-blitz-fastest-solver-wins-ccf0b313)

## The entry

`main.py` (Python 3.13, standard library only) reads the batch from the
single file in `/input`, writes one exact maximum-value line per case to
the matching file in `/output`, and exits immediately with `os._exit`
once the output is written. A stdin/stdout fallback exists for local
testing when `/input` is absent.

## How it works

Per case, in order:

1. **Trivial shapes first.** Unusable items (weight > W, value 0) are
   dropped; if everything usable fits, the answer is the total value.
   When `W >= N * 10^12` every item provably fits, so only the value
   column is even parsed.
2. **Weight compression.** With far more items than capacity, only the
   best `floor(W / w)` items of each weight `w` can appear in a feasible
   set, so the rest are discarded by bucketing (20,000 items at W = 60
   collapse to about 260).
3. **Lagrangian core reduction.** Items are sorted by value/weight; the
   fractional-knapsack upper bound and a greedy lower bound define a
   gap, and every item whose reduced profit `v - lambda*w` exceeds the
   gap is provably in (or out of) every optimum and fixed. What remains
   is a small core — typically 10–25 items even for N = 500 inputs.
4. **Shape-dispatched exact core solver**, chosen by a calibrated cost
   model:
   - branch-and-bound with the fractional bound from prefix sums
     (node-capped, with exact fallback) when efficiencies are spread;
   - meet-in-the-middle over recursively combined Pareto frontiers;
   - SWAR packed-field DP over capacities, or over values, where one
     Python big-int operation updates every DP cell at once and the
     field width is sized from the fractional upper bound, not the
     total value.
5. **Lean parsing.** One `bytes.split()`, C-speed `map(int, ...)`
   conversion (a single all-token pass for batches of 50+ cases), and
   no imports beyond `os` at startup — everything else is imported
   lazily inside the branch that needs it.

## Verification

- Fuzzed against brute force on 875 cases (random shapes: uncorrelated,
  strongly correlated, huge weights/values, tiny values, duplicates,
  plus hand-made edges: N = 0, W = 0, all too heavy, exact fit, zero
  values, equal items, W = 10^18), with each core solver also checked
  directly; larger cases cross-checked against textbook DP references.
- Benchmarked on locally generated suites mirroring the brief's shapes
  (in-process parse + solve, best of 9, on a throttled shared CPU — the
  grader's machine differs, the relative shape costs are the point):

  | suite | time |
  |---|---|
  | 1,500 small cases | ~14 ms |
  | 15,000 items, all fit (×3 variants) | ~5–8 ms each |
  | N = 20,000, W = 4,000, 250 usable | ~7 ms |
  | 40 mixed-kind cases | ~4 ms |
  | meet-in-the-middle N = 26/28/30 | ~25 ms (correlated case dominates) |
  | correlated N = 150, W = 8,000 | ~0.4 ms |
  | N = 20,000, W = 60 | ~14 ms |
  | 20 practice-like cases | ~3 ms |
  | value-DP 2 × N = 500 | ~2 ms |

  Core reduction is what makes the DP shapes cheap: the practice suite
  drops from ~15 ms of textbook packed DP to ~2–3 ms, the correlated
  case from ~8 ms to under half a millisecond, and the value-DP cases
  from ~23 ms to about 1 ms, because the exact solver only ever sees
  the 10–25 item core.
- Public examples reproduce 220 and 0 / 11; the `/input` → `/output`
  file path was exercised end to end.

## License

MIT — see [LICENSE](LICENSE).
