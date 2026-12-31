# Alignment performance (Dec 2026)

These are the results of the final performance tests in
`docs/plans/gc_issues_plan.md`. They compare the finished code (B, commit
`9626d97`) with the code before the plan's changes (A, `50e5d8c`), and
measure the cost of each new option. Rerun the measurements with
`docs/benchmark_alignment.py` before a release.

## Setup

- **Machine:** an Apple M5 Pro laptop with 64 GB of memory, running Python
  3.14.6, NumPy 2.4.6, SciPy 1.18.0 and Astropy 8.0.1. Every run used
  `processes=1` and `match_workers=1`, except where marked.
- **Measurements:** each configuration ran three times, each time in a new
  process, with `--no-profile`. The tables give the median wall time of
  `fit()` and the median peak resident memory of the process. On this
  machine the peak memory of identical runs varies by about ±15%, so smaller
  differences in memory are noise. Runtime varies by about ±5%.
- **Data sets:**
  - `gaia`: the OB150029 NIRC2 lists aligned to Gaia with
    {class}`~flystar.align.MosaicToRef` and `update_ref_orig=True`.
    `gaiaF` is the same run with `update_ref_orig=False`. A fails on
    `gaia` (list 3 finds no matches) because of the stale-motion bug that
    PR #36 fixes, so A and B are compared on `gaiaF`.
  - `f146`: the Roman F146 stack, a 30″ box of 35 lists,
    {class}`~flystar.align.MosaicSelfRef`, `Fixed` only.
  - `sN`: synthetic {class}`~flystar.align.MosaicSelfRef` mosaics with
    10{sup}`N` stars per list and 35 lists over 5 years. `L5` and
    `L100` change the number of lists, `x20` adds 20 extra float columns,
    and `toref` aligns to the full catalog with
    {class}`~flystar.align.MosaicToRef` and `update_ref_orig=True`.
- **Not run here:** the 10{sup}`6`-star mosaics and the runs on mulab4. The
  GC AO v1 data set was run on dragon; see
  [The Galactic Center AO and speckle data](#gc-v1).
- **Peak memory on macOS:** the peak resident set size overstates what the
  fit needs. macOS leaves freed pages resident until it wants them back, so
  RSS climbs through a fit even though the live data does not. The peak
  physical footprint is the real figure. On `s4` the RSS peak is 1,154 MB
  but the footprint peak is 300 MB (235 MB before the fit); on `s5` they
  are 5,251 MB and 1,680 MB (498 MB before the fit). The ratios in the
  tables below compare like with like, but the absolute RSS values are not
  the memory a run needs.

## Final code against the baseline (B against A)

All options are at their defaults.

| Data set | A time (s) | B time (s) | B / A time | A peak (MB) | B peak (MB) | B / A peak |
|---|---|---|---|---|---|---|
| gaiaF | 0.66 | 0.66 | 1.00 | 274 | 274 | 1.00 |
| f146 | 6.08 | 6.00 | 0.99 | 953 | 816 | 0.86 |
| s4 | 8.30 | 8.17 | 0.98 | 1072 | 1068 | 1.00 |
| s4toref | 8.51 | 8.65 | 1.02 | 1122 | 1089 | 0.97 |
| s4L5 | 0.76 | 0.78 | 1.03 | 379 | 388 | 1.02 |
| s4L100 | 45.2 | 46.0 | 1.02 | 3957 | 3736 | 0.94 |
| s4x20 | 9.83 | 8.70 | 0.88 | 1367 | 1237 | 0.90 |
| s5 | 59.7 | 60.4 | 1.01 | 4922 | 4859 | 0.99 |

B passes the plan's criteria:

- No data set is more than 10% slower or larger in memory.
- On the mosaic with 20 extra columns, B is faster and uses less memory,
  because of item 8.

The cProfile stage times of `s4` and `f146` match within 0.1 s in every
stage. In both versions, `gc.collect()` after each list takes 23% (`s4`)
to 43% (`f146`) of the fit. Removing it would be the largest remaining
saving.

## Carrying only the alignment columns (item 8)

C is B with `keep_columns='all'`, which carries every column through the
iterations as the old code did.

| Data set | Extra columns | C / B time | C / B peak |
|---|---|---|---|
| s4L5x20 | 20 | 1.08 | 1.12 |
| s4x20 | 20 | 1.15 | 1.15 |
| s4L100x20 | 20 | 1.36 | 1.10 |
| s5, 20 extra columns, 35 lists (one run each) | 20 | 1.28 | 1.30 |
| f146 | 4 | 1.04 | 1.13 |

The time saved grows with the number of lists. The memory saved is 10–15% at
10{sup}`4` stars per list and 30% at 10{sup}`5`. On `s5` with 20 extra
columns, the default saves 18 s and 1.8 GB (80 s and 7.7 GB carried, 62 s and
5.9 GB trimmed). The output tables are identical apart from column order.

## Cost of each option (D to J against B)

| Run | Setting | Time / B | Peak / B | Notes |
|---|---|---|---|---|
| D | `keep_ref_orig=True` | 0.98–1.04 | 0.99–1.02 | Within noise. Keeps 0 (`s4toref`) to 247 (`f146`) more rows. |
| E | `final_unmatched` and `final_ambiguous` set to `'new_row'` | 1.05–1.11 | 0.98–2.03 | The memory follows the added rows. On `f146` the final pass adds 13,700 rows (9,916 to 23,591), which doubles the peak. |
| F | a `w` column | 0.99–1.04 | 1.01–1.04 | |
| G | `min_baseline={'Linear': 2.0}` | 0.99–1.07 | 0.96–0.97 | |
| H | `model_selection='bic'`, `model_selection_at='iteration'` | 1.04–1.07 | 1.00–1.02 | The `motion_model_fits` stage grows from 3.2 s to 3.5 s. |
| I | `model_selection='bic'`, `model_selection_at='final'` | 1.00–1.04 | 0.99–1.07 | |
| J | `calc_bootstrap_errors(n_boot=100, calc_vel_in_bootstrap=True)` | 5.0 | 1.46 | 33 s for 100 draws on `s4`. After H, the bootstrap costs the same (1.01×), because it reuses the selection. |

**Parallelism.** With `processes=4` and `match_workers=4`, B takes
0.96× its serial time on `s4` and 0.90× on `s5`. H with the same settings
takes 1.01× and 1.04× the parallel B time, so the new code still runs in
parallel.

**F146 with a `Linear` model.** F146 spans 0.2 days, and B fits only
`Fixed`. Adding `Linear` (`Blin`) fragments the mosaic: 27,373 rows
instead of 9,916, with 2.0× the time and 3.5× the memory. The fitted
velocities extrapolate badly over such a short span, so later lists fail to
match. Results with `Linear` added:

- `min_baseline={'Linear': 0.1}` (days) restores 10,178 rows, at 0.60× the
  time and 0.33× the memory of `Blin`.
- `model_selection='bic'` doesn't help: 26,877 rows. The first iteration
  runs before any comparison, so the per-list updates there use the count
  rule.

## Differences in output (B against A)

The data sets were run at each commit from A to B and the outputs diffed in
order. Every difference comes from a decided change:

- **PR #36 (`5fbbcba`): stale motion after single-epoch refits.** This
  makes nearly all the change on the synthetic sets:
  - almost every row's position and motion change, by a median of 0.012 in
    `x0`/`y0` (p99 0.04; per-epoch errors are 0.005);
  - 38–42 stars change from `Linear` to `Fixed`;
  - about 100 more rows.

  On `s4toref`, whose catalog is the true frame, the new output is much
  closer to the truth. The median velocity error drops from 0.0092 to 0.0008
  (the true velocities scatter by 0.01), and the median position error at
  the last epoch drops from 0.046 to 0.0027. On `s4`, with the frame's
  common motion removed, the median velocity error drops from 0.0023 to
  0.0007. On `f146`, which fits `Fixed` only, the output doesn't change.
- **Item 6 (`0e1b6b8`): unique names.** Rows added during the run whose
  names collided are renamed with `_<n>`. This renames 4–5 rows on the
  synthetic sets and removes all 362 repeated names on `f146`.
- **Item 9 (`c8851b6`):** adds the new column `motion_model_from_ref`.
- **Item 4 (`19fa983`):** with the `'footprint'` default (at the time) for
  {class}`~flystar.align.MosaicToRef`, keeps 4 catalog rows on `s4toref`
  that the cleanup used to remove.
- **No change with defaults:** items 5 and 7 on these data sets, and items 1,
  3, 2 and 8.

(gc-v1)=
## The Galactic Center AO and speckle data (v1)

The GC project's v1 driver (`scripts/ao_flystar_toref_v1.py` in the GC
astrometry repository), run unchanged with the code under test on its path.
It aligns 100 starlists (26 speckle, 74 NIRC2) to `label_abs.dat` (4,585
rows, 33 of them `Orbit` rows held fixed) with
{class}`~flystar.align.MosaicToRef`, `update_ref_orig=False`,
`use_ref_new=False`, `matching='chi2'`, name matching, three iterations and
an order-2 `PolyTransform`.

**Machine.** dragon: Intel Xeon W-3245 (16 cores), 192 GB, Python 3.14.6,
NumPy 2.5.1, SciPy 1.18.0, Astropy 8.0.1. Another user's jobs held 24 of
the 32 threads, and the load average rose from 20 to 60 during the runs,
so absolute times vary by up to 2×. The runs alternated A, B and C, and only
runs from the same round are compared.

| Round | A fit (s) | B fit (s) | C fit (s) |
|---|---|---|---|
| 1 | 165 | 170 | 206 |
| 2 | 296 | 300 | 302 |
| 3 | 295 | 306 | 303 |

- B is within 3% of A in rounds 2 and 3. Round 1 ran while the load was
  changing.
- The peak physical footprint is 652–669 MB for A and 661–680 MB for B. The
  peak RSS is 3.0–4.7 GB for both.
- C (`keep_columns='all'`) gives the same table as B, and takes the same time
  within the noise: the AO lists have few columns beyond the ones the
  alignment uses.
- The bootstrap with 100 draws (`calc_vel_in_bootstrap=True`) takes 657 s
  with A and 648 s with B.
- Repeated runs of the same code give identical tables.

**Output.** A reproduces the production v1 catalog (made with `fc417f9`)
exactly. From A to B:

- **Item 4 (`'footprint'`):** 141 more `label_abs` rows are kept (2,152
  against 2,011). 134 of them are never detected; the driver's list-error
  refit labels these `Empty`.
- **Item 7 (same-name preference):** 52 `label_abs` stars gain detections
  that A had put on added rows (S2-189 goes from 5 detections to 15). Their
  catalog values do not change, since `update_ref_orig=False`. The driver's
  refit from the transformed positions moves them by a median of 0.5–1.2 mas
  in position and 0.5–0.9 mas/yr in velocity, and by at most 16 mas.
- **Item 6 (unique names):** rows sharing a name drop from 43 to 0.
- **PR #36:** of the rows added during the run (4,794 in A, 4,755 in B),
  4,344 match within 5 mas at 2015.0, and 4,278 of these are identical.
  About 400 on each side have no counterpart.

**Where the time goes.** Under cProfile, the driver's `iter_callback`
(`ReferenceUpdateTracker`) takes 242 s of the 405 s fit: for each of its 4
calls it predicts the whole table once per distinct catalog `t0` (about
1,800 times), Kepler orbits included. Of FlyStar's own 164 s, `gc.collect()`
takes 34 s (300 calls at 113 ms), the per-list motion updates 37 s, matching
26 s and adding rows 19 s. Without profiling, in the same round:

| Variant of B | Fit (s), two runs |
|---|---|
| as is | 297, 322 |
| `iter_callback=None` | 135, 139 |
| `gc.freeze()` around `fit()` | 282, 286 |

All three give identical tables.
