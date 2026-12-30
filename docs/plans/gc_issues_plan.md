# Plan: FlyStar fixes from the Galactic Center AO analysis

The Galactic Center AO astrometry analysis found seven problems in FlyStar. Lingfeng Wei has two open pull requests against `dev` (#36 and #38) and has proposed a memory and runtime change for large catalogs (item 8). Item 9 is a rule for which motion models `MosaicToRef` reports for reference stars. This plan says what the code does now, what to change, how to test it, and which choices are still open. Line numbers are for `tangent-plane-impl` at `fc417f9`, except where a section names `50e5d8c` (Phase 0, the performance check, and items 8 and 9). "v1" is the analysis run with `update_ref_orig=False`. "v2" is the newer driver.

| # | Issue | Kind | Size | Phase |
|---|---|---|---|---|
| PR #36 | Stale motion after single-epoch refits; Parallax needs 4 epochs | bug fix (Lingfeng) | merge | 0 |
| PR #38 | Merge overlapping tests, remove clutter | tests only (Lingfeng) | merge | 0 |
| 5 | `MosaicToRef` with name matching fails | bug | small | 1 |
| 7 | Same-name candidates no longer prefer original rows (superseded: added rows get a blank `name_key`) | regression | small | 1 |
| 6 | Rows added during a run can share a name | bug | small | 1 |
| 4 | Cleanup deletes reference rows | behavior | medium | 2 |
| 9 | `MosaicToRef` output can carry catalog motion models when `update_ref_orig` is not `False` | behavior | small–medium | 2 |
| 1 | Final re-match drops ambiguous detections | behavior | medium | 2 |
| 3 | Per-list weight column `w` is not implemented | missing feature | medium | 3 |
| 2 | No baseline or information-criterion gate for motion models | missing feature | large | 3 |
| 8 | Alignment carries every starlist column (Lingfeng) | performance | medium | 4 |

Phase 0 brings Lingfeng's two PRs onto `tangent-plane-impl`. Phase 1 fixes bugs. It needs no new options. A performance check comes before Phases 2 and 3. Phase 2 changes which rows end up in the output, so each change needs a decision about its default. Phase 3 adds new features. Phase 4 is longer-term performance work. Final performance testing, at the end of this plan, measures the finished set of changes against today's code.

After each phase, rerun v1 and compare it with the previous run:

- identity statistics: named detections outside the main row of their name, list names on more than one row, and split named java stars;
- per-epoch positions and the velocity comparison with java.

---

## Phase 0: Lingfeng's pull requests

Both PRs target `dev`. `tangent-plane-impl` is `dev` plus 16 commits, and both PRs branch from the current `dev` tip. Each one merges into `tangent-plane-impl` without conflicts, and they merge with each other (#38 says so too). With both merged into `tangent-plane-impl`, the suite gives 241 passed and 1 failed. The failure is `test_mosaic_fit_with_name_match[MosaicToRef]`, which is item 5 and fails without the PRs too.

**Order.** Review and merge #36 and #38 into `dev`, then merge `dev` into `tangent-plane-impl`. Rerun v1 after Phase 0 and use that run as the baseline for Phase 1, so that #36's output changes are not counted as Phase 1 changes.

### PR #36: stale motion after single-epoch refits; Parallax needs 4 epochs

**What it changes.**

- **Single-epoch refits.** `update_ref_table_aggregates` sends stars with at most one valid epoch to the fast path, `combine_lists_xym`. That path sets `x0`, `y0` and `m0` but leaves the motion model, `t0` and the motion parameters from an earlier fit, so `predict_positions` moves the star with its old velocity. With clustered epochs, such stars stop matching and split into several rows: on OB150211 pass 1, `dev` keeps 4–9 stars in at least 6 of 12 epochs, against about 200 with the PR. The PR makes those stars `Fixed`, with NaN motion parameters and infinite errors, as FlyStar did before `cea7916`. Models with `demote` other than `'always'` (`Orbit`) are left alone. Only rows being refit are touched (`need_update = ~keep_orig`), so frozen catalog rows keep their values.
- **`MotionModel.min_epochs`.** A class attribute, with a `required_epochs()` method that returns `max(min_epochs, n_params)`. Model selection in `fit_motion_models` uses it in place of `n_params`. `Parallax.min_epochs = 4`, because 3 epochs in one season cannot separate parallax from proper motion. The setting is per session, not per run (the PR dropped a per-run argument).
- **Bootstrap.** Each velocity-bootstrap draw now needs `required_epochs()` distinct epochs, capped at the number of epochs.
- **Tests.** Adds `test_refit_from_one_epoch_drops_stale_motion` and `test_parallax_min_epochs`. Adjusts `test_mosaic_fit_and_fixed_orbit_with_update_ref_orig`.

**Effect on v1.** Rows refit from one epoch, and stars with `Parallax` on 3 epochs, change model. Frozen `ref_orig` rows don't. v1 output may change, hence the new baseline.

**Effect on this plan.** Item 2 builds on `required_epochs()`, and its step 3 is mostly settled; see item 2. Item 4 gains an interaction; see item 4.

**Decided.**

- `Parallax.min_epochs = 4` is the default.
- `min_epochs` is a per-run argument, like item 2's `min_baseline`. The class attribute stays as the default for a run that does not pass it. The PR as it stands is class-attribute only: its commit `969354f` had a per-run argument and `1741b8e` removed it. Ask Lingfeng to bring the per-run argument back before merging. If #36 merges first, add the argument with item 2.

### PR #38: merge overlapping tests, remove clutter

Tests only. It merges five overlapping tests, removes the empty `test_example.py`, a test whose body was all comments, unused helpers and plots, and makes the `make_fake_starlists_*` generators write to pytest's `tmp_path` rather than `flystar/tests/test_data`.

**Effect on this plan.** It removes `test_original_orbit_held_when_update_ref_orig_is_false`, which this plan doesn't use. The tests this plan names (`test_mosaic_fit_with_name_match`, `test_zero_detection_frozen_orbit_is_unchanged_then_dropped`) survive. New tests in this plan should follow its conventions: files in `tmp_path`, no plots or prints.

---

## Phase 1

### 5. `MosaicToRef` with name matching fails

**Now.** `MosaicSelfRef.fit` builds the `name_key` column before its iteration loop (`align.py:836`). `MosaicToRef.fit` overrides `fit` and builds `self.ref_table` at `align.py:3532` without that step. The matching calls read `ref_table['name_key']`, so the first starlist raises `KeyError: 'name_key'`. `match_lists` does build the column (`align.py:2254`), but it runs only after the loop.

**Change.** Move the two lines into a helper method that both `fit` methods call right after they build `ref_table`. A shared helper means a future override cannot leave the step out again. Once this is fixed, the analysis driver no longer needs to add the column itself.

**Tests.** `test_mosaic_fit_with_name_match` in `flystar/tests/test_name_match.py` is committed (`a787cf5`). It runs both classes with `name_match=True`. One star is moved beyond `dr_tol` but stays inside `name_match_dr_tol`. The test checks that `name_key` exists, that this star is one row detected in every epoch, and, as a control, that without name matching the star splits into two rows. It fails on the `MosaicToRef` case now and passes with the fix.

### 7. Same-name candidates prefer original rows again

**Now.** `match.same_name_candidates` (`match.py:476`) takes the nearest candidate that qualifies. All three call sites in `align.py` pass `name_key` as `names2`. In `name_key`, an original reference row and the rows added during the run share the plain name by design (`set_name_keys`). Commits `35300f9` and `62d4ba9` removed `name_prefer2` because "the reference list has unique names". That is true of `name`, but not of `name_key`, which is the column being matched. The `match.match` docstring still says "preferred rows first" (`match.py:884`).

**Change.**

- Restore `prefer2` in `same_name_candidates`: among qualifying candidates, preferred rows win, and the nearest wins after that.
- Restore `name_prefer2` in `match.match`, `match_chi2` and `match_name_override`.
- Pass `ref_table['ref_orig']` from the three call sites in `align.py`. Subset it with `_use` at the transform-star call site, the same way as `names2`.
- Keep the duplicate-name check in `MosaicToRef.__init__`.

Reverting `62d4ba9` and the `align.py` half of `35300f9` gets most of the way there.

**Evidence.** In a diagnostic v1 run with the preference restored, the identity statistics match the first FlyStar version: 235 named detections outside the main row of their name (543 without the preference), 105 list names on more than one row (99), and 340 split named java stars (334). Per-epoch positions change by at most 0.001 mas, and the velocity comparison with java by at most 0.0002 mas/yr. The second pass is unaffected.

**Tests.** A list star's name is carried by an original row and by a nearer added row, both inside `name_match_dr_tol`. The star must pair with the original row in `override` and `tiebreak` modes, under both `legacy` and `chi2` matching. Add one case that goes through a `Mosaic*Ref.fit`.

**Decided.** The preference is always on when name matching is on. There is no option to turn it off. That was the behavior before the removal.

**Superseded (2026-12-30).** The preference was replaced by removing its cause. `set_name_keys` now gives an added row a blank `name_key` when another row already holds that name, or when the name occurs twice among the rows added together. Each name is then the key of at most one row, so name matching never has to choose, and `name_prefer2` was removed from `match.py` and `align.py`. One case differs from the preference: when the original row is outside `name_match_dr_tol` and the added row is inside, the star is now matched by position, not to the added row by name.

### 6. Rows added during a run get unique names

**Now.** `update_old_and_new_names` (`align.py:5567`) names an added row `"<list index:3d>_<name>"`. In every iteration, each detection that fails to match becomes a new row (`add_rows_for_new_stars`, `align.py:1895`). A detection can create a row in one iteration and fail to match that row in the next. The likely cause is that it is ambiguous; see item 1. The detection then gets a second row with the same name. The first row stays as long as another list detected it. In v1, 41 names are on more than one row. `MosaicToRef.__init__` rejects a reference list with duplicate names (`align.py:3338`), so FlyStar output cannot be fed back in as a reference list.

**Change.**

- **(a)** Make new names unique. If a new name already exists in the table, or occurs twice in the same batch, add a numeric suffix. Names that don't collide stay exactly as they are now. `name_key` comes from the starlist names (`set_name_keys`), so name matching is unaffected. The v2 driver then no longer needs to rename rows.
- **(b)** The root cause is that ambiguous detections become new rows in every iteration. That is handled by the ambiguity policy in item 1.

**Tests.** Build a case in which one detection is added in two iterations. Check that every name in `ref_table` is unique, and that the output can be passed straight to `MosaicToRef` as the reference list.

**Decided.** On collision, append `_<n>`: `"  3_S0-2"` becomes `"  3_S0-2_1"`, then `"  3_S0-2_2"`. The list-index prefix keeps its current padding (`f"{list_index:3d}_"`). Names that don't collide don't change.

**Notes on the format.**

- A suffixed name can't be told apart, by parsing alone, from an added row whose starlist name really ends in `_1` (for example `star_1`). The analysis should take identity from `name_key` or `idx_in_list`, not by parsing `name`.
- `ref_name_keys` strips only the leading `"<n>_"` prefix (`_NEW_ROW_PREFIX`, `align.py:5679`), so a suffixed name would get the key `"S0-2_1"`. That is safe because, once item 5 is fixed, `name_key` is built before any row is added, and added rows get their key from the starlist name through `set_name_keys`. Add an assertion that `ref_name_keys` is never called on a table that already has added rows.

---

## Performance check before Phases 2 and 3

Before implementing Phase 2 or 3, measure how three changes affect runtime and memory: keeping reference rows (item 4), the baseline gate (item 2, step 1) and the information criterion (item 2, step 2). The defaults for these options, and whether each goes ahead, are decided from the results.

### Where the cost would come from

Line numbers in this section are for `50e5d8c`.

- **Baseline gate.** It computes one time span per star from the 2D `t` column and the validity mask. That is a vectorized operation over stars × lists, and should cost little compared with the fits. The indirect effect could go either way. Demoted stars get cheaper fits, but their predicted positions change, so matching and the number of rows can change.
- **Information criterion.** Each star with more than one candidate model is fit once per candidate: about 2–3× the model-fitting time. `update_ref_table_aggregates` runs after every list in `match_and_transform` (`align.py:1436`), so model fitting runs N_lists × iters + 1 times per alignment, plus once per bootstrap draw (`align.py:2753`). The multiplier applies to every one of those calls. The total depends on what share of the runtime model fitting is now, which nobody has measured.
  - **Decided:** inside the loop, use the count rule, and compare models only once per iteration (after the last list) or only in the final pass. See item 2, step 2. That cuts the comparisons per alignment to iters + 1 or 1. What remains to measure is the cost of each variant, and whether `'iteration'` changes the matching enough to justify its extra comparisons.
- **Keeping reference rows.** The per-row work is small: the catalog values are restored through `keep_orig`. But every kept row stays in the table, and every row is matched against for each list, copied each time the table grows, and reset each iteration. The cost grows with the number of reference rows that are removed today.
  - With `update_ref_orig=False` (v1), only rows no list ever detects are removed. Their number is the extra table size.
  - For `MosaicToRef` against a catalog that covers more sky than the lists (Gaia around a JWST footprint), most catalog rows are never detected. Today they are removed after the first iteration; keeping them could multiply the table size.
  - Mitigation to measure: keep only `ref_orig` rows inside the union of the list footprints (`starlist_vertices`, `reflist_polygon`).

### How to measure

Run on three data sets: v1, a `MosaicToRef` run against Gaia, and a large synthetic mosaic (for example 35 lists of 10⁵ stars).

1. **Baseline profile, after Phases 0 and 1.** Record wall time and peak memory (peak RSS). Use cProfile to split the time into:
   - matching,
   - transformation fits,
   - motion-model fits (`update_ref_table_aggregates`),
   - table growth and copying (`add_starlist`, `add_rows_for_new_stars`, `copy_over_values`),
   - the final pass,
   - the bootstrap.
2. **Estimates before writing the features.**
   - Information criterion: on a finished `ref_table`, time one `fit_motion_models` call per candidate model (forced through `motion_model_input`) against one normal call. That gives the cost of one comparison. Multiply it by iters + 1 for `'iteration'` and by 1 for `'final'`, and compare with the total runtime from step 1.
   - Baseline gate: time computing the per-star time span on the same table.
   - Keeping reference rows: count the `ref_orig` rows removed in each iteration. On a scratch branch, rerun with the removal turned off and time it. Repeat with the footprint restriction.
3. **After implementing.** Repeat step 1 with each option on and off, one at a time, and run the information criterion with both `'iteration'` and `'final'`. For those two runs, also compare the identity statistics and the velocity comparison with java, to see whether the feedback into matching changes the result.

### Report

For each data set, record the runtime, peak memory and number of output rows, with each option on and off, and the share of runtime per stage from step 1. Put the table in this plan. Use it to decide item 4's default and the `model_selection_at` default, and whether the information criterion and the baseline gate go ahead at all. (Their defaults are decided already: off.)

### Results (2026-12-17)

**Setup.**

- Code: `tangent-plane-impl` at `0e1b6b8`: Phase 1 done, Phase 0 (PRs #36, #38) not yet merged.
- Machine: the laptop, one process, `match_workers=1`.
- Method: `docs/benchmark_alignment.py`, one run per configuration, under cProfile. The profiler adds some overhead, and the stages overlap, so their shares don't sum to 100%.
- Data sets:
  - Roman F146: the commissioning `stack_align.py` settings, 35 lists, `Fixed` motion model, with 30″ and 60″ boxes.
  - Synthetic: 35 lists over 5 years, moving stars, `Fixed` and `Linear` models, 2 iterations.
  - Synthetic `MosaicToRef`: against a `Linear` catalog covering 4× the lists' area, `update_ref_orig=False`.
- Not run here: GC v1 (its data isn't on the laptop). The repo's Gaia example is too small to time (570 rows, under 1 s).

**Baseline (Phase 1 code).**

| Data set | Stars per list | Fit (s) | Peak RSS (GB) | Output rows | Table (MB) | Largest stages |
|---|---|---|---|---|---|---|
| F146, 30″ box | ~3,000 | 7.3 | 0.89 | 9,916 | 48 | `gc.collect` 44%, motion-model fits 17%, matching 10% |
| F146, 60″ box | ~11,500 | 16.9 | 3.18 | 41,862 | 202 | motion-model fits 32%, matching 19%, `gc.collect` 19% |
| Synthetic `MosaicSelfRef` | 10⁴ | 9.2 | 1.12 | 16,160 | 68 | motion-model fits 34%, `gc.collect` 23%, matching 19% |
| Synthetic `MosaicSelfRef` | 10⁵ | 61.7 | 4.84 | 161,671 | 678 | motion-model fits 43%, matching 32%, table growth 10% |
| Synthetic `MosaicToRef` | 10⁴ | 9.4 | 2.08 | 16,117 | 68 | `gc.collect` 24%, matching 21%, motion-model fits 18% |

The aggregate step (and its motion-model fit) runs 71 times in a 35-list, 2-iteration run (N_lists × iters + 1), and 106 times in the 3-iteration F146 run.

**Information criterion (item 2).** These times are from `estimate`, on the finished synthetic tables:

- **One comparison.** One count-rule fit takes 0.040 s (10⁴ table) and 0.40 s (10⁵ table). A comparison, fitting `Fixed` and `Linear` separately, takes 2.0–2.2× as long, so each comparison adds about 0.05 s or 0.39 s.
- **`'iteration'`** (3 comparisons in a 2-iteration run): +0.15 s on 9.2 s (+1.6%), and +1.2 s on 61.7 s (+1.9%).
- **`'final'`** (1 comparison): +0.05 s (+0.5%), and +0.4 s (+0.6%).
- **For reference, a comparison after every list** (71): +3.5 s (+38%), and +28 s (+45%). Restricting comparisons to selection points is what makes the criterion affordable.

**Baseline gate (item 2).** The per-star time span takes 0.8 ms (10⁴ rows) and 10 ms (10⁵ rows). Even computed in every one of the 71 fits, that is 0.7 s on 61.7 s (about 1%).

**Keeping reference rows (item 4).** On the synthetic `MosaicToRef` run, which emulates the item 4 cleanup without the catalog-value restore:

| Variant | Fit (s) | Peak RSS (GB) | Output rows | Table (MB) |
|---|---|---|---|---|
| Off (today) | 9.4 | 2.08 | 16,117 | 68 |
| Keep all `ref_orig` rows | 11.2 (+19%) | 2.18 (+5%) | 46,158 (2.9×) | 196 (2.9×) |
| Keep `ref_orig` rows inside the lists' footprint | 9.1 (±0%) | 2.03 (±0%) | 16,168 | 68 |

The catalog has 30,000 stars outside the lists' field. Each of the three cleanups removes them today, and "keep all" carries every one of them through all matching and table growth. Inside the footprint, only 149 reference rows would have been removed. Those are the rows item 4 is about, and keeping them costs nothing measurable.

**Findings outside the plan.**

- **`gc.collect()` after every list** (`align.py:1466`, "clean up memory after each iteration"). It takes about 30 ms per call, whatever the data size, so 2–3 s per run: 44% of the F146 30″ run, 19% of the 60″ run, 4% of the 10⁵ run.
- **Peak memory is 5–19× the output table:** 3.2 GB for a 202 MB table (F146 60″) and 4.8 GB for a 678 MB table (10⁵ synthetic). Item 8 removes the extra columns, but most of the peak is elsewhere, probably the per-list copies of the reference list and starlists. A memory profile would say where.

**Conclusions.**

- **Item 4:** restricting kept reference rows to the lists' footprint costs nothing, while keeping every row costs +19% runtime and 2.9× the rows when the catalog covers 4× the field. Recommended: build the footprint restriction into item 4, and turn the option on for `MosaicToRef`.
- **Item 2, `model_selection_at`:** `'iteration'` costs about 2%, and `'final'` about 0.5%. Recommended default: `'iteration'`.
- **Item 2 overall:** the criterion and the baseline gate both cost little at selection points. Recommended: go ahead with both, off by default as decided.

---

## Phase 2

### 4. Cleanup keeps reference rows

**Now.** After each iteration and after the final pass, every row with `n_detect == 0` is removed, including rows from the reference catalog (`ref_orig`). This happens in `MosaicToRef.fit` at `align.py:3571` and `align.py:3608`, and in `MosaicSelfRef.fit` at `align.py:871` and `align.py:909`. A commented-out `& (ref_orig == False)` at those lines shows that exempting reference rows was once considered.

The damage depends on `update_ref_orig`:

- With `True` or `'periter'`, a reference row can be refit to bad detections and move off its star. It then matches nothing in the next iteration and is deleted.
- With `False`, as in v1, the row keeps its catalog values, so only a row that no list ever detects is dropped.

`test_zero_detection_frozen_orbit_is_unchanged_then_dropped` (`test_align.py:2789`) currently asserts that a never-detected reference row is dropped.

**Interaction with PR #36.** Under `update_ref_orig=True` or `'periter'`, a `ref_orig` row detected in only one epoch now becomes `Fixed` at that detection and loses its catalog motion. For a catalog with real proper motions (Gaia), that is a weaker state than the catalog itself. The PR's first version kept the catalog motion and shifted `x0`/`y0` onto the new position instead. Lingfeng dropped that because, in a self-referenced loop, it let a smooth pattern in the motions grow each iteration until the loop stopped converging (Westerlund 1 pass 3). So any exception for `ref_orig` rows should be limited to `MosaicToRef` against an external catalog, and should be tested for convergence across iterations.

**Change.**

1. Add a new option, named for example `keep_ref_orig`. When it is on, the cleanup never removes `ref_orig` rows.
2. During the iterations, a kept reference row with zero detections gets its catalog values back (position and motion-model parameters). The next iteration then matches against the catalog, not against the bad refit. `update_ref_table_aggregates` already restores catalog values through `keep_orig`; the cleanup should reuse that path rather than keep a second copy.
3. In the final catalog, a kept row with zero detections has `n_detect = 0`. Its motion model follows item 9: the catalog values with `update_ref_orig=False`; otherwise `Empty`, with NaN parameters and infinite errors.
4. In every mode, record the removed rows, so that no deletion is silent. (As built: names on `self.removed_rows`, one entry per cleanup, and counts in `ref_table.meta`. Names in meta would grow with every junk row of a large run.)

**Tests.**

- Under `update_ref_orig=True`, a reference star is pulled off its position by a wrong match. With the option on, it survives the iterations with its catalog values, and comes out of the final pass as `Empty` with `n_detect = 0`. With the option off it is dropped, as now.
- Under `update_ref_orig=False`, a never-detected reference star kept by the option comes out with its catalog values.
- Parametrize the zero-detection orbit test over both settings of the option.

**Decided.** A `ref_orig` row with one detection doesn't keep its catalog motion unless `update_ref_orig=False`. That is the PR #36 behavior, and it follows from item 9.

**Decided (after the performance check).** `keep_ref_orig` takes `False`, `'footprint'` or `True`. `'footprint'` keeps only the `ref_orig` rows inside the lists' footprint: the union of the convex hulls of each list's transformed detections. That costs nothing measurable, while `True` costs +19% runtime and 2.9× the rows against a catalog covering 4× the field. Defaults: `'footprint'` for `MosaicToRef`; `False` for `MosaicSelfRef`, whose reference rows come from one of its own lists.

### 9. `MosaicToRef`: catalog motion models reach the output only with `update_ref_orig=False`

**Decided rule.** In the final catalog of a `MosaicToRef` run, a reference row's motion model and its parameters come from the reference catalog only when `update_ref_orig=False`, or when the star is frozen (`update_ref_motion=False`). With `True`, `'periter'` or `'atend'`, each other reference row's output model is whatever FlyStar fits to the lists' detections, and nothing of the catalog's motion model is carried into the final catalog. During the iterations, catalog values can still be used to predict positions for matching, as now.

**Now.** With `update_ref_orig` not `False`, the final pass refits every row (`keep_orig=None`, `align.py:3650` at `50e5d8c`). Even so, catalog motion can reach the output in four ways:

1. **Frozen rows.** Rows that `motion_model.frozen_motion_mask` flags (`update_ref_motion=False`) are added to `keep_orig` on every pass, and their catalog values are restored (`align.py:2039` at `50e5d8c`).
2. **Held models.** A model whose `demote` is `'never'` or `'on-missing-init'` (`Orbit`) keeps the star's catalog elements when the star has too few epochs, and the fit is skipped (`keep_model_mask`; the fast path excludes these rows, `align.py:2132` at `50e5d8c`).

   For `Orbit` this is the only case where the catalog elements are held without a freeze. An `Orbit` row that is not frozen is fit: `Orbit.run_fit` (`motion_model.py:2748`) solves for the six elements, starting from the catalog values. It does that whenever `update_ref_orig` refits original rows and the star has at least `n_params` epochs. `Orbit.n_params` is 6 in the code; `orbit_motion_model_plan.md` (decision 3) says 3. `attach_orbits` (`orbits.py`) sets `motion_model_input='Orbit'` but not `update_ref_motion`, so attached orbits can be fit by default. Under `update_ref_orig=False` they are held, as original rows. The orbit plan's `fixed_motion_models` and `fit_motion` were never built; the freeze is the `update_ref_motion` column. Comments at `align.py:2037`, `align.py:3414` and `orbits.py:511` still mention `fit_motion`.
3. **Single-epoch rows.** These kept stale catalog motion; PR #36 fixes that. They become `Fixed` with NaN motion parameters.
4. **Item 4 as first planned.** Kept zero-detection rows would have gone into the output restored to their catalog values. Item 4 now follows this rule.

A `motion_model_input` column in the catalog is a request to the fit (a ceiling), not an output model, and it stays a request.

**Change.**

- In the final pass of `MosaicToRef.fit`, when `update_ref_orig` is not `False`, fit the `ref_orig` rows with no catalog carry-over:
  - Held models (way 2): a reference row with too few epochs for its held model is demoted, as with `demote='always'`, to the most complex model its detections support.
  - Zero-detection rows kept by item 4 (way 4): `Empty`, with NaN parameters and infinite errors.
  - Single-epoch rows (way 3): covered by PR #36.
  - Frozen rows (way 1): unchanged. They keep their catalog motion model and parameters in every mode (decided).
- Add a boolean column, `motion_model_from_ref`, that is True where a row's output motion model is the catalog's. It is True only for original rows under `update_ref_orig=False`, and for frozen rows.
- Document the rule in the `update_ref_orig` docstring of `MosaicToRef`.

**Tests.** Use a catalog with real (Gaia-like) `Linear` motions, and run `update_ref_orig` in `True`, `'periter'`, `'atend'` and `False`:

- A star detected in many epochs: its output `vx` comes from the fit for every value except `False`, where it is the catalog's.
- A star detected once: `Fixed` with NaN `vx`, except under `False`.
- An `Orbit` star with too few epochs: under any value other than `False`, it does not come out as `Orbit` with the catalog elements.
- A never-detected star kept by item 4: `Empty`, except under `False`.
- A frozen star (`update_ref_motion=False`), `Linear` or `Orbit`, keeps its catalog motion model and parameters under all four values, with `motion_model_from_ref` True.
- `motion_model_from_ref` is True exactly on the rows that carry catalog motion.
- Update `test_update_ref_orig_holds_or_refits_around_a_frozen_orbit`, `test_mosaic_fit_and_fixed_orbit_with_update_ref_orig` and `test_zero_detection_frozen_orbit_is_unchanged_then_dropped` to match the frozen-row decision.

**Decided: per-star freezes.** Stars with `update_ref_motion=False` keep their frozen motion models in every mode, as the per-star version of `update_ref_orig=False`, and `motion_model_from_ref` marks them. Held `Orbit` models (way 2) follow the rule. To keep a catalog orbit, such as S0-2's, freeze that star explicitly.

**Decided: orbit fitting stays as it is.** `attach_orbits` does not change; it still sets only `motion_model_input='Orbit'`, so attached orbits can be fit. The GC driver sets `update_ref_motion=False` on its orbit stars to hold them to the input elements. Any run with `update_ref_orig` other than `False` that does not freeze its orbit stars will fit them, and under this rule will demote those with too few epochs.

### 1. Final re-match: nothing dropped silently

**Now.** `match_lists` (`align.py:2228`) copies only the matched pairs (`copy_over_values`, `align.py:2291`). It discards unmatched and ambiguous detections, and reports them only in verbose output. The iteration loop does the opposite: `add_rows_for_new_stars` turns every unmatched detection into a new row, ambiguous ones included. That is how item 6 arises.

`match.match` already knows which stars were ambiguous, but it returns only the pairs:

- `chi2` matching: `contested` (`match.py:684`);
- `legacy` matching: `amb1` (`match.py:977`), plus the duplicate claims it drops as confused.

**Change.**

1. **Match status.** Give `match.match` a `return_status=False` argument. When it is `True`, also return one status per catalog-1 star: matched, ambiguous, or no candidate. The default return is unchanged.
2. **Record what is dropped.** In `match_lists`, record every dropped detection: list index, index in the list, name, `x`, `y`, `m` and reason. Keep the record on the object, for example as `self.dropped_detections`, and put the per-list counts in `ref_table.meta`.
3. **Final-pass options (decided).** Add `final_unmatched` and `final_ambiguous` to `MosaicSelfRef` and `MosaicToRef`. Each is `'drop'` (the default, today's behavior) or `'new_row'`.
   - **Same path as the loop.** New rows in the final pass go through the same code as in the loop: `add_rows_for_new_stars`, then `update_old_and_new_names` (with item 6's unique names), then `set_name_keys`.
   - **Add rows list by list.** Add them inside the per-list loop of `match_lists`, right after that list's `copy_over_values`, not after all lists. `match_lists` predicts reference positions from `ref_table` for each list (`align.py:2322` at `50e5d8c`), so a row added for one list is there for every later list to match. A star found in several lists then gets one row, not one row per list.
   - **Then aggregate.** `update_ref_table_aggregates` runs after all lists, as now. A new row starts at the transformed position of its first detection, and the aggregate step averages or fits it like any other row. A row seen once comes out `Fixed` (see PR #36).
   - **What `'new_row'` for ambiguous detections means.** The detection had more than one plausible row, so its new row is by construction a possible split of an existing star. Mark these rows in a boolean column, `from_ambiguous`, so the analysis can find them.
   - The record of step 2 lists only the detections still dropped. Rows created in the final pass are counted in `ref_table.meta`, per list and by reason (`unmatched`, `ambiguous`).
4. **Loop option (decided).** Add an `ambiguous` option for the iteration loop, `'new_row'` or `'drop'`. The default is `'new_row'`, which reproduces today's behavior. With `'drop'`, ambiguous detections no longer create the duplicate rows of item 6. Unmatched detections in the loop always become new rows, as now; that is how the loop finds stars missing from the reference.
5. **Documentation.** Document all three options and the match status:
   - **Docstrings.**
     - `MosaicSelfRef` and `MosaicToRef`: the `ambiguous`, `final_unmatched` and `final_ambiguous` parameters, with what each mode does and when to use it.
     - `match_lists`: the per-list row additions.
     - `match.match`, `match_chi2` and `match_legacy`: `return_status` and the status values.
     - The `from_ambiguous` column and the `ref_table.meta` counts, in the output description.
   - **`docs/alignment.rst`.** A new subsection under "Matching", "Unmatched and ambiguous detections". It covers:
     - what happens to each kind of detection in the loop and in the final pass, under each mode, with a short table;
     - how to read the drop record and the counts.

     Also update the `'legacy'` paragraph, which says a discarded star "becomes a duplicate reference row" (`alignment.rst:491`), to point to `ambiguous='drop'`.
   - **`CHANGES.rst`.** Under Unreleased: the three options, their defaults (today's behavior), the new column, the meta counts and `return_status`.

**Tests.**

- Two close stars, so that one detection is ambiguous. By default it is dropped in the final pass and recorded with reason `ambiguous`. With `final_ambiguous='new_row'` it becomes a row with `from_ambiguous` True.
- A star that is absent from the reference and detected only in the final pass, in two lists. With `final_unmatched='new_row'` it is one row with `n_detect = 2`, not two rows. With `'drop'` it is recorded twice as `unmatched`.
- New rows from the final pass have unique names (item 6) and a `name_key`.
- With `ambiguous='drop'` in the loop, an ambiguous detection no longer makes a row. (As built: the test uses a detection midway between two reference rows. The item 6 test case is not ambiguous: its second row comes from a detection beyond `dr_tol`, which is unmatched, so `ambiguous='drop'` does not change it.)
- The recorded counts agree with `n_detect`.
- With all options at their defaults, the output is identical to today's.

**Decided.** `'new_row'` is available for both ambiguous and unmatched detections in the final pass. All defaults reproduce today's behavior: `final_unmatched='drop'`, `final_ambiguous='drop'`, `ambiguous='new_row'`.

---

## Phase 3

### 3. Per-list weight column `w`

**Now.** The docstrings of both classes (`align.py:161-169`, `align.py:2917-2925`) say the transformation weights are `star_list['w'] * ref_list['w'] * keyword weight`. In fact `get_weights_for_lists` (`align.py:2145`) never reads `w`. The column is only renamed and copied into `ref_table` (`align.py:1610`, `align.py:4009`, `align.py:5706`).

A starlist's own `use_in_trans` column is ignored as well. Only `ref_list['use_in_trans']` selects transformation stars: at `align.py:1166` for the initial guess, and at `align.py:1193` for the transform match. That flag is one value per star, the same for every epoch. So the choice of transformation stars for each epoch cannot be made inside FlyStar, which is why the analysis script makes it.

**Change.** Read a per-detection `w >= 0` from each starlist.

- `w == 0` takes a detection out of every step of the transformation:
  - the initial guess,
  - the transform match,
  - outlier rejection,
  - the fit,
  - the bootstrap (`align.py:2603`).
- `w > 0` multiplies the keyword weight.
- A missing column means `w = 1` everywhere.

`w` must survive the `mag_lim` trim (`star_list_orig_trim`). Keep the 2D `w` in `ref_table` next to `used_in_trans`. Correct the docstrings to match.

**Tests.**

- Without a `w` column, the output is identical to now.
- Stars with `w = 0` in one epoch are never `used_in_trans` for that epoch, and moving them does not change that epoch's transformation.
- Non-uniform `w` gives the same transformation as calling `derive_transform` directly with those weights.

**Open decisions.**

- **Decided:** a starlist's `use_in_trans` is an alias for `w` in {0, 1}. A starlist's `use_in_trans == False` means `w = 0`, and `True` means `w = 1`. If a list has both columns, the weight is `w` where `use_in_trans` is True and 0 where it is False. This changes the output of any run whose starlists already carry `use_in_trans`, which is ignored today (`test_use_in_trans_on_input_starlist` checks only that it doesn't crash). Update that test to check the new behavior.
- **Decided:** no reference-side `w`. Reference stars are selected by the reference table's `use_in_trans`, as now.

### 2. Baseline and information-criterion gate for motion models

**Now.** `StarTable.fit_motion_models` (`startables.py:1352-1385`) adopts the most complex model with `n_fit >= n_params`, where `n_fit` is the number of distinct epochs (`startables.py:1349`). PR #36 replaces `n_params` there with `MotionModel.required_epochs()`, which adds a per-model minimum epoch count (`Parallax` needs 4). Neither applies a time-baseline check or a goodness-of-fit comparison. Prediction chooses separately: `motion_model.determine_motion_models` (`motion_model.py:1827`) takes the most complex model whose parameters are all finite. That is safe for demotions inside `fit_motion_models`, which resets every parameter that doesn't belong to a star's new model to NaN (`startables.py:1555-1580`). The one path that skipped the reset was the single-epoch fast path in `update_ref_table_aggregates`, and PR #36 closes it.

**Change.** Both parts are opt-in.

1. **Baseline gate.** Add `min_baseline`, a dict from model name to the shortest time span of a star's valid detections, in the units of `t`, for example `{'Linear': 1.0, 'Acceleration': 4.0}` years. A star below a model's minimum is demoted the same way as a star with too few epochs, and each model's `demote` setting is respected, so a held `Orbit` is unaffected. Implement it next to `required_epochs()` from PR #36, at the same point in model selection, so that the epoch and baseline gates are applied together, and the velocity bootstrap honors both.
2. **Information criterion.** Add `model_selection`, either `'count'` (the current rule) or `'bic'`. With `'bic'`, each star that passes the count and baseline checks for more than one model is fit with each of them. It gets the model with the lowest BIC = χ²_x + χ²_y + k ln(2N), where k is the number of fit parameters and N the number of valid epochs. `motion_model_input` is a ceiling: the BIC can choose a simpler model than the one requested, never a more complex one. `'bic'` requires `xe` and `ye`.

   **When it runs (decided).** The comparison never runs after each list. The per-list updates inside `match_and_transform` always use the count rule. The comparison runs only at selection points, set by a second option, `model_selection_at`:

   - `'iteration'`: after the last list of each iteration (`is_last` in `match_and_transform`, `align.py:1137` at `50e5d8c`), and in the final pass;
   - `'final'`: only in the final pass (the `update_ref_table_aggregates` call after `match_lists`, `align.py:895` and `align.py:3653` at `50e5d8c`).

   Which one is the default is decided by the performance check.

   **Carrying the choice.** Each selection point writes the chosen model to a column, `motion_model_selected`, along with each candidate's BIC. With `'iteration'`, the per-list count-rule fits in the next iteration treat `motion_model_selected` as a ceiling for that star, the same way as `motion_model_input`: the most complex model the epochs support, but no more complex than the selection. Without the ceiling, the next per-list update would overwrite the choice with the count rule, and a once-per-iteration comparison would never reach the matching. With `'final'`, the loop runs on the plain count rule, and the comparison only decides the output models.

   **Not capped by the previous choice.** At each selection point, the comparison considers every model the count, baseline and `motion_model_input` rules allow, not only models up to the previous selection. A star demoted to `Fixed` in one iteration can return to `Linear` when later matches support it.

   **Bootstrap.** The draws reuse each star's final `motion_model_selected` as a ceiling and do not compare models again. PR #36 already makes each draw keep enough distinct epochs for that model. So the bootstrap errors don't include uncertainty in the model choice. Say so in the docstring.

   **Trade-off between the two variants.** `'final'` is cheapest, but during the iterations a star with a spurious `Linear` fit keeps predicting positions with it, and that affects matching. `'iteration'` feeds the choice back into matching from the second iteration on, at the cost of one comparison per iteration.
3. **Make prediction follow the choice.** If both gates live in `fit_motion_models` model selection, a demoted star's higher-order parameters are already reset to NaN there, and prediction follows. With PR #36 merged, that covers the fast path too. What remains is a test that `predict_positions` uses the gated model, not a new mechanism. Switching `infer_positions` to `motion_model_used` is no longer needed for this item.
4. **Pass it through and record it.** Expose both options on `MosaicSelfRef` and `MosaicToRef`, passed through `update_ref_table_aggregates`. Record the chosen model and its BIC in columns.

**Cost.** A comparison fits each candidate model for every star it applies to, so one comparison costs about 2–3× one count-rule fit. Restricting it to selection points reduces the number of comparisons per alignment from N_lists × iters + 1 (plus one per bootstrap draw) to iters + 1 with `'iteration'`, or 1 with `'final'`. With 35 lists and 2 iterations, that is 71 or more down to 3 or 1. The per-list fits keep their current cost.

**Tests.**

- Three epochs within 0.1 yr, with `min_baseline` set for `Linear`: the star gets `Fixed`.
- Real motion over a long baseline, with `'bic'`: the star gets `Linear`.
- A constant position over many epochs, with `'bic'`: the star gets `Fixed`.
- In every case, `predict_positions` uses the chosen model.
- With both options at their defaults, the output is unchanged.
- The comparison runs only at selection points: count the calls with `'iteration'` (iters + 1) and `'final'` (1).
- With `'iteration'`, a star the comparison sets to `Fixed` stays `Fixed` through the next iteration's per-list fits, even though the count rule alone would give it `Linear`.
- A star set to `Fixed` at one selection point gets `Linear` at a later one once its detections support it.
- The bootstrap does not compare models, and each star keeps its selected model in every draw.

**Open decisions.**

- **Decided:** both gates are off by default (`min_baseline=None`, `model_selection='count'`), so current results reproduce.
- **Decided:** the criterion is BIC.
- **Decided:** χ² keeps today's definition: the `chi2_x` and `chi2_y` that the fits already compute, Σ w (residual)² with the fit's own weights. `absolute_sigma` does not change χ²; as today, it only rescales the parameter errors. Note: with `weighting='std'` the weights are 1/xe, not 1/xe², so that χ² is not on the usual scale, and BIC differences between models are not calibrated. Say so in the `model_selection` docstring.
- **Decided:** `min_epochs` and `min_baseline` are per-run arguments on `MosaicSelfRef`, `MosaicToRef` and `StarTable.fit_motion_models`, each a dict from model name to value. For `min_epochs`, the `MotionModel.min_epochs` class attribute is the default for any model the dict leaves out.

---

## Phase 4

### 8. Carry only the alignment columns through the iterations

Proposed by Lingfeng for large JWST and Roman catalogs. FlyCat does this outside FlyStar as a workaround for now.

**Now.** Every column of every starlist goes through the whole alignment, though the alignment reads only a few of them.

- `setup_ref_table_from_starlist` (`align.py:1562`) turns every starlist column into a 2D per-list column of `ref_table`.
- `copy_over_values` (`align.py:4098`) copies every shared column, for every list, in every iteration.
- `add_starlist` (`startables.py:399`, `startables.py:477`) reallocates every 2D column each time a list is added.
- `add_rows_for_new_stars` (`align.py:4209`) grows every column when new stars are added.
- `reset_ref_values` resets every 2D column each iteration.

So memory and time grow with the number of extra columns as well as with stars times lists. The alignment needs only `name`, `x`, `y`, `m`, `xe`, `ye`, `me` and `t` (or `list_time`), plus `w`, `use_in_trans`, `n_detect` (with `inherit_n_detect`), `motion_model_input` and `update_ref_motion` when present. The same idea already replaced the per-list copy of `name` with `idx_in_list`.

**Change.**

1. Before the alignment, split each starlist into the working columns and the rest.
2. Run the alignment on the working columns only.
3. After the final pass, add each extra column to `ref_table` as a 2D column, filled through `idx_in_list`. That column already records each star's row in each list; `names_in_list` (`align.py:5585`) uses it to recover names. Rows where a star was not detected get the column's invalid value, as now.

Extra columns are never transformed, so the output should be identical to the current output, apart from column order.

**Tests.**

- On the A–D test lists and on a synthetic mosaic with extra columns of several types (string, integer, float, and one column present in only some lists), the output is identical with and without trimming.
- Measure peak memory and runtime on a large synthetic mosaic, for example 35 lists of 10⁵ stars with 20 extra columns. Report these numbers; don't assert on them.

**Notes.** `iter_callback` sees `ref_table` during the iterations, so with trimming it would no longer see the extra columns. Item 8 touches the same functions as items 1, 3 and 6 (`copy_over_values`, `add_rows_for_new_stars`), so it comes after them.

**Decided.** On by default. The identical-output test is required before this ships. One behavior does change: an `iter_callback` no longer sees the extra columns during the iterations. Say so in the docstring and in `CHANGES.rst`.

**Results (2026-12-18, laptop, one run each, synthetic `MosaicSelfRef`, 35 lists, 20 extra float columns, `--no-profile`).** Identical output tables in both modes (also checked by the tests).

| Stars per list | `keep_columns='all'` | default (trimmed) |
|---|---|---|
| 10⁴ | 10.4 s, 1.51 GB peak | 9.1 s, 1.35 GB peak |
| 10⁵ | 80.2 s, 7.66 GB peak | 62.5 s, 5.88 GB peak |

With no extra columns the two modes run the same code (the lists are used as they are), and repeated runs vary by about ±15% in peak memory (1.04–1.46 GB at 10⁴), so single-run differences smaller than that are noise. The final performance tests repeat each run three times.

**Decided.** Callers can add working columns with `keep_columns` (a list of names); `keep_columns='all'` carries every column, as before. The final `iter_callback` call (after the final pass) sees the extra columns.

---

## Decided

| # | Decision |
|---|---|
| PR #36 | `Parallax.min_epochs = 4` is the default. |
| PR #36, 2 | `min_epochs` and `min_baseline` are per-run arguments. The `MotionModel.min_epochs` class attribute is the default for any model a run leaves out. Ask Lingfeng to restore the per-run argument in #36. |
| 7 | The original-row preference is always on when name matching is on. There is no option. |
| 6 | Colliding new names get `_<n>`, for example `"  3_S0-2_1"`. Only names that collide change. |
| 3 | A starlist's `use_in_trans` is an alias for `w` in {0, 1}. No reference-side `w`. |
| 2 | The information criterion never runs after each list; the loop uses the count rule. Models are compared only at selection points: after the last list of each iteration and in the final pass (`'iteration'`), or only in the final pass (`'final'`). The choice is a per-star ceiling until the next comparison, and the bootstrap reuses it. |
| 2 | Baseline gate and information criterion are off by default. The criterion is BIC. χ² keeps today's definition (`chi2_x`, `chi2_y`; not rescaled by `absolute_sigma`). |
| 9 | In `MosaicToRef` output, reference rows carry catalog motion models only with `update_ref_orig=False`, or when frozen (`update_ref_motion=False`, kept in every mode). Otherwise the output model comes from the fit. |
| 4 | A one-detection `ref_orig` row doesn't keep catalog motion unless `update_ref_orig=False` (follows from 9). |
| 8 | Carrying only the alignment columns is on by default. |
| 8 | `keep_columns`: `None` (default), a list of extra working columns, or `'all'` to carry every column. |
| 4 | `keep_ref_orig` is `False`, `'footprint'` or `True`; the default is `'footprint'` for `MosaicToRef` and `False` for `MosaicSelfRef`. |
| 2 | `model_selection_at` defaults to `'iteration'` (about +2% runtime). |
| PR #36, 2 | The per-run `min_epochs` argument is added with item 2, not in PR #36. |
| Phase 0 | PRs #36 and #38 are merged into `tangent-plane-impl` (`5fbbcba`, `8d50b43`). The v1 rerun is skipped. |
| 9 | Orbit fitting stays as it is: `attach_orbits` does not freeze orbits. The GC driver freezes its orbit stars (`update_ref_motion=False`). |
| 1 | Final pass: `final_unmatched` and `final_ambiguous` each `'drop'` or `'new_row'`, default `'drop'`. Loop: `ambiguous` `'new_row'` or `'drop'`, default `'new_row'`. All defaults reproduce today's behavior. New modes are documented in the docstrings, `docs/alignment.rst` and `CHANGES.rst`. |

## Decisions needed

None open.

---

## Final performance testing

**Status (2026-12-18).** Run on the laptop against `50e5d8c`, at `9626d97`; results in `docs/benchmark_alignment.md`, costs in each option's docstring, summary in `CHANGES.rst`. B passes both pass criteria. GC v1 (run on dragon, 2026-12-18, at `9b67657`): B within 3% of A in time and footprint; A reproduces the production v1 catalog; the A→B output changes come from items 4, 6, 7 and PR #36; the driver's `iter_callback` takes more than half the fit. Not run: 10⁶-star mosaics and the mulab4 runs. Findings: A fails on the Gaia example with `update_ref_orig=True` (fixed by PR #36); `gc.collect()` takes 23–43% of the fit in both versions; adding `Linear` to F146 (0.2-day span) fragments the mosaic (2.8× the rows) unless `min_baseline` is set.

After all phases, measure the finished code against today's code: runtime, peak memory and table size, with every option at its default and each new option turned on. This reuses the benchmark from the performance check before Phases 2 and 3, and keeps it in the repository so it can be rerun before a release.

### Benchmark script

- Add `docs/benchmark_alignment.py`, next to `docs/benchmark_motion_models.py`. Write it during the performance check before Phases 2 and 3; this section reuses it. It runs one configuration on one data set and writes one row of results: wall time, peak RSS, the time per stage, the size of `ref_table` (rows, columns and `nbytes`), and the number of output rows.
- Time per stage, from cProfile:
  - matching,
  - transformation fits,
  - motion-model fits,
  - table growth and copying,
  - the final pass,
  - the bootstrap.
- Record the machine, the FlyStar commit, the NumPy and SciPy versions, and `processes` / `match_workers`. Run each configuration three times and report the median.

### Baseline

Today's code: `tangent-plane-impl` at `50e5d8c`, before Phase 0. Run it on the same machines as the final code: the laptop, and mulab4 for the large cases.

### Data sets

1. v1 (GC, `update_ref_orig=False`).
2. A `MosaicToRef` run against Gaia, `update_ref_orig=True`.
3. The 35-list F146 set from the commissioning project (30″ box).
4. Synthetic mosaics, for scaling:
   - stars per list: 10⁴, 10⁵ and 10⁶ (10⁶ on mulab4 only);
   - lists: 5, 35 and 100;
   - extra starlist columns: 0 and 20.

   Hold two of these at their middle values while varying the third.

### Configurations

| Run | Settings |
|---|---|
| A | Baseline code, today's settings |
| B | Final code, all defaults |
| C | B with item 8 off (all columns carried) |
| D | B with `keep_ref_orig` on (item 4) |
| E | B with `final_unmatched='new_row'` and `final_ambiguous='new_row'` (item 1) |
| F | B with a `w` column (item 3) |
| G | B with `min_baseline` set (item 2) |
| H | B with `model_selection='bic'`, `model_selection_at='iteration'` |
| I | B with `model_selection='bic'`, `model_selection_at='final'` |
| J | B, then `calc_bootstrap_errors(n_boot=100, calc_vel_in_bootstrap=True)`; then the same after H |

Also run B and H with `processes > 1` and `match_workers > 1`, to check that the new code paths still parallelize.

### Pass criteria

- **B against A.** Runtime and peak memory are no worse than 10% above A on any data set. On the synthetic mosaic with 20 extra columns, peak memory is lower, because of item 8.
- **C against B.** This measures item 8's saving. Report the ratio and how it scales with the number of extra columns and lists.
- **D to J against B.** Report each option's cost. There is no fixed limit, but each option's docstring states its cost from these numbers (for example "about 2× runtime on a 35-list mosaic").
- **Same output.** B's output equals A's except for the decided behavior changes:
  - PR #36: `Parallax` needs 4 epochs, and stars refit from one epoch become `Fixed`;
  - item 7: name-match preference;
  - item 6: unique names;
  - item 3: `use_in_trans` as `w`;
  - item 9: catalog motion models.

  Diff the tables, and list every row and column that differs and the reason.

### Report

Put the results table in `docs/benchmark_alignment.md`, or in a section of `docs/alignment.rst`, with the machine and commit. Put a short summary in `CHANGES.rst`. If B misses a pass criterion, profile the stage that grew, and fix it before release or record why the cost is accepted.
