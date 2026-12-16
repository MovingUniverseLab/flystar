# Plan: FlyStar fixes from the Galactic Center AO analysis

The Galactic Center AO astrometry analysis found seven problems in FlyStar. This plan says what the code does now, what to change, how to test it, and which choices are still open. Line numbers are for `tangent-plane-impl` at `fc417f9`. "v1" is the analysis run with `update_ref_orig=False`. "v2" is the newer driver.

| # | Issue | Kind | Size | Phase |
|---|---|---|---|---|
| 5 | `MosaicToRef` with name matching fails | bug | small | 1 |
| 7 | Same-name candidates no longer prefer original rows | regression | small | 1 |
| 6 | Rows added during a run can share a name | bug | small | 1 |
| 4 | Cleanup deletes reference rows | behavior | medium | 2 |
| 1 | Final re-match drops ambiguous detections | behavior | medium | 2 |
| 3 | Per-list weight column `w` is not implemented | missing feature | medium | 3 |
| 2 | No baseline or information-criterion gate for motion models | missing feature | large | 3 |

Phase 1 fixes bugs. It needs no new options. Phase 2 changes which rows end up in the output, so each change needs a decision about its default. Phase 3 adds new features.

After each phase, rerun v1 and compare it with the previous run:

- identity statistics: named detections outside the main row of their name, list names on more than one row, and split named java stars;
- per-epoch positions and the velocity comparison with java.

---

## Phase 1

### 5. `MosaicToRef` with name matching fails

**Now.** `MosaicSelfRef.fit` builds the `name_key` column before its iteration loop (`align.py:836`). `MosaicToRef.fit` overrides `fit` and builds `self.ref_table` at `align.py:3532` without that step. The matching calls read `ref_table['name_key']`, so the first starlist raises `KeyError: 'name_key'`. `match_lists` does build the column (`align.py:2254`), but it runs only after the loop.

**Change.** Move the two lines into a helper method that both `fit` methods call right after they build `ref_table`. A shared helper means a future override cannot leave the step out again. Once this is fixed, the analysis driver no longer needs to add the column itself.

**Tests.** `test_mosaic_fit_with_name_match` in `flystar/tests/test_name_match.py` is already written but not yet committed. It runs both classes with `name_match=True`. One star is moved beyond `dr_tol` but stays inside `name_match_dr_tol`. The test checks that `name_key` exists, that this star is one row detected in every epoch, and, as a control, that without name matching the star splits into two rows. It fails on the `MosaicToRef` case now and passes with the fix.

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

**Open decision.** Should the preference always be on when name matching is on, or be an option? Recommended: always on. That was the behavior before the removal, and there is no known reason to turn it off.

### 6. Rows added during a run get unique names

**Now.** `update_old_and_new_names` (`align.py:5567`) names an added row `"<list index:3d>_<name>"`. In every iteration, each detection that fails to match becomes a new row (`add_rows_for_new_stars`, `align.py:1895`). A detection can create a row in one iteration and fail to match that row in the next. The likely cause is that it is ambiguous; see item 1. The detection then gets a second row with the same name. The first row stays as long as another list detected it. In v1, 41 names are on more than one row. `MosaicToRef.__init__` rejects a reference list with duplicate names (`align.py:3338`), so FlyStar output cannot be fed back in as a reference list.

**Change.**

- **(a)** Make new names unique. If a new name already exists in the table, or occurs twice in the same batch, add a numeric suffix. Names that don't collide stay exactly as they are now. `name_key` comes from the starlist names (`set_name_keys`), so name matching is unaffected. The v2 driver then no longer needs to rename rows.
- **(b)** The root cause is that ambiguous detections become new rows in every iteration. That is handled by the ambiguity policy in item 1.

**Tests.** Build a case in which one detection is added in two iterations. Check that every name in `ref_table` is unique, and that the output can be passed straight to `MosaicToRef` as the reference list.

**Open decision.** The suffix format, for example `"  3_S0-2_1"` or `"  3_S0-2#1"`. It must not match `_NEW_ROW_PREFIX`, and the analysis must be able to parse it.

---

## Phase 2

### 4. Cleanup keeps reference rows

**Now.** After each iteration and after the final pass, every row with `n_detect == 0` is removed, including rows from the reference catalog (`ref_orig`). This happens in `MosaicToRef.fit` at `align.py:3571` and `align.py:3608`, and in `MosaicSelfRef.fit` at `align.py:871` and `align.py:909`. A commented-out `& (ref_orig == False)` at those lines shows that exempting reference rows was once considered.

The damage depends on `update_ref_orig`:

- With `True` or `'periter'`, a reference row can be refit to bad detections and move off its star. It then matches nothing in the next iteration and is deleted.
- With `False`, as in v1, the row keeps its catalog values, so only a row that no list ever detects is dropped.

`test_zero_detection_frozen_orbit_is_unchanged_then_dropped` (`test_align.py:2789`) currently asserts that a never-detected reference row is dropped.

**Change.**

1. Add a new option, named for example `keep_ref_orig`. When it is on, the cleanup never removes `ref_orig` rows.
2. A kept reference row with zero detections gets its catalog values back (position and motion-model parameters). The next iteration then matches against the catalog, not against the bad refit. Its `n_detect = 0` marks it in the output. `update_ref_table_aggregates` already restores catalog values through `keep_orig`; the cleanup should reuse that path rather than keep a second copy.
3. In every mode, record the names of removed rows in `ref_table.meta`, so that no deletion is silent.

**Tests.**

- Under `update_ref_orig=True`, a reference star is pulled off its position by a wrong match. With the option on it survives, with its catalog values. With the option off it is dropped, as now.
- Parametrize the zero-detection orbit test over both settings of the option.

**Open decision.** The default. Recommended: on for `MosaicToRef`, because silently losing catalog stars is the worse failure. But it changes the output of existing runs. The conservative choice is off.

### 1. Final re-match: nothing dropped silently

**Now.** `match_lists` (`align.py:2228`) copies only the matched pairs (`copy_over_values`, `align.py:2291`). It discards unmatched and ambiguous detections, and reports them only in verbose output. The iteration loop does the opposite: `add_rows_for_new_stars` turns every unmatched detection into a new row, ambiguous ones included. That is how item 6 arises.

`match.match` already knows which stars were ambiguous, but it returns only the pairs:

- `chi2` matching: `contested` (`match.py:684`);
- `legacy` matching: `amb1` (`match.py:977`), plus the duplicate claims it drops as confused.

**Change.**

1. **Match status.** Give `match.match` a `return_status=False` argument. When it is `True`, also return one status per catalog-1 star: matched, ambiguous, or no candidate. The default return is unchanged.
2. **Record what is dropped.** In `match_lists`, record every dropped detection: list index, index in the list, name, `x`, `y`, `m` and reason. Keep the record on the object, for example as `self.dropped_detections`, and put the per-list counts in `ref_table.meta`.
3. **Final-pass options.** Add `final_unmatched` and `final_ambiguous` options, each `'drop'` (the current behavior) or `'new_row'`. New rows in the final pass go through the same path as in the loop (`add_rows_for_new_stars`, `update_old_and_new_names`, `set_name_keys`), before `update_ref_table_aggregates`.
4. **Loop option.** Add an `ambiguous` option for the loop, `'new_row'` (the current behavior) or `'drop'`. With `'drop'`, ambiguous detections no longer create the duplicate rows of item 6.

**Tests.**

- Two close stars, so that one detection is ambiguous. By default it is dropped and recorded with reason `ambiguous`. With `'new_row'` it becomes a row.
- The recorded counts agree with `n_detect`.
- With all options at their defaults, the output is unchanged.

**Open decisions.**

- Whether `'new_row'` for ambiguous detections is ever wanted. It makes split stars.
- Whether the loop default should move to `'drop'`. That changes the output.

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

- Should a starlist's `use_in_trans` become an alias for `w` in {0, 1}, or trigger a warning that it is ignored?
- Should there also be a reference-side `w`? Recommended: no. Reference stars are already selected by `use_in_trans`.

### 2. Baseline and information-criterion gate for motion models

**Now.** `StarTable.fit_motion_models` (`startables.py:1352-1385`) adopts the most complex model with `n_fit >= n_params`, where `n_fit` is the number of distinct epochs (`startables.py:1349`). It applies no time-baseline check and no goodness-of-fit comparison. Prediction chooses separately: `motion_model.determine_motion_models` (`motion_model.py:1827`) takes the most complex model whose parameters are all finite. So a star demoted by a new gate but still holding finite `vx` from an earlier iteration would still be propagated with `Linear`.

**Change.** Both parts are opt-in.

1. **Baseline gate.** Add `min_baseline`, a dict from model name to the shortest time span of a star's valid detections, in the units of `t`, for example `{'Linear': 1.0, 'Acceleration': 4.0}` years. A star below a model's minimum is demoted the same way as a star with too few epochs, and each model's `demote` setting is respected, so a held `Orbit` is unaffected.
2. **Information criterion.** Add `model_selection`, either `'count'` (the current rule) or `'bic'`. With `'bic'`, each star that passes the count and baseline checks for more than one model is fit with each of them. It gets the model with the lowest BIC = χ²_x + χ²_y + k ln(2N), where k is the number of fit parameters and N the number of valid epochs. `motion_model_input` is a ceiling: the BIC can choose a simpler model than the one requested, never a more complex one. `'bic'` requires `xe` and `ye`.
3. **Make prediction follow the choice.** Either blank the higher-order columns when a star is demoted, or have `infer_positions` use `motion_model_used` where it is set. The second is cleaner, but it touches the precedence rules in the orbit plan.
4. **Pass it through and record it.** Expose both options on `MosaicSelfRef` and `MosaicToRef`, passed through `update_ref_table_aggregates`. Record the chosen model and its BIC in columns.

**Cost.** With `'bic'`, each candidate model is fit for every star the comparison applies to, so model fitting takes about two to three times as long.

**Tests.**

- Three epochs within 0.1 yr, with `min_baseline` set for `Linear`: the star gets `Fixed`.
- Real motion over a long baseline, with `'bic'`: the star gets `Linear`.
- A constant position over many epochs, with `'bic'`: the star gets `Fixed`.
- In every case, `predict_positions` uses the chosen model.
- With both options at their defaults, the output is unchanged.

**Open decisions.**

- The defaults. Recommended: both off, so current results reproduce.
- BIC, or AIC or an F-test instead.
- Whether χ² is rescaled when `absolute_sigma=False`.
- Which of the two approaches in step 3 to use.

---

## Decisions needed

| # | Decision | Recommendation |
|---|---|---|
| 7 | Prefer original rows always, or only as an option | always |
| 6 | Suffix format for colliding names | `_<n>`, applied only on collision |
| 4 | Default for keeping reference rows | on for `MosaicToRef` (changes output) |
| 1 | Allow `'new_row'` for ambiguous detections; loop default | allow it; leave the loop default at `'new_row'` |
| 3 | Starlist `use_in_trans` as an alias for `w`; reference-side `w` | alias; no reference-side `w` |
| 2 | Defaults, criterion, how prediction follows the choice | off; BIC; `infer_positions` uses `motion_model_used` |
