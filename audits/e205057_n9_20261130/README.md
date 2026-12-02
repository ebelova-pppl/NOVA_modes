# E205057A01t030 n=9 filtering audit — November 30, 2026

Nikolai identified `egn09w.1277E+02`, `1301`, `1549`, and `1799`, with
intermediate files, as missing from the GOOD selection. This is a non-blind
audit of existing production decisions and raw structures, not a new labeling
exercise. Input: `$NOVA_DITW_ROOT/nstxuE205057A01t030/N9`.

The subsequent [other-n review](other_n_review.md) inspects all 87 primary
crossing-window rejections outside n=9, finds analogous smooth crossings
at n=2..8 and n=10, and identifies the August Q62 precedent. It includes
eight representative examples, a complete plot set, and per-mode notes.

The [local-flatness follow-up](continuum_flatness.md) measures slopes at
every upper crossing of the ten original n=9 candidates. Several smooth
modes cross appreciably rising sections, so local flatness is not common
to all ten. It includes native-grid comparisons and a complete slope table.

## Follow-up: isolated continuum recalculation

The user inspected all ten TAE-side candidates and judged their profiles
smooth enough to be physical, with upper-continuum crossings but no
resonant-like spikes. That observation is preserved against the original
input fingerprints in [user_visual_review.csv](user_visual_review.csv).
It is not a final GOOD override. The user authorized recalculation and
explicitly required preserving the old `datcon#` files.

**The larger harmonic range does not resolve this discrepancy.** An isolated
calculation with **m=-2..151** retains the same inner crossings for all ten
modes. Their maximum crossing-position shift is `7.2401e-11` in normalized
radius, compared with the native interval `0.005`. All ten retain
`BAD_CONT_CROSS_WINDOW`, with identical native-window amplitude and energy
maxima. A diagnostic production-v13 run over all 129 n=9 modes has no routing
or final-classification changes. This establishes reproducibility of the
screen, not the physical validity or damping of the modes.

The active `N9/clichlmax` specifies saved m=0..149 and internal m=-2..151,
consistent with all 150-component mode arrays. The old `out_go_prev` instead
describes a 149-component run and cannot supply per-mode frequency matches.
The active header is the basis for this reconstruction; full historical
eigenmode-run provenance remains unavailable.

The original case executable supports only 125 harmonics. A separate local
154-harmonic executable was built from frozen source copies. The installed
`libnagcc.a` was unreadable, so the build uses the existing `nagnova.f`
implementation, with baseline validation before interpreting range changes.
No installed source or executable was edited. Flux job **2575763** completed
three isolated calculations:

1. Original executable at m=-3..108: reproduces the old continuum with
   maximum relative frequency difference `2.28e-10` over valid native samples.
2. Rebuilt executable at the same range: agrees with the original-executable
   control to maximum relative frequency difference `6.26e-10`.
3. The same rebuilt executable at m=-2..151: only lmin/lmax change.

These comparisons are numerical, not byte-identical. All three q-profile
outputs are byte-identical. Density/equilibrium inputs, gamma=1.66666666,
iden=4, ksound=1, and the 201-point radial grid were held fixed. Reported
calculation times were 15.54, 14.43, and 27.41 seconds, excluding the queue.

| Native frequency comparison, new versus old | Maximum lower change | Maximum upper change |
| --- | ---: | ---: |
| r<=0.5 | 1.66e-8% | 4.27e-8% |
| r<=0.9 | 3.46e-8% | 1.39e-7% |
| r=0.985 | -2.78% | -22.73% |
| r=0.99 | -98.77% | -93.32% |

The last two rows show signed changes; the first two give maximum absolute
changes. Large changes are confined to the extreme edge and do not explain
the disputed inner crossings. Raw and shared-viewer-processed comparisons
are both retained. This is a basis-matching check, not a convergence study.

The earlier `lmax=90` clue is superseded: it appears in `N9/run.scr`, where
the continuum call is commented out. The case-root `outcon` records -3..108,
and the successful control now supplies numerical evidence for that old
range. The executable's compiled defaults are separately -3..121; defaults
alone are not a record of the requested range.

New artifacts are under `research_archive/e205057_n9_continuum_20261130/`:

- `internal_basis/cases/nstxuE205057A01t030/N9/datcon9`: new native continuum.
- `continuum_comparison.pdf` / `.png`: old/new native profiles and differences.
- `ten_modes_old_new.pdf`: all ten unchanged mode structures with both
  continua and crossing locations; individual images are in `mode_plots/`.
- `internal_ten_modes.csv` / `old_ten_modes.csv`: viewer manifests. The new
  manifest resolves to a separate local input tree containing the new continuum.
- `analysis_summary.json`, `profile_comparison.csv`, `crossings.csv`,
  `ten_mode_comparison.csv`, `rules_internal/`: measurements and diagnostics.
- `before/`, `build/`, `preflight.json`, `build_receipt.json`, calculation
  receipts, logs, and scripts: frozen inputs and reconstruction provenance.

The compact [ten-mode comparison](continuum_comparison.csv) is retained here.
To browse the recalculated continuum from the repository root:

```tcsh
python viz/view_modes_csv.py \
  research_archive/e205057_n9_continuum_20261130/internal_ten_modes.csv \
  --topk 150
```

Final integrity checks verified all 165 frozen source/input records, all ten
original `datcon#` files, and unchanged membership/bytes for all 129 n=9
modes. No continuum was published and no production selection was replaced.
Old/new datcon9 SHA-256 values are respectively
`20bb8d83daca0a62b284cc8d37326becc9cd277560b664085e446febd2901c84` and
`4e629e418430fd78c644bdcb42fd22dd0c905e643f564e3cb7b29bcb6faaeb54`.
The smooth crossings remain unexplained; further work should examine the
eigenmode/continuum formulation or matched frequency-specific solver evidence,
before treating these as confirmed physical rejections or relaxing the gate.

## Initial filtering audit: reproduction

A fresh canonical rules run restricted to n=9 reproduces the installed
September 21 output. All **129 mode-plus-continuum fingerprints match**;
routing, primary reasons, final decisions, selection flags, and configuration
hashes agree for every row. No mode was lost through duplicate removal.

Preset: `tae_rules_production_v13`, SHA-256
`5d1319910b578d9b684a367d358d5a2304a7319218fe1571b462e9ce9d3b3919`.
Every n=9 input has 201 radial points and 150 stored harmonics.

| Outcome | All n=9 | Filename interval 1277–1799, inclusive |
| --- | ---: | ---: |
| BAD_CONT_CROSS_WINDOW | 20 | 10 |
| BAD_AXIS_SPIKE | 5 | 0 |
| BAD_GRID_SCALE_SPIKE | 5 | 0 |
| EAE-like routing, outside TAE quality gates | 99 | 17 |
| GOOD | 0 | 0 |

There are 29 TAE-like and one mixed candidate among the 30 BAD modes.
The shot's three installed GOOD representatives are at n=5, 7, and 10.
The [27-row evidence table](mode_summary.csv) covers every file in the
requested interval. Filename tokens are rounded **omega squared**, not kHz.

## What rejected the named examples

Gate 4 examines native samples within two grid intervals of each true
TAE-boundary crossing: here `delta_r=0.005`, so the half-window is 0.01.
It rejects if either the largest individual-harmonic amplitude is >=0.25
or `W/max(W)` is >=0.05 in an unexcused window, with `W=sum_h xi_h^2`.
The smooth-crossing exception requires both `A_cross<0.2` and `K_cross<0.1`;
all offending crossings must qualify. Exact-point gate 3 is disabled.

| Filename token | Decisive upper-boundary crossing r | Maximum amplitude in crossing windows | Maximum W/max(W) in crossing windows | Result |
| --- | --- | ---: | ---: | --- |
| 1277 | 0.245864 | 0.633570 | 0.522225 | BAD_CONT_CROSS_WINDOW |
| 1301 | 0.247792 | 0.706275 | 0.490256 | BAD_CONT_CROSS_WINDOW |
| 1549 | 0.295918, 0.308850, 0.318468 | 0.721637 | 0.579482 | BAD_CONT_CROSS_WINDOW |
| 1799 | Not evaluated by TAE quality gates | — | — | EAE-like routing |

At the actual crossing, rather than its window, `W/max(W)` is 0.2518 for
1277, 0.2972 for 1301, and up to 0.5153 for 1549. These are appreciable
values under the supplied continuum. The separate crossing-tail gate also
qualifies for 1277 (`K=0.4311>0.4`, tail/top-two energy=2.0504>0.035),
although gate 4 retains the primary reason. All ten TAE-side modes in the
requested interval fail gate 4; nine have no other enabled gate firing.
This last statement comes from retained severity diagnostics, not from
changing or disabling production rules.

For 1799, the routing measure `fraction_below_upper2=0.00350924`, or
**0.3509%**, is far below the direct-EAE threshold of 20%. This measures
energy below the upper TAE boundary and is not an EAE validity judgment.
The raw profile has pronounced core oscillations. The other 16 EAE-routed
files are also included in the plot bundle; no new physical family labels
are assigned here.

## Visual interpretation and limits

The named 1277, 1301, and 1549 modes have extended, organized multiharmonic
structure. Their automatic BAD label is specifically a continuum-interaction
screen; it is not a statement that no TAE-like structure exists. Native
profiles, full radial energy, and crossing locations are shown together.
Among the intermediate candidates, 1378 is closer to the gate threshold
(`A_window=0.225`, `W_window=0.0744`), while 1441 illustrates the effect of
the finite window (`W_cross=0.0201`, `W_window=0.2924`). These are useful
follow-up review cases after checking continuum consistency.

At the initial audit, **the continuum/eigenmode match had not been
independently established.** The follow-up above tests the active internal
basis and supersedes the initial recommendation to perform that calculation.
The available `N9/commands` requests `lmax=90`; the saved modes contain 150
harmonics. `out_go` is empty, and `out_go_prev` contains no complete
frequency-associated singularity records. Its initialization mentions a
different harmonic setup, but cannot be tied to these saved frequencies.
The command file alone does not prove which calculation produced `datcon9`,
so this is a provenance limitation, not a demonstrated continuum mismatch.
All saved input fingerprints matching the original sort establishes
reproducibility, not physical consistency.

Shared continuum preprocessing leaves the entire inner half-radius exactly
unchanged; its only change for this profile is at r=0.99. Thus it did not
create the inner crossings responsible for these rejections. Before judging
these as physical rejections or classifier false negatives, recover the
matching eigenmode metadata/continuum or reconstruct an internally matched
continuum and repeat the comparison. Do not infer a specific physical m
offset from the stored array indices alone.

## Artifacts and viewing

Generated files are in `outputs/review_e205057_n9_20261130/`:

- `four_examples.pdf` / `.png`: the four explicitly named modes.
- `requested_modes_27.pdf`: one page per file, with full-radius and inner
  signed-harmonic/continuum panels; individual PNGs are in `plots/`.
- `requested_range.csv`, `tae_candidates_requested.csv`, `all_n9.csv`:
  path-only viewer manifests for 27, 10, and 129 files respectively.
- `mode_summary_all_n9.csv`, `mode_summary_requested.csv`: measured evidence.
- `current_rules/`, `verification.json`, `continuum_preprocessing_check.json`,
  `sort.log`, `audit.log`, and `audit_n9.py`: fresh sorter outputs, input
  hashes, comparisons, and reproducible plotting/measurement code. Input
  hashes were checked again after rendering.

From the repository root, in the scientific Python environment (Flux tcsh):

```tcsh
python viz/view_modes_csv.py \
  outputs/review_e205057_n9_20261130/requested_range.csv --topk 150
```

Use `tae_candidates_requested.csv` to browse only the ten crossing-rejected
candidates, or `all_n9.csv` for the whole n=9 scope. The viewer defaults to
signed harmonics. The plots use frequency in NOVA units with no
radius-dependent frequency normalization.

The initial filtering audit changed no input files, production outputs,
thresholds, overrides, labels, catalogs, or HDF5 releases. Its requested
continuum follow-up is recorded above; the physical interpretation remains open.
