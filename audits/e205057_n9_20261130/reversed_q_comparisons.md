# Two additional reversed-q comparison cases

November 30, 2026. The user requested additional off-axis-q-minimum cases
to investigate whether smooth upper-continuum crossings recur. Two cases
were chosen for different q-minimum locations and available rule evidence,
before inspecting their mode plots. This is a non-blind diagnostic, not a
representative population sample or a physical relabeling exercise.

## Confirmed mapped profiles

| Case | Estimated q(0) | Sampled q_min | r=sqrt(psi_N) at minimum |
| --- | ---: | ---: | ---: |
| nstxuE204118F01t035 | 3.72260 | 2.68667 | 0.580 |
| nstxuE205016A01t017 | 2.08965 | 1.66867 | 0.245 |
| Reference: nstxuE205057A01t030 | 3.97976 | 3.02748 | 0.565 |
| Reference: nstxuG121123Q62 | 2.86065 | 2.10255 | 0.300 |

The shared `nova_equilibrium.load_equilibrium` loader verifies the current
mapped qa/psi copies against mpout1 and qpvspsi.dat. q(0) is locally
extrapolated in psi_N; minima are native mapped-grid samples, with radial
spacing 0.005. Neither new case is listed in the current known-invalid-input
registry. This does not independently establish every mode's physical
validity or continuum consistency.

The November 15 scalar inventory has 49 cases satisfying q_axis_near-q_min
>0.05 and r_qmin>0.05, including the two reference cases. These are practical
shortlist criteria, not a definition of reversed shear or a newly verified
whole-database census. Only the four profiles above were freshly loaded
and cross-checked for this comparison.

## Available crossing cases

All 75 primary crossing-window rejections in the two new cases have live
mode-plus-continuum fingerprints matching their installed production-v13
evidence. No sorter run or data replacement was needed.

| Case | All stored modes | Primary BAD_CONT_CROSS_WINDOW | Only upper crossings cause rejection | At least one rejecting upper crossing | No other enabled gate fires |
| --- | ---: | ---: | ---: | ---: | ---: |
| E204118F01t035 | 677 | 44 | 44 | 44 | 29 |
| E205016A01t017 | 843 | 31 | 10 | 12 | 6 |

These are counts of recorded gate outcomes, not counts of smooth modes.
The first case's n=9 has 11 primary crossing-window rejections. The second
case supplies lower-boundary and mixed-boundary examples as well as upper
crossings, providing a different comparison.

## Four-mode first look

Inspected signed full profiles, native-grid rejecting-crossing zooms,
outer-crossing zooms, and absolute NOVA continuum frequencies for these
four modes. All saved harmonics are plotted. Purple dashed lines mark q_min
on the full-radius panels. Recomputed crossing locations agree with stored
gate records to within 1e-12 in normalized radius.

- **E204118F01t035/N9/egn09w.5345E+01:** smooth broad lobe across rejecting
  upper crossings at r=0.308702 and 0.320936; no isolated narrow spikes.
  Maximum K among rejecting crossings is approximately 0.0706.
- **E204118F01t035/N9/egn09w.6213E+01:** smooth lobe/node passage at rejecting
  upper crossings r=0.352107 and 0.376150; no isolated narrow spikes.
  Maximum K is approximately 0.058. Neither of these two modes fires another
  enabled gate. They were selected from the recorded low-curvature examples;
  their appearance cannot be generalized to all 44 rejections without review.
- **E205016A01t017/N2/egn02w.1525E+02:** sharp localized structure around
  upper crossings, particularly r~0.445 and 0.480, plus an abrupt change
  near r~0.202. The crossing-tail gate also fires.
- **E205016A01t017/N6/egn06w.1537E+02:** sharp harmonic change near the
  rejecting upper crossing r=0.366516; the full mode also has a dominant
  narrow peak around r=0.30. No other enabled gate fires. This does not
  resemble the broad smooth passage of the first case's two examples.

The [four fingerprinted observations](reversed_q_preview.csv) preserve
these assistant notes without physical labels. The two E205016 examples
were selected to include a multiple-upper-crossing case and an upper
crossing that fires no other gate. Sharp morphology alone does not prove
a physical resonance.

E204118 therefore supplies another instance of the smooth-crossing symptom,
while E205016 supplies contrasting examples. The sampled smooth crossings
at r~0.309–0.376 are well inside the q minimum at 0.580, just as the original
E205057 crossings are separated from its minimum at 0.565. Co-location with
the minimum is not the observed common feature. No causal relation to
reversed shear, or whole-shot classification of either case, is established.

## Artifacts and viewing

Local output: `research_archive/reversed_q_comparisons_20261130/`.

- `q_profiles.pdf` / `.png`: both new profiles plus the two references.
- `four_mode_preview.pdf` and `plots/`: inspected four-mode comparison.
- `preview_modes.csv`: four-mode viewer list.
- `<shot>_upper_crossing_rejections.csv`: 44 and 12 candidate modes with at
  least one rejecting upper crossing, respectively.
- `<shot>_all_crossing_rejections.csv`: complete 44- and 31-mode gate lists.
- `profiles.csv`, `summary.csv`, `crossings.csv`, `verification.json`:
  extracted measurements, input hashes and integrity checks.
- `nov15_inventory_screen.csv`: dated 49-case shortlist, including references.
- `prepare.py`: reproducible extraction and plotting, using shared loaders
  and the existing non-blind crossing plot helper.

From the repository root in the NOVA Python environment:

```tcsh
python viz/view_modes_csv.py \
  research_archive/reversed_q_comparisons_20261130/preview_modes.csv --topk 200
```

All original inputs, including the 20 datcon files in the two new cases,
were verified unchanged. Rules, labels, overrides, and installed selections
are unchanged. Further review can use the full upper-crossing manifests;
this first look covers only two modes from each new case.

## Follow-up: cleaner spike counterexamples

The user correctly noted that E205016A01t017's strongly wavy upper boundary
makes it an ambiguous comparison. A subsequent targeted search found two
cleaner **n=2** examples, plus an n=1 reference. These are non-blind visual
observations of resonance-like structure, not a proof of physical damping.

| Case | Mode | q(0) | q_min | r_qmin | Upper crossing r | Native strictly rising upper segment |
| --- | --- | ---: | ---: | ---: | ---: | --- |
| E205045A01t027 | N2/egn02w.8784E+01 | 3.06696 | 2.64200 | 0.505 | 0.354393 | 0.030–0.735 |
| E205042A01t020 | N2/egn02w.5510E+01 | 5.34205 | 4.66041 | 0.530 | 0.473636 | 0.010–0.715 |
| E205052A01t035 | N1/egn01w.9044E+01 | 2.06079 | 1.95799 | 0.445 | 0.205675 | 0.010–0.845 |

All radii use sqrt(normalized poloidal flux). Fresh shared equilibrium loading
validates qa/psi copies against mpout1 and qpvspsi.dat. These profiles have
flat or slightly raised central regions followed by a decline to the stated
off-axis minimum; strict decrease from the first grid point is not claimed.
The rising intervals above are computed directly from consecutive unsmoothed
upper-frequency samples. Ripples farther out do not bracket these crossings.

- **E205045/N2/8784:** a modest localized positive peak at r=0.350 drops from
  about 0.26 to 0.09 at the next native point, accompanied by sharp changes
  in other signed harmonics. The crossing lies at 0.354393, in that same
  native interval. It fires only `BAD_CONT_CROSS_WINDOW`; every other enabled
  gate passes. K_cross=0.739; A_cross=0.179.
- **E205042/N2/5510:** the clearest n=2 example. A narrow positive peak and
  negative excursion occur at r=0.470, followed by abrupt harmonic changes
  across the crossing at 0.473636. For example, stored harmonic index 10 is
  -0.240, -0.534, +0.443 at r=0.465, 0.470, 0.475. These are native globally
  normalized signed amplitudes, not inferred physical m labels. The mode
  also fires `BAD_CONTINUUM_CROSSING_TAIL`. K_cross=1.294; A_cross=0.400.
- **E205052/N1/9044:** a strong narrow negative spike at r=0.205 lies within
  0.00068 of the crossing. Stored harmonic index 3 goes +0.021, -0.732,
  -0.374 at r=0.200, 0.205, 0.210. Its upper branch is especially clean,
  but n=1 was already known to be an exception in the original case.

For the two n=2 cases, normalized upper slopes (d omega_upper/dr)/omega_mode
are +1.458 and +2.338; frequency excursions over r_cross +/-0.01 are 2.95%
and 4.70%. Five- and nine-point fits agree with the rising native secants.
Thus these are neither extrema nor rapidly oscillating upper-branch crossings.
The existence of these examples shows that reversed q alone does not imply
absence of upper-crossing spikes. It does not identify the cause of the
smooth crossings in E205057A01t030 or establish a population correlation.

### Search scope and checks

The existing 49-case November 15 shortlist was screened using installed
crossing-window evidence, with whole cases containing registered invalid
scopes and the three prior reference/contrast cases excluded. Forty-one
cases had usable detailed evidence; two additional cases had only legacy
crossing records that were omitted. Six cases were excluded. This is not a
fresh complete database census. Numerical filters (upper rejecting crossing,
0.1<r<0.85, K>0.2, A>0.1) supplied 1,349 candidate crossing records; ranking
by upper-branch total variation selected 30 distinct case/n candidates.
Eight of those had stale installed fingerprints and were skipped, leaving
22 plotted and visually inspected candidates. High K alone was not treated
as evidence of a localized resonance: globally ragged R48 modes were not
selected. E205045A01t035 duplicates the selected t027 profile/mode and is
not counted as an independent counterexample.

For the three final examples, live mode/continuum fingerprints match
production-v13, freshly recomputed crossing radii match stored records to
1e-12, and raw versus processed upper frequencies are identical within
r_cross +/-0.06. All 22 hashed source files were checked unchanged after the
analysis, including the three original datcon files. No modes, continua,
production gates, physical labels, manual overrides or selections changed.

Local artifacts: `research_archive/reversed_q_spike_counterexamples_20261130/`.

- `cleaner_counterexamples.pdf`: three pages with full signed structure,
  native crossing zoom, raw continuum, and q profile; individual PNGs in
  `plots/`. First two pages are the n=2 comparisons.
- `verified_examples.csv`, `crossings.csv`, `q_profiles.csv`,
  `local_signed_samples.csv`, `raw_continuum_samples.csv`: measurements.
- `verification.json`: source hashes and successful checks.
- `screen.csv`, `screen_scope.csv`, `initial_candidates.csv`,
  `screen_fingerprint_skips.json`, `candidate_screen.pdf`, `screen_plots/`:
  search trail, including unselected diagnostic candidates.
- `screen.py`, `render_screen.py`, `verify_examples.py`: reproduction scripts
  using shared parsers, crossing calculations, equilibrium validation,
  fingerprinting and the earlier slope diagnostic.

Viewer example from the repository root:

```tcsh
python viz/view_modes_csv.py \
  research_archive/reversed_q_spike_counterexamples_20261130/verified_examples.csv --topk 200
```

## E205042A01t020: upper crossings at other n

The user accepted N2/5510 as a useful resonance-like counterexample and asked
whether the same shot also has smooth upper crossings at other n. This is
confirmation of the example's relevance, not a physical GOOD label.

**Yes: clear smooth upper crossings occur at n=7, 8 and 9, in weak inner
mode tails/rising flanks.** In the inspected set, they do not reproduce the
substantial-amplitude, crossing-rejected smooth modes from E205057A01t030.

| Mode | Upper crossing r | A_cross | W(r_cross)/max(W) | Crossing window violates gate? |
| --- | ---: | ---: | ---: | --- |
| N7/egn07w.3925E+01 | 0.353667 | 0.03537 | 0.1249% | no |
| N8/egn08w.4424E+01 | 0.400671 | 0.05133 | 0.2794% | no |
| N9/egn09w.4761E+01 | 0.441450 | 0.06979 | 0.5846% | no |
| N9/egn09w.4982E+01 | 0.448969 | 0.07279 | 0.6225% | no |
| Sharp reference N2/egn02w.5510E+01 | 0.473636 | 0.40010 | 38.9685% | yes |

Here r=sqrt(psi_N), A_cross is the largest globally normalized harmonic
magnitude at the crossing, and W=sum of squared signed harmonics. W values
are linearly interpolated from the native envelope; they are pointwise
fractions of peak W, not fractions of integrated mode energy.

The four weak examples have smooth signed harmonics through the crossing
and no localized resonance-like spike there. Their window maxima remain
below the crossing gate's amplitude and W cuts, so they pass directly,
without invoking its smooth-crossing exception. Installed production-v13
lists them as GOOD; this audit does not adjudicate their complete structures
or alter that selection. N9/2365 also has smooth upper crossings in a much
smaller tail (A about 0.001-0.002). N8/1306 has mixed behavior: sharp structure
at the first crossing and a smooth weak later crossing near r=0.6503.

The selected smooth crossings are on rising upper branches: normalized
slopes are +1.70, +3.67, +2.76 and +3.25, respectively; upper-frequency
excursions across r_cross +/-0.01 are 2.98%, 7.18%, 5.03% and 6.52%.
Thus local flatness is not common to these weak smooth examples either.

### Scope and visual findings

The installed shot has 441 modes: 109 TAE-like, 13 mixed and 319 EAE-like.
All 122 TAE-side live mode-plus-continuum fingerprints match installed
production-v13. Seventy-eight of those modes have an upper crossing. Fresh
crossing calculations agree with stored radii to 1e-12; raw and processed
upper profiles agree exactly near all inner upper crossings in this set.
The EAE-routed population was not visually reviewed for this TAE comparison.

| n | TAE/mixed modes | With upper crossing | With a rejecting upper window | Visually inspected |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 7 | 2 | 2 | 2 |
| 2 | 10 | 7 | 5 | 7 |
| 3 | 10 | 4 | 4 | 4 |
| 4 | 8 | 4 | 3 | 4 |
| 5 | 2 | 1 | 0 | 1 |
| 6 | 17 | 9 | 5 | 9 |
| 7 | 5 | 3 | 1 | 3 |
| 8 | 26 | 20 | 0 | 11 |
| 9 | 20 | 13 | 0 | 3 |
| 10 | 17 | 15 | 1 | 2 |

Inspected all 46 modes on 16 sheets: all 42 modes with an inner upper crossing
having A_cross>0.05, window_A_max>0.1, or window_W_max>0.02, plus the
least-curved candidate at each n when not already included. These are search
cuts, not physical thresholds. All 21 modes with rejecting upper windows are
included, even if an earlier axis or grid-scale gate determines the primary
rejection reason. They show sharp harmonic changes, localized peaks, or
oscillatory crossing neighborhoods; no clean substantial-amplitude smooth
upper-crossing rejection was found. None of the measured inner upper
crossings has both A_cross>0.1 and K_cross<0.1; that scalar observation
supports the search but is not the visual conclusion's definition.

N1-4 include distinct resonance-like peaks or abrupt changes, as in 5510.
N5/5921 has a small crossing-region dip/peak despite passing the window gate.
At n=6-7, larger crossings commonly lie beside short oscillatory packets.
Several n=8 modes contain weak narrow features superposed on smooth small
background harmonics and also have dominant axis artifacts. These were not
called smooth simply because the dominant background crosses smoothly.
N10/1239 has a jagged crossing region. Detailed per-mode observations are
saved without physical labels; a sharp appearance alone is not a damping
calculation.

Artifacts: `research_archive/e205042_other_n_20261130/`:

- `smooth_upper_comparison.png` / `.pdf`: 5510 versus n=7, 8 and 9 examples.
- `smooth_upper_examples.pdf`, `examples/`: five individual pages/PNGs,
  including both smooth n=9 modes.
- `selected_examples.csv`: measurements and viewer manifest.
- `upper_crossing_screen.pdf`, `sheets/`, `visual_observations.csv`:
  complete 46-mode inspection and individual observations.
- `upper_modes.csv`, `crossings.csv`, `summary_by_n.csv`,
  `tae_side_fingerprint_checks.csv`, `verification.json`: extraction and checks.
- `audit.py`, `record_review.py`: reproduction using shared loaders and
  continuum calculations.

All 133 hashed inputs, including all ten original datcon files and all
122 TAE-side mode files, were checked unchanged after analysis. Rules,
physical labels, overrides and production selections remain unchanged.
