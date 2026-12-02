# E205057A01t030: crossing behavior at the other n values

November 30, 2026. Non-blind assistant morphology diagnostic, following the
user's inspection of ten n=9 candidates. No new physical labels or overrides.

## Finding

The smooth-crossing pattern also occurs at **n=2, 3, 4, 5, 6, 7, 8, and 10**.
It is not a property of every continuum-window rejection. All three n=1
examples have visible sharp crossing-region features, and many low-frequency
members at higher n have rapid, sometimes poorly resolved inner oscillations.

Inspected all **87 primary `BAD_CONT_CROSS_WINDOW` rejections outside n=9**,
using full signed structures, native-grid inner and outer crossing zooms,
and the supplied TAE continuum. The 25 review sheets include every saved
harmonic. Their 245 recorded crossings are all upper-boundary crossings;
152 individual windows reject. This population therefore does not supply
a lower-versus-upper response comparison.

| n | Primary crossing-window rejects inspected | No other enabled gate fires | Every rejecting crossing has K<0.1 | Representative smooth-crossing filename token |
| --- | ---: | ---: | ---: | --- |
| 1 | 3 | 0 | 0 | No clean example |
| 2 | 6 | 5 | 2 | 1312 |
| 3 | 5 | 3 | 1 | 1252 |
| 4 | 7 | 6 | 3 | 1536 |
| 5 | 7 | 4 | 2 | 1613 |
| 6 | 11 | 6 | 2 | 1674 |
| 7 | 13 | 8 | 4 | 1870 |
| 8 | 16 | 8 | 4 | 1904 |
| 10 | 19 | 11 | 3 | 1955 |
| Total | 87 | 51 | 21 | |

For example, token 1536 at n=4 means `N4/egn04w.1536E+02`; the token
encodes rounded omega squared, not kHz. The K column is a numerical subset,
**not a count of physically acceptable or visually spike-free modes**.
Per-mode assistant observations, including qualifications, are retained in
[other_n_visual_observations.csv](other_n_visual_observations.csv).

## Why smooth examples still fail

Gate 4 tests amplitude/energy near each crossing; it does not require a
resonant spike. On these 201-point grids it examines +/-2 native intervals
and rejects an unexcused window if A_max>=0.25 or W/max(W)>=0.05. The current
smooth-crossing exception additionally requires **both A_cross<0.2 and
K_cross<0.1** at the same crossing.

In all 21 modes in the low-K subset, **every rejecting crossing passes the
curvature condition but fails A_cross<0.2**. None fires another enabled gate,
including the edge-artifact gate. This explains the rejection mechanically;
it does not establish continuum damping or physical invalidity.

| Example | Rejecting r | K_cross | A_cross | Maximum window W/max(W) |
| --- | ---: | ---: | ---: | ---: |
| N2/1312 | 0.244845 | 0.0944 | 0.798 | 0.652 |
| N3/1252 | 0.215592 | 0.0752 | 0.452 | 0.388 |
| N4/1536 | 0.313767 | 0.0175 | 0.687 | 0.649 |
| N5/1613 | 0.309150 | 0.0413 | 0.906 | 0.695 |
| N6/1674 | 0.327328 | 0.0255 | 0.750 | 0.663 |
| N7/1870 | 0.356701 | 0.0281 | 0.478 | 0.348 |
| N8/1904 | 0.367362 | 0.0239 | 0.611 | 0.494 |
| N10/1955 | 0.386426 | 0.0221 | 0.792 | 0.785 |

These examples show smooth resolved lobe/node structure at the rejecting
inner crossing, with no distinct localized resonance-like spike. Their
outer crossing windows do not reject and carry little mode structure.
N2/1312 has a small slope change but no isolated narrow peak. More generally,
small or structured edge residuals can remain, so this is not a claim that
every harmonic is featureless at every crossing.

Multiple-crossing examples also exist: N5/1345 and N6/1477 each have three
rejecting upper crossings through smooth lobe/node structure. N7/2955 has
two smooth crossings and a modest kink at its third, r~0.651; its low K
alone must not be interpreted as an absence of any local feature.

Contrasts: N5/3005 has sharp localized extrema at several crossings.
N10/2661 has a smooth inner crossing that does not reject, but its rejection
is at r~0.957 in a strongly structured outer region. Across the full 87-mode
set, 36 also fire `BAD_CONTINUUM_CROSSING_TAIL`; the other 51 fire only the
crossing-window gate. Smoothness of one crossing does not settle other
parts of the mode or its physical acceptability.

## Q62 precedent

Yes: **nstxuG121123Q62** was the earlier case. The archived project state
records two directly relevant observations:

- **August 23:** the user adjudicated an 11-mode family as low-confidence
  GOOD because its small-r crossings had smooth profiles without
  resonance-like amplitude spikes; the provenance was explicitly non-blind.
- **August 27:** the user's whole-shot inspection reported a usual
  resonance-like response at the upper crossing only for n=3; the other n
  values appeared insensitive to the upper crossing, while lower-boundary
  crossings retained the usual response. The subsequent audit distinguished
  broad lobes and pre-existing oscillatory packets from convincing isolated
  upper-crossing resonances.

The retained historical source is
`research_archive/cleanup_20261109/originals/docs/project_state.md`, sections
"2026-08-23: compared refreshed Q62 review with old labels" and
"2026-08-27 Q62 upper/lower continuum-crossing audit" / "Q62 suspended
pending upper-boundary correction". Those records document the concern;
they do not demonstrate that the current shot has the same underlying cause.
The later [October status](../r42_f62_followup_20261007/README.md) records Q62's
production release and seven approved selected TAEs, while its 249 older
training rows remained suspended. Production release did not restore them.

For E205057A01t030, the separate n=9 basis-matched recalculation already
left the disputed inner crossings unchanged. Its result and limitations are
in the [n=9 follow-up](README.md). The broader n scan strengthens the case
for investigating the upper-crossing response, but establishes neither a
common solver cause nor an erroneous continuum. No gate adjustment follows
from this audit.

## Viewing and provenance

### Follow-up: q-profile comparison

Both E205057A01t030 and G121123Q62 have an off-axis q minimum. The shared
`nova_equilibrium.load_equilibrium` loader verifies mapped `qa` against
`mpout1` and `qpvspsi.dat`. On their 201-point mapped grids, q decreases
strictly up to the sampled minimum and increases strictly afterward.

| Shot | Estimated q(0) | Sampled q_min | psi_N at q_min | r=sqrt(psi_N) at q_min | q_LCFS |
| --- | ---: | ---: | ---: | ---: | ---: |
| E205057A01t030 | 3.97976 | 3.02748 | 0.319225 | 0.565 | 16.28098 |
| G121123Q62 | 2.86065 | 2.10255 | 0.090000 | 0.300 | 20.39795 |

The q(0) estimates use the shared local linear extrapolation in poloidal
flux; minima are sampled values, with native radial spacing 0.005. The
comparison uses normalized **poloidal** flux radius, matching the mode plots.
The inspected continuum source writes **toroidal** flux radius in
`qprofile.txt`, so its first column is not used for the radii reported here.
The common reversed-shear shape is established; whether it explains the
similar upper-crossing response is not established.

The subsequent [two-case comparison](reversed_q_comparisons.md) identifies
E204118F01t035 and E205016A01t017 as additional reversed-q cases and records
a four-mode first look, including another pair of smooth upper crossings.

Reproduction script: `research_archive/e205057_other_n_20261130/compare_q.py`.
Its `q_comparison/` output contains `q_profiles.pdf` / `.png`, `summary.csv`,
native `profiles.csv`, and source hashes in `verification.json`. All eight
source files were verified unchanged.

### Mode-review artifacts

Generated artifacts are under `research_archive/e205057_other_n_20261130/`:

- `eight_smooth_crossing_examples.pdf`: one detailed page per n listed above.
- `all_87_crossing_rejections.pdf`: complete 25-sheet review, ordered by n
  then frequency, with individual PNGs in `sheets/`.
- `smooth_vs_sharp.pdf` / `.png`: N4/1536 versus N5/3005.
- `eight_examples.csv`, `low_curvature_21_viewer.csv`, `all_87_viewer.csv`:
  viewer manifests, with all mode harmonics available.
- `mode_measurements.csv`, `crossings.csv`, `visual_observations.csv`,
  `verification.json`, `review_summary.json`: numerical and visual evidence.
- `audit.py`, `record_review.py`: reproduction and explicit review notes.

From the repository root in the existing NOVA Python environment:

```tcsh
python viz/view_modes_csv.py \
  research_archive/e205057_other_n_20261130/eight_examples.csv --topk 200
```

The audit uses the installed production-v13 output, configuration SHA-256
`5d1319910b578d9b684a367d358d5a2304a7319218fe1571b462e9ce9d3b3919`.
All 87 live mode-plus-continuum fingerprints match that output. Shared
`nova_mode_loader` and `cont_features` routines supply the plots; signed
arrays are harmonic-by-radius, with no inferred physical m labels and no
frequency renormalization. Zooms explicitly show native samples and use
different y-scales. All ten original datcon files, the 87 mode files, and
the installed rules CSV were hash-verified unchanged. No original datcon
was overwritten, and no production output, labels, or rules were changed.
