# Local upper-continuum flatness at smooth crossings

November 30, 2026. The user proposed that a small d(omega_upper)/dr might
be associated with the missing resonance-like spikes and clarified that
the hypothesis concerns a **locally flat section**, not an extremum. This
audit measures local slopes and frequency excursions; it does not use an
extremum-distance criterion or change classifier rules.

## Result

Local flatness is not shared by all ten user-reviewed smooth n=9 modes in
E205057A01t030. Seven modes—1277, 1301, 1328, 1441, 1491, 1617, and 1699—
have rejecting crossings on rising sections where the upper frequency
varies by **6.3–7.1% across r_cross +/-0.01**. The native spacing is 0.005,
so this spans four grid intervals. Some crossings of 1359, 1378, and 1549
are flatter. Flatness could still influence individual responses, but
these measurements do not support it as a necessary condition for the
observed smooth crossings.

Define S=(1/omega_mode) Delta(omega_upper)/Delta(r), using the native
interval containing the crossing. Excursion is
100*(max(omega_upper)-min(omega_upper))/omega_mode over r_cross +/-0.01.
It measures the frequency range within the window rather than just the net
endpoint change, which could cancel when the curve bends. Frequency is
the square root of datcon's omega-squared values; r=sqrt(psi_N).

| E205057 n=9 token | Rejecting inner crossing r | S at those crossings | Window excursion at those crossings [%] |
| --- | --- | --- | --- |
| 1277 | 0.245864 | +4.75 | 6.96 |
| 1301 | 0.247792 | +4.71 | 7.02 |
| 1328 | 0.250008 | +3.28 | 7.08 |
| 1359 | 0.253554; 0.269716; 0.277716 | +3.25; -1.75; +2.01 | 5.28; 1.67; 4.44 |
| 1378 | 0.256588; 0.265845 | +1.31; -1.74 | 3.82; 1.66 |
| 1441 | 0.285680 | +4.45 | 6.93 |
| 1491 | 0.289550 | +4.37 | 6.62 |
| 1549 | 0.295918; 0.308850; 0.318468 | +1.41; -1.15; +1.28 | 4.03; 1.02; 3.79 |
| 1617 | 0.325729 | +4.17 | 6.35 |
| 1699 | 0.331833 | +3.72 | 6.33 |

All tokens in this table have suffix E+02. Mode 1378 has another inner
upper crossing at r=0.280495 that does not reject; it is retained in the
complete crossing CSV rather than hidden. The table focuses on the
15 rejecting inner crossings; there are 16 inner upper crossings in total.
Small-amplitude outer crossings are retained separately in the full CSV.

For 1617 and 1699, the native absolute slopes are approximately +16.77 and
+15.33 NOVA frequency units per normalized radius. Their centered-gradient
estimates are +15.10 and +14.87; their normalized five-point fit slopes
are +3.24 and +3.48. Thus the rising-section observation is not an artifact
of a single finite-difference choice.

## Comparison examples

- **E204118F01t035/N9/5345E+01:** its rejecting crossings at r=0.308702 and
  0.320936 have S=+2.49 and -1.11, with excursions 4.16% and 1.03%. The
  second crossing is a clear example of the user's locally flat-section
  observation. The five-point fit there gives S=-0.44.
- **E204118F01t035/N9/6213E+01:** crossings at r=0.352107 and 0.376150 have
  S=+1.59 and +2.46, with excursions 3.68% and 3.99%. These are shallower
  than the steepest E205057 cases but have finite local slopes.
- **E205016A01t017/N2/1525E+02:** its sharp-change crossing near r=0.202245
  has S=+4.86, close to E205057/1277's +4.75 despite their differing local
  morphology. Its excursion is 9.22%. The other two rejecting upper
  crossings have larger slope magnitudes and excursions.
- **E205016A01t017/N6/1537E+02:** its sharp change near r=0.366516 has
  S=-7.51 and a 16.79% excursion. This illustrates that steeper examples
  exist, without establishing a universal relation between slope and
  resonance-like appearance.

This is a deliberately selected, non-blind set, not a correlation study.
The observations do not establish that continuum slope is irrelevant,
nor do they determine damping or coupling to a specific continuum branch.
Small slope does not by itself specify the strength of the singular
response: resonant-eigenfunction coupling enters the analysis separately
([Wright & Thompson, 1994](https://awright0.github.io/publications/PoP_WT1994.pdf)).
Numerical representation near a continuum resonance also matters
([Bowden et al., 2014](https://arxiv.org/abs/1402.6389)). Neither paper is
used to assign a physical verdict to these particular stored modes.

## Measurements, checks and plots

Generated output: `research_archive/upper_crossing_slopes_20261130/`.

- `local_flatness_comparison.pdf` / `.png`: mode profiles and local upper
  frequency for 1617, 1699, the flatter E204118/5345 crossing, and the sharp
  E205016/N2/1525 comparison. All rows use identical radial window widths,
  signed-amplitude limits, and frequency-percentage limits.
- `all_ten_n9_slope_table.pdf` / `.png`: all 15 rejecting crossings for the
  ten original modes, including finite-difference and five-point fit slopes.
- `all_upper_crossings.csv`: all 61 upper crossings for the 14 modes,
  including non-rejecting and outer crossings.
- `rejecting_inner_crossings.csv`: 23 rejecting inner crossings, retained
  compactly here as [continuum_flatness.csv](continuum_flatness.csv).
- `mode_summary.csv`, `basis_range_slope_check.csv`, `verification.json`,
  `analyze.py`: aggregate values, range-check comparison, provenance and
  reproducible extraction.

The audit reuses shared NOVA mode/continuum readers and crossing detection.
Every live input fingerprint matches its recorded production-v13 evidence.
All inner local windows are identical between raw and processed continuum
frequencies, so tail repair did not create the measured flatness or slopes.
Reported primary slopes use native-cell frequency secants. The CSV also
records centered gradients, five- and nine-point linear fits, and the
exact derivative of the piecewise-linear omega-squared interpolant used
for crossing locations. Window endpoints use that same interpolant.

The basis-matched n=9 continuum gives the same result: at the original 16
inner crossing locations the largest absolute secant-slope change is
2.08e-8 NOVA frequency units per normalized radius. This compares slopes
at fixed original crossing positions, whose negligible shifts were already
quantified in the earlier reconstruction audit. All source hashes were
verified unchanged; no datcon files, rules, labels or selections were edited.
