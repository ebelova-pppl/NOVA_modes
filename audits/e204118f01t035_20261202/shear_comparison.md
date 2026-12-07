# Q shear at smooth upper crossings: December 2, 2026

All three suspect cases have off-axis q minima, but **unusually small
|dq/dpsi| is not a common property of their reviewed smooth crossings**.
Those crossings lie on descending q, with appreciable negative shear.
The three previously inspected resonance-like examples have smaller shear
magnitudes at their crossings. These observations test the suggested
low-shear explanation; they do not establish a different causal mechanism.

## Coordinates, inputs and comparison scope

Use normalized poloidal flux psi_N and r=sqrt(psi_N), consistent with the
mode/continuum plots. The requested derivative is dq/dpsi_N. A derivative
with respect to dimensional flux would also depend on each case's flux
normalization. To compare a dimensionless measure, also compute

```
s_hat_psi = (r/q) dq/dr = (2 psi_N/q) dq/dpsi_N.
```

This is shear in the flux-radius coordinate, not a separately reconstructed
geometric-minor-radius derivative. Neither quantity here is the local slope
of the upper continuum.

Fresh `load_equilibrium` calls validate mapped q and pressure against
`mapdsk.cdf`, `mpout1`, and `qpvspsi.dat` and reconstruct NOVA's confirmed
iden=4 ion mass density from TRANSP. All three suspect q minima are interior:

| Case | q(0) | q_min | r at q_min | q(0)-q_min |
|---|---:|---:|---:|---:|
| G121123Q62 | 2.86065 | 2.10255 | 0.300 | 0.75809 |
| E205057A01t030 | 3.97976 | 3.02748 | 0.565 | 0.95227 |
| E204118F01t035 | 3.72260 | 2.68667 | 0.580 | 1.03593 |

Of the bounded 200-case inventory, 199 equilibria load and validate. The
unpopulated `nstxu_202806` entry lacks `mapdsk.cdf` and is excluded. There are
69 strictly off-axis sampled minima. For a clear reversed-q comparison,
retain the earlier practical screen q(0)-q_min>0.05 and 0.05<r_qmin<0.95:
49 cases satisfy it. Another 75 have monotonic increasing q to numerical
tolerance; 75 have weaker reversals or other nonmonotonic shapes. This screen
is a population grouping, not a physical threshold or a mode-validity test.

The three suspects are excluded from every reference group: comparisons use
46 other pronounced reversed-q cases, 75 monotonic cases, and 75 weak/complex
cases. Each equilibrium has equal weight, evaluated at exactly the same
radius as the target crossing. No claim is made that all reference cases
have resonant spikes; only the three explicit mode references below have
prior visual evidence of resonance-like features.

The selected smooth-mode set is the earlier 11-mode Q62 family (nine N9,
two N10), the ten user-reviewed A01/N9 modes, and the thirteen newly
user-confirmed F01/N8,N9 modes. Current mode/continuum fingerprints match
installed records for all 37 selected modes, including the three spike
references. Freshly recomputed crossings match stored radii within 1e-12.
Use all upper crossings in 0.05<=r<0.7, including exempt/weak crossings:
54 crossings from the 34 smooth examples and 3 reference crossings. Q62's
very weak near-axis roots at r~0.012 and outer crossings are outside scope;
they remain recorded in the local exclusion table.

## Measured shear at actual crossings

| Reviewed set | Modes / crossings | Crossing r range | dq/dpsi_N range | s_hat_psi range |
|---|---:|---:|---:|---:|
| Q62 smooth | 11 / 11 | 0.20707–0.28051 | -7.813 to -1.129 | -0.299 to -0.084 |
| A01 smooth | 10 / 16 | 0.24586–0.33183 | -5.847 to -3.735 | -0.245 to -0.197 |
| F01 smooth | 13 / 27 | 0.22228–0.37615 | -7.061 to -3.065 | -0.295 to -0.207 |

Q62 has nearly zero dq/dpsi_N at r=0.30 because its q-min is there. However,
the reviewed smooth crossings occur inward of that minimum. At r=0.20,
its dq/dpsi_N is -8.616; at r=0.40 it has changed sign to +3.122. Thus a
single value at r=0.30 would misrepresent the selected crossing region.

For fixed-radius context, at r=0.30:

- A01: dq/dpsi_N=-4.470, s_hat_psi=-0.234.
- F01: dq/dpsi_N=-4.648, s_hat_psi=-0.267.
- The 46 reversed-q references have median **|dq/dpsi_N|=1.766**,
  with interquartile range 0.743–2.585.
- The 75 monotonic references have median |dq/dpsi_N|=1.868,
  with interquartile range 1.208–2.429.

At the actual smooth crossings, the median matched-radius percentile of
|dq/dpsi_N| among the 46 reversed references is 74% for Q62 and 85% for
both A01 and F01. Across individual crossings, the ranges are 43–87%,
78–87%, and 67–87%, respectively. The corresponding median percentiles of
|s_hat_psi| are 85%, 83%, and 87%. These are descriptive ranks across
equilibria, not independent-mode significance tests.

## Previously inspected spike references

| Case / mode | r_cross | dq/dpsi_N | s_hat_psi |
|---|---:|---:|---:|
| E205042A01t020 / N2/5510 | 0.473636 | -0.854 | -0.0818 |
| E205045A01t027 / N2/8784 | 0.354393 | -1.620 | -0.1485 |
| E205052A01t035 / N1/9044 | 0.205675 | -1.714 | -0.0709 |

All three have reversed q and negative shear at the crossing. The first is
the user's accepted strong spike example. The other two place comparable
evidence inside the requested r~0.2–0.4 interval. Low shear therefore does
not separate the smooth examples from these spike references. The selected
smooth cases instead tend to have larger negative shear magnitudes. More
matched examples would be needed to test whether that tendency is relevant
to the physical mechanism.

## Other distinguishing properties

**The q depressions are pronounced in all three.** Their q(0)-q_min values
are at the 93rd–95th percentiles of the other 196 equilibria, but only the
72nd–80th percentiles within the pronounced reversed-q group. The 5510
reference has a sizable depression too (~0.682). Reversed q and a substantial
drop are therefore shared features, not unique identifiers of smooth crossings.

**A01 and F01 are especially similar to each other.** They have nearly the
same q-profile shape and q-min radius, and broad ion mass-density profiles
with modest off-axis maxima. For the NOVA iden=4 density:

| Case | rho(psi_N=0.5)/rho(0) | Peak rho/rho(0) | Peak r |
|---|---:|---:|---:|
| A01 | 1.15595 | 1.1635 | 0.745 |
| F01 | 1.13385 | 1.1538 | 0.770 |
| Q62 | 0.66077 | ~1.0002 | ~0.070 |

A01 and F01 have the two highest half-flux/axis ratios among all 199 cases;
the next is E205035A01t020 at 1.04393. Here psi_N=0.5 means r=0.707,
**not r=0.5**. Near the actual crossing region the density is almost flat:
A01 rho/rho(0) is 1.0038, 1.0011, 1.0033 at r=0.2,0.3,0.4; F01 is
1.0009,0.9870,0.9774. This provides a concrete profile similarity to examine
for A01/F01. Q62's density decreases over that region, so the off-axis peak
does not explain all three suspect cases by itself.

The broader scalar check does not identify a common extreme pressure/beta
condition: the axis pressure proxy 2 mu0 p_axis/B_v^2 is 0.358 for Q62,
0.119 for A01 and 0.150 for F01 (98th, 53rd and 62nd percentiles among
the other cases). This is an axis proxy, not volume-averaged beta. Q62 also
differs strongly in B_v and elongation. Thus the present evidence identifies
profile similarities and distinctions without resolving the continuum issue.

## Numerical checks and saved evidence

The primary derivative is the native nonuniform-psi three-point gradient,
interpolated to each crossing. Cross-checks use dq/dr divided by 2r and
five-/nine-point local linear fits in psi_N. All four estimates are negative
at every retained crossing. The maximum spread relative to the primary
value is 5.26% (Q62); the median spread is 0.91%. The finding of appreciable
negative shear is therefore not sensitive to these derivative choices. All 852 recorded source
hashes remained unchanged, including the source continua. No NOVA calculation,
production rerun, label override or training change was performed in this
follow-up. The F01 user's observation is preserved separately.

Retained data: [crossing values](shear_crossings.csv),
[set summaries](shear_summary.csv), [population scalars](shear_population.csv),
[reference statistics](shear_reference_statistics.csv),
[mode provenance](shear_mode_checks.csv), and
[verification](shear_verification.json).

Local plots, each also available as PDF:

- [q and shear with actual crossings](../../research_archive/shear_comparison_20261202/q_and_shear.png)
- [Comparison with reversed and monotonic populations](../../research_archive/shear_comparison_20261202/population_shear.png)
- [q and mass-density comparison](../../research_archive/shear_comparison_20261202/q_and_density.png)

The full local archive is `research_archive/shear_comparison_20261202/`.
Reproduce with `analyze.py --data-root /path/DiTw --sort-root /path/sort_outputs`,
then `plot.py`, using the project's scientific Python environment. The scripts
reuse the shared equilibrium, mode and continuum readers. Population results
describe the available case inventory, not a random or independent sample of
discharges; repeated times from the same discharge can be present.
