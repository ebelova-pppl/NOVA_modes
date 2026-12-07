# Plasma beta and smooth upper-continuum crossings

December 7, 2026. Read-only equilibrium comparison using the December 2
non-blind morphology registry. No new mode inspection or physical labels.

The clear smooth-example cases have a modestly higher median beta, with a
large overlap with the remaining cases. The original Q62/A01/F01 cases are
above the database median, but M03 and A02 provide lower-beta smooth examples.
Beta alone does not distinguish smooth from spiky upper crossings.

## Definitions and coverage

The main comparison uses the final named `outequ: av-beta` diagnostic:

`beta_volume = 2 mu0 <p>_V / <B_t^2 + B_p^2>_V`.

This is a ratio of volume averages, not the volume average of local `2 mu0 p/B^2`.
The current inspected `eqsolvAnis.f` computes it as
`2*pav/(bt2av+bp2av)` (line 5158). The printed identity is checked in every
complete case to within 0.01%, consistent with its five-significant-digit output.
The normalization follows the previously verified pressure convention,
`pa = mu0 p / B_v^2`, where B_v is the vacuum toroidal field at the midplane
geometric center. Two supplementary quantities are retained separately:

- `beta_T_reference = 2 mu0 <p>_V / B_v^2 = 2*outequ:av-pres`.
- `beta_reference(r) = 2 mu0 p(r)/B_v^2 = 2*mapdsk.cdf:pa(r)`;
  this pressure-based profile uses a fixed reference field, not local B(r,theta).

All reported beta values are percentages. The NetCDF `Beta=0.78` placeholder
and its unverified `BetaN` field are not used. `beta_axis_local_pct` in the
CSV retains `outequ:beta-0` separately from the reference-field axis estimate.

There are 200 registry entries: 199 populated equilibria, minus the whole-case
invalid-input hold G133964R06, leave 198 usable mapped-pressure profiles.
G142301E55 has a truncated `outequ`, so the global-beta comparison covers
**197 cases: 27 clear smooth-example cases and 170 remaining cases**.
The profile comparison has 27 versus 171 cases. These represent 46 physical
discharge numbers, with 18 represented in the clear-example group; time slices
and alternate runs are not statistically independent.

The remaining group includes local smooth crossings with other rough structure,
borderline candidates, and cases where the numerical screen found no candidate.
It is **not an established negative-control population**. The registry's
TAE/mixed routing, radial search limits, and incomplete negative coverage remain
in force. No significance or causal claim follows from these descriptive counts.

## Comparison

| Group | Cases | Median overall beta | Middle 50% | Mean |
| --- | ---: | ---: | ---: | ---: |
| Clear smooth example | 27 | 2.247% | 1.619–3.246% | 2.892% |
| Remaining cases | 170 | 1.781% | 0.782–3.489% | 2.753% |
| Local smooth crossing with other structure | 46 | 2.990% | 1.618–6.586% | 4.267% |
| Candidate needing further review | 20 | 1.807% | 1.171–2.827% | 2.121% |
| No current candidate found by screen | 104 | 1.399% | 0.701–2.729% | 2.205% |

The clear-group median is 26% higher than the remaining-group median, but their
means are close and their distributions overlap substantially. The group with
other rough structure has a higher median than the clear group. Thus an elevated
beta distribution is not specific to clean smooth-crossing modes.

| Restricted comparison | Clear / remaining cases | Median beta: clear / remaining |
| --- | ---: | ---: |
| Pronounced reversed q | 13 / 35 | 3.108% / 2.384% |
| Weak or complex q | 13 / 61 | 2.014% / 1.764% |
| Strictly monotonic q | 1 / 74 | 2.755% / 1.504% |
| E cases only | 24 / 130 | 2.048% / 1.312% |
| Nonrotating mapped cases (`imach=0`) | 26 / 166 | 2.165% / 1.674% |

The monotonic-q smooth group contains only one case. The E-case comparison
shows a larger descriptive shift, but still no beta threshold separating
the behaviors. Within reversed q, even the group means are nearly equal:
3.565% versus 3.598%.

Using reference-field toroidal beta instead gives medians 3.083% versus
2.454%. In the crossing region, reference-field pressure beta at r=0.2,
0.3, and 0.4 has medians 10.956%, 9.536%, and 7.562% in the clear group,
versus 9.758%, 8.043%, and 6.321% in the remaining group. The interquartile
ranges overlap at all three radii; this is not a comparison of poloidally
resolved local beta at individual crossings.

## Named examples

| Case | Overall beta | Reference-field toroidal beta | Overall-beta percentile |
| --- | ---: | ---: | ---: |
| G121123Q62 | 10.578% | 13.916% | 97th |
| E205057A01t030 | 3.368% | 4.600% | 73rd |
| E204118F01t035 | 3.964% | 5.563% | 82nd |
| E204669M03t020 | 0.932% | 1.308% | 26th |
| E205072A02t034 | 1.263% | 1.801% | 33rd |
| E205052A01t022, monotonic-q smooth example | 2.755% | 3.878% | 64th |
| E205042A01t020, spiky N2/5510 | 0.870% | 1.188% | 25th |
| E205045A01t027, spiky N2/8784 | 2.091% | 2.703% | 55th |
| E205052A01t035, spiky N1/9044 | 3.234% | 4.658% | 72nd |

Percentiles use midranks among the 197 usable global-beta cases. Q62 is high,
but M03 and A02 are below the 1.843% database median. The spiky 5510 case is
close to M03; the spiky 9044 case is close to A01. F01's
[complete TAE-side review](../e204118f01t035_20261202/upper_crossings_by_n.md)
also shows smooth and spiky upper crossings within the same equilibrium.
This excludes a simple shot-global-beta threshold as a complete explanation;
it does not exclude an interaction between pressure, geometry, and mode structure.
The physical cause and the pending superNOVA comparison remain open.

## Validation and artifacts

All 199 equilibria were freshly loaded through `src/nova_equilibrium.py`;
mapped q/pressure/flux copies agree, all axis reference betas match the
December 2 extraction, and q scalars match the registry. One case,
`nstxu_204202` (`imach=1`), has a 2.715% difference between the printed and
mapped central pressures. Its printed global beta is retained as that
diagnostic, without treating the two pressure values as identical. Omitting
this case changes the remaining-group median from 1.781% to 1.764%; excluding
all five rotating mapped cases likewise preserves the conclusion. This audit
does not resolve that mapping difference. Other central-pressure differences
are below 1%.

All 999 recorded input/script hashes were unchanged at completion. No mode,
datcon, equilibrium input, rule, override, label, or installed output was changed.
The compact evidence is [beta_population.csv](beta_population.csv),
[beta_summary.csv](beta_summary.csv), and
[beta_verification.json](beta_verification.json).

Local scientific figures: [comparison PDF](../../research_archive/smooth_crossing_beta_20261207/beta_comparison.pdf)
and [PNG](../../research_archive/smooth_crossing_beta_20261207/beta_comparison.png).
Reproduction script, numerical checks, full hashes, and profile arrays are in
`research_archive/smooth_crossing_beta_20261207/` (ignored local archive).
