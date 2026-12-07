# E204118F01t035: upper-continuum crossing review, December 2, 2026

The subsequent [all-n upper-crossing comparison](upper_crossings_by_n.md)
completes visual coverage of all 65 TAE/mixed modes. It distinguishes smooth
inner crossings from localized spikes and jagged outer crossings, including
both behaviors within N8/1025E+02. Of 29 modes rejected only by the crossing
window gate, 24 have clearly smooth inner crossings, two have small nearby
kinks, and three reject at outer crossings.

Follow-up: the user confirms that all 13 shortlisted modes look good apart
from their upper-continuum crossings. This is recorded with current input
fingerprints in [user_visual_review.csv](user_visual_review.csv), without
production overrides. The subsequent [q-shear comparison](shear_comparison.md)
finds appreciable negative shear at the smooth crossings in Q62/A01/F01,
and compares these profiles with 199 mapped equilibria.

Nikolai reports that only one n=8 mode was considered good, while n=9
`egn09w.5345E+01`, `egn09w.6213E+01`, and other rejected modes look good.
This review confirms the selection counts and extends the November 30
two-mode preview to all n=8/n=9 TAE modes and every primary
`BAD_CONT_CROSS_WINDOW` rejection in the case.

The two named modes show substantial, smooth signed harmonics through their
upper crossings. Both pass every other enabled gate, including edge checks.
They fail because the smooth-crossing exception requires low amplitude as
well as low roughness. The physical reason for their smooth response remains
unresolved, as for Q62 and E205057A01t030; this audit does not assign new
physical labels or change the production rules.

## Current sorting and provenance

A fresh `scripts/sort_shot_mixed.py --method rules` run with frozen production
v13 reproduces all 677 installed gap classes, primary reasons, and final
decisions. Of these, 62 are TAE-like, 3 mixed, and 612 EAE-like. The 65
TAE/mixed modes yield 64 BAD and one final GOOD. The EAE-like modes are routed
separately; they are not 612 additional physical BAD decisions.

| n | TAE/mixed | Primary crossing rejection | Primary axis rejection | Primary grid-spike rejection | Final GOOD |
|---|---:|---:|---:|---:|---:|
| 1 | 0 | 0 | 0 | 0 | 0 |
| 2 | 1 | 0 | 1 | 0 | 0 |
| 3 | 4 | 2 | 1 | 1 | 0 |
| 4 | 7 | 2 | 5 | 0 | 0 |
| 5 | 6 | 3 | 2 | 1 | 0 |
| 6 | 4 | 4 | 0 | 0 | 0 |
| 7 | 8 | 3 | 3 | 2 | 0 |
| 8 | 9 | 7 | 0 | 1 | 1 |
| 9 | 11 | 11 | 0 | 0 | 0 |
| 10 | 15 | 12 | 0 | 3 | 0 |

All 44 primary crossing rejections are caused by upper crossings; 29 fire no
other enabled gate. No deduplication removals or manual overrides explain
the low GOOD count. `N8/egn08w.4937E+01` is the sole GOOD both before and after
deduplication.

The installed input fingerprints differ from the live files for all 69 n=1/2
entries, so the fresh run is the authority for current gates. All n=3..10
fingerprints match, including every n=8/n=9 mode. Fresh crossings agree with
the replay records to <1e-12. Raw and processed continuum frequencies agree
exactly at native samples in +/-0.01 crossing windows. This checks the local
reader processing, not the physical validity or harmonic-range convergence
of the original continuum calculation. No continuum recalculation was done.

All 696 recorded source hashes are unchanged after the audit, including all
original modes, ten `datcon#` files, equilibrium inputs, installed result
CSVs, rules configuration and invalid-input registry. The local run and
plots are in `research_archive/e204118f01t035_review_20261202/`.

## Why smooth modes fail

At the native 201-point radial grid, a crossing window extends +/-2 intervals
(+/-0.01 in r). It violates the gate if its maximum normalized harmonic
amplitude is >=0.25 or its maximum W/max(W) is >=0.05, where
W=sum_m |xi_m|^2. Each violating window is excused only if **both**
`A_cross < 0.2` and `K_cross < 0.1`. A_cross is the largest absolute signed
harmonic interpolated to the crossing, normalized by the global harmonic
maximum. K is the square root of second-difference energy divided by local
amplitude energy within +/-4 native intervals; it is not a direct test of
a physical resonance.

| Mode | Rejecting upper r | A_cross at these crossings | K_cross at these crossings | Other enabled gates |
|---|---|---|---|---|
| N9/5345 | 0.308702, 0.320936 | 0.769, 0.492 | 0.062, 0.071 | All pass |
| N9/6213 | 0.352107, 0.376150 | 0.304, 0.205 | 0.058, 0.058 | All pass |
| N8/4720 | 0.289035 | 0.707 | 0.098 | All pass |

These all satisfy the low-K condition but fail the amplitude condition.
N9/5345 has another inner crossing at 0.330936 that is exempt, and N9/6213
has an exempt near-node crossing at 0.363920. Their very weak outer crossings
do not reject.

For comparison, the sole GOOD, N8/4937, crosses at r=0.294117 close to a node:
A_cross=0.158 and K=0.099. Its window exceeds the base amplitude/energy
limits, but both exception conditions pass. Thus the current rule separates
these examples largely by where the crossing falls on the smooth lobe/node
structure. Smoothness alone does not earn an exception.

## Visual findings and scope

Inspected all saved signed harmonics on the native grid for 46 modes: all 44
primary crossing rejections plus the other two n=8 TAE modes. Plots include
full structures, enlarged core and outer crossing windows, and continuum
curves. The r=0.7 division in the plots is only a display choice.
[Per-mode observations](visual_observations.csv) are explicitly non-blind
assistant diagnostics, with prior exposure recorded. They are not GOOD/BAD
adjudications. The other 19 TAE/mixed modes and 612 EAE modes were audited
numerically but were not visually inspected here.

For n=8:

- **4058, 4359, 4489, 4720:** resolved smooth lobes/nodes at the rejecting
  inner crossings, with no localized resonance-like spike. All other enabled
  gates pass.
- **4937:** smooth crossing near a node; the sole final GOOD.
- **3560:** strong grid-scale alternating packet; primary grid-spike rejection.
- **3576:** rapid repeated lobes with coarse sampling; also fires the
  crossing-tail gate. Less clean as a smooth-mode example.
- **6470:** weak smooth inner crossing passes; rejection is at r=0.965452,
  where the window overlaps a narrow outer packet.
- **1025E+02:** a smooth core crossing at 0.627685 coexists with rejecting
  jagged outer crossings around 0.799–0.824; also fires the crossing-tail gate.

For n=9:

- **4090, 4177, 4267, 4365, 4488, 4636, 4776, 5345, 6213:** resolved
  smooth lobe/node passages at rejecting inner crossings without localized
  crossing spikes. All other enabled gates pass. The lower-frequency members
  have more rapid radial variation, so their numerical K can exceed 0.1 even
  without a separate isolated spike. This is a list of smooth-crossing
  examples, not a claim that every whole-mode feature is physically validated.
- **3910:** more rapidly varying repeated inner lobes; also fires the
  crossing-tail gate.
- **9599:** inner crossing at 0.540229 is weak and smooth and passes;
  rejecting crossings at 0.882951/0.887223 lie in jagged outer structure.

The effect is also visible at other n. Especially clear broad-lobe examples
are N4/4429, N5/4686 and N10/5816; each fails only the crossing-window gate
and has K<0.1 at its rejecting crossing. N6/3977 and /5826 also show smooth
crossing passages, although K exceeds the exception cutoff. Several other
modes have rapid repeated lobes or sharp outer structures; this inspection
does not support calling every continuum rejection a smooth physical mode.

The equilibrium has reversed q: q(0)=3.72260, q_min=2.68667 at
**r=sqrt(psi_N)=0.580**, and q_edge=8.53860. The named n=9 crossings are well
inside q_min. Reversed q is shared with Q62/A01, but it does not establish
the cause; the earlier reversed-q counterexamples still apply. The prior
local-flatness result is unchanged: some smooth crossings are locally flat,
but flatness is not common to all smooth modes across the cases.

## Plots and viewing commands

- [Nikolai's two n=9 examples](../../research_archive/e204118f01t035_review_20261202/nikolai_n9.png)
- [Rejected N8/4720 versus GOOD N8/4937](../../research_archive/e204118f01t035_review_20261202/n8_rejected_vs_good.png)
- [Focused two-page PDF](../../research_archive/e204118f01t035_review_20261202/focused_examples.pdf)
- [All 46 inspected modes](../../research_archive/e204118f01t035_review_20261202/all_crossing_rejections_and_n8_n9.pdf)

From the repository root with the NOVA Python environment active, view all
11 n=9 TAE modes:

```tcsh
python viz/view_modes_csv.py audits/e204118f01t035_20261202/n9_viewer.csv \
  --base_dir /p/nstxdigtwin/energetic_particles/nova/DiTw --topk 200
```

Replace `n9_viewer.csv` with `n8_viewer.csv` for all nine n=8 TAE modes, or
`n8_n9_smooth_crossings.csv` for the 13 smooth-crossing examples listed above.
Signed harmonics and continuum are shown by default; use left/right arrows
to navigate and q to quit. Manifests contain relative paths without labels.
All manifest paths and their mode/continuum loads were verified.

The compact retained evidence is [mode_summary.csv](mode_summary.csv),
[crossings.csv](crossings.csv), [summary_by_n.csv](summary_by_n.csv), and
[verification.json](verification.json). Full hashes, fresh sorter outputs,
plot-generation scripts and PNG/PDF sheets remain in the local research
archive. No rules, overrides, training labels or installed selections changed.
