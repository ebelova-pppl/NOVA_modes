# F01: smooth and spiky upper crossings across n

December 2 follow-up for `nstxuE204118F01t035`. F01 mostly repeats the
smooth-inner-crossing behavior in otherwise acceptable modes, but it does
contain upper crossings with localized spikes and jagged structure. Inner
and outer crossings need to be distinguished, sometimes within the same mode.

## Comparable subset: all other enabled gates pass

Of the 29 modes rejected **only** by `BAD_CONT_CROSS_WINDOW`:

- 24 have clearly smooth appreciable inner crossings.
- 2, N4/5411 and N5/5642, have small nearby kinks; no isolated spike is
  centered at the crossing itself.
- 3 have weak smooth inner crossings but reject at outer crossings:
  N8/6470, N9/9599, and N10/9560. For 6470 the rejection window catches
  the flank of a nearby narrow edge packet, rather than a spike centered
  exactly on the interpolated crossing.

| n | Crossing-only rejected modes | Clearly smooth inner crossings | Other observations in this subset |
| --- | ---: | ---: | --- |
| 1–3 | 0 | 0 | Other gates reject the available lower-n TAE-side modes; n=1 has no TAE/mixed modes |
| 4 | 2 | 1 | 4429 smooth; 5411 has a small nearby kink |
| 5 | 2 | 1 | 4686 smooth; 5642 has a small nearby kink |
| 6 | 2 | 2 | 3977 and 5826 have resolved crossing passages |
| 7 | 0 | 0 | Available crossing rejects also fail other gates |
| 8 | 5 | 4 | 4058, 4359, 4489, 4720 smooth; 6470 rejects at the outer packet |
| 9 | 10 | 9 | 4090 through 6213 in the prior nine-mode list are smooth; 9599 rejects at outer crossings |
| 10 | 8 | 7 | 4211, 4395, 4484, 4597, 4908, 5170, 5816 smooth; 9560 rejects at outer crossings |

N8/4937, the sole final GOOD, also crosses smoothly near a node and receives
the low-amplitude/low-K exception. It is additional to the 29 rejected modes.
These are crossing-morphology observations, not new physical GOOD labels.

## Explicit spike/rough-crossing examples

**N3/egn03w.1026E+02:** the clearest interior localized example. The upper
crossing is at r=0.543300; several signed harmonics show positive/negative
spike-like deflections at the adjacent native point r=0.540 (less than one
grid interval away). A_cross=0.1991, K=0.9474, and the crossing-window maximum
amplitude is 0.2738. It also has sharp outer crossing structure around
r=0.792–0.835. The crossing-tail and extended-continuum-noise gates also fire.
This is a visible crossing feature, not proof of the physical cause of a resonance.

**N8/egn08w.1025E+02:** a particularly useful within-mode contrast. It has a
smooth appreciable upper crossing at r=0.627685 (A=0.3484, K=0.0402), but sharp
signed spikes and jagged structure around upper crossings at r=0.799–0.824.
The crossing-tail gate also fires. A shot-wide or even mode-wide binary
"all crossings are smooth" description would lose this distinction.

**N9/egn09w.9599E+01:** weak smooth inner crossing at r=0.540229; jagged outer
crossings at r=0.882951 and 0.887223. This mode passes all other enabled gates,
so an outer-crossing counterexample exists even in the comparable subset.

Further outer examples are N7/9657 (r~0.860–0.901), N10/9560 (r~0.870), and
N10/9973 (r~0.825–0.876). N8/6470's window overlaps a narrow edge packet near
its r=0.965452 crossing; it should not be described as an isolated spike
exactly centered on that crossing.

[Three-mode comparison figure](../../research_archive/f01_upper_crossings_by_n_20261202/contrast/signed_review.pdf):
N3/1026E+02 interior spike, N8/1025E+02 smooth-inner/spiky-outer coexistence,
and N9/5345 smooth inner crossings.

## Full TAE-side coverage

The follow-up inspected the 19 modes omitted from the earlier visual review,
bringing coverage to all **65 TAE/mixed modes**. The earlier 46 observations
are reused, with the relevant contrasts re-inspected. All 65 current paired
input fingerprints match. The 612 EAE-routed modes are outside this review;
an absence of TAE/mixed modes at n=1 is not an absence of saved n=1 modes.

| n | TAE/mixed modes | Modes with upper crossings | Inner-crossing observations across this full set |
| --- | ---: | ---: | --- |
| 1 | 0 | 0 | No TAE-side examples |
| 2 | 1 | 1 | Upper crossing lies within a jagged near-axis packet |
| 3 | 4 | 4 | Three jagged crossing neighborhoods; 1026E+02 has a localized interior spike |
| 4 | 7 | 3 | Two smooth (4345, 4429), one small nearby kink; four have no upper crossing |
| 5 | 6 | 5 | One smooth, one small nearby kink, one rapid repeated-lobe mode, two grid-scale packets |
| 6 | 4 | 4 | Two smooth; two rapid repeated-lobe modes |
| 7 | 8 | 4 | Three rapid repeated-lobe modes; one weak smooth inner crossing with rough outer crossings |
| 8 | 9 | 9 | Six smooth inner crossings, one weak smooth inner crossing, one rapid repeated-lobe mode, one grid-scale packet |
| 9 | 11 | 11 | Nine smooth inner crossings, one weak smooth inner crossing, one rapid repeated-lobe mode |
| 10 | 15 | 13 | Seven smooth, two weak smooth, three rapid repeated-lobe modes, one grid-scale packet; two have no upper crossing |

Here "inner" is r<0.7, the diagnostic plotting division, not a physical
boundary. The principal smooth family is around r=0.2–0.4. Rapid repeated
lobes are kept separate from an isolated crossing-associated spike: a large K
in an oscillatory mode does not by itself establish a resonance. Likewise,
smoothness of an upper crossing does not remove axis or edge defects elsewhere.
For example N4/4345 has a smooth inner crossing but a severe axis packet.
N10/2694 has a conspicuous feature at a **lower** crossing; it is correctly
excluded as an upper-crossing counterexample.

Retained data:
[all 65 observations](upper_morphology_all_n.csv),
[counts by n](upper_morphology_by_n.csv),
[verification](upper_morphology_verification.json).
The existing [crossing measurements](crossings.csv) contain the numerical
coordinates and diagnostics. All 696 original source hashes remain unchanged;
there were no datcon, mode, production-rule, or physical-label changes.

## View the contrast or counterexamples

With the NOVA environment active, from the repository root:

```tcsh
python viz/view_modes_csv.py audits/e204118f01t035_20261202/upper_contrast_viewer.csv \
  --base_dir /p/nstxdigtwin/energetic_particles/nova/DiTw --topk 200
```

Use `upper_spike_examples_viewer.csv` for six spike/rough-crossing examples,
or `all_tae_modes_viewer.csv` for all 65 TAE/mixed modes. All manifests are
path-only. Additional review sheets and the reproduction script are under
`research_archive/f01_upper_crossings_by_n_20261202/`; existing sheets remain
in the earlier F01 archive. Per-mode records give exact sheet paths.
