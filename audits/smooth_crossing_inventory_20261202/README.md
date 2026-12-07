# Smooth upper-continuum crossings: case registry

December 2, 2026. Non-blind diagnostic inspection (`prior_seen=true`), using
native signed harmonics and the frozen production rules. These flags record
crossing morphology, not physical GOOD/BAD labels or manual overrides.

December 7 follow-up: the [beta comparison](beta_comparison_20261207.md) finds
a modestly higher median overall beta in the clear-example group (2.247%
versus 1.781%), with substantial overlap. Q62/A01/F01 are above the database
median, but M03 and A02 are lower-beta smooth examples; beta alone does not
separate smooth and spiky crossings.

## Requested cases

Both have pronounced reversed q, and both contain smooth upper crossings in
the requested toroidal number. Here r = sqrt(psi_N).

| Case | q(0) | q_min | r(q_min) | Representative | Rejecting upper crossings |
| --- | ---: | ---: | ---: | --- | --- |
| E204669M03t020 | 5.50085 | 4.42198 | 0.445 | N7/egn07w.2634E+01 | 0.264781, 0.275206, 0.300586 |
| E205072A02t034 | 5.00877 | 2.23844 | 0.680 | N4/egn04w.3434E+01 | 0.237601 |

These two modes fail **only BAD_CONT_CROSS_WINDOW**. Every other enabled
gate passes, including the edge-spike gates. The M03 crossing amplitudes
are 0.264, 0.361, 0.597, with K=0.0401, 0.0312, 0.0179. A02 has A=0.616
and K=0.0560. The smooth-crossing exception requires both A<0.2 and K<0.1;
these crossings are too strong to receive that exception, despite low K.
The raw signed harmonics show resolved lobes through the crossings.
Irregular far-edge structure remains visible, especially for A02/3434;
passing the edge gates is not a claim that every part of a mode is smooth.

All 16 TAE/mixed modes in M03/N7 and A02/N4 were inspected. M03/N7 has
three TAE-side modes; the other two, 1823 and 1843, have near-axis/grid
structure. A02/N4 has 13 TAE-side modes. Its 2121 and 2186 also have smooth
inner crossing passages, despite higher numerical K near their nodes.
Other A02/N4 modes, including 5871, 6375, and 2472E+02, show localized
kinks or spikes. A shot flag therefore means that it **contains** smooth
crossing examples; it does not describe all modes in the shot.

Fresh canonical full-shot runs reproduce all installed gap assignments,
primary reasons, and final decisions for the two requested cases (206 and
405 modes). The per-mode evidence is in [target_modes.csv](target_modes.csv)
and [target_crossings.csv](target_crossings.csv).

## What this adds to the q-profile question

The new examples do not support a common near-zero q shear. At M03/2634's
crossings dq/dpsi_N=-6.55, -5.92, -4.54; at A02/3434's crossing it is
-15.04. Their dimensionless flux-radius shears,
2 psi_N/q * dq/dpsi_N, are -0.194, -0.191, -0.178 and -0.443.

More decisively, **E205052A01t022/N9/egn09w.1506E+02** has a smooth upper
crossing with a strictly increasing mapped q profile: all 200 native q
increments are positive, q(0)=q_min=1.61230. The crossing is at r=0.276345,
A=0.76017, K=0.00729, and dq/dpsi_N=+2.04764. It fails only the crossing
window gate. A fresh full-shot replay and current-input signed inspection
support this example. Reversed q is therefore not necessary for this
observed morphology. Several other examples have their global q minimum
on axis but weak/complex profiles, which should not be confused with
strictly monotonic q.

Density is not a common discriminator either. M03 has an off-axis density
bump nearer r~0.45, while A02 decreases outward. M03's
rho(psi_N=0.5)/rho(0)=0.748 does **not** imply that its full profile lacks
a hollow region; a single-radius ratio misses that inner bump. A02's
ratio is 0.609. No causal explanation or continuum-consistency resolution
is established. The pending Q62/A01 superNOVA comparison remains useful;
the monotonic-q example supplies a contrasting control case.

## Registry and search scope

[shot_registry.csv](shot_registry.csv) contains all 200 inventory entries:

| Flag | Cases | Meaning |
| --- | ---: | --- |
| smooth_example_seen | 27 | At least one visually smooth upper-crossing example that passes the other enabled gates |
| local_smooth_with_other_structure | 46 | A locally smooth crossing exists, but the reviewed mode has rough structure or spikes elsewhere |
| candidate_needs_further_review | 21 | Current numerical candidates remain; the inspected representative was borderline or showed spikes |
| no_current_candidate_found_by_screen | 104 | This search did not establish a current candidate; not an absence claim |
| known_invalid_input | 1 | Whole-shot hold on G133964R06 |
| no_mode_data | 1 | Unpopulated nstxu_202806 |

The 27 clear-example cases comprise 13 pronounced reversed-q, 13 weak/complex,
and one strictly monotonic-q profile. The registry includes Q62, A01, F01,
and both newly requested cases. [confirmed_cases_viewer.csv](confirmed_cases_viewer.csv)
provides one inspected example per case. Existing user confirmations for
Q62/A01/F01 remain in their prior audit records; this registry adds assistant
morphological observations without replacing those reviews.

The initial search covers saved/current frozen-rule TAE/mixed outputs across
199 populated cases, excluding known-invalid scopes. It looks for rejecting
upper crossings at 0.05<=r<0.7 with A>=0.2. The strict numerical tier requires
every rejecting crossing to be an upper crossing in this range with K<0.1
and no other enabled gate firing; the relaxed tier uses K<0.2. A third tier
also admits one low-K crossing in an otherwise rough mode. These are search
heuristics, not new classifier gates.

All **977 proposed modes** were checked on current paired inputs. For 721,
saved input fingerprints matched; 256 required exact-mode canonical replays
(including 29 earlier representative replays). **970 modes in 94 cases**
still satisfy at least one candidate criterion; 459 modes in 56 cases meet
the strict tier. Seven historical candidates no longer qualify on current
inputs. [candidate_modes.csv](candidate_modes.csv) retains all 977 with
their current status and fingerprints, including those seven exclusions.

Visual inspection covers **111 distinct modes in 96 cases**, including all
16 targeted TAE-side modes and at least one representative of every current
candidate case. There are 30 smooth-example mode observations in 27 cases.
Every reviewed fingerprint was rechecked. Per-mode observations, plot
locations, and current gate summaries are in
[visual_observations.csv](visual_observations.csv); measured crossings are
in [reviewed_crossings.csv](reviewed_crossings.csv).

### Candidate-list clarification, December 7

The 977 proposals are a numerical search pool, not 977 confirmed smooth modes.
Among the 970 retained candidates, 884 are TAE-like and 86 are mixed. One of
the seven removed proposals now routes to EAE-like; the other six remain
TAE-side but fail the search criteria. These counts refer to the December 2
input recheck, not a new sorter run.

Of the 970, **681 fail only BAD_CONT_CROSS_WINDOW; 289 also fail other enabled
gates**. A primary crossing reason alone does not establish that other gates
passed. The strict tier has 459 modes; the inclusive relaxed tier has 650.
Another 31 crossing-only rejects qualify through one low-K crossing despite
other rejecting crossings outside the relaxed criteria. The 289 additional-gate
rejects enter through the same isolated-low-K search tier. Low K is a numerical
screening measure, not visual confirmation.

The registry's 111-row visual table contains 97 of the original proposals
(95 retained and two removed), plus 14 targeted modes outside that pool.
Within those 97: 28 clear smooth examples, 46 locally smooth with other
structure, 15 crossing spikes/kinks, five borderline, two with no current
rejection, and one with other structure. The 30 clear examples quoted above
include two targeted modes outside the candidate pool. Earlier and subsequent
reviews also exist; these are counts of this particular visual table.

The registry assigned no new human GOOD/BAD labels or production overrides.
Some candidates already had human labels: 33 overlap the active training list,
of which 31 have matching saved mode/continuum fingerprints and human BAD
labels. The other two have historical GOOD labels but changed fingerprints.
Another 23 Q62 candidates overlap its preserved v3 labels (six GOOD, 17 BAD);
Q62 remains suspended from active training, and these path overlaps do not by
themselves validate every historical label against the registry inputs.
Six candidates match the user's fingerprinted F01 smooth-morphology observations;
those observations were not production overrides. The assistant's visual
categories in this registry must be kept distinct from these human labels.

**Completeness limits:** this is a candidate registry, not an exhaustive
census of physical modes. Some saved noncandidate inputs are stale; those
cases were not all fully reprocessed. `input_coverage` records that limit.
Modes routed to EAE/BAE, crossings outside the search range, and smooth
node crossings with higher K can be missed. A02/2121 and /2186 illustrate
the latter and were found through the complete targeted inspection.
One rough representative cannot clear an entire case. No negative flag
should be interpreted as proving that the phenomenon is absent.

## Viewing and retained artifacts

From the repository root, with the NOVA Python environment active:

```tcsh
python viz/view_modes_csv.py audits/smooth_crossing_inventory_20261202/target_examples_viewer.csv \
  --base_dir /p/nstxdigtwin/energetic_particles/nova/DiTw --topk 200
```

Use `target_all_viewer.csv` for all 16 targeted TAE/mixed modes, or
`confirmed_cases_viewer.csv` for the 27 case representatives. The optional
`all_candidates_viewer.csv` contains all 970 current numerical candidates;
use `--topk 1000` to include the full list. Left/right arrows navigate; q quits.

Standalone local figures:

- [Two requested examples](../../research_archive/smooth_crossing_inventory_20261202/focused/signed_review.pdf)
- [All targeted modes](../../research_archive/smooth_crossing_inventory_20261202/targets/signed_review.pdf)
- [Five-case q, shear, and density comparison](../../research_archive/smooth_crossing_inventory_20261202/five_profiles.pdf)
- [Monotonic-q counterexample](../../research_archive/smooth_crossing_inventory_20261202/monotonic_counterexample.pdf)

The local reproduction scripts, isolated full-shot and exact-mode replays,
input audit, PNG review sheets, and detailed hashes are under
`research_archive/smooth_crossing_inventory_20261202/` (ignored archive).
The refresh review was rendered in two batches; the per-mode sheet paths
are authoritative. The interrupted intermediate PDF is not used as evidence.
[verification.json](verification.json) records counts and checks, including
641 unchanged target-source hashes. Original datcon files, mode files,
installed outputs, production rules, and physical labels were not changed.
