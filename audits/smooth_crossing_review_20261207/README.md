# Manual review of 459 smooth-crossing candidates

Prepared December 7, 2026 at the user's request. The user intends to add
manually approved modes to the accepted TAE list with the explicit flag
`SUSPICIOUS_SMOOTH_CROSSING`. This package prepares that review; acceptance
depends on the user's individual decisions. It is a non-blind post-rule review.

**Completed December 7:** Elena labeled all 459 modes: **381 GOOD, 78 BAD**,
with no missing or unresolved rows. All 459 current input fingerprints match.
The GOOD modes are now incorporated in the shared accepted catalog with the
suspicious-crossing flag; details are below.

[candidates.csv](candidates.csv) contains exactly the strict subset of the
December 2 registry: **459 modes in 56 cases, 441 TAE-like and 18 mixed**.
Every mode fails only `BAD_CONT_CROSS_WINDOW`; all other enabled gates pass.
All rejecting crossings are upper crossings at `0.05 <= r < 0.7` with K<0.1,
and at least one has A>=0.2. This is a numerical shortlist, not a prior visual
acceptance. The original BAD rule decision is preserved in the input CSV.

All 459 live mode/continuum fingerprints match the checked records. All modes
and continua load, all modes have 201 radial samples, and current known-invalid
scopes are excluded. [verification.json](verification.json) records the checks;
[counts_by_shot.csv](counts_by_shot.csv) gives the 56-case breakdown. Paths in
the manifest are portable `shot/N#/filename` paths relative to the data root.
The `acceptance_flag` column states the flag to retain **if approved**.

## Start or resume on Flux

From the repository root, with the NOVA Python environment active and a
working graphical display, run this in the user's `tcsh` shell:

```tcsh
setenv NOVA_DATA /p/nstxdigtwin/energetic_particles/nova/DiTw
python scripts/label_modes_fast.py "$NOVA_DATA" \
  --mode-list audits/smooth_crossing_review_20261207/candidates.csv \
  --csv_out audits/smooth_crossing_review_20261207/manual_overrides.csv \
  --adjudication all --reviewer Elena --no-rf \
  --good-reason "SUSPICIOUS_SMOOTH_CROSSING: visually accepted; continuum consistency unresolved"
```

The labeler reads these listed paths directly across all cases, ordered by
case, n, and frequency. It does not scan the entire data tree. Signed
harmonics, the continuum and mode frequency, and the harmonic-index spectrum
are shown. The plot title includes progress through the current session.

Enter a letter **in the terminal**, then press Enter:

| Input | Effect |
| --- | --- |
| `g` | Save GOOD with the suspicious-crossing reason automatically; advance |
| `b` | Save BAD after entering a short reason; advance |
| `r` | Save REVIEW after entering a short reason; keep out of accepted modes |
| `u` | Undo the previous decision in this session and return to that mode |
| `q` | Quit; decisions already entered remain saved |

Use `g` when the signed structure looks physically acceptable despite the
smooth upper crossing. Use `b` for a spike or other unacceptable structure;
use `r` when unresolved. The requested suspicious category deliberately
preserves the continuum-consistency uncertainty.

Each decision is saved immediately in `manual_overrides.csv` with the reviewer,
time, original rule decision, and exact mode-plus-continuum fingerprint.
Run the same command to resume at the first unreviewed mode. Saved REVIEW rows
also count as reviewed on resume; they remain unresolved for acceptance and
can be revisited in a subsequent pass. Undo applies within the current session.
Changed inputs are skipped with a stale-input diagnostic, not silently accepted.

To focus on one case, replace the first argument `"$NOVA_DATA"` with
`"$NOVA_DATA/nstxuE205057A01t030"`, keeping the same manifest and output file.
The same output can collect reviews across different sessions/cases.

## Completed review and catalog incorporation

[manual_overrides.csv](manual_overrides.csv) is the original human decision
source. The 381 GOOD modes span 50 cases and comprise 373 TAE-like and eight
mixed modes. The 78 BAD modes remain excluded. Counts by case are in
[review_summary_by_shot.csv](review_summary_by_shot.csv); six cases have no
GOOD in this strict shortlist, which is not an exhaustive absence finding.

All decisions were applied to the fingerprint-matched canonical rule rows
through the shared `apply_manual_overrides` implementation. All 459 applied,
with zero stale, ambiguous, ineligible, or unmatched records. The original
rule BAD and BAD_CONT_CROSS_WINDOW evidence remain intact. The user-selected
GOOD records are retained in [accepted_tae_modes.csv](accepted_tae_modes.csv)
with `selection_policy=manual_review_addition_v1`, the original reason,
reviewer, timestamp, fingerprint, and `acceptance_flag`.

The shared [accepted_modes.csv](../../catalogs/accepted_modes.csv) now contains
**9,323 unique modes**. This adds 380 new paths to the installed 8,943-mode
baseline; `E203656A02t030/N9/egn09w.1023E+02` was already accepted and receives
the flag once. All 8,943 original rows retain their original twelve fields.
The new thirteenth column, `acceptance_flag`, is
`SUSPICIOUS_SMOOTH_CROSSING` for exactly these 381 human GOOD modes and empty
for the other 8,942. The accepted set contains none of the 78 human BAD modes.

[catalog_addition_sources.csv](../../configs/catalog_addition_sources.csv)
registers this source so ordinary catalog regeneration retains the additions
and their flag. This is an additive human selection, without a new frequency/
structure clustering pass or changes to unrelated per-shot rule decisions.
The human decision source is also registered as review evidence. Canonical
training labels remain a separate, unchanged dataset.

Per-shot installed sorter outputs and raw modes/continua were not changed.
The common catalog is now a union of those installed selections and registered
reviewed additions. The published 9,001-mode HDF5 v5 handoff remains unchanged;
the existing HDF5 exporter requires installed-selection equality and needs
addition/flag support before exporting this revised catalog.

[review_completion.json](review_completion.json) records decision counts and
input validation; [catalog_update_verification.json](catalog_update_verification.json)
records exact membership, flag coverage, unchanged baseline fields, and hashes.
The pre-update catalog/metadata/conflict files are backed up locally under
`research_archive/smooth_crossing_review_20261207/before_incorporation/`.

The local reproduction script and source hashes are under
`research_archive/smooth_crossing_review_20261207/`. Four focused tests cover
the optional GOOD reason, cross-case filenames, undo, resume, stale inputs,
manual reasons, and the default adjudication scope.
The catalog's 13 tests additionally check flag propagation, matching human
evidence, exact GOOD coverage, existing-key updates, duplicate rejection,
invalid/EAE exclusions, and refusal to ignore a rejected baseline selection.

## NOVA-C supplementary input lists

Nikolai's workflow reads `<sort-root>/<shot>/good_tae_final.csv`. The December 7
supplement preserves that layout under a separate local root:

```text
outputs/novac_additions_20261207/
  README.txt
  shots.csv
  additional_modes.csv
  already_selected.csv
  <shot>/good_tae_final.csv
  <shot>/good_tae_final_minimal.csv
  verification.json
  SHA256SUMS
```

It contains **380 additional modes in 50 cases**: **366 in 45 E cases** and
**14 in five G cases**. The retained [task list](novac_additional_modes.csv)
and [shot list](novac_additional_shots.csv) contain the same rows as the
package. All are flagged `SUSPICIOUS_SMOOTH_CROSSING`. The single already
selected E203656A02t030/N9/1023E+02 mode is listed separately as a flag update;
it is excluded from all supplementary processing lists.

Use the new root for an additional pass over completed E cases. For unfinished
cases, process the original lists and the supplement, tracking completion by
the full `shot/N#/filename` key. These are additions relative to the installed
lists; Nikolai's NOVA-C execution logs were not available to establish which
calculations have actually completed.

Every supplementary `good_tae_final.csv` retains the complete canonical rules
schema, including `n`, `ntor`, `nr`, `nhar`, and `gamma_d`, with the flag and
selection policy appended. All 50 files were successfully read by the unchanged
`scripts/compact_mode_csv.py`. The provided minimal files retain its fourteen
usual columns and add `final_decision` and `acceptance_flag`. The combined
task list adds the portable mode key and review input fingerprint.

The original compactor drops fields outside its fixed fourteen-column set.
If Nikolai uses it unchanged, retain the flagged master list alongside the
compacted output. The ready-made minimal files already preserve the flag.
All entries have **final_decision=GOOD and manual_decision=GOOD**, while
**rule_decision=BAD** preserves the original crossing-gate result. An extra
`rule_decision==GOOD` filter would incorrectly discard the entire supplement.

The local shareable archive is `outputs/novac_additions_20261207.tar.gz`.
It contains the CSV package and instructions, without raw eigenmode files.
Raw paths are rooted at the supplied `--data-root`. Reproduction uses the local
builder and retained full candidate-source index:

```tcsh
python research_archive/smooth_crossing_review_20261207/package_novac_additions.py \
  --sort-root ../sort_outputs \
  --data-root /p/nstxdigtwin/energetic_particles/nova/DiTw \
  --output outputs/novac_additions_20261207_new
```

The output directory must be new. [novac_handoff.json](novac_handoff.json)
records counts and hashes, including the verified archive. All 381 reviewed
mode/continuum pairs were checked before and after packaging, all 198 baseline
list hashes match the catalog receipts, all compact fields agree with their
full rows, and the 380 processing keys exactly match the catalog additions.
No installed list, raw input, training label, or HDF5 handoff was changed.
