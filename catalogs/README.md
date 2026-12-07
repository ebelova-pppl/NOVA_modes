# Common accepted-mode catalog

[accepted_modes.csv](accepted_modes.csv) is the compact, **13-column catalog**
combining installed per-shot selections with explicit human-approved additions.
The December 7, 2026 version contains **9,323 modes**: the 8,943 installed
selections plus 380 new reviewed smooth-crossing modes. One further reviewed
mode was already selected and now carries the same flag.

All **381** reviewed acceptances have
`acceptance_flag=SUSPICIOUS_SMOOTH_CROSSING`; other rows have an empty flag.
The review contains 381 GOOD and 78 BAD decisions across 459 candidates.
All current input fingerprints match, the 78 BAD modes are excluded, and all
8,943 prior entries retain their original twelve column values. See the
[review and incorporation record](../audits/smooth_crossing_review_20261207/README.md).

The installed baseline comes from `$NOVA_REPO/../sort_outputs/`.
[catalog_addition_sources.csv](../configs/catalog_addition_sources.csv) registers
the explicit additions and their human decision source. Ordinary training
labels and review evidence still supply review status, not membership.
The additions follow the user's additive acceptance policy: no new clustering
or unrelated full-shot re-sorting is performed. Per-shot installed outputs
remain the original baseline; the shared catalog incorporates the new review.

For NOVA-C processing through the original per-shot CSV interface, use the
[supplementary input package](../audits/smooth_crossing_review_20261207/README.md#nova-c-supplementary-input-lists).
It supplies only the 380 new modes, with compatible per-shot filenames and
flagged compact files under a separate root.

The November 19 HDF5 v5 handoff has a separate release catalog at
`research_archive/nova_surrogate_export_20261119_v5/accepted_modes_v5.csv`:
**9,001 modes**, comprising this unchanged 8,943-row snapshot plus 58 new
E205059A01t025 production selections. Their review status remains pending.
See the [HDF5 release](../docs/surrogate_hdf5.md#current-handoff-all-populated-cases-v5).

The October 26, 2026 baseline contains **8,943 modes** from 190 nonempty
shot lists. All 198 installed lists were checked, including eight empty ones.
There are 8,941 TAE and two mixed modes, with nine applied manual GOOD
overrides. All rows retain `final_decision=GOOD`. No EAE or BAE modes occur in
these final GOOD lists; routed family lists are not appended automatically.

| Column | Definition |
| --- | --- |
| `path` | Portable `shot/N#/filename`, relative to `$NOVA_DITW_ROOT`, the raw-mode database. It is not relative to the catalog or sorting-output directory. |
| `shot` | Full shot/case directory name, retaining equilibrium variants and time slices. |
| `family` | `TAE`, `mixed`, `EAE`, or `BAE`, taken from the saved family routing. |
| `ntor` | Toroidal mode number; checked against the N directory. |
| `omega` | Original exported NOVA frequency, with source precision preserved. No unit conversion is applied; this column is not asserted to be Hz or kHz. |
| `rad_loc` | Normalized radial energy centroid, not the peak radius. |
| `rad_width` | RMS radial width in normalized radius, not FWHM. |
| `rule_config` | Production preset name from the original run, e.g. `tae_rules_production_v13`. |
| `overall_rule_severity` | Original rule severity, rounded for display. Lower means farther from rejection thresholds, not a probability of physical validity. Blank means unavailable. |
| `manual_override` | `yes` only for an applied manual GOOD override; otherwise `no`. |
| `final_decision` | Final selected classification. Preliminary rule REVIEW/BAD is not substituted here. |
| `review_status` | `reviewed`, `pending`, or `unknown`, using the evidence policy below. |
| `acceptance_flag` | `SUSPICIOUS_SMOOTH_CROSSING` for explicitly accepted modes whose smooth upper crossing remains physically unresolved; empty otherwise. Preserve this column when sharing the new catalog. |

The current catalog has 9,313 TAE and ten mixed modes, with 389 applied manual
GOOD decisions including the earlier nine overrides. The suspicious flag is
an acceptance qualification; the original BAD crossing-gate result remains
in the detailed reviewed source.

Rows are ordered by full shot name, numeric `ntor`, frequency and path.
`rad_loc`, `rad_width` and severity use four significant digits. Use the
unrounded original audit for numerical threshold comparisons. Manually
accepted modes can legitimately retain severity above one.

## Review evidence

| Status | Current modes | Meaning |
| --- | ---: | --- |
| `reviewed` | 1,245 | Recorded GOOD review applies to the same exported mode-plus-continuum fingerprint, or an applied manual GOOD override establishes the decision. |
| `pending` | 6,590 | 6,551 selections await visual review; another 39 conflict with the saved human training label and need adjudication. |
| `unknown` | 1,488 | No matching per-mode review record in the configured evidence sources. This does not mean nobody ever reviewed the mode. |

Training-shot review does count. Within the installed baseline's 577 selected modes, **538 match
human GOOD labels** and are `reviewed`. The remaining **39 have human BAD
labels** but were selected by the older rules outputs. They remain in the
catalog, marked `pending`; [the discrepancy list](accepted_modes.review_conflicts.csv)
identifies them. No training labels or source selections were changed.

The original 39-shot comparison review covered disagreements, not every
selected mode. Only modes explicitly covered by those review dispositions
are marked reviewed on that basis. The 1,488 `unknown` entries are remaining
selections from that cohort. Its accepted-set export alone is not treated as
evidence that each mode was visually inspected. E202806A02t045's separately
recorded result review and the subsequent 14-shot and four-shot GOOD-list
reviews are also included. The October 25 five-mode diagnostic is attributed
to Codex in the review-source registry; it is not described as a human or
blind review.

[configs/catalog_review_sources.csv](../configs/catalog_review_sources.csv)
lists the explicit evidence files, decision columns, shot scopes and reviewers.
The canonical training labels omit fingerprints; the preserved September 13
training audit supplies them through the retained
[training fingerprint evidence](evidence/README.md). A changed fingerprint
cannot inherit an old review status. Matching is against the saved final-list fingerprint; this
export does not reload or revalidate the current raw mode files.

## Provenance and regeneration

[accepted_modes.metadata.json](accepted_modes.metadata.json) records source
file hashes and counts, full internal rule versions, configuration hashes,
review evidence, conflicts and the catalog checksum. The installed outputs use
v13 for 8,366 modes, v1 for 406 modes and v2 for 171 modes. The 380 new
additions also retain v13, giving 8,746 v13 rows in the updated catalog.
The 577 legacy v1/v2 rows lack saved severity, so those
cells remain blank. No score is invented or recomputed.

From the repository root, using Python 3.10+:

```tcsh
python scripts/build_accepted_catalog.py \
  --sort-root ../sort_outputs \
  --output catalogs/accepted_modes.csv
```

The exporter uses the Python standard library and shared repository I/O and
input-validity helpers. It reads exactly one level of shot directories, checks
inventory coverage, selected GOOD membership, uniqueness, summary counts,
shot/n consistency, configuration identity and current invalid-input scopes.
It refuses inconsistent sources rather than silently dropping rows. It writes
the catalog and metadata after validation and replaces previous exports
atomically per file. CSV and metadata can be paired using the catalog checksum.
It also regenerates the separate conflict CSV. The original per-shot outputs,
raw data, labels and models remain unchanged.

The default `--addition-sources` reads the registered additions on every rebuild.
The exporter requires exact coverage of human GOOD decisions, matching review
fingerprints/reasons, a consistent flag, valid TAE-side routing, and current
input-exclusion eligibility. Duplicate additions and rejected baseline selections
cause an error. An existing key is updated once rather than duplicated.

The schema is now `accepted-mode-catalog-v2`. Metadata retains installed-shot
receipts separately from addition-source receipts and lists added/updated keys.
This is a catalog update, not a replacement HDF5 handoff. The published v5
HDF5/release catalog remain unchanged. The existing HDF5 exporter enforces an
exact match to installed per-shot selections and cannot yet consume these
catalog additions; that export path must incorporate the additions and their
flag before generating a new handoff from this catalog.

When a new visual review is completed, add its fingerprinted decision file to
the review-source registry. Registry paths are relative to the repository;
explicit shot scopes prevent a cohort manifest from implying review of modes
outside its recorded review scope.

The November 9 repository cleanup preserved the then-published catalog and metadata
unchanged. Regeneration reads the extracted training fingerprints from
`catalogs/evidence/` through the review registry, with the same keys and values
as the formerly ignored full audit. Original metadata source paths remain a
record of the October 26 export. See [research records](../docs/research_archive.md).
