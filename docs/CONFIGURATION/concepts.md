# Concept table (`vocab/CONCEPT.csv`)

Generated data only holds concept IDs. Bunny and Daphne need a `CONCEPT` table to turn
those IDs into names, so somop can copy a `CONCEPT.csv` into the data directory with
`--concepts` (or `concepts:` in a multi config).

## Two files

| File | Committed | Contents |
|---|---|---|
| `vocab/CONCEPT.csv` | Yes | Only the concepts referenced by `configs/*.yaml` (~100k rows, ~11 MB; CPT4 names blank). Use this by default. |
| `./CONCEPT.csv` | No (gitignored) | A full local vocabulary (~10M rows, ~1.3 GB) for ad-hoc work. Keep it locally. |

## Rebuilding the committed file

Run this after adding or changing concept IDs in any config:

```bash
python scripts/build_concepts.py \
  --source ./CONCEPT.csv \
  --source /path/to/newer/athena/CONCEPT.csv \
  --out vocab/CONCEPT.csv
```

- Every key ending in `concept_id` is collected. That includes item, unit, gender, race,
  death cause and type, location country, and threshold `above_`/`below_concept_id`.
- Later `--source` files win when the same `concept_id` appears more than once, so list
  the newest download last. All sources must share the standard Athena header.
- IDs that no source contains are printed per config on stderr.

The current file was built from a full local vocabulary plus Athena downloads made in
December 2026, including **OMOP Genomic** (for `35957802`, GFAP gene variant measurement),
**RxNorm**, and the **CPT4** rows from `CONCEPT_CPT4.csv`.

## CPT4 concepts

Athena ships CPT4 in a separate `CONCEPT_CPT4.csv` with an empty `concept_name`, because
CPT descriptions are licensed by the AMA. Pass that file as a `--source` too. The neuro
biomarkers in `conditions.yaml` are CPT4 concepts:

| concept_id | CPT code | Meaning |
|---|---|---|
| 745511 | 0479U | Tau, phosphorylated, pTau217 |
| 745751 | 83884 | Neurofilament light chain (NfL) |

Their rows are committed with blank names. To fill the names locally, run Athena's
`cpt.sh <UMLS API key>` against the download's `CONCEPT.csv`. Do not commit the filled names,
as this repository is public.

## Config concept IDs that no vocabulary contains

These are referenced by configs but have no row in any vocabulary checked. They still
generate data, but will not resolve to a name.

| Config | Missing IDs | Notes |
|---|---|---|
| `more_symptoms.yaml` | 135048, 4182215, 12310001–12310004 | 135048/4182215 are labelled RA/osteoporosis elsewhere; the standard SNOMED concepts are 80809 and 80502. |
| `ckd_antibodies.yaml`, `ckd_antibodies_v2.yaml` | 12310001–12310004 | |
| `symptoms.yaml` | 12310003 | |
| `CPRD.yaml` | 104 IDs in 2000000068–2000000782 | IDs above 2 billion are site-local custom concepts. |
| `bhf_acs_pci.yaml` | 100020–100040, 100080–100100, 93000001–93000004, 94000001–94000007 | Placeholders. |
| `cardiometabolic_risk.yaml` | 100010–100050, 99900001–99900008, 99910001–99910004 | Placeholders (the config says so). |
| `mortality_conditions.yaml` | 100030, 100080 | Placeholders. |
| `respiratory_asthma_copd.yaml` | 100030, 100060, 100070, 99920001–99920006, 99921001–99921004 | Placeholders. |
| `uk_t2d_primary_care.yaml` | 100010–100040, 100080–100100, 99921001–99921003, 99930001–99930010, 99931001–99931005 | Placeholders. |
