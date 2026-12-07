# Concept table (`vocab/CONCEPT.csv`)

Generated data only holds concept IDs. Bunny and Daphne need a `CONCEPT` table to turn
those IDs into names, so somop can copy a `CONCEPT.csv` into the data directory with
`--concepts` (or `concepts:` in a multi config).

## Two files

| File | Committed | Contents |
|---|---|---|
| `vocab/CONCEPT.csv` | Yes | Only the concepts referenced by `configs/*.yaml` (~100k rows, ~11 MB). Use this by default. |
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

The current file was built from a full local vocabulary plus two Athena downloads made in
December 2026, the second including the **OMOP Genomic** vocabulary (needed for
`35957802`, GFAP gene variant measurement).

## Config concept IDs that no vocabulary contains

These are referenced by configs but have no row in any vocabulary checked. They still
generate data, but will not resolve to a name.

| Config | Missing IDs | Notes |
|---|---|---|
| `conditions.yaml` | 745511, 745751 | pTau217 and NfL as specified for the neuro biomarkers. Not a `concept_id` in Athena; the numbers exist only as RxNorm `concept_code`s for unrelated drugs. |
| `more_symptoms.yaml` | 135048, 4182215, 12310001–12310004 | 135048/4182215 are labelled RA/osteoporosis elsewhere; the standard SNOMED concepts are 80809 and 80502. |
| `ckd_antibodies.yaml`, `ckd_antibodies_v2.yaml` | 12310001–12310004 | |
| `symptoms.yaml` | 12310003 | |
| `CPRD.yaml` | 2514505 and 104 IDs in 2000000068–2000000782 | IDs above 2 billion are site-local custom concepts. |
| `CPRD2.yaml` | 2514505 | |
| `bhf_acs_pci.yaml` | 100020–100040, 100080–100100, 93000001–93000004, 94000001–94000007 | Placeholders. |
| `cardiometabolic_risk.yaml` | 100010–100050, 99900001–99900008, 99910001–99910004 | Placeholders (the config says so). |
| `mortality_conditions.yaml` | 100030, 100080 | Placeholders. |
| `respiratory_asthma_copd.yaml` | 100030, 100060, 100070, 99920001–99920006, 99921001–99921004 | Placeholders. |
| `uk_t2d_primary_care.yaml` | 100010–100040, 100080–100100, 99921001–99921003, 99930001–99930010, 99931001–99931005 | Placeholders. |
