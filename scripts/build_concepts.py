import argparse
import glob
import sys
from pathlib import Path

import yaml


def collect_concept_ids(node):
    ids = set()
    if isinstance(node, dict):
        for key, value in node.items():
            if str(key).endswith("concept_id") and isinstance(value, int):
                ids.add(value)
            else:
                ids |= collect_concept_ids(value)
    elif isinstance(node, list):
        for value in node:
            ids |= collect_concept_ids(value)
    return ids


def _ids_by_config(config_paths):
    return {
        Path(path).name: collect_concept_ids(yaml.safe_load(Path(path).read_text()) or {})
        for path in config_paths
    }


def _matching_rows(sources, wanted):
    header = None
    rows = {}
    for source in sources:
        with open(source, encoding="utf-8") as f:
            source_header = f.readline()
            if header is None:
                header = source_header
            elif source_header != header:
                raise ValueError(f"{source} has a different header from {sources[0]}")
            for line in f:
                concept_id = line.split("\t", 1)[0]
                if concept_id.isdigit() and int(concept_id) in wanted:
                    rows[int(concept_id)] = line if line.endswith("\n") else line + "\n"
    return header, rows


def build(config_paths, sources, out):
    ids_by_config = _ids_by_config(config_paths)
    wanted = set().union(*ids_by_config.values())
    header, rows = _matching_rows(list(sources), wanted)
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    with open(out, "w", encoding="utf-8") as f:
        f.write(header)
        f.writelines(rows[concept_id] for concept_id in sorted(rows))
    return {
        name: sorted(ids - rows.keys())
        for name, ids in ids_by_config.items()
        if ids - rows.keys()
    }


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Build a CONCEPT.csv holding only the concepts referenced by somop configs."
    )
    parser.add_argument("--configs", default="configs/*.yaml")
    parser.add_argument("--source", action="append", required=True)
    parser.add_argument("--out", default="vocab/CONCEPT.csv")
    args = parser.parse_args(argv)

    missing = build(sorted(glob.glob(args.configs)), args.source, args.out)
    for name, ids in missing.items():
        print(f"{name}: {len(ids)} missing: {' '.join(map(str, ids))}", file=sys.stderr)


if __name__ == "__main__":
    main()
