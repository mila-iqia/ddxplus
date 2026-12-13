"""Report exact overlaps without modifying DDXPlus patient files.

Run python code/audit_splits.py DIRECTORY with the three English release
ZIPs. Counts refer to distinct records shared by each pair. Matching
synthetic records do not establish patient identity or data leakage.
"""
import csv
import hashlib
import io
import itertools
import json
import zipfile
from pathlib import Path


def fingerprints(path):
    with zipfile.ZipFile(path) as archive:
        files = [item for item in archive.infolist() if not item.is_dir()]
        if len(files) != 1:
            raise ValueError(f"Expected one patient file in {path}")
        with archive.open(files[0]) as raw:
            rows = csv.DictReader(io.TextIOWrapper(raw, encoding='utf-8-sig', newline=''))
            for row in rows:
                record = json.dumps(row, sort_keys=True, ensure_ascii=False)
                yield hashlib.sha256(record.encode('utf-8')).digest()


def audit(folder):
    unique = {}
    for split in ('train', 'validate', 'test'):
        path = folder / f'release_{split}_patients.zip'
        records = set()
        count = 0
        for count, digest in enumerate(fingerprints(path), 1):
            records.add(digest)
        unique[split] = records
        print(f'{split}: {count} rows, {len(records)} distinct')
    for a, b in itertools.combinations(unique, 2):
        print(f'{a} / {b}: {len(unique[a] & unique[b])} distinct records in common')


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('folder', type=Path)
    audit(parser.parse_args().folder)
