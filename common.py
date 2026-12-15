"""Shared helpers: CSV loading, input/package keys and the deterministic grouped folds.

Copied unchanged from the exploration scripts so the main scripts do not depend on them.
"""
import csv
from collections import defaultdict
import numpy as np


def load_csv(path):
    with path.open(encoding='utf-8-sig', newline='') as stream:
        return list(csv.DictReader(stream))


def number(row, field):
    value = float(row[field])
    if not np.isfinite(value) or value <= 0:
        raise ValueError(f"Invalid {field} for {row.get('part_number', '')}")
    return value


def inputs(row):
    """Electrical specification key: (C in uF, rated DC voltage in V)."""
    return (number(row, 'capacitance_uF'), number(row, 'rated_voltage_V'))


def package(row):
    """Package key: (W, H, L) in mm."""
    return tuple(number(row, field) for field in ('width_mm', 'height_mm', 'length_mm'))


def grouped_folds(rows, group_fn, n_folds=5):
    """Deterministic grouped folds: largest groups first, each to the currently smallest fold."""
    groups = defaultdict(list)
    for i, row in enumerate(rows):
        groups[group_fn(row)].append(i)
    if len(groups) < n_folds:
        raise ValueError('Too few groups for requested folds')
    bins = [[] for _ in range(n_folds)]
    for key, indices in sorted(groups.items(), key=lambda item: (-len(item[1]), item[0])):
        destination = min(range(n_folds), key=lambda i: (len(bins[i]), i))
        bins[destination].extend(indices)
    return bins, len(groups)


def excluded_parts(root):
    """Part numbers marked action=exclude in Working data/data_quality_flags.csv (empty set if none)."""
    path = root / 'Working data' / 'data_quality_flags.csv'
    if not path.exists():
        return set()
    return {r['part_number'] for r in load_csv(path) if r.get('action', '').strip() == 'exclude'}
