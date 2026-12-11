"""Shared results I/O for the run_*.py scripts.

RESULTS is the results/ directory (created on import). save_fig and the write_csv
helpers replace the per-script boilerplate; figures default to the house dpi.
"""

import csv
from pathlib import Path

RESULTS = Path(__file__).resolve().parents[1] / "results"
RESULTS.mkdir(exist_ok=True)


def save_fig(fig, name: str, dpi: int = 160) -> None:
    """Save a figure to results/name."""
    fig.savefig(RESULTS / name, dpi=dpi)


def write_csv_dicts(name: str, rows) -> None:
    """Write a list of dicts to results/name; the header is the first row's keys."""
    with open(RESULTS / name, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)


def write_csv_rows(name: str, header, rows) -> None:
    """Write rows (lists/tuples/strings) with an explicit header to results/name."""
    with open(RESULTS / name, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def write_csv_grouped(name: str, rows_by_key: dict, label: str = "plate") -> None:
    """Write {key: [row dicts]} as one CSV with a leading `label` column (the study_*.csv format)."""
    with open(RESULTS / name, "w", newline="") as f:
        w = None
        for key, rows in rows_by_key.items():
            for r in rows:
                if w is None:
                    w = csv.DictWriter(f, fieldnames=[label] + list(r))
                    w.writeheader()
                w.writerow({label: key, **{k: round(v, 4) for k, v in r.items()}})
