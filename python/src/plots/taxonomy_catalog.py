"""Versioned taxonomy ingestion for OM/UVW1 Results.

The supplied Max Mahlke CSV contains individual ``class`` labels and a
``complex`` column which is *not* the 2022 formal three-complex assignment.
The latter is derived separately, with endmember classes kept explicit.

Deliberately reads ONLY identifiers and taxonomy from the file.  Colours,
reflectances, albedos and diameters in the Max CSV are comparison data and
must not silently override the independently reduced photometry or rocks.
"""
from __future__ import annotations
import csv
import re
from dataclasses import dataclass
from pathlib import Path

# Formal core-complex members in Mahlke, Carry & Mattei (2022).
# Endmembers (A, D, E, O, R, V, Z) are deliberately NOT assigned to a
# core complex here. X is a degenerate/placeholder label.
CORE_COMPLEX_BY_CLASS = {
    "B": "C", "C": "C", "Ch": "C", "P": "C",
    "K": "M", "L": "M", "M": "M",
    "S": "S", "Q": "S",
}
ENDMEMBERS = frozenset({"A", "D", "E", "O", "R", "V", "Z"})
VALID_LABELS = frozenset({*CORE_COMPLEX_BY_CLASS, *ENDMEMBERS, "X"})
GROUP_ORDER = ("C", "M", "S", "D", "V", "A", "E", "O", "R", "Z", "X", "UNK")
GROUP_COLORS = {
    "C": "tab:blue", "M": "tab:green", "S": "tab:orange",
    "D": "tab:red", "V": "tab:brown", "A": "tab:purple",
    "E": "tab:cyan", "O": "tab:pink", "R": "tab:olive",
    "Z": "tab:gray", "X": "0.45", "UNK": "0.65",
}
# Plot-specific bins requested for the UVW1–Vpred diagnostic. These are
# descriptive *extended groups*, NOT Mahlke (2022) formal complexes:
# D is an endmember and V is an endmember in the formal taxonomy.
COLOUR_PLOT_ORDER = ("C-", "M", "S-", "UNK")
COLOUR_PLOT_MEMBERS = {
    "C-": frozenset({"B", "C", "Ch", "P", "D"}),
    "M": frozenset({"K", "L", "M"}),
    "S-": frozenset({"S", "V"}),
}
COLOUR_PLOT_COLORS = {"C-": "tab:blue", "M": "tab:green", "S-": "tab:orange", "UNK": "0.60"}
COLOUR_PLOT_MARKERS = {"C-": "o", "M": "s", "S-": "^", "UNK": "x"}

# Individual Max classes for the REFLECTANCE versus taxonomy figure only.
GROUP_ORDER_MAX = ("B", "C", "Ch", "P", "D", "K", "L", "M", "S", "V")
CLASS_PLOT_COLORS = dict(zip(GROUP_ORDER_MAX, (
    "tab:blue", "tab:cyan", "tab:purple", "tab:olive", "tab:brown",
    "tab:green", "tab:pink", "tab:gray", "tab:orange", "tab:red",
)))
CLASS_PLOT_MARKERS = dict(zip(GROUP_ORDER_MAX, (
    "o", "s", "^", "D", "v", "P", "X", "h", ">", "*",
)))


def colour_plot_group(class_label: str | None) -> str:
    """Extended UVW1–Vpred bin; deliberately distinct from formal complex."""
    if not class_label:
        return "UNK"
    for group, members in COLOUR_PLOT_MEMBERS.items():
        if class_label in members:
            return group
    return "UNK"


GROUP_MARKERS = {
    "C": "o", "M": "s", "S": "^", "D": "D", "V": "*",
    "A": "P", "E": "v", "O": "h", "R": "p", "Z": ">",
    "X": "X", "UNK": "x",
}


def norm_name(name: str) -> str:
    text = re.sub(r"^\s*\(\s*\d+\s*\)\s*", "", str(name or "").strip())
    return re.sub(r"[^a-z0-9]", "", text.lower())


def norm_number(value) -> str | None:
    try:
        s = str(value).strip()
        return str(int(float(s))) if s else None
    except (TypeError, ValueError, OverflowError):
        return None


@dataclass(frozen=True)
class Taxon:
    number: str
    name: str
    class_label: str | None
    complex_csv_raw: str | None
    formal_complex: str | None
    plot_group: str


class TaxonomyCatalog:
    def __init__(self, path: Path):
        self.path = Path(path).expanduser()
        if not self.path.is_file():
            raise FileNotFoundError(f"Taxonomy CSV unavailable: {self.path}")
        self.by_name: dict[str, Taxon] = {}
        self.by_number: dict[str, Taxon] = {}
        with self.path.open(newline="", encoding="utf-8-sig") as f:
            reader = csv.DictReader(f)
            needed = {"number", "name", "class", "complex"}
            absent = needed - set(reader.fieldnames or [])
            if absent:
                raise ValueError(f"Taxonomy CSV missing columns: {sorted(absent)}")
            for line_num, row in enumerate(reader, start=2):
                number = norm_number(row["number"])
                name = (row["name"] or "").strip()
                key = norm_name(name)
                raw_class = (row["class"] or "").strip()
                label = next((code for code in VALID_LABELS
                              if code.lower() == raw_class.lower()), None) if raw_class else None
                if raw_class and label is None:
                    raise ValueError(f"Invalid Mahlke class {raw_class!r} at line {line_num}")
                if not number or not key:
                    raise ValueError(f"Missing number/name at line {line_num}")
                if number in self.by_number or key in self.by_name:
                    raise ValueError(f"Duplicate taxonomy number/name at line {line_num}: {number}, {name}")
                formal = CORE_COMPLEX_BY_CLASS.get(label)
                group = formal or label or "UNK"
                rec = Taxon(number, name, label, (row["complex"] or "").strip() or None, formal, group)
                self.by_name[key] = rec
                self.by_number[number] = rec

    def lookup(self, name: str, rocks_number=None) -> Taxon:
        key = norm_name(name)
        rec_by_name = self.by_name.get(key)
        rock_num = norm_number(rocks_number)
        rec_by_number = self.by_number.get(rock_num) if rock_num else None
        if rec_by_name is None and rec_by_number is None:
            raise LookupError(f"Object missing from Max taxonomy CSV: {name!r} ({rock_num})")
        if rec_by_name and rec_by_number and rec_by_name != rec_by_number:
            raise ValueError(f"Conflicting taxonomy matches: {name!r} vs rocks number {rock_num}")
        rec = rec_by_name or rec_by_number
        if rock_num and rec.number != rock_num:
            raise ValueError(f"MPC number mismatch for {name}: CSV={rec.number}; rocks={rock_num}")
        if key and key != norm_name(rec.name):
            # Possible legitimate aliases need review, not silent acceptance.
            raise ValueError(f"Asteroid name mismatch for MPC {rec.number}: phot={name!r}, Max={rec.name!r}")
        return rec
