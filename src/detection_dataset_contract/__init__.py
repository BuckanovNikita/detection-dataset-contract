"""Version 1 of the published detection dataset format. All operations are pure."""

from collections import Counter
from collections.abc import Callable, Iterable, Mapping, Sequence
from math import isfinite
from pathlib import PurePath, PurePosixPath
from typing import Literal

SCHEMA_VERSION = 1
REQUIRED_COLUMNS = (
    "image_name",
    "image_path",
    "instance_label",
    "bbox_x_tl",
    "bbox_y_tl",
    "bbox_x_br",
    "bbox_y_br",
    "split",
)
Inventory = Literal["csv", "managed", "upload"]
_MANAGED = frozenset({"dataset.csv", "dataset.yaml", "tasks.yaml"})
_INVENTORIES: dict[frozenset[str], Inventory] = {
    frozenset({"dataset.csv"}): "csv",
    _MANAGED: "managed",
    _MANAGED | {"sources.tar.gz"}: "upload",
}


class ContractError(ValueError):
    """An inventory, format version or CSV record violates the wire contract."""


def classify_inventory(names: Iterable[str]) -> Inventory:
    """Match complete root-relative names, including any nested or unexpected files."""
    entries = tuple(names)
    inventory = frozenset(entries)
    if len(entries) != len(inventory) or inventory not in _INVENTORIES:
        raise ContractError(f"Unsupported dataset inventory: {sorted(entries)!r}")
    return _INVENTORIES[inventory]


def validate_bundle_version(metadata: object) -> None:
    """Require the physically present integer schema_version field from decoded dataset.yaml."""
    value = metadata.get("schema_version") if isinstance(metadata, Mapping) else None
    if type(value) is not int or value != SCHEMA_VERSION:
        raise ContractError(f"Missing or unsupported dataset schema_version: {value!r}")


def _annotation(label: str, cells: Sequence[str], size: tuple[int, int] | None) -> tuple[float, ...] | None:
    if label == "" and all(cell == "" for cell in cells):
        return None
    if label == "background":
        raise ContractError("reserved label 'background'")
    if label == "" or any(cell == "" for cell in cells):
        raise ContractError("incomplete box or missing label")
    try:
        box = tuple(float(cell) for cell in cells)
    except ValueError as error:
        raise ContractError("box coordinates must be numeric") from error
    x1, y1, x2, y2 = box
    if not all(map(isfinite, box)) or x2 <= x1 or y2 <= y1:
        raise ContractError("box must have finite coordinates and positive area")
    if min(x1, y1) < 0 or (size is not None and (x2 > size[0] or y2 > size[1])):
        raise ContractError("coordinates outside image bounds")
    return box


def validate_rows(
    header: Sequence[str],
    rows: Iterable[Sequence[str]],
    *,
    resolve_path: Callable[[str], PurePath] = PurePosixPath,
    image_size: Callable[[PurePath], tuple[int, int] | None] | None = None,
) -> None:
    """Validate uncoerced CSV cells. Callers supply canonical media paths and known sizes.

    Header order and extra named columns do not affect validation. Box coordinates
    are parsed for checks only. Callers retain ownership of the original bytes.
    """
    duplicates = [name for name, count in Counter(header).items() if count > 1]
    if duplicates:
        raise ContractError(f"duplicate CSV headers: {duplicates}")
    missing = set(REQUIRED_COLUMNS).difference(header)
    if missing:
        raise ContractError(f"missing required columns: {sorted(missing)}")
    indices = [header.index(column) for column in REQUIRED_COLUMNS]
    owners: dict[str, tuple[PurePath, str]] = {}
    path_owners: dict[PurePath, str] = {}
    annotations: dict[str, set[tuple[str, tuple[float, ...] | None]]] = {}
    for number, row in enumerate(rows, start=2):
        if not row:
            continue
        values = [row[i] if i < len(row) else "" for i in indices]
        name, raw_path, label, *cells, split = values
        if not all(isinstance(cell, str) for cell in values):
            raise ContractError(f"CSV row {number}: required cells must be literal strings")
        if not name or not raw_path:
            raise ContractError(f"CSV row {number}: missing image name or path")
        path = resolve_path(raw_path)
        if path.name != name:
            raise ContractError(f"CSV row {number}: image name {name!r} differs from basename {path.name!r}")
        if split not in ("train", "val", "test"):
            raise ContractError(f"CSV row {number}: invalid final split {split!r}")
        if owners.setdefault(name, (path, split)) != (path, split):
            raise ContractError(f"CSV row {number}: conflicting path or split for {name!r}")
        if path_owners.setdefault(path, name) != name:
            raise ContractError(f"CSV row {number}: canonical path {path} identifies multiple image names")
        try:
            box = _annotation(label, cells, image_size(path) if image_size else None)
        except ContractError as error:
            raise ContractError(f"CSV row {number}: {error}") from error
        seen = annotations.setdefault(name, set())
        if (label, box) in seen:
            raise ContractError(f"CSV row {number}: duplicate annotation or background for {name!r}")
        if seen and (box is None or ("", None) in seen):
            raise ContractError(f"CSV row {number}: mixed annotation and background for {name!r}")
        seen.add((label, box))
    if not owners:
        raise ContractError("CSV contains no data rows")
