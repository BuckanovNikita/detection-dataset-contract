import json
import unittest
from importlib.resources import files
from pathlib import PurePosixPath, PureWindowsPath

from detection_dataset_contract import (
    REQUIRED_COLUMNS,
    ContractError,
    classify_inventory,
    validate_bundle_version,
    validate_rows,
)


class ContractTests(unittest.TestCase):
    def test_exact_inventory(self):
        managed = ["dataset.csv", "tasks.yaml", "dataset.yaml"]
        for names, mode in [(["dataset.csv"], "csv"), (managed, "managed"), (managed + ["sources.tar.gz"], "upload")]:
            self.assertEqual(classify_inventory(reversed(names)), mode)
        for invalid in [
            [],
            ["nested/dataset.csv"],
            managed + ["notes.txt"],
            managed[:-1],
            ["dataset.csv", "nested/tasks.yaml"],
            ["dataset.csv", "dataset.csv"],
        ]:
            with self.assertRaises(ContractError):
                classify_inventory(invalid)

    def test_explicit_integer_version(self):
        validate_bundle_version({"schema_version": 1, "managed": {"version": 22}})
        for metadata in [
            {},
            None,
            [],
            {"schema_version": True},
            {"schema_version": 1.0},
            {"schema_version": "1"},
            {"schema_version": 2},
            {"managed": {"schema_version": 1}},
        ]:
            with self.assertRaises(ContractError):
                validate_bundle_version(metadata)

    def test_published_corpus(self):
        corpus = json.loads(files("detection_dataset_contract").joinpath("corpus.json").read_text())
        for case in corpus:
            with self.subTest(case=case["name"]):
                headers = case.get("headers", REQUIRED_COLUMNS)

                sizes = {PurePosixPath(path): dims for path, dims in case.get("image_sizes", {}).items()}

                if case["published"] == "accept":
                    validate_rows(headers, case["rows"], image_size=sizes.get)
                else:
                    with self.assertRaisesRegex(ContractError, case["error"]):
                        validate_rows(headers, case["rows"], image_size=sizes.get)

    def test_caller_resolves_paths_and_supplies_dimensions(self):
        row = ["001.png", "./data/001.png", "001", "0", "0", "32", "32", "train"]
        other = ["001.png", "alias/001.png", "NA", "1", "1", "2", "2", "train"]
        validate_rows(REQUIRED_COLUMNS, [row, other], resolve_path=lambda _: PurePosixPath("data/001.png"))
        with self.assertRaisesRegex(ContractError, "bounds"):
            validate_rows(REQUIRED_COLUMNS, [row], image_size=lambda _: (31, 32))

    def test_extra_columns_and_reordered_headers(self):
        row = ["literal", "001.png", "./001.png", "NA", "0", "0", "32", "32", "train"]
        validate_rows(["source", *REQUIRED_COLUMNS], [row])
        validate_rows(list(reversed(REQUIRED_COLUMNS)), [list(reversed(row[1:]))])

    def test_case_insensitive_path_has_one_owner(self):
        rows = [
            ["A.png", "C:/pics/A.png", "cat", "0", "0", "4", "4", "train"],
            ["a.png", "C:/pics/a.png", "cat", "0", "0", "4", "4", "test"],
        ]
        with self.assertRaisesRegex(ContractError, "canonical path"):
            validate_rows(REQUIRED_COLUMNS, rows, resolve_path=PureWindowsPath)

    def test_legacy_csv_projection(self):
        row = ["001.png", "001.png", "NA", "0", "0", "4", "4", "train"]
        validate_rows([*REQUIRED_COLUMNS, "optional"], [[], row, []])
        validate_rows(REQUIRED_COLUMNS, [[*row, "unused trailing cell"]])
        with self.assertRaisesRegex(ContractError, "final split"):
            validate_rows(REQUIRED_COLUMNS, [row[:-1]])
