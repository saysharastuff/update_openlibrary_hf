"""Small offline regression suite: synthetic records, no credentials or remote data."""
import argparse
from contextlib import ExitStack
import gzip
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

import openlibrary_pipeline as pipeline


class PipelineTests(unittest.TestCase):
    def setUp(self):
        stack = self.enterContext(ExitStack())
        self.root = Path(stack.enter_context(tempfile.TemporaryDirectory()))
        # A missed mock must fail rather than make a real request or login.
        self.login = stack.enter_context(patch.object(pipeline, "login", side_effect=AssertionError("unexpected login")))
        self.upload = stack.enter_context(patch.object(pipeline, "upload_file", side_effect=AssertionError("unexpected upload")))
        self.head = stack.enter_context(patch.object(pipeline.requests, "head", side_effect=AssertionError("unexpected HEAD")))
        self.get = stack.enter_context(patch.object(pipeline.requests, "get", side_effect=AssertionError("unexpected GET")))
        stack.enter_context(patch.object(pipeline, "HfApi", side_effect=AssertionError("unexpected Hub API")))
        stack.enter_context(patch.object(pipeline, "BATCH_ROWS", 1))

    def dump(self, records):
        path = self.root / "ol_dump_authors_latest.txt.gz"
        with gzip.open(path, "wt") as f:
            for record in records:
                f.write("/type/author\t/key\t1\tdate\t" + json.dumps(record) + "\n")
        return path

    def convert(self, records, *, dry=False):
        path = self.dump(records)
        tables = []
        schemas = []
        def capture(local, remote, **kwargs):
            if str(local).endswith(".parquet"):
                tables.append(pq.read_table(local))
            else:
                schemas.append(json.loads(Path(local).read_text()))
        with patch.object(pipeline, "login") as login, patch.object(pipeline, "upload_with_chunks", side_effect=capture):
            pipeline.convert_cli(argparse.Namespace(input_file=str(path), config=None, dry_run=dry))
        return tables, schemas, login

    def test_regular_records_round_trip(self):
        records = [{"key": "/a", "revision": 1}, {"key": "/b", "revision": 2}]
        tables, schemas, login = self.convert(records)
        self.assertEqual(pa.concat_tables(tables).to_pylist(), records)
        self.assertEqual(schemas[0]["revision"], "int64")
        login.assert_called_once()

    def test_nullable_numeric_field_stays_numeric(self):
        records = [{"revision": None}, {"revision": 2}, {}]
        tables, _, _ = self.convert(records)
        table = pa.concat_tables(tables)
        self.assertEqual(table["revision"].to_pylist(), [None, 2, None])
        self.assertEqual(table.schema.field("revision").type, pa.int64())

    def test_mixed_values_are_preserved_as_text(self):
        tables, _, _ = self.convert([{"revision": 1}, {"revision": "2"}, {"revision": None}])
        self.assertEqual(pa.concat_tables(tables)["revision"].to_pylist(), ["1", "2", None])

    def test_mixed_integer_and_float_preserve_values(self):
        tables, _, _ = self.convert([{"n": 9007199254740993}, {"n": 1.5}])
        self.assertEqual(pa.concat_tables(tables)["n"].to_pylist(), ["9007199254740993", "1.5"])

    def test_large_integers_are_text_without_precision_loss(self):
        tables, _, _ = self.convert([{"n": 2**80}, {"n": 1}])
        self.assertEqual(pa.concat_tables(tables)["n"].to_pylist(), [str(2**80), "1"])

    def test_boolean_fields_remain_boolean(self):
        tables, _, _ = self.convert([{"active": True}, {"active": None}, {"active": False}])
        table = pa.concat_tables(tables)
        self.assertEqual(table.schema.field("active").type, pa.bool_())
        self.assertEqual(table["active"].to_pylist(), [True, None, False])

    def test_nested_values_and_null_only_fields(self):
        tables, _, _ = self.convert([{"nested": {"name": "Ada"}, "empty": None}, {"nested": ["Grace"]}])
        rows = pa.concat_tables(tables).to_pylist()
        self.assertEqual(json.loads(rows[0]["nested"]), {"name": "Ada"})
        self.assertEqual(json.loads(rows[1]["nested"]), ["Grace"])
        self.assertEqual([row["empty"] for row in rows], [None, None])

    def test_invalid_and_nonobject_records_are_skipped(self):
        path = self.dump([[], None, 3, {"key": "/a"}])
        with gzip.open(path, "at") as f:
            f.write("not JSON\n")
        self.assertEqual(list(pipeline.iter_records(str(path))), [{"key": "/a"}])
        pipeline.convert_cli(argparse.Namespace(input_file=str(path), config=None, dry_run=True))

    def test_conversion_dry_run_needs_no_login_or_upload(self):
        path = self.dump([{"key": "/a", "revision": 1}])
        before = set(self.root.iterdir())
        pipeline.convert_cli(argparse.Namespace(input_file=str(path), config=None, dry_run=True))
        self.login.assert_not_called()
        self.upload.assert_not_called()
        self.assertEqual(set(self.root.iterdir()), before)

    def test_fetch_dry_run_has_no_network_or_file_changes(self):
        manifest = {"existing": {"source_last_modified": "yesterday"}}
        with patch.object(pipeline, "load_manifest", return_value=manifest), patch.object(pipeline, "save_manifest") as save:
            pipeline.fetch_cli(argparse.Namespace(only=None, dry_run=True, keep=False))
        self.assertEqual(manifest, {"existing": {"source_last_modified": "yesterday"}})
        save.assert_not_called()
        self.head.assert_not_called()
        self.get.assert_not_called()
        self.login.assert_not_called()
        self.upload.assert_not_called()

    def test_upload_dry_run_does_not_even_require_a_local_file(self):
        pipeline.upload_with_chunks(self.root / "missing.txt.gz", "raw.txt.gz", dry=True)
        self.upload.assert_not_called()

    def test_all_parts_use_the_complete_schema(self):
        with patch.object(pipeline, "TARGET_BYTES", 1):
            tables, _, _ = self.convert([{"early": 1}, {"late": "x"}])
        self.assertEqual(len(tables), 2)
        self.assertEqual(tables[0].schema, tables[1].schema)
        self.assertEqual(pa.concat_tables(tables).to_pylist(), [{"early": 1, "late": None}, {"early": None, "late": "x"}])

    def test_empty_input_fails_before_login(self):
        path = self.dump([[], None])
        with self.assertRaisesRegex(ValueError, "no fields"):
            pipeline.convert_cli(argparse.Namespace(input_file=str(path), config=None, dry_run=False))
        self.login.assert_not_called()

    def test_unknown_filename_requires_config(self):
        with self.assertRaisesRegex(ValueError, "--config"):
            pipeline.convert_cli(argparse.Namespace(input_file="sample.gz", config=None, dry_run=True))


if __name__ == "__main__":
    unittest.main()
