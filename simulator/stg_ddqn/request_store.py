"""Bounded-memory storage for realization-level request diagnostics."""
from __future__ import annotations

import csv
import json
import os
from pathlib import Path
import shutil

from .types import RequestRecord


_AGGREGATE = "request_records.csv"
_BASE = "request_records.base.csv"
_MANIFEST = "request_records_manifest.json"
_PARTS = "request_records_parts"
_VERSION = 1
_METADATA_FIELDS = ("algorithm", "seed", "experiment", "x_name", "x_value")


class RequestRecordStore:
    """Persist each completed realization separately, then stream the final CSV.

    The previous evaluator loaded every request row into Python dictionaries
    and rebuilt the full dataframe after each realization. This store retains
    only the small set of realization keys in memory. An existing aggregate CSV
    is migrated to an immutable base file on resume; new realizations are
    committed as atomic CSV chunks. A crash before the aggregate row commits
    leaves an orphan chunk that the same realization can safely replace.
    """

    def __init__(self, output_dir: str | Path, resume: bool) -> None:
        self.output = Path(output_dir)
        self.output.mkdir(parents=True, exist_ok=True)
        self.aggregate_path = self.output / _AGGREGATE
        self.base_path = self.output / _BASE
        self.manifest_path = self.output / _MANIFEST
        self.parts_dir = self.output / _PARTS

        if not resume:
            self._clear_storage()
            self.fieldnames = self._default_fields()
            self._write_header(self.base_path, self.fieldnames)
            self._write_manifest(mode="parts")
        else:
            self._open_resumable_storage()

        self.base_keys = self._read_base_keys()

    @staticmethod
    def _default_fields() -> list[str]:
        return [*RequestRecord.__dataclass_fields__.keys(), *_METADATA_FIELDS]

    def _clear_storage(self) -> None:
        for path in (self.aggregate_path, self.base_path, self.manifest_path):
            if path.exists():
                path.unlink()
        if self.parts_dir.exists():
            shutil.rmtree(self.parts_dir)
        for path in self.output.glob("request_records*.tmp"):
            path.unlink()

    def _open_resumable_storage(self) -> None:
        manifest = self._read_manifest()
        mode = manifest.get("mode") if manifest else None

        # A materialized file is the canonical source after a completed merge.
        # Rebase it before accepting additional runs into the same directory.
        if mode == "materialized":
            if not self.aggregate_path.exists():
                raise FileNotFoundError("Materialized request-record CSV is missing")
            if self.base_path.exists():
                self.base_path.unlink()
            os.replace(self.aggregate_path, self.base_path)
            if self.parts_dir.exists():
                shutil.rmtree(self.parts_dir)
            self.parts_dir.mkdir(parents=True, exist_ok=True)
            self.fieldnames = self._read_header(self.base_path)
            self._write_manifest(mode="parts")
            return

        if manifest and mode == "parts":
            if not self.base_path.exists() and self.aggregate_path.exists():
                os.replace(self.aggregate_path, self.base_path)
            if not self.base_path.exists():
                raise FileNotFoundError("Request-record base CSV is missing")
            self.parts_dir.mkdir(parents=True, exist_ok=True)
            self.fieldnames = self._read_header(self.base_path)
            expected = manifest.get("fieldnames")
            if expected and expected != self.fieldnames:
                raise ValueError("Request-record manifest/header mismatch")
            return

        # Upgrade an older handoff without parsing its entire request CSV into
        # memory. The original file becomes the immutable base for this resume.
        if not self.base_path.exists() and self.aggregate_path.exists():
            os.replace(self.aggregate_path, self.base_path)
        if not self.base_path.exists():
            self.fieldnames = self._default_fields()
            self._write_header(self.base_path, self.fieldnames)
        else:
            self.fieldnames = self._read_header(self.base_path)
        self.parts_dir.mkdir(parents=True, exist_ok=True)
        self._write_manifest(mode="parts")

    def _read_manifest(self) -> dict | None:
        if not self.manifest_path.exists():
            return None
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        if manifest.get("format_version") != _VERSION:
            raise ValueError("Unsupported request-record storage manifest version")
        if manifest.get("base_file") != _BASE or manifest.get("parts_dir") != _PARTS:
            raise ValueError("Unexpected request-record storage paths")
        return manifest

    def _write_manifest(self, mode: str) -> None:
        payload = {
            "format_version": _VERSION,
            "mode": mode,
            "base_file": _BASE,
            "parts_dir": _PARTS,
            "fieldnames": self.fieldnames,
            "note": "Per-realization CSV chunks are the resume source until materialized.",
        }
        temporary = self.manifest_path.with_name(self.manifest_path.name + ".tmp")
        with temporary.open("w", encoding="utf-8") as stream:
            stream.write(json.dumps(payload, indent=2) + "\n")
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, self.manifest_path)

    @staticmethod
    def _read_header(path: Path) -> list[str]:
        with path.open("r", newline="", encoding="utf-8") as stream:
            header = next(csv.reader(stream), None)
        if header:
            return header
        fields = RequestRecordStore._default_fields()
        RequestRecordStore._write_header(path, fields)
        return fields

    @staticmethod
    def _write_header(path: Path, fieldnames: list[str]) -> None:
        with path.open("w", newline="", encoding="utf-8") as stream:
            csv.writer(stream).writerow(fieldnames)
            stream.flush()
            os.fsync(stream.fileno())

    @staticmethod
    def _key(row: dict) -> tuple[str, float, str, int]:
        return (
            str(row["experiment"]), float(row["x_value"]),
            str(row["algorithm"]), int(row["seed"]),
        )

    @staticmethod
    def chunk_name(row: dict) -> str:
        value = float(row["x_value"])
        token = str(int(value)) if value.is_integer() else format(value, ".12g")
        return (
            f"{row['experiment']}__{row['x_name']}_{token}__{row['algorithm']}"
            f"__seed_{int(row['seed'])}.csv"
        )

    def _read_base_keys(self) -> set[tuple[str, float, str, int]]:
        keys: set[tuple[str, float, str, int]] = set()
        with self.base_path.open("r", newline="", encoding="utf-8") as stream:
            for row in csv.DictReader(stream):
                if row.get("experiment") and row.get("algorithm"):
                    keys.add(self._key(row))
        return keys

    def part_path(self, row: dict) -> Path:
        return self.parts_dir / self.chunk_name(row)

    def write_run(self, row: dict, requests: list[dict]) -> str:
        """Atomically save request details for one completed realization."""
        if self._key(row) in self.base_keys:
            # Legacy aggregate already contains these request rows, e.g. when
            # resuming after its raw summary was interrupted during a prior save.
            return ""
        final = self.part_path(row)
        temporary = final.with_name(final.name + ".tmp")
        with temporary.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=self.fieldnames, extrasaction="raise")
            writer.writeheader()
            writer.writerows(requests)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, final)
        return final.name

    def materialize(self, raw_rows: list[dict]) -> Path:
        """Stream base plus realization chunks into the final CSV without pandas."""
        required_parts: list[Path] = []
        for row in raw_rows:
            key = self._key(row)
            if key not in self.base_keys:
                part = self.part_path(row)
                if not part.is_file():
                    if int(row.get("generated_requests", 0) or 0) == 0:
                        continue
                    raise FileNotFoundError(
                        f"Request-record chunk missing for {self.chunk_name(row)}"
                    )
                required_parts.append(part)

        temporary = self.aggregate_path.with_name(self.aggregate_path.name + ".tmp")
        inputs = [self.base_path, *sorted(set(required_parts))]
        with temporary.open("w", newline="", encoding="utf-8") as output:
            writer = csv.writer(output)
            writer.writerow(self.fieldnames)
            for path in inputs:
                with path.open("r", newline="", encoding="utf-8") as source:
                    reader = csv.reader(source)
                    header = next(reader, None)
                    if header is None:
                        continue
                    if header != self.fieldnames:
                        raise ValueError(f"Request-record header mismatch in {path.name}")
                    writer.writerows(reader)
            output.flush()
            os.fsync(output.fileno())
        os.replace(temporary, self.aggregate_path)
        self._write_manifest(mode="materialized")
        if self.base_path.exists():
            self.base_path.unlink()
        if self.parts_dir.exists():
            shutil.rmtree(self.parts_dir)
        return self.aggregate_path
