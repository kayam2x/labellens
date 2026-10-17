"""LabelLens ingest (spec 4.1): openFDA labels -> SQLite labels/sections/tables."""
from .parse import Label, Section, Table, parse_record, is_rx
from .store import DEFAULT_DB, connect, upsert_label
from .pipeline import ingest_records

__all__ = ["Label", "Section", "Table", "parse_record", "is_rx", "DEFAULT_DB",
           "connect", "upsert_label", "ingest_records"]
