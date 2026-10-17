"""Parse one openFDA label JSON record into label/section/table rows."""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field

from lxml import html as lxml_html

from .loinc import FIELD_TO_LOINC


@dataclass
class Table:
    html: str
    rows: list[list[str]]


@dataclass
class Section:
    loinc_code: str
    title: str
    text: str
    tables: list[Table] = field(default_factory=list)


@dataclass
class Label:
    set_id: str
    version: str
    effective_time: str
    brand: str | None
    generic: str | None
    rx_otc: str | None
    sections: list[Section]
    hash: str = ""


def _first(v):
    if isinstance(v, list):
        return v[0] if v else None
    return v


def parse_table(html_str: str) -> list[list[str]]:
    """Return table rows as lists of cell text (header row included)."""
    try:
        root = lxml_html.fromstring(html_str)
    except Exception:
        return []
    rows = []
    for tr in root.iter("tr"):
        cells = [" ".join(td.text_content().split()) for td in tr if td.tag in ("td", "th")]
        if any(cells):
            rows.append(cells)
    return rows


def content_hash(sections: list[Section]) -> str:
    payload = [
        [s.loinc_code, s.text, [t.html for t in s.tables]] for s in sections
    ]
    return hashlib.sha256(json.dumps(payload, ensure_ascii=False).encode()).hexdigest()


def is_rx(rec: dict) -> bool:
    pt = (rec.get("openfda") or {}).get("product_type") or []
    return any("PRESCRIPTION" in p.upper() for p in pt)


def parse_record(rec: dict) -> Label | None:
    set_id = rec.get("set_id")
    if not set_id:
        return None
    of = rec.get("openfda") or {}
    sections: list[Section] = []
    for fld, (code, title) in FIELD_TO_LOINC.items():
        val = rec.get(fld)
        tables_html = rec.get(f"{fld}_table") or []
        if not val and not tables_html:
            continue
        text = "\n\n".join(val) if isinstance(val, list) else str(val or "")
        tables = [Table(html=h, rows=parse_table(h)) for h in tables_html]
        sections.append(Section(code, title, text.strip(), tables))
    lab = Label(
        set_id=set_id,
        version=str(rec.get("version") or "1"),
        effective_time=str(rec.get("effective_time") or ""),
        brand=_first(of.get("brand_name")),
        generic=_first(of.get("generic_name")),
        rx_otc=_first(of.get("product_type")),
        sections=sections,
    )
    lab.hash = content_hash(sections)
    return lab
