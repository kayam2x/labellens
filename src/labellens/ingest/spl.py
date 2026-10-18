"""Parse a DailyMed SPL XML document (HL7 v3) into a Label with the same schema as openFDA ingest.

Section identity is the section's LOINC code, mapped with the same table as openFDA
(`loinc.FIELD_TO_LOINC`). Text is flattened the way openFDA flattens it: every text node of
the section subtree (title, paragraphs, lists, tables, nested subsections) joined by a single
space, so version diffs against openFDA-ingested rows are not polluted by formatting.
"""
from __future__ import annotations

import re

from lxml import etree

from .loinc import LOINC_TO_TITLE
from .parse import Label, Section, Table, content_hash, parse_table

NS = "urn:hl7-org:v3"
N = {"v3": NS}
_WS = re.compile(r"\s+")
# Sections openFDA files under other fields or drops; skip them so both sources line up.
SKIP_CODES = {"48780-1", "42229-5"}  # SPL listing data elements, unclassified


def _flat(el) -> str:
    parts = [t for t in el.itertext() if t and t.strip()]
    return _WS.sub(" ", " ".join(parts)).strip()


def _strip_ns(el):
    el = etree.fromstring(etree.tostring(el))
    for e in el.iter():
        if isinstance(e.tag, str) and "}" in e.tag:
            e.tag = e.tag.split("}", 1)[1]
    etree.cleanup_namespaces(el)
    return el


def _table_html(tbl) -> str:
    return etree.tostring(_strip_ns(tbl), encoding="unicode", with_tail=False)


def _attr(root, path: str, attr: str = "value") -> str:
    el = root.find(path, N)
    return el.get(attr, "") if el is not None else ""


def parse_spl(xml: bytes | str, rx_otc: str | None = None, brand: str | None = None,
              generic: str | None = None) -> Label:
    """Parse SPL XML. brand/generic/rx_otc default to values found in the document."""
    if isinstance(xml, str):
        xml = xml.encode()
    root = etree.fromstring(xml, etree.XMLParser(recover=True, huge_tree=True, resolve_entities=False,
                                                 no_network=True))
    set_id = _attr(root, "v3:setId", "root")
    version = _attr(root, "v3:versionNumber")
    eff = _attr(root, "v3:effectiveTime")[:8]
    doc_type = _attr(root, "v3:code", "displayName")
    prod = root.find(".//v3:manufacturedProduct/v3:manufacturedProduct", N)
    if prod is None:
        prod = root.find(".//v3:manufacturedProduct/v3:manufacturedMedicine", N)
    if prod is not None:
        nm = prod.find("v3:name", N)
        if not brand and nm is not None:
            brand = _flat(nm) or None
        gen = prod.find(".//v3:genericMedicine/v3:name", N)
        generic = generic or (_flat(gen).upper() if gen is not None else None)

    by_code: dict[str, Section] = {}
    order: list[str] = []
    body = root.find(".//v3:structuredBody", N)
    if body is not None:
        for sec in body.iter(f"{{{NS}}}section"):
            code = sec.find("v3:code", N)
            code = code.get("code") if code is not None else None
            if not code or code in SKIP_CODES or code not in LOINC_TO_TITLE:
                continue
            text = _flat(sec)
            tables = []
            for t in sec.iter(f"{{{NS}}}table"):
                h = _table_html(t)
                tables.append(Table(html=h, rows=parse_table(h)))
            if not text and not tables:
                continue
            if code in by_code:  # repeated section (e.g. two Package Label panels): append
                s = by_code[code]
                s.text = f"{s.text}\n\n{text}".strip()
                s.tables.extend(tables)
            else:
                by_code[code] = Section(code, LOINC_TO_TITLE[code], text, tables)
                order.append(code)
    # Same section order as openFDA parse (LOINC map order) so hashes are comparable in spirit.
    canon = list(LOINC_TO_TITLE)
    sections = sorted((by_code[c] for c in order), key=lambda s: canon.index(s.loinc_code))
    lab = Label(set_id=set_id, version=str(version or "1"), effective_time=eff,
                brand=brand, generic=generic,
                rx_otc=rx_otc or ("HUMAN PRESCRIPTION DRUG" if "PRESCRIPTION" in doc_type.upper() else doc_type or None),
                sections=sections)
    lab.hash = content_hash(sections)
    return lab
