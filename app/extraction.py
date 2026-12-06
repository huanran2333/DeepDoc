"""Text extraction with ordered source units and real PDF page boundaries."""

from __future__ import annotations

import io
import csv
import zipfile
from dataclasses import asdict, dataclass
from importlib.metadata import version
from openpyxl import load_workbook
from openpyxl.utils import get_column_letter
from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE_TYPE

import docx
from docx.table import Table
from pypdf import PdfReader
from pypdf.errors import PdfReadError

SUPPORTED_CONTENT_TYPES = {
    "application/pdf",
    "text/plain",
    "text/markdown",
    "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
    "text/csv",
    "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
    "application/vnd.openxmlformats-officedocument.presentationml.presentation",
}

CSV_TYPE = "text/csv"
XLSX_TYPE = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"
PPTX_TYPE = "application/vnd.openxmlformats-officedocument.presentationml.presentation"
MAX_OFFICE_UNCOMPRESSED = 32 * 1024 * 1024
MAX_STRUCTURED_UNITS = 100_000
MAX_STRUCTURED_CHARS = 5_000_000
MAX_PPTX_GROUP_DEPTH = 12
MAX_PPTX_SHAPES = 100_000


class ExtractionError(Exception):
    """The original bytes cannot yield usable text."""


@dataclass(frozen=True)
class SourceUnit:
    order: int
    kind: str
    start_char: int
    end_char: int
    page_number: int | None = None
    locator: dict | None = None

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class ExtractedContent:
    text: str
    units: tuple[SourceUnit, ...]
    parser_version: str


def _assemble(parts: list[tuple[str, str, int | None]], parser_version: str) -> ExtractedContent:
    units: list[SourceUnit] = []
    position = 0
    for order, (content, kind, page_number) in enumerate(parts):
        end = position + len(content)
        units.append(SourceUnit(order, kind, position, end, page_number))
        position = end + (order < len(parts) - 1)
    return ExtractedContent("\n".join(part[0] for part in parts), tuple(units), parser_version)


def _assemble_structured(parts: list[tuple[str, str, dict]]) -> ExtractedContent:
    units: list[SourceUnit] = []
    body_parts: list[str] = []
    position = 0
    for order, (content, kind, locator) in enumerate(parts):
        if len(units) >= MAX_STRUCTURED_UNITS or position + len(content) > MAX_STRUCTURED_CHARS:
            raise ExtractionError("Structured document exceeds the processing limit")
        units.append(SourceUnit(order, kind, position, position + len(content), None, locator))
        body_parts.append(content)
        position += len(content) + 1
    return ExtractedContent("\n".join(body_parts), tuple(units), "structured-v1")


def _check_office_archive(data: bytes) -> None:
    """Reject malformed or highly expanded Office packages before library parsing."""
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            members = archive.infolist()
            if len(members) > 5_000 or sum(member.file_size for member in members) > MAX_OFFICE_UNCOMPRESSED:
                raise ExtractionError("Office archive exceeds the processing limit")
            for member in members:
                if member.file_size > 16 * 1024 * 1024 or (
                    member.file_size > 1024 * 1024 and
                    member.file_size / max(1, member.compress_size) > 200
                ):
                    raise ExtractionError("Office archive member exceeds the processing limit")
    except (zipfile.BadZipFile, zipfile.LargeZipFile) as exc:
        raise ExtractionError("Invalid Office archive") from exc


def _extract_csv(data: bytes) -> ExtractedContent:
    try:
        if data.startswith((b"\xff\xfe", b"\xfe\xff")):
            text = data.decode("utf-16")
            encoding = "utf-16-bom"
        else:
            text = data.decode("utf-8-sig")
            encoding = "utf-8-sig" if data.startswith(b"\xef\xbb\xbf") else "utf-8"
    except UnicodeDecodeError as exc:
        raise ExtractionError("CSV encoding is unsupported; use UTF-8 or BOM-marked UTF-16") from exc
    if "\x00" in text:
        raise ExtractionError("CSV contains an unexpected NUL character")
    try:
        dialect = csv.Sniffer().sniff(text[:8192], delimiters=",;\t")
    except csv.Error:
        dialect = csv.excel
    parts: list[tuple[str, str, dict]] = []
    try:
        reader = csv.reader(io.StringIO(text, newline=""), dialect=dialect, strict=True)
        headers: list[str] = []
        for row_number, row in enumerate(reader, 1):
            if len(row) > 512:
                raise ExtractionError("CSV row exceeds the column limit")
            if row_number == 1:
                headers = row
            for column_number, value in enumerate(row, 1):
                label = get_column_letter(column_number)
                header = headers[column_number - 1][:128] if row_number > 1 and column_number <= len(headers) else None
                prefix = f"CSV row {row_number} column {label}" + (f" ({header})" if header else "") + ": "
                parts.append((prefix + value, "csv_cell", {
                    "row": row_number, "column": column_number, "column_label": label,
                    "header": header, "physical_line_end": reader.line_num,
                    "value_offset": len(prefix), "empty": value == "",
                }))
                if len(parts) > MAX_STRUCTURED_UNITS:
                    raise ExtractionError("CSV exceeds the cell limit")
    except csv.Error as exc:
        raise ExtractionError("CSV quoting or row structure is invalid") from exc
    result = _assemble_structured(parts)
    return ExtractedContent(result.text, result.units, f"csv-{encoding}-v1")


def _extract_xlsx(data: bytes) -> ExtractedContent:
    _check_office_archive(data)
    formulas = None
    cached = None
    try:
        formulas = load_workbook(io.BytesIO(data), read_only=False, data_only=False, keep_links=False)
        cached = load_workbook(io.BytesIO(data), read_only=True, data_only=True, keep_links=False)
        parts: list[tuple[str, str, dict]] = []
        for sheet in formulas.worksheets:
            if sheet.max_row * sheet.max_column > MAX_STRUCTURED_UNITS or sheet.max_column > 512:
                raise ExtractionError("XLSX sheet exceeds the processing limit")
            values = cached[sheet.title]
            merged_lookup: dict[tuple[int, int], str] = {}
            for merged in sheet.merged_cells.ranges:
                label = str(merged)
                for row_number in range(merged.min_row, merged.max_row + 1):
                    for column_number in range(merged.min_col, merged.max_col + 1):
                        merged_lookup[(row_number, column_number)] = label
            for row in sheet.iter_rows():
                for cell in row:
                    merged_range = merged_lookup.get((cell.row, cell.column))
                    if cell.value is None and merged_range is None:
                        continue
                    location = {"sheet_name": sheet.title, "row": cell.row, "column": cell.column,
                                "column_label": get_column_letter(cell.column), "cell": cell.coordinate}
                    if merged_range is not None:
                        location["merged_range"] = merged_range
                    if cell.data_type == "f":
                        cached_value = values[cell.coordinate].value
                        value = f"formula {cell.value}; cached value " + (
                            str(cached_value) if cached_value is not None else "unavailable")
                        location["formula_cache_available"] = cached_value is not None
                    else:
                        value = "" if cell.value is None else str(cell.value)
                    prefix = f"{sheet.title}!{cell.coordinate}: "
                    location["value_offset"] = len(prefix)
                    location["empty"] = cell.value is None
                    parts.append((prefix + value, "xlsx_cell", location))
                    if len(parts) > MAX_STRUCTURED_UNITS:
                        raise ExtractionError("XLSX exceeds the cell limit")
        result = _assemble_structured(parts)
        return ExtractedContent(result.text, result.units, f"openpyxl-{version('openpyxl')}")
    except ExtractionError:
        raise
    except Exception as exc:
        raise ExtractionError("Failed to read XLSX workbook") from exc
    finally:
        if formulas is not None:
            formulas.close()
        if cached is not None:
            cached.close()


def _extract_pptx(data: bytes) -> ExtractedContent:
    _check_office_archive(data)
    try:
        presentation = Presentation(io.BytesIO(data))
        parts: list[tuple[str, str, dict]] = []
        shape_count = 0

        def visit_shapes(shapes, slide_number: int, title_shape, group_path: tuple[int, ...], depth: int) -> None:
            nonlocal shape_count
            if depth > MAX_PPTX_GROUP_DEPTH:
                raise ExtractionError("PPTX group nesting exceeds the processing limit")
            for shape_index, shape in enumerate(shapes, 1):
                shape_count += 1
                if shape_count > MAX_PPTX_SHAPES:
                    raise ExtractionError("PPTX exceeds the shape limit")
                base = {"slide_number": slide_number, "shape_index": shape_index,
                        "group_path": list(group_path)}
                if shape.shape_type == MSO_SHAPE_TYPE.GROUP:
                    visit_shapes(shape.shapes, slide_number, title_shape,
                                 (*group_path, shape_index), depth + 1)
                    continue
                if shape.has_table:
                    for row_number, row in enumerate(shape.table.rows, 1):
                        for column_number, cell in enumerate(row.cells, 1):
                            prefix = f"Slide {slide_number} table {shape_index} row {row_number} column {column_number}: "
                            parts.append((prefix + cell.text, "pptx_table_cell", {
                                **base, "row": row_number, "column": column_number,
                                "value_offset": len(prefix), "empty": not cell.text,
                            }))
                elif shape.has_text_frame and shape.text.strip():
                    is_title = not group_path and shape == title_shape
                    prefix = f"Slide {slide_number} " + ("title" if is_title else f"text {shape_index}") + ": "
                    parts.append((prefix + shape.text, "pptx_title" if is_title else "pptx_text", {
                        **base, "value_offset": len(prefix),
                    }))
                elif getattr(shape, "has_chart", False) or shape.shape_type is not None:
                    # A zero-length unit records the omission without presenting
                    # unseen image/chart contents as indexed document facts.
                    parts.append(("", "pptx_unparsed_object", {**base, "unparsed": True}))
                if len(parts) > MAX_STRUCTURED_UNITS:
                    raise ExtractionError("PPTX exceeds the shape limit")

        for slide_number, slide in enumerate(presentation.slides, 1):
            visit_shapes(slide.shapes, slide_number, slide.shapes.title, (), 0)
        result = _assemble_structured(parts)
        return ExtractedContent(result.text, result.units, f"python-pptx-{version('python-pptx')}")
    except ExtractionError:
        raise
    except Exception as exc:
        raise ExtractionError("Failed to read PPTX presentation") from exc


def _extract_plain_text(data: bytes) -> ExtractedContent:
    try:
        content = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ExtractionError("Document is not valid UTF-8 text") from exc
    return _assemble([(content, "text", None)], "utf-8-direct-v1")


def _extract_pdf_text(data: bytes) -> ExtractedContent:
    try:
        reader = PdfReader(io.BytesIO(data))
        parts = [(page.extract_text() or "", "page", number) for number, page in enumerate(reader.pages, 1)]
    except (PdfReadError, ValueError) as exc:
        raise ExtractionError("Failed to read PDF document") from exc
    return _assemble(parts, f"pypdf-{version('pypdf')}")


def _extract_docx_text(data: bytes) -> ExtractedContent:
    try:
        document = docx.Document(io.BytesIO(data))
        parts: list[tuple[str, str, int | None]] = []
        for block in document.iter_inner_content():
            if isinstance(block, Table):
                text = "\n".join(cell.text for row in block.rows for cell in row.cells)
                parts.append((text, "table", None))
            else:
                parts.append((block.text, "paragraph", None))
    except Exception as exc:
        raise ExtractionError("Failed to read DOCX document") from exc
    return _assemble(parts, f"python-docx-{version('python-docx')}")


def extract_document(content_type: str, data: bytes) -> ExtractedContent:
    """Return complete text plus source units; page numbers exist only for PDF."""

    if content_type in ("text/plain", "text/markdown"):
        return _extract_plain_text(data)
    if content_type == "application/pdf":
        return _extract_pdf_text(data)
    if content_type == "application/vnd.openxmlformats-officedocument.wordprocessingml.document":
        return _extract_docx_text(data)
    if content_type == CSV_TYPE:
        return _extract_csv(data)
    if content_type == XLSX_TYPE:
        return _extract_xlsx(data)
    if content_type == PPTX_TYPE:
        return _extract_pptx(data)
    raise ExtractionError(f"Unsupported content type for extraction: {content_type}")


def extract_text(content_type: str, data: bytes) -> str:
    """Preserve the existing text-only API for callers that do not need locations."""

    return extract_document(content_type, data).text


def locator_for_range(units: list[dict] | None, start: int, end: int) -> dict | None:
    """Derive structure only from persisted source units intersecting real text."""
    matched = [unit for unit in units or [] if unit.get("locator") is not None
               and start < unit["end_char"] and end > unit["start_char"]]
    if not matched:
        return None
    if len(matched) > 100:
        return {"status": "unavailable", "reason": "too_many_source_units", "source_unit_count": len(matched)}
    return {"status": "available", "source_unit_count": len(matched),
            "locations": [{"kind": unit["kind"], **{
                key: value for key, value in unit["locator"].items()
                if key not in {"value_offset", "empty"}
            }} for unit in matched]}
