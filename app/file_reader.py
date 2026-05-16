from PyPDF2 import PdfReader
from io import BytesIO
import base64
import csv
import mimetypes
import re
import zipfile
import xml.etree.ElementTree as ET

try:
    from PIL import Image, ImageEnhance, ImageFilter, ImageOps
except ImportError:  # Optional OCR enhancement dependency.
    Image = ImageEnhance = ImageFilter = ImageOps = None

try:
    import fitz
except ImportError:  # Optional scanned-PDF rendering dependency.
    fitz = None

MAX_UPLOAD_BYTES = 100 * 1024 * 1024
MAX_IMAGE_BYTES = 12 * 1024 * 1024
SUPPORTED_EXTENSIONS = (
    ".txt",
    ".pdf",
    ".csv",
    ".tsv",
    ".xlsx",
    ".png",
    ".jpg",
    ".jpeg",
    ".gif",
    ".webp",
)
IMAGE_EXTENSIONS = (".png", ".jpg", ".jpeg", ".gif", ".webp")
TABLE_EXTENSIONS = (".csv", ".tsv", ".xlsx")
MAX_TABLE_ROWS = 60
MAX_TABLE_COLS = 14
MAX_CELL_CHARS = 120
MAX_PDF_LAYOUT_ROWS = 120
MAX_PDF_OUTLINE_ITEMS = 80
MAX_PDF_OCR_PAGES = 6
MAX_OCR_IMAGE_DIMENSION = 2200


def image_data_url(filename: str, content: bytes) -> str:
    mime_type = mimetypes.guess_type(filename)[0] or "application/octet-stream"
    encoded = base64.b64encode(content).decode("ascii")
    return f"data:{mime_type};base64,{encoded}"


def image_to_png_data_url(image) -> str:
    output = BytesIO()
    image.save(output, format="PNG", optimize=True)
    encoded = base64.b64encode(output.getvalue()).decode("ascii")
    return f"data:image/png;base64,{encoded}"


def resize_for_ocr(image):
    width, height = image.size
    longest = max(width, height)
    if longest > MAX_OCR_IMAGE_DIMENSION:
        scale = MAX_OCR_IMAGE_DIMENSION / longest
        image = image.resize((int(width * scale), int(height * scale)), Image.Resampling.LANCZOS)
    elif longest < 1000:
        scale = min(2.0, MAX_OCR_IMAGE_DIMENSION / max(1, longest))
        image = image.resize((int(width * scale), int(height * scale)), Image.Resampling.LANCZOS)
    return image


def enhanced_ocr_image_data_urls(filename: str, content: bytes) -> list[str]:
    original = image_data_url(filename, content)
    if not Image:
        return [original]

    try:
        with Image.open(BytesIO(content)) as source:
            image = resize_for_ocr(source.convert("RGB"))
            gray = ImageOps.grayscale(image)
            gray = ImageOps.autocontrast(gray)
            gray = ImageEnhance.Contrast(gray).enhance(1.8)
            gray = ImageEnhance.Sharpness(gray).enhance(1.6)
            sharpened = gray.filter(ImageFilter.UnsharpMask(radius=1.2, percent=160, threshold=3))
            enhanced = Image.merge("RGB", (sharpened, sharpened, sharpened))
            return [original, image_to_png_data_url(enhanced)]
    except Exception:
        return [original]


def pdf_page_ocr_images(content: bytes, filename: str) -> list[str]:
    if not fitz:
        return []

    images = []
    try:
        document = fitz.open(stream=content, filetype="pdf")
        for page_index in range(min(len(document), MAX_PDF_OCR_PAGES)):
            page = document.load_page(page_index)
            pixmap = page.get_pixmap(matrix=fitz.Matrix(2.4, 2.4), alpha=False)
            page_bytes = pixmap.tobytes("png")
            images.extend(enhanced_ocr_image_data_urls(f"{filename}-page-{page_index + 1}.png", page_bytes))
        document.close()
    except Exception:
        return []
    return images


def decode_text(content: bytes) -> str:
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue
    return content.decode("utf-8", errors="ignore")


def clean_cell(value) -> str:
    text = "" if value is None else str(value)
    text = " ".join(text.replace("\n", " ").replace("\r", " ").split())
    return text[:MAX_CELL_CHARS]


def trim_table(rows):
    cleaned = [[clean_cell(cell) for cell in row[:MAX_TABLE_COLS]] for row in rows[:MAX_TABLE_ROWS]]
    cleaned = [row for row in cleaned if any(cell for cell in row)]
    if not cleaned:
        return []
    width = max(len(row) for row in cleaned)
    while width > 1 and all((len(row) < width or not row[width - 1]) for row in cleaned):
        width -= 1
    return [row + [""] * (width - len(row)) for row in cleaned]


def escape_table_cell(value: str) -> str:
    return clean_cell(value).replace("|", "\\|")


def rows_to_markdown_table(rows, label: str) -> str:
    rows = trim_table(rows)
    if not rows:
        return f"### {label}\n[No readable table rows found.]"

    header = rows[0]
    if not any(header):
        header = [f"Column {index + 1}" for index in range(len(rows[0]))]
    header = [cell or f"Column {index + 1}" for index, cell in enumerate(header)]
    body = rows[1:] or [["" for _ in header]]

    lines = [f"### {label}", "| " + " | ".join(escape_table_cell(cell) for cell in header) + " |"]
    lines.append("| " + " | ".join("---" for _ in header) + " |")
    for row in body:
        lines.append("| " + " | ".join(escape_table_cell(cell) for cell in row[: len(header)]) + " |")
    return "\n".join(lines)


def parse_delimited_table(content: bytes, filename: str) -> str:
    text = decode_text(content)
    sample = text[:4096]
    if filename.lower().endswith(".tsv"):
        delimiter = "\t"
    else:
        try:
            delimiter = csv.Sniffer().sniff(sample).delimiter
        except csv.Error:
            delimiter = ","

    reader = csv.reader(text.splitlines(), delimiter=delimiter)
    rows = [row for row in reader]
    return rows_to_markdown_table(rows, f"Table from {filename}")


def xlsx_col_index(cell_ref: str) -> int:
    match = re.match(r"([A-Z]+)", cell_ref or "")
    if not match:
        return 0
    index = 0
    for char in match.group(1):
        index = index * 26 + (ord(char) - ord("A") + 1)
    return index - 1


def xlsx_shared_strings(zf: zipfile.ZipFile) -> list[str]:
    try:
        xml = zf.read("xl/sharedStrings.xml")
    except KeyError:
        return []

    root = ET.fromstring(xml)
    ns = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    strings = []
    for item in root.findall("x:si", ns):
        parts = [node.text or "" for node in item.findall(".//x:t", ns)]
        strings.append("".join(parts))
    return strings


def xlsx_cell_value(cell, shared_strings) -> str:
    ns = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    cell_type = cell.attrib.get("t")
    if cell_type == "inlineStr":
        return "".join(node.text or "" for node in cell.findall(".//x:t", ns))

    value_node = cell.find("x:v", ns)
    if value_node is None or value_node.text is None:
        return ""

    if cell_type == "s":
        try:
            return shared_strings[int(value_node.text)]
        except (ValueError, IndexError):
            return ""
    return value_node.text


def parse_xlsx_table(content: bytes, filename: str) -> str:
    outputs = []
    with zipfile.ZipFile(BytesIO(content)) as zf:
        shared_strings = xlsx_shared_strings(zf)
        sheet_paths = sorted(
            path for path in zf.namelist()
            if path.startswith("xl/worksheets/sheet") and path.endswith(".xml")
        )

        ns = {"x": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
        for sheet_number, sheet_path in enumerate(sheet_paths[:3], start=1):
            root = ET.fromstring(zf.read(sheet_path))
            rows = []
            for row in root.findall(".//x:sheetData/x:row", ns)[:MAX_TABLE_ROWS]:
                values = []
                for cell in row.findall("x:c", ns):
                    col_index = xlsx_col_index(cell.attrib.get("r", ""))
                    if col_index >= MAX_TABLE_COLS:
                        continue
                    while len(values) <= col_index:
                        values.append("")
                    values[col_index] = xlsx_cell_value(cell, shared_strings)
                rows.append(values)
            outputs.append(rows_to_markdown_table(rows, f"{filename} - Sheet {sheet_number}"))

    return "\n\n".join(outputs) or f"[No readable worksheet rows found in {filename}.]"


def extract_pdf_layout_rows(reader: PdfReader) -> str:
    rows = []

    for page_number, page in enumerate(reader.pages, start=1):
        fragments = []

        def visitor(text, cm, tm, font_dict, font_size):
            value = " ".join((text or "").split())
            if value:
                fragments.append((round(float(tm[5]), 1), round(float(tm[4]), 1), value))

        try:
            page.extract_text(visitor_text=visitor)
        except Exception:
            continue

        grouped = []
        for y, x, value in sorted(fragments, key=lambda item: (-item[0], item[1])):
            if not grouped or abs(grouped[-1][0] - y) > 3:
                grouped.append([y, [(x, value)]])
            else:
                grouped[-1][1].append((x, value))

        page_rows = []
        for _, cells in grouped:
            ordered = [value for _, value in sorted(cells)]
            if len(ordered) >= 4:
                page_rows.append(" | ".join(ordered))

        if page_rows:
            rows.append(f"### Layout-preserved table rows from page {page_number}")
            rows.extend(page_rows[:MAX_PDF_LAYOUT_ROWS])

    return "\n".join(rows)


def extract_pdf_outline(text: str) -> str:
    outline = []
    seen = set()
    pattern = re.compile(r"^\s*(?:[•\-]\s*)?(\d+(?:\.\d+)*\.?)\s+(.{3,140})$")

    for raw_line in text.splitlines():
        line = " ".join(raw_line.split())
        match = pattern.match(line)
        if not match:
            continue
        number = match.group(1).rstrip(".")
        title = match.group(2).strip(" :-")
        key = (number, title.lower())
        if key in seen:
            continue
        seen.add(key)
        outline.append(f"- {number} {title}")
        if len(outline) >= MAX_PDF_OUTLINE_ITEMS:
            break

    if not outline:
        return ""
    return "### Detected PDF section outline\n" + "\n".join(outline)


def extract_pdf_text(content: bytes, filename: str) -> str:
    reader = PdfReader(BytesIO(content))
    pages = []
    for page_number, page in enumerate(reader.pages, start=1):
        page_text = page.extract_text() or ""
        if page_text:
            pages.append(f"Page {page_number}:\n{page_text.strip()}")

    text = "\n\n".join(pages).strip()
    outline = extract_pdf_outline(text)
    layout_rows = extract_pdf_layout_rows(reader)
    sections = []
    if outline:
        sections.append(outline)
    if text:
        sections.append("### Full extracted PDF text\n" + text)
    if layout_rows:
        sections.append("### Layout-preserved PDF table rows\n" + layout_rows)
    return "\n\n---\n\n".join(sections).strip() or f"[No readable text was found in {filename}.]"


async def extract_upload_context(uploaded_file):
    if not uploaded_file:
        return {"text": "", "images": []}

    filename = uploaded_file.filename or "uploaded-file"
    filename_lower = filename.lower()
    if not filename_lower.endswith(SUPPORTED_EXTENSIONS):
        return {"text": "", "images": []}

    try:
        content = await uploaded_file.read()
        if len(content) > MAX_UPLOAD_BYTES:
            return {
                "text": "[Uploaded file was too large to read. Please upload a file under 100 MB.]",
                "images": [],
            }

        if filename_lower.endswith(".txt"):
            return {"text": content.decode("utf-8", errors="ignore"), "images": []}

        if filename_lower.endswith((".csv", ".tsv")):
            return {"text": parse_delimited_table(content, filename), "images": []}

        if filename_lower.endswith(".xlsx"):
            return {"text": parse_xlsx_table(content, filename), "images": []}

        if filename_lower.endswith(".pdf"):
            pdf_text = extract_pdf_text(content, filename)
            pdf_text_is_sparse = pdf_text.startswith("[No readable text") or len(pdf_text) < 700
            ocr_images = pdf_page_ocr_images(content, filename) if pdf_text_is_sparse else []
            if ocr_images:
                pdf_text = (
                    f"{pdf_text}\n\n"
                    "[This PDF appears image-based or has sparse extractable text. "
                    "Rendered page images were prepared for Urdu/Arabic-aware OCR.]"
                )
            return {"text": pdf_text, "images": [], "ocr_images": ocr_images}

        if filename_lower.endswith(IMAGE_EXTENSIONS):
            if len(content) > MAX_IMAGE_BYTES:
                return {
                    "text": f"[Image {filename} is too large for vision analysis. Please upload an image under 12 MB.]",
                    "images": [],
                }
            ocr_images = enhanced_ocr_image_data_urls(filename, content)
            return {
                "text": (
                    f"[Student uploaded image: {filename}. First transcribe any visible Urdu, Arabic, "
                    "Roman Urdu/Arabic, English, formulas, or tables exactly; then answer the student's question.]"
                ),
                "images": [ocr_images[0]],
                "ocr_images": ocr_images,
            }

    except Exception as exc:
        return {"text": f"[Could not read uploaded file: {exc}]", "images": []}

    return {"text": "", "images": []}

async def extract_file_content(uploaded_file):
    context = await extract_upload_context(uploaded_file)
    return context["text"]
