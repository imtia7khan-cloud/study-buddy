import re
from dataclasses import dataclass
from html.parser import HTMLParser
from io import BytesIO
from typing import Dict, List
from urllib.parse import urljoin, urlparse

import httpx
from PyPDF2 import PdfReader


DEFAULT_BISEP_CURRICULUM_URL = "https://www.bisep.edu.pk/page-10030.html"
ALLOWED_DOMAINS = {"www.bisep.edu.pk", "bisep.edu.pk", "bisep.com.pk", "www.bisep.com.pk"}
MAX_PDF_PAGES = 15
MAX_EXTRACTED_CHARS = 45000
GRADE_WORD_RE = re.compile(r"Grades?-([A-Za-z0-9 ,&/]+?)(?=\s*(?:$|<|\n))", re.I)
GRADE_NUMBER_RE = re.compile(r"(\d{1,2})(?:st|nd|rd|th)?", re.I)
SUBJECT_CLEAN_RE = re.compile(r"\s+")


@dataclass
class CurriculumLink:
    subject: str
    url: str
    grades: List[int]
    grade_label: str


class CurriculumPageParser(HTMLParser):
    def __init__(self, base_url: str):
        super().__init__()
        self.base_url = base_url
        self.current_href = ""
        self.current_anchor = []
        self.current_grade_label = ""
        self.links: List[CurriculumLink] = []

    def handle_starttag(self, tag, attrs):
        if tag.lower() != "a":
            return
        attr_map = dict(attrs)
        self.current_href = attr_map.get("href", "")
        self.current_anchor = []

    def handle_data(self, data):
        text = " ".join((data or "").split())
        if not text:
            return
        if self.current_href:
            self.current_anchor.append(text)
            return
        if "Grades-" in text or "Grade-" in text:
            self.current_grade_label = text

    def handle_endtag(self, tag):
        if tag.lower() != "a" or not self.current_href:
            return

        subject = clean_subject(" ".join(self.current_anchor))
        href = self.current_href
        self.current_href = ""
        self.current_anchor = []
        if not subject or not href:
            return

        url = urljoin(self.base_url, href)
        grades = parse_grade_label(self.current_grade_label)
        if grades and is_allowed_url(url) and urlparse(url).path.lower().endswith(".pdf"):
            self.links.append(
                CurriculumLink(
                    subject=subject,
                    url=url,
                    grades=grades,
                    grade_label=self.current_grade_label,
                )
            )


def is_allowed_url(url: str) -> bool:
    parsed = urlparse(url)
    return parsed.scheme in {"http", "https"} and parsed.netloc.lower() in ALLOWED_DOMAINS


def clean_subject(value: str) -> str:
    value = SUBJECT_CLEAN_RE.sub(" ", (value or "").replace("\xa0", " ")).strip(" :-")
    value = re.sub(r"\s+Curriculum$", "", value, flags=re.I).strip()
    return value


def parse_grade_label(label: str) -> List[int]:
    text = label or ""
    numbers = [int(item) for item in GRADE_NUMBER_RE.findall(text)]
    numbers = [number for number in numbers if 1 <= number <= 12]
    if not numbers:
        return []
    if "to" in text.lower() and len(numbers) >= 2:
        return list(range(numbers[0], numbers[-1] + 1))
    return sorted(set(numbers))


def filter_links(links: List[CurriculumLink], min_class: int, max_class: int) -> List[CurriculumLink]:
    filtered = []
    seen = set()
    for link in links:
        grades = [grade for grade in link.grades if min_class <= grade <= max_class]
        if not grades:
            continue
        key = (link.subject.lower(), link.url)
        if key in seen:
            continue
        seen.add(key)
        filtered.append(
            CurriculumLink(
                subject=link.subject,
                url=link.url,
                grades=grades,
                grade_label=link.grade_label,
            )
        )
    return filtered


async def discover_curriculum_links(
    source_url: str = DEFAULT_BISEP_CURRICULUM_URL,
    min_class: int = 6,
    max_class: int = 12,
) -> List[CurriculumLink]:
    if not is_allowed_url(source_url):
        raise ValueError("Only official BISEP curriculum URLs are allowed")

    async with httpx.AsyncClient(timeout=60, follow_redirects=True) as client:
        response = await client.get(source_url, headers={"User-Agent": "StudyBuddyCurriculumCrawler/1.0"})
        response.raise_for_status()

    parser = CurriculumPageParser(str(response.url))
    parser.feed(response.text)
    return filter_links(parser.links, min_class, max_class)


async def fetch_pdf_text(url: str) -> str:
    if not is_allowed_url(url):
        raise ValueError("Only official BISEP curriculum URLs are allowed")

    async with httpx.AsyncClient(timeout=120, follow_redirects=True) as client:
        response = await client.get(url, headers={"User-Agent": "StudyBuddyCurriculumCrawler/1.0"})
        response.raise_for_status()

    reader = PdfReader(BytesIO(response.content))
    pages = []
    total_chars = 0
    for index, page in enumerate(reader.pages):
        if index >= MAX_PDF_PAGES:
            break
        try:
            text = page.extract_text() or ""
        except Exception:
            text = ""
        text = normalize_pdf_text(text)
        if text:
            pages.append(f"[Page {index + 1}]\n{text}")
            total_chars += len(text)
        if total_chars >= MAX_EXTRACTED_CHARS:
            break
    return "\n\n".join(pages)[:MAX_EXTRACTED_CHARS]


def normalize_pdf_text(text: str) -> str:
    text = (text or "").replace("\r", "\n")
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def grade_band(grade: int) -> str:
    if grade <= 8:
        return "VI-VIII"
    if grade <= 10:
        return "IX-X"
    return "XI-XII"


def relevant_text_for_grade(full_text: str, grade: int) -> str:
    band = grade_band(grade)
    patterns: Dict[str, List[str]] = {
        "VI-VIII": [
            r"Grades?\s+VI\s*[,/&and]+\s*VII\s*[,/&and]+\s*VIII",
            r"Grades?\s+VI\s*-\s*VIII",
            r"Grades?\s+6\s*(?:to|-)\s*8",
        ],
        "IX-X": [
            r"Grades?\s+IX\s*[,/&and]+\s*X",
            r"Grades?\s+IX\s*-\s*X",
            r"Grades?\s+9\s*(?:to|-)\s*10",
        ],
        "XI-XII": [
            r"Grades?\s+XI\s*[,/&and]+\s*XII",
            r"Grades?\s+XI\s*-\s*XII",
            r"Grades?\s+11\s*(?:to|-)\s*12",
        ],
    }
    next_patterns = {
        "VI-VIII": patterns["IX-X"] + patterns["XI-XII"] + [r"Section\s+4\b", r"Assessment\b"],
        "IX-X": patterns["XI-XII"] + [r"Section\s+4\b", r"Assessment\b"],
        "XI-XII": [r"Section\s+4\b", r"Assessment\b", r"Guidelines\b", r"Glossary\b"],
    }

    start = first_match(full_text, patterns[band])
    if start < 0:
        return full_text[:45000]

    end_candidates = [
        first_match(full_text[start + 80 :], next_patterns[band])
        for _ in [0]
    ]
    end_candidates = [candidate for candidate in end_candidates if candidate >= 0]
    if end_candidates:
        end = start + 80 + min(end_candidates)
        selected = full_text[start:end]
    else:
        selected = full_text[start : start + 45000]

    return selected.strip() or full_text[:45000]


def first_match(text: str, patterns: List[str]) -> int:
    positions = []
    for pattern in patterns:
        match = re.search(pattern, text, flags=re.I)
        if match:
            positions.append(match.start())
    return min(positions) if positions else -1


def curriculum_content(subject: str, source_url: str, grade: int, grade_label: str, extracted_text: str) -> str:
    relevant = relevant_text_for_grade(extracted_text, grade)
    if not relevant.strip():
        relevant = (
            "This official curriculum PDF appears to be image-based or otherwise has no extractable text. "
            "Use the source URL for manual review or upload an OCR/text version for richer AI tutoring."
        )
    return (
        f"Official BISE Peshawar National Curriculum\n"
        f"Subject: {subject}\n"
        f"Class: {grade}\n"
        f"Original grade range: {grade_label}\n"
        f"Source URL: {source_url}\n\n"
        f"Curriculum text for exam preparation and AI tutoring:\n\n"
        f"{relevant}"
    )
