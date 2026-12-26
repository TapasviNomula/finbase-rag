"""Load the FinBase PDFs, clean them and split them into section / FAQ chunks."""
import re
from dataclasses import dataclass, field
from pathlib import Path

import pdfplumber

CATEGORIES = {
    "sample_1.pdf": "Fixed Deposits & Wealth",
    "sample_2.pdf": "Payments & UPI",
    "sample_3.pdf": "Credit Cards",
    "sample_4.pdf": "Savings Accounts",
    "sample_5.pdf": "Personal Loans",
    "sample_6.pdf": "KYC & Security",
}
SECTION_RE = re.compile(r"^Section \d+(\.\d+)?:\s")
FAQ_RE = re.compile(r"^(Q\d{3}):\s*(.*)")


@dataclass
class Chunk:
    text: str
    source: str
    category: str
    section: str
    page: int
    also_in: list = field(default_factory=list)  # ids of duplicate FAQs


def clean(text: str) -> str:
    text = text.replace("\u25a0", "₹").replace("(cid:127)", "•")
    text = text.replace("**", "").replace("`", "")
    return re.sub(r"[ \t]+", " ", text).strip()


def table_rows(table) -> list:
    """Turn a table into 'Header: value' lines so columns stay attached to values."""
    rows = [[clean((c or "").replace("\n", " ")) for c in r] for r in table.extract()]
    if len(rows) < 2:
        return [" | ".join(r) for r in rows]
    header = rows[0]
    return ["; ".join(f"{h}: {v}" for h, v in zip(header, r) if v) for r in rows[1:]]


def page_lines(page) -> list:
    """Text and table lines of one page, in reading order."""
    for char in page.chars:
        # The PDFs draw the rupee sign with a symbol font, which extracts as "n".
        if char["fontname"].endswith("ZapfDingbats") and char["text"] == "n":
            char["text"] = "₹"
    tables = page.find_tables()
    body = page
    for t in tables:
        body = body.outside_bbox(t.bbox)
    items = [(ln["top"], clean(ln["text"])) for ln in body.extract_text_lines()]
    for t in tables:
        items += [(t.bbox[1] + i * 0.001, row) for i, row in enumerate(table_rows(t))]
    return [text for _, text in sorted(items) if text]


def split_long(lines: list, size: int = 1200, overlap: int = 2) -> list:
    """Split a long section on line boundaries, repeating the last lines as overlap."""
    parts, current, new = [], [], 0
    for line in lines:
        if new and sum(map(len, current)) + len(line) > size:
            parts.append(current)
            current, new = current[-overlap:], 0
        current.append(line)
        new += 1
    if new:
        parts.append(current)
    return parts


def chunk_pdf(path: Path) -> list:
    source = path.name
    category = CATEGORIES.get(source, source)
    blocks = []  # [section title, start page, lines]
    with pdfplumber.open(path) as pdf:
        for number, page in enumerate(pdf.pages, start=1):
            for line in page_lines(page):
                faq = FAQ_RE.match(line)
                if SECTION_RE.match(line) and "](#" not in line:
                    blocks.append([line, number, []])
                elif faq:
                    blocks.append([f"FAQ {faq.group(1)}", number, [line]])
                elif blocks:  # skips the cover page and table of contents
                    blocks[-1][2].append(line)

    chunks = []
    for title, page_no, lines in blocks:
        if not lines:
            continue
        for part in split_long(lines):
            text = f"{category} | {title}\n" + "\n".join(part)
            chunks.append(Chunk(text, source, category, title, page_no))
    return chunks


def faq_key(chunk: Chunk) -> str:
    """Identical question + answer (ignoring case numbers and reference codes)."""
    body = chunk.text.split("\n", 1)[1]  # drop the "category | title" header
    body = body.split("\n•")[0]  # drop the per-case boilerplate bullets
    body = re.sub(r"\([A-Za-z\s]+(case|query)\s+\d+\)|\[Reference[^\]]*\]|Q\d{3}:", "", body)
    return chunk.source + re.sub(r"\W+", "", body).lower()


def deduplicate(chunks: list) -> list:
    """Repeated FAQs would otherwise fill the whole top-k with one answer."""
    seen, result = {}, []
    for chunk in chunks:
        if not chunk.section.startswith("FAQ"):
            result.append(chunk)
            continue
        key = faq_key(chunk)
        if key in seen:
            seen[key].also_in.append(chunk.section)
        else:
            seen[key] = chunk
            result.append(chunk)
    return result


def load_chunks(data_dir: str = "data") -> list:
    paths = sorted(Path(data_dir).glob("*.pdf"))
    if not paths:
        raise FileNotFoundError(f"No PDFs found in {data_dir}")
    return deduplicate([c for p in paths for c in chunk_pdf(p)])
