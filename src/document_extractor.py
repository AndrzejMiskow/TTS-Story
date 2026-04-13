"""Document text extraction for various file formats."""
from __future__ import annotations

import base64
import io
import logging
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

COMMON_MOJIBAKE_REPLACEMENTS = {
    "\u00a0": " ",
    "â€™": "'",
    "â€˜": "'",
    'â€œ': '"',
    "â€¦": "...",
    "â€“": "-",
    "â€”": "-",
    "â€": '"',
    "Ã©": "e",
    "Ã¨": "e",
    "Ã": "a",
}

SKIPPED_EPUB_SECTION_KEYWORDS = (
    "table of contents",
    "contents",
    "copyright",
    "cover",
    "illustration",
)


def extract_document_from_file(file_path: str | Path, file_content: Optional[bytes] = None) -> Dict[str, Any]:
    """Extract text and structured metadata from a document file."""
    path = Path(file_path)
    suffix = path.suffix.lower()

    if file_content is None:
        file_content = path.read_bytes()

    extractors = {
        '.txt': ('Plain Text', _extract_txt),
        '.md': ('Markdown', _extract_markdown),
        '.pdf': ('PDF', _extract_pdf),
        '.docx': ('Word Document', _extract_docx),
        '.doc': ('Word Document (Legacy)', _extract_doc),
        '.rtf': ('Rich Text Format', _extract_rtf),
        '.epub': ('EPUB', _extract_epub_document),
        '.odt': ('OpenDocument Text', _extract_odt),
        '.html': ('HTML', _extract_html),
        '.htm': ('HTML', _extract_html),
    }

    if suffix not in extractors:
        raise ValueError(f"Unsupported file format: {suffix}")

    format_name, extractor = extractors[suffix]

    try:
        extracted = extractor(file_content)
        if isinstance(extracted, dict):
            text = _clean_extracted_text(extracted.get("text") or "")
            sections = _sanitize_sections(extracted.get("sections") or [])
            metadata = extracted.get("metadata") or {}
            return {
                "text": text,
                "format": format_name,
                "sections": sections,
                "metadata": metadata,
            }

        text = _clean_extracted_text(str(extracted or ""))
        return {
            "text": text,
            "format": format_name,
            "sections": [],
            "metadata": {},
        }
    except Exception as exc:
        logger.error("Failed to extract text from %s: %s", format_name, exc)
        raise


def extract_text_from_file(file_path: str | Path, file_content: Optional[bytes] = None) -> Tuple[str, str]:
    """Backward-compatible plain-text extractor wrapper."""
    result = extract_document_from_file(file_path, file_content)
    return result["text"], result["format"]


def _clean_extracted_text(text: str) -> str:
    """Clean up extracted text by normalizing whitespace and common artifacts."""
    if not text:
        return ""

    text = unicodedata.normalize("NFKC", text)
    for bad, good in COMMON_MOJIBAKE_REPLACEMENTS.items():
        text = text.replace(bad, good)

    text = text.replace('\r\n', '\n').replace('\r', '\n')
    text = re.sub(r'\s�\s', ' - ', text)
    text = re.sub(r'(?<=\w)�(?=\w)', "'", text)
    text = re.sub(r'(?<=\s)�(?=\w)', '"', text)
    text = re.sub(r'(?<=\w)�(?=\s)', '"', text)
    text = re.sub(r'\n[ \t]+', '\n', text)
    text = re.sub(r'[ \t]{2,}', ' ', text)
    text = re.sub(r'\n{4,}', '\n\n\n', text)

    cleaned_lines: List[str] = []
    previous_blank = False
    for raw_line in text.split('\n'):
        line = raw_line.strip()
        if not line:
            if not previous_blank:
                cleaned_lines.append("")
            previous_blank = True
            continue

        line = re.sub(r'\s+([,.;:!?])', r'\1', line)
        line = re.sub(r'([\("\'])\s+', r'\1', line)
        cleaned_lines.append(line)
        previous_blank = False

    return '\n'.join(cleaned_lines).strip()


def _sanitize_sections(sections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    sanitized: List[Dict[str, Any]] = []
    for index, section in enumerate(sections, start=1):
        content = _clean_extracted_text(section.get("content") or "")
        if not content:
            continue
        sanitized.append({
            "index": int(section.get("index") or index),
            "title": (section.get("title") or "").strip(),
            "content": content,
            "kind": (section.get("kind") or "content").strip(),
            "source_name": (section.get("source_name") or "").strip(),
            "toc_label": (section.get("toc_label") or "").strip(),
        })
    return sanitized


def _extract_txt(content: bytes) -> str:
    for encoding in ['utf-8', 'utf-16', 'latin-1', 'cp1252']:
        try:
            return content.decode(encoding)
        except UnicodeDecodeError:
            continue
    return content.decode('utf-8', errors='replace')


def _extract_markdown(content: bytes) -> str:
    return _extract_txt(content)


def _extract_pdf(content: bytes) -> str:
    try:
        from pypdf import PdfReader
    except ImportError:
        raise ImportError("pypdf is required for PDF extraction. Install with: pip install pypdf")

    reader = PdfReader(io.BytesIO(content))
    text_parts = []
    for page in reader.pages:
        page_text = page.extract_text()
        if page_text:
            text_parts.append(page_text)
    return '\n\n'.join(text_parts)


def _extract_docx(content: bytes) -> str:
    try:
        from docx import Document
    except ImportError:
        raise ImportError("python-docx is required for Word document extraction. Install with: pip install python-docx")

    doc = Document(io.BytesIO(content))
    text_parts = []
    for para in doc.paragraphs:
        if para.text.strip():
            text_parts.append(para.text)
    return '\n\n'.join(text_parts)


def _extract_doc(content: bytes) -> str:
    try:
        import docx2txt
        return docx2txt.process(io.BytesIO(content))
    except ImportError:
        pass

    try:
        text = content.decode('utf-8', errors='ignore')
        text = ''.join(c for c in text if c.isprintable() or c in '\n\r\t')
        if len(text) > 100:
            return text
    except Exception:
        pass

    raise ValueError(
        "Legacy .doc files require additional tools. "
        "Please convert to .docx format or save as .txt/.pdf."
    )


def _extract_rtf(content: bytes) -> str:
    try:
        from striprtf.striprtf import rtf_to_text
    except ImportError:
        raise ImportError("striprtf is required for RTF extraction. Install with: pip install striprtf")

    rtf_content = content.decode('utf-8', errors='replace')
    return rtf_to_text(rtf_content)


def _extract_epub_document(content: bytes) -> Dict[str, Any]:
    try:
        import ebooklib
        from ebooklib import epub
        from bs4 import BeautifulSoup
    except ImportError:
        raise ImportError("ebooklib and beautifulsoup4 are required for EPUB extraction.")

    book = epub.read_epub(io.BytesIO(content))
    toc_labels = _extract_epub_toc_labels(book)
    metadata = _extract_epub_metadata(book)
    sections = []
    seen_names = set()

    def append_item(item: Any) -> None:
        if item is None or item.get_type() != ebooklib.ITEM_DOCUMENT:
            return
        item_name = _normalize_epub_href(item.get_name())
        if not item_name or item_name in seen_names:
            return
        seen_names.add(item_name)
        section = _extract_epub_item_section(item, toc_labels, BeautifulSoup)
        if section:
            sections.append(section)

    for spine_entry in getattr(book, 'spine', []) or []:
        item_id = spine_entry[0] if isinstance(spine_entry, (list, tuple)) and spine_entry else spine_entry
        append_item(book.get_item_with_id(item_id))

    for item in book.get_items():
        append_item(item)

    merged_sections = _merge_epub_sections(sections)
    full_text = '\n\n'.join(_render_epub_section(section) for section in merged_sections if section.get("content"))

    metadata.update({
        "section_count": len(merged_sections),
        "cover_present": bool(metadata.get("cover_name")),
    })

    return {
        "text": full_text,
        "sections": merged_sections,
        "metadata": metadata,
    }


def _extract_epub_metadata(book: Any) -> Dict[str, Any]:
    def first_meta(namespace: str, name: str) -> str:
        values = book.get_metadata(namespace, name) or []
        if not values:
            return ""
        return _clean_extracted_text(str(values[0][0] or ""))

    cover_item = _find_epub_cover(book)
    return {
        "title": first_meta('DC', 'title'),
        "author": first_meta('DC', 'creator'),
        "language": first_meta('DC', 'language'),
        "identifier": first_meta('DC', 'identifier'),
        "publisher": first_meta('DC', 'publisher'),
        "description": first_meta('DC', 'description'),
        "cover_name": cover_item.get_name() if cover_item else "",
        "cover_media_type": getattr(cover_item, 'media_type', '') if cover_item else "",
        "cover_base64": base64.b64encode(cover_item.get_content()).decode("ascii") if cover_item else "",
    }


def _find_epub_cover(book: Any) -> Any:
    try:
        import ebooklib
    except ImportError:
        return None

    for item in book.get_items_of_type(ebooklib.ITEM_COVER):
        if item is not None and getattr(item, 'media_type', '').startswith('image/'):
            return item

    for meta in book.get_metadata('OPF', 'cover'):
        item = book.get_item_with_id(meta[1].get('content'))
        if item is not None and getattr(item, 'media_type', '').startswith('image/'):
            return item

    item = book.get_item_with_id('cover')
    if item is not None and getattr(item, 'media_type', '').startswith('image/'):
        return item

    for item in book.get_items():
        if getattr(item, 'media_type', '').startswith('image/') and 'cover' in item.get_name().lower():
            return item
    return None


def _extract_epub_toc_labels(book: Any) -> Dict[str, str]:
    labels: Dict[str, str] = {}

    def walk(entry: Any) -> None:
        if isinstance(entry, (list, tuple)):
            for child in entry:
                walk(child)
            return

        href = getattr(entry, 'href', None) or getattr(entry, 'file_name', None) or getattr(entry, 'src', None)
        title = getattr(entry, 'title', None)
        if href and title:
            labels[_normalize_epub_href(str(href))] = str(title).strip()

        for child in getattr(entry, 'subitems', None) or []:
            walk(child)

    walk(getattr(book, 'toc', []) or [])
    return labels


def _extract_epub_item_section(item: Any, toc_labels: Dict[str, str], soup_class: Any) -> Optional[Dict[str, Any]]:
    body = item.get_body_content()
    soup = soup_class(body, 'html.parser')
    for element in soup(["script", "style", "nav", "svg", "noscript"]):
        element.decompose()

    root = soup.find('body') or soup
    headings = []
    blocks = []
    for tag in root.find_all(['h1', 'h2', 'h3', 'h4', 'p', 'li', 'blockquote']):
        text = ' '.join(tag.stripped_strings)
        text = _clean_extracted_text(text)
        if not text:
            continue
        if tag.name.startswith('h'):
            headings.append(text)
        blocks.append(text)

    if not blocks:
        fallback_text = _clean_extracted_text(root.get_text('\n'))
        if not fallback_text:
            return None
        blocks = [line for line in fallback_text.splitlines() if line.strip()]

    source_name = item.get_name()
    toc_label = toc_labels.get(_normalize_epub_href(source_name), "")
    title = toc_label or (headings[0] if headings else "")
    content = '\n\n'.join(blocks).strip()
    if not content:
        return None

    kind = _classify_epub_section(source_name, title, content)
    return {
        "title": title,
        "content": content,
        "kind": kind,
        "source_name": source_name,
        "toc_label": toc_label,
        "group_key": _epub_group_key(source_name, title),
    }


def _classify_epub_section(source_name: str, title: str, content: str) -> str:
    sample = f"{Path(source_name).stem} {title} {content[:240]}".lower()
    normalized_title = title.strip().lower()
    if any(keyword in sample for keyword in ("table of contents", "contents", "toc")):
        return "toc"
    if any(keyword in sample for keyword in ("fan translation note", "translator", "translation notes")):
        return "notes"
    if any(keyword in sample for keyword in ("synopsis", "summary")):
        return "synopsis"
    if any(keyword in sample for keyword in ("prologue", "monologue")):
        return "prologue"
    if any(keyword in sample for keyword in ("epilogue",)):
        return "epilogue"
    if re.match(r'^part\s+\d+', normalized_title) or re.match(r'^book\s+\d+', normalized_title):
        return "part"
    if re.match(r'^chapter\s+\d+', normalized_title):
        return "chapter"
    if re.search(r'\bchapter\b|\bch[-_ ]?\d+\b', sample):
        return "chapter"
    if re.search(r'\bpart\b|\bbook\b', sample):
        return "part"
    if any(keyword in sample for keyword in ("copyright", "dedication", "acknowledg", "preface", "foreword", "afterword")):
        return "frontmatter"
    return "content"


def _epub_group_key(source_name: str, title: str) -> str:
    stem = Path(source_name).stem.lower()
    stem = re.sub(r'(?:[-_](?:p|part)[-_]?\d+)$', '', stem)
    if title and re.match(r'(?i)^chapter\s+\d+', title.strip()):
        return re.sub(r'\s+', '-', title.strip().lower())
    return stem or source_name.lower()


def _merge_epub_sections(sections: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    merged: List[Dict[str, Any]] = []
    for section in sections:
        content = _clean_extracted_text(section.get("content") or "")
        if not content:
            continue

        title = (section.get("title") or "").strip()
        kind = (section.get("kind") or "content").strip()
        lowered_title = title.lower()
        if kind in {"toc", "notes"} or lowered_title in SKIPPED_EPUB_SECTION_KEYWORDS:
            continue

        if merged:
            prev = merged[-1]
            same_group = prev.get("group_key") and prev.get("group_key") == section.get("group_key")
            mergeable_kind = kind in {"chapter", "part", "content", "epilogue"} and prev.get("kind") in {"chapter", "part", "content", "epilogue"}
            follows_parent_chapter = prev.get("kind") in {"chapter", "epilogue"} and kind in {"part", "content", "epilogue"} and _epub_should_append_to_previous_chapter(prev, section)
            if (same_group and mergeable_kind) or follows_parent_chapter:
                merged_content = content
                if kind == "part" and title:
                    merged_content = f"{title}\n\n{content}"
                prev["content"] = _clean_extracted_text(f"{prev.get('content', '')}\n\n{merged_content}")
                if not prev.get("title") and title:
                    prev["title"] = title
                continue

        merged.append({
            "index": len(merged) + 1,
            "title": title,
            "content": content,
            "kind": kind,
            "source_name": section.get("source_name") or "",
            "toc_label": section.get("toc_label") or "",
            "group_key": section.get("group_key") or "",
        })
    return merged


def _epub_should_append_to_previous_chapter(previous: Dict[str, Any], current: Dict[str, Any]) -> bool:
    prev_source = Path(previous.get("source_name") or "").stem.lower()
    curr_source = Path(current.get("source_name") or "").stem.lower()
    if prev_source and curr_source:
        if curr_source.startswith(f"{prev_source}-") or curr_source.startswith(f"{prev_source}_"):
            return True
        normalized_prev = re.sub(r'(?:[-_](?:p|part)[-_]?\d+)$', '', prev_source)
        normalized_curr = re.sub(r'(?:[-_](?:p|part)[-_]?\d+)$', '', curr_source)
        if normalized_prev and normalized_prev == normalized_curr:
            return True

    current_title = (current.get("title") or "").strip().lower()
    return bool(re.match(r'^part\s+\d+', current_title))


def _render_epub_section(section: Dict[str, Any]) -> str:
    title = (section.get("title") or "").strip()
    content = (section.get("content") or "").strip()
    if not content:
        return ""
    if title and not content.lower().startswith(title.lower()):
        return f"{title}\n\n{content}".strip()
    return content


def _normalize_epub_href(value: str) -> str:
    return (value or '').split('#', 1)[0].lstrip('./').strip()


def _extract_odt(content: bytes) -> str:
    try:
        from odf import text as odf_text
        from odf.opendocument import load
    except ImportError:
        raise ImportError("odfpy is required for ODT extraction. Install with: pip install odfpy")

    doc = load(io.BytesIO(content))
    text_parts = []
    for para in doc.getElementsByType(odf_text.P):
        para_text = ''.join(node.data for node in para.childNodes if hasattr(node, 'data'))
        if para_text.strip():
            text_parts.append(para_text)
    return '\n\n'.join(text_parts)


def _extract_html(content: bytes) -> str:
    try:
        from bs4 import BeautifulSoup
    except ImportError:
        raise ImportError("beautifulsoup4 is required for HTML extraction.")

    html_text = None
    for encoding in ['utf-8', 'latin-1', 'cp1252']:
        try:
            html_text = content.decode(encoding)
            break
        except UnicodeDecodeError:
            continue

    if html_text is None:
        html_text = content.decode('utf-8', errors='replace')

    soup = BeautifulSoup(html_text, 'html.parser')
    for element in soup(["script", "style", "nav", "header", "footer", "aside"]):
        element.decompose()

    main_content = soup.find('main') or soup.find('article') or soup.find('body') or soup
    return main_content.get_text(separator='\n')


def get_supported_formats() -> list[dict]:
    return [
        {"extension": ".txt", "name": "Plain Text", "mime": "text/plain"},
        {"extension": ".md", "name": "Markdown", "mime": "text/markdown"},
        {"extension": ".pdf", "name": "PDF Document", "mime": "application/pdf"},
        {"extension": ".docx", "name": "Word Document", "mime": "application/vnd.openxmlformats-officedocument.wordprocessingml.document"},
        {"extension": ".doc", "name": "Word Document (Legacy)", "mime": "application/msword"},
        {"extension": ".rtf", "name": "Rich Text Format", "mime": "application/rtf"},
        {"extension": ".epub", "name": "EPUB eBook", "mime": "application/epub+zip"},
        {"extension": ".odt", "name": "OpenDocument Text", "mime": "application/vnd.oasis.opendocument.text"},
        {"extension": ".html", "name": "HTML", "mime": "text/html"},
        {"extension": ".htm", "name": "HTML", "mime": "text/html"},
    ]
