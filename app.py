import base64
import io
import json
import os
import re
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from urllib.parse import parse_qs, urlparse

import requests
from docx import Document
from flask import Flask, jsonify, render_template, request
from pypdf import PdfReader, PdfWriter

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024

MAX_FOLDER_FILES = 12      # Keeps folder + OCR processing within Vercel limits
MAX_OCR_SPACE_CHUNKS = 4   # Up to 12 pages per PDF via free OCR.space batching

STOPWORDS = {
    "the", "and", "for", "that", "this", "with", "from", "are", "was", "were",
    "will", "would", "could", "should", "have", "has", "had", "not", "but",
    "you", "your", "their", "they", "them", "its", "can", "all", "any", "each",
    "one", "two", "three", "four", "five", "into", "about", "what", "which",
    "when", "where", "how", "why", "who", "use", "using", "used", "give",
    "show", "find", "state", "explain", "discuss", "describe", "define",
    "compare", "contrast", "calculate", "evaluate", "analyze", "analyse",
    "list", "determine", "prove", "derive", "design", "write", "answer",
    "question", "questions", "marks", "mark", "section", "part", "paper",
    "exam", "examination", "time", "hours", "hour", "minutes", "total",
    "page", "pages", "following", "below", "above", "based", "given",
    "between", "among", "during", "within", "without", "only", "also",
    "such", "than", "then", "more", "most", "other", "some", "many", "much",
    "make", "made", "does", "did", "been", "being", "may", "might", "must",
    "need", "needs", "note", "notes", "please", "read", "carefully", "end",
    "figure", "table", "diagram", "example", "examples", "briefly", "clearly",
    "fully", "suitable", "appropriate", "relevant", "necessary", "different",
    "various", "certain", "main", "major", "common", "important", "include",
    "including", "required", "require", "solution", "solutions", "problem"
}

COMMAND_VERBS = (
    "explain", "discuss", "describe", "define", "compare", "contrast",
    "calculate", "evaluate", "analyze", "analyse", "list", "state",
    "determine", "prove", "derive", "design", "illustrate", "justify",
    "identify", "outline", "summarize", "summarise", "distinguish",
    "classify", "implement", "compute", "solve", "demonstrate", "assess"
)

SKIPPED_MIME_PREFIXES = ("video/", "audio/")
SKIPPED_MIMES = {
    "application/zip",
    "application/x-zip-compressed",
    "application/x-rar-compressed",
    "application/x-7z-compressed",
    "application/vnd.google-apps.form",
}
OCR_IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp")


# ---------------------------------------------------------------------------
# OCR Helpers (Gemini PDF/Image OCR + OCR.space Free Chunked Fallback)
# ---------------------------------------------------------------------------

def _split_pdf_for_limit(pdf_bytes: bytes, max_pages_per_chunk: int, max_bytes_per_chunk: int):
    """Split a PDF into smaller PDF byte chunks using pypdf."""
    reader = PdfReader(io.BytesIO(pdf_bytes))
    chunks = []
    writer = PdfWriter()
    pages_in_chunk = 0

    for page in reader.pages:
        writer.add_page(page)
        pages_in_chunk += 1

        buf = io.BytesIO()
        writer.write(buf)
        size = buf.tell()

        if pages_in_chunk >= max_pages_per_chunk or size >= max_bytes_per_chunk:
            if size > max_bytes_per_chunk and pages_in_chunk > 1:
                # Step back 1 page so chunk stays under byte limit
                prev_writer = PdfWriter()
                for idx in range(len(writer.pages) - 1):
                    prev_writer.add_page(writer.pages[idx])
                prev_buf = io.BytesIO()
                prev_writer.write(prev_buf)
                chunks.append(prev_buf.getvalue())

                writer = PdfWriter()
                writer.add_page(page)
                pages_in_chunk = 1
            else:
                chunks.append(buf.getvalue())
                writer = PdfWriter()
                pages_in_chunk = 0

    if pages_in_chunk > 0:
        buf = io.BytesIO()
        writer.write(buf)
        chunks.append(buf.getvalue())

    return chunks


def ocr_with_gemini(file_bytes: bytes, mime_type: str, gemini_key: str) -> str:
    """Use Gemini 3.8 Flash multimodal API to perform accurate OCR on PDFs or images."""
    endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-3.8-flash:generateContent?key={gemini_key.strip()}"

    if mime_type == "application/pdf" and len(file_bytes) > 14 * 1024 * 1024:
        chunks = _split_pdf_for_limit(file_bytes, max_pages_per_chunk=12, max_bytes_per_chunk=14 * 1024 * 1024)
    else:
        chunks = [file_bytes]

    extracted_parts = []
    for chunk in chunks:
        payload = {
            "contents": [{
                "parts": [
                    {
                        "inline_data": {
                            "mime_type": mime_type,
                            "data": base64.b64encode(chunk).decode("ascii"),
                        }
                    },
                    {
                        "text": (
                            "Perform exact OCR on every page of this exam/study document. "
                            "Transcribe all headings, question numbers, sub-questions, marks, formulas, and text verbatim. "
                            "Return plain text only."
                        )
                    },
                ]
            }],
            "generationConfig": {"temperature": 0.1},
        }
        resp = requests.post(endpoint, json=payload, timeout=45)
        if resp.status_code >= 400:
            raise RuntimeError(f"Gemini OCR HTTP {resp.status_code}: {resp.text[:180]}")
        data = resp.json()
        txt = data["candidates"][0]["content"]["parts"][0]["text"]
        if txt:
            extracted_parts.append(txt.strip())

    return "\n".join(extracted_parts)


def _call_ocr_space(file_bytes: bytes, filename: str, filetype: str, mime: str, api_key: str) -> str:
    resp = requests.post(
        "https://api.ocr.space/parse/image",
        headers={"apikey": api_key},
        files={"file": (filename, file_bytes, mime)},
        data={
            "OCREngine": "2",
            "scale": "true",
            "isTable": "true",
            "detectOrientation": "true",
            "filetype": filetype,
        },
        timeout=35,
    )
    if resp.status_code >= 400:
        raise RuntimeError(f"OCR.space HTTP {resp.status_code}")

    res_json = resp.json()
    if res_json.get("IsErroredOnProcessing"):
        err = res_json.get("ErrorMessage") or res_json.get("ErrorDetails") or "Processing error"
        if isinstance(err, list):
            err = "; ".join(str(x) for x in err)
        raise RuntimeError(str(err))

    parsed = res_json.get("ParsedResults") or []
    return "\n".join(item.get("ParsedText", "").strip() for item in parsed if item.get("ParsedText"))


def ocr_pdf_with_ocr_space(pdf_bytes: bytes, filename: str, ocr_key: str) -> tuple[str, str | None]:
    """Split PDF into <950KB / 3-page batches and run OCR.space Engine 2."""
    key = (ocr_key or os.environ.get("OCR_SPACE_API_KEY") or "helloworld").strip()
    chunks = _split_pdf_for_limit(pdf_bytes, max_pages_per_chunk=3, max_bytes_per_chunk=920 * 1024)

    notice = None
    if len(chunks) > MAX_OCR_SPACE_CHUNKS:
        notice = f"'{filename}' is large; free OCR.space scanned the first {MAX_OCR_SPACE_CHUNKS * 3} pages (add a Gemini API key for full unlimited-page OCR)."
        chunks = chunks[:MAX_OCR_SPACE_CHUNKS]

    texts = []
    for idx, chunk in enumerate(chunks):
        if len(chunk) > 1000 * 1024:
            # If even 1 PDF page > 1MB, try extracting its embedded image directly
            try:
                page_reader = PdfReader(io.BytesIO(chunk))
                imgs = page_reader.pages[0].images
                if imgs and len(imgs[0].data) < 1000 * 1024:
                    img_name = imgs[0].name or f"page_{idx + 1}.jpg"
                    ext = img_name.rsplit(".", 1)[-1].upper() if "." in img_name else "JPG"
                    if ext not in ("JPG", "JPEG", "PNG", "GIF", "TIF", "BMP"):
                        ext = "JPG"
                    t = _call_ocr_space(imgs[0].data, img_name, ext, f"image/{ext.lower()}", key)
                    if t:
                        texts.append(t)
                    continue
            except Exception:
                pass
            notice = f"A scanned page in '{filename}' exceeded OCR.space's 1MB free limit. Add a free Gemini API key to OCR large scans."
            continue

        t = _call_ocr_space(chunk, f"{filename}_part{idx + 1}.pdf", "PDF", "application/pdf", key)
        if t:
            texts.append(t)

    return "\n".join(texts), notice


def extract_text_and_ocr(data: bytes, filename: str = "", content_type: str = "", gemini_key: str = "", ocr_key: str = ""):
    """Extract text from PDF/DOCX/TXT/Images, automatically running OCR on scanned PDFs and images."""
    lower_name = filename.lower()

    # 1. Image files inside folders (JPG, PNG, WEBP) -> Direct OCR
    if lower_name.endswith(OCR_IMAGE_EXTS) or content_type.startswith("image/"):
        mime = content_type if content_type.startswith("image/") else (
            "image/png" if lower_name.endswith(".png") else "image/jpeg"
        )
        ext = "PNG" if "png" in mime else "JPG"
        if gemini_key:
            text = ocr_with_gemini(data, mime, gemini_key)
            return text, "Gemini Image OCR", None
        key = (ocr_key or os.environ.get("OCR_SPACE_API_KEY") or "helloworld").strip()
        if len(data) > 1000 * 1024:
            return "", None, f"Image '{filename}' is over 1MB for free OCR.space. Add a Gemini API key to OCR large images."
        text = _call_ocr_space(data, filename, ext, mime, key)
        return text, "OCR.space Image OCR", None

    # 2. PDF files -> Try native text first, automatically fall back to OCR for scanned pages
    if data.startswith(b"%PDF") or lower_name.endswith(".pdf") or "pdf" in content_type:
        reader = PdfReader(io.BytesIO(data))
        num_pages = max(len(reader.pages), 1)
        page_texts = [(page.extract_text() or "").strip() for page in reader.pages]
        native_text = "\n".join(t for t in page_texts if t)

        scanned_pages = sum(1 for t in page_texts if len(t) < 40)
        needs_ocr = (len(native_text) < 80) or (scanned_pages / num_pages > 0.5 and len(native_text) < 350)

        if not needs_ocr:
            return native_text, None, None

        # Run OCR on scanned PDF
        if gemini_key:
            try:
                ocr_text = ocr_with_gemini(data, "application/pdf", gemini_key)
                combined = ocr_text if len(ocr_text) >= len(native_text) else f"{native_text}\n{ocr_text}"
                return combined, "Gemini PDF OCR", None
            except Exception as exc:
                # Fall back to OCR.space if Gemini OCR errored
                ocr_text, notice = ocr_pdf_with_ocr_space(data, filename, ocr_key)
                warn = f"Gemini OCR fallback for '{filename}' ({exc})."
                return (ocr_text or native_text), "OCR.space PDF OCR", (notice or warn)

        try:
            ocr_text, notice = ocr_pdf_with_ocr_space(data, filename, ocr_key)
            combined = ocr_text if len(ocr_text) >= len(native_text) else f"{native_text}\n{ocr_text}"
            return combined, "OCR.space PDF OCR", notice
        except Exception as exc:
            return native_text, None, (
                f"OCR failed for scanned PDF '{filename}' ({exc}). Tip: Add a free Gemini API key or OCR.space API key in Optional Settings."
            )

    # 3. DOCX files
    if data.startswith(b"PK\x03\x04") or lower_name.endswith(".docx") or "wordprocessingml" in content_type:
        doc = Document(io.BytesIO(data))
        parts = [p.text for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text:
                    parts.append(row_text)
        return "\n".join(parts), None, None

    # 4. Plain text / CSV
    for encoding in ("utf-8", "latin-1", "cp1252"):
        try:
            return data.decode(encoding), None, None
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="ignore"), None, None


# ---------------------------------------------------------------------------
# Google Drive File & Folder Fetching Helpers
# ---------------------------------------------------------------------------

def extract_folder_id(url: str):
    m = re.search(r"drive\.google\.com/drive/(?:mobile/|u/\d+/)*folders/([a-zA-Z0-9_-]+)", url)
    if m:
        return m.group(1)
    m2 = re.search(r"drive\.google\.com/embeddedfolderview\?.*id=([a-zA-Z0-9_-]+)", url)
    if m2:
        return m2.group(1)
    return None


def parse_google_drive_url(url: str):
    url = url.strip()
    if not url:
        return None

    folder_id = extract_folder_id(url)
    if folder_id:
        qs = parse_qs(urlparse(url).query)
        return {
            "id": folder_id,
            "kind": "folder",
            "resourcekey": qs.get("resourcekey", [None])[0],
            "label": f"DriveFolder_{folder_id[:6]}",
        }

    doc_match = re.search(r"docs\.google\.com/document/d/([a-zA-Z0-9_-]+)", url)
    if doc_match:
        file_id = doc_match.group(1)
        return {
            "id": file_id,
            "kind": "gdoc",
            "download_url": f"https://docs.google.com/document/d/{file_id}/export?format=txt",
            "label": f"GoogleDoc_{file_id[:6]}.txt",
        }

    slide_match = re.search(r"docs\.google\.com/presentation/d/([a-zA-Z0-9_-]+)", url)
    if slide_match:
        file_id = slide_match.group(1)
        return {
            "id": file_id,
            "kind": "gslide",
            "download_url": f"https://docs.google.com/presentation/d/{file_id}/export/pdf",
            "label": f"GoogleSlides_{file_id[:6]}.pdf",
        }

    sheet_match = re.search(r"docs\.google\.com/spreadsheets/d/([a-zA-Z0-9_-]+)", url)
    if sheet_match:
        file_id = sheet_match.group(1)
        return {
            "id": file_id,
            "kind": "gsheet",
            "download_url": f"https://docs.google.com/spreadsheets/d/{file_id}/export?format=csv",
            "label": f"GoogleSheet_{file_id[:6]}.csv",
        }

    patterns = [
        r"drive\.google\.com/file/d/([a-zA-Z0-9_-]+)",
        r"drive\.google\.com/open\?id=([a-zA-Z0-9_-]+)",
        r"drive\.google\.com/uc\?.*id=([a-zA-Z0-9_-]+)",
        r"drive\.usercontent\.google\.com/download\?.*id=([a-zA-Z0-9_-]+)",
    ]
    for pat in patterns:
        m = re.search(pat, url)
        if m:
            file_id = m.group(1)
            return {
                "id": file_id,
                "kind": "gdrive",
                "download_url": f"https://drive.google.com/uc?export=download&id={file_id}",
                "label": f"DriveFile_{file_id[:6]}",
            }

    parsed = urlparse(url)
    if parsed.scheme in ("http", "https"):
        name = os.path.basename(parsed.path) or "RemoteFile"
        return {"id": None, "kind": "direct", "download_url": url, "label": name}

    return {"error": f"Invalid URL format: {url}"}


def _item_to_target_url(item_id: str, mime_type: str = "") -> str:
    if mime_type == "application/vnd.google-apps.folder":
        return f"https://drive.google.com/drive/folders/{item_id}"
    if mime_type == "application/vnd.google-apps.document":
        return f"https://docs.google.com/document/d/{item_id}/export?format=txt"
    if mime_type == "application/vnd.google-apps.presentation":
        return f"https://docs.google.com/presentation/d/{item_id}/export/pdf"
    if mime_type == "application/vnd.google-apps.spreadsheet":
        return f"https://docs.google.com/spreadsheets/d/{item_id}/export?format=csv"
    return f"https://drive.google.com/file/d/{item_id}/view"


def _scrape_folder_items(folder_id: str, resourcekey: str = None):
    headers = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36"}
    params = {"resourcekey": resourcekey} if resourcekey else {}
    folder_url = f"https://drive.google.com/drive/folders/{folder_id}"

    try:
        resp = requests.get(folder_url, params=params, headers=headers, timeout=20, allow_redirects=True)
    except requests.RequestException as exc:
        return [], [], [f"Network error accessing folder {folder_id}: {exc}"]

    if "accounts.google.com" in resp.url or "ServiceLogin" in resp.text[:3000]:
        return [], [], [
            f"Folder is private ({folder_url}). Set folder General Access to 'Anyone with the link'."
        ]

    file_entries = []
    subfolder_ids = []
    notices = []
    seen_ids = set()

    ivd_match = re.search(r"window\['_DRIVE_ivd'\]\s*=\s*'([^']+)'", resp.text)
    if ivd_match:
        try:
            decoded = re.sub(r"\\x([0-9a-fA-F]{2})", lambda m: chr(int(m.group(1), 16)), ivd_match.group(1))
            decoded = decoded.replace("\\'", "'")
            parsed = json.loads(decoded)
            items = parsed[0] if isinstance(parsed, list) and parsed and isinstance(parsed[0], list) else []

            for entry in items:
                if not isinstance(entry, list) or len(entry) < 4:
                    continue
                item_id = entry[0]
                name = str(entry[2] or "")
                mime = str(entry[3] or "")
                if not item_id or item_id in seen_ids:
                    continue
                seen_ids.add(item_id)

                if mime == "application/vnd.google-apps.folder":
                    subfolder_ids.append(item_id)
                elif mime.startswith(SKIPPED_MIME_PREFIXES) or mime in SKIPPED_MIMES:
                    notices.append(f"Skipped unsupported media/archive '{name}'.")
                else:
                    file_entries.append((_item_to_target_url(item_id, mime), name))
        except Exception:
            pass

    if not file_entries and not subfolder_ids:
        embed_url = f"https://drive.google.com/embeddedfolderview?id={folder_id}#list"
        try:
            er = requests.get(embed_url, params=params, headers=headers, timeout=20, allow_redirects=True)
            if "accounts.google.com" in er.url or "ServiceLogin" in er.text[:3000]:
                return [], [], [f"Folder is private ({folder_url}). Set sharing to 'Anyone with the link'."]

            link_patterns = [
                (r"https://drive\.google\.com/file/d/([a-zA-Z0-9_-]{15,})", "file"),
                (r"https://docs\.google\.com/document/d/([a-zA-Z0-9_-]{15,})", "application/vnd.google-apps.document"),
                (r"https://docs\.google\.com/presentation/d/([a-zA-Z0-9_-]{15,})", "application/vnd.google-apps.presentation"),
                (r"https://docs\.google\.com/spreadsheets/d/([a-zA-Z0-9_-]{15,})", "application/vnd.google-apps.spreadsheet"),
                (r"https://drive\.google\.com/drive/folders/([a-zA-Z0-9_-]{15,})", "folder"),
            ]
            for pat, kind in link_patterns:
                for found_id in re.findall(pat, er.text):
                    if found_id == folder_id or found_id in seen_ids:
                        continue
                    seen_ids.add(found_id)
                    if kind == "folder":
                        subfolder_ids.append(found_id)
                    else:
                        file_entries.append((_item_to_target_url(found_id, kind), None))
        except requests.RequestException as exc:
            notices.append(f"Could not read folder listing for {folder_id}: {exc}")

    return file_entries, subfolder_ids, notices


def fetch_drive_folder(folder_url: str, gemini_key: str = "", ocr_key: str = ""):
    meta = parse_google_drive_url(folder_url)
    if not meta or meta.get("kind") != "folder":
        return [], ["Invalid Google Drive folder link."]

    all_entries = []
    warnings = []

    entries, subfolders, notices = _scrape_folder_items(meta["id"], meta.get("resourcekey"))
    all_entries.extend(entries)
    warnings.extend(notices)

    for sub_id in subfolders[:5]:
        if len(all_entries) >= MAX_FOLDER_FILES:
            break
        sub_entries, _, sub_notices = _scrape_folder_items(sub_id, meta.get("resourcekey"))
        all_entries.extend(sub_entries)
        warnings.extend(sub_notices)

    if not all_entries:
        if not warnings:
            warnings.append(
                f"No readable documents found in folder ({folder_url}). Ensure it is set to 'Anyone with the link'."
            )
        return [], warnings

    if len(all_entries) > MAX_FOLDER_FILES:
        warnings.append(f"Folder had {len(all_entries)} files; processed the first {MAX_FOLDER_FILES} files.")
        all_entries = all_entries[:MAX_FOLDER_FILES]

    docs = []
    with ThreadPoolExecutor(max_workers=4) as pool:
        future_map = {
            pool.submit(fetch_remote_file, url, forced_name=name, gemini_key=gemini_key, ocr_key=ocr_key): (url, name)
            for url, name in all_entries
        }
        for future in as_completed(future_map):
            doc, err_list = future.result()
            if err_list:
                warnings.extend(err_list)
            if doc:
                docs.append(doc)

    return docs, warnings


def fetch_remote_file(url: str, forced_name: str = None, gemini_key: str = "", ocr_key: str = ""):
    meta = parse_google_drive_url(url)
    if not meta:
        return None, ["Empty URL"]
    if "error" in meta:
        return None, [meta["error"]]
    if meta.get("kind") == "folder":
        return None, ["Unexpected folder URL inside single file fetcher."]

    session = requests.Session()
    headers = {"User-Agent": "Mozilla/5.0 (compatible; ExamPulseAnalyzer/1.0)"}

    try:
        resp = session.get(meta["download_url"], headers=headers, timeout=25, allow_redirects=True)
    except requests.RequestException as exc:
        return None, [f"Network error fetching {forced_name or url}: {exc}"]

    content_type = resp.headers.get("Content-Type", "").lower()
    if "text/html" in content_type and meta["kind"] == "gdrive":
        html_text = resp.text
        if "accounts.google.com" in resp.url or "Sign in" in html_text[:2000]:
            return None, [f"Access denied for {forced_name or url}. Set sharing to 'Anyone with the link'."]

        confirm_match = re.search(r'name="confirm"\s+value="([^"]+)"', html_text)
        uuid_match = re.search(r'name="uuid"\s+value="([^"]+)"', html_text)
        if confirm_match:
            params = {"export": "download", "id": meta["id"], "confirm": confirm_match.group(1)}
            if uuid_match:
                params["uuid"] = uuid_match.group(1)
            resp = session.get(
                "https://drive.usercontent.google.com/download",
                params=params,
                headers=headers,
                timeout=30,
            )
            content_type = resp.headers.get("Content-Type", "").lower()

    if resp.status_code >= 400:
        return None, [f"HTTP {resp.status_code} fetching {forced_name or url}."]

    if "text/html" in content_type and not resp.content.startswith((b"%PDF", b"PK\x03\x04")):
        if "accounts.google.com" in resp.url or "ServiceLogin" in resp.text[:3000]:
            return None, [f"File is private ({forced_name or url}). Enable 'Anyone with the link'."]
        return None, [f"Skipped '{forced_name or url}' (returned HTML instead of a readable document)."]

    disp = resp.headers.get("Content-Disposition", "")
    filename_match = re.search(r'filename\*?=(?:UTF-8\'\')?"?([^";\n]+)"?', disp, re.IGNORECASE)
    filename = forced_name or (filename_match.group(1).strip() if filename_match else meta["label"])

    text, ocr_method, ocr_notice = extract_text_and_ocr(
        resp.content, filename, content_type, gemini_key=gemini_key, ocr_key=ocr_key
    )
    notices = [ocr_notice] if ocr_notice else []

    if not text or len(text.strip()) < 30:
        if not notices:
            notices.append(f"No readable text found in '{filename}'.")
        return None, notices

    return {
        "name": filename,
        "source": url,
        "text": text,
        "ocr_method": ocr_method,
    }, notices


# ---------------------------------------------------------------------------
# Built-in NLP Question Extraction & Probability Forecasting Engine
# ---------------------------------------------------------------------------

def clean_line(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def extract_questions_from_text(text: str):
    lines = [clean_line(ln) for ln in text.splitlines() if clean_line(ln)]
    merged_chunks = []
    current = ""

    question_start_re = re.compile(
        r"^(?:Q(?:uestion)?\s*\d+[\).:\-]?|\d{1,2}[\).]\s+|\([a-zA-Z0-9]{1,3}\)\s+|[ivxIVX]{1,4}[\).]\s+)"
    )

    for ln in lines:
        if re.match(r"^(page\s+\d+|confidential|end of paper|section\s+[a-z0-9]+|instructions?:)", ln, re.I):
            continue

        if question_start_re.match(ln):
            if current:
                merged_chunks.append(current)
            current = ln
        elif current:
            if len(current) < 420 and not ln.endswith((".", "?", ":")) or len(ln.split()) <= 18:
                current = f"{current} {ln}"
            else:
                merged_chunks.append(current)
                current = ln
        else:
            current = ln

        if current.endswith("?") and len(current.split()) >= 5:
            merged_chunks.append(current)
            current = ""

    if current:
        merged_chunks.append(current)

    candidates = []
    seen = set()

    for chunk in merged_chunks:
        stripped = re.sub(
            r"^(?:Q(?:uestion)?\s*\d+[\).:\-]?\s*|\d{1,2}[\).]\s+|\([a-zA-Z0-9]{1,3}\)\s+|[ivxIVX]{1,4}[\).]\s+)",
            "",
            chunk,
        ).strip()

        marks_match = re.search(r"[\[(]\s*(\d{1,2})\s*(?:marks?|m|pts?)\s*[\])]", stripped, re.I)
        marks = int(marks_match.group(1)) if marks_match else None
        stripped_clean = re.sub(r"[\[(]\s*\d{1,2}\s*(?:marks?|m|pts?)\s*[\])]", "", stripped, flags=re.I).strip()

        words = stripped_clean.split()
        if len(words) < 5 or len(words) > 85:
            continue

        lower = stripped_clean.lower()
        is_question = (
            stripped_clean.endswith("?")
            or any(lower.startswith(v + " ") for v in COMMAND_VERBS)
            or bool(question_start_re.match(chunk))
        )
        if not is_question:
            continue

        norm_key = re.sub(r"[^a-z0-9]", "", lower)[:75]
        if norm_key in seen:
            continue
        seen.add(norm_key)

        candidates.append({"text": stripped_clean, "marks": marks})

    return candidates


def extract_keywords_and_topics(documents):
    doc_token_counts = []
    global_unigrams = Counter()
    global_bigrams = Counter()

    for doc in documents:
        tokens = re.findall(r"[a-zA-Z][a-zA-Z\-]{2,}", doc["text"].lower())
        filtered = [t for t in tokens if t not in STOPWORDS and len(t) >= 3]
        doc_token_counts.append(Counter(filtered))
        global_unigrams.update(filtered)

        bigrams = [
            f"{filtered[i]} {filtered[i + 1]}"
            for i in range(len(filtered) - 1)
            if filtered[i] != filtered[i + 1]
        ]
        global_bigrams.update(bigrams)

    num_docs = max(len(documents), 1)
    topic_scores = {}

    for bigram, freq in global_bigrams.most_common(60):
        if freq < 2:
            continue
        w1, w2 = bigram.split()
        doc_presence = sum(1 for c in doc_token_counts if c[w1] > 0 and c[w2] > 0)
        score = freq * (1.0 + (doc_presence / num_docs) * 1.6)
        topic_scores[bigram] = {"score": score, "freq": freq, "doc_presence": doc_presence}

    for word, freq in global_unigrams.most_common(60):
        if freq < 3:
            continue
        if any(word in bg and topic_scores[bg]["freq"] >= freq * 0.55 for bg in list(topic_scores)):
            continue
        doc_presence = sum(1 for c in doc_token_counts if c[word] > 0)
        score = freq * 0.85 * (1.0 + (doc_presence / num_docs) * 1.4)
        topic_scores[word] = {"score": score, "freq": freq, "doc_presence": doc_presence}

    ranked = sorted(topic_scores.items(), key=lambda x: x[1]["score"], reverse=True)
    selected_topics = []
    used_words = set()
    for term, info in ranked:
        parts = set(term.split())
        if len(selected_topics) >= 8:
            break
        if parts & used_words and len(parts) == 1:
            continue
        used_words.update(parts)
        selected_topics.append((term, info))

    return selected_topics, doc_token_counts


def classify_question_type(q_text: str) -> str:
    low = q_text.lower()
    if any(k in low for k in ("calculate", "compute", "solve", "derive", "determine", "find the value", "prove")):
        return "Calculation / Problem Solving"
    if any(k in low for k in ("compare", "contrast", "distinguish", "difference", "advantages")):
        return "Comparison / Analysis"
    if any(k in low for k in ("define", "what is", "state", "list", "identify", "name")):
        return "Definition / Short Answer"
    if any(k in low for k in ("design", "implement", "propose", "develop", "create")):
        return "Application / Design"
    return "Essay / Conceptual"


def analyze_with_nlp(documents):
    num_docs = len(documents)
    ocr_count = sum(1 for d in documents if d.get("ocr_method"))
    all_questions = []

    for idx, doc in enumerate(documents):
        qs = extract_questions_from_text(doc["text"])
        for q in qs:
            q_copy = dict(q)
            q_copy["doc_index"] = idx
            q_copy["doc_name"] = doc["name"]
            all_questions.append(q_copy)

    selected_topics, doc_token_counts = extract_keywords_and_topics(documents)

    if not selected_topics:
        return {
            "summary": {
                "documents_analyzed": num_docs,
                "ocr_documents": ocr_count,
                "questions_extracted": len(all_questions),
                "topics_identified": 0,
                "top_topic": "N/A",
                "top_probability": 0,
            },
            "topics": [],
            "predicted_questions": [],
            "trend_series": {"labels": [d["name"] for d in documents], "datasets": []},
            "engine": "Built-in NLP + Auto-OCR",
        }

    max_raw_score = max(info["score"] for _, info in selected_topics) or 1.0
    topic_results = []

    for term, info in selected_topics:
        terms = term.split()
        doc_hits = []
        for counts in doc_token_counts:
            hit_count = min(counts[w] for w in terms) if len(terms) > 1 else counts[terms[0]]
            doc_hits.append(hit_count)

        docs_present = sum(1 for h in doc_hits if h > 0)
        presence_ratio = docs_present / num_docs
        norm_score = info["score"] / max_raw_score

        probability = round(min(95, max(38, 36 + (norm_score * 38) + (presence_ratio * 21))))

        if num_docs > 1:
            if doc_hits[-1] == 0 and docs_present >= 1:
                reason = f"Due for rotation: appeared in {docs_present}/{num_docs} earlier papers."
                probability = min(96, probability + 5)
            elif docs_present == num_docs:
                reason = f"Core recurring topic: appeared in every analyzed document ({docs_present}/{num_docs})."
            else:
                reason = f"Consistent exam weight: found in {docs_present}/{num_docs} documents ({info['freq']} mentions)."
        else:
            reason = f"High conceptual density ({info['freq']} key occurrences across extracted sections)."

        topic_results.append({
            "topic": term.title(),
            "raw_term": term,
            "probability": probability,
            "mentions": info["freq"],
            "docs_present": docs_present,
            "doc_hits": doc_hits,
            "reason": reason,
        })

    topic_results.sort(key=lambda t: t["probability"], reverse=True)

    total_prob = sum(t["probability"] for t in topic_results) or 1
    running_sum = 0
    for i, t in enumerate(topic_results):
        if i == len(topic_results) - 1:
            t["weightage"] = max(1, 100 - running_sum)
        else:
            w = round((t["probability"] / total_prob) * 100)
            t["weightage"] = w
            running_sum += w

    predicted_questions = []
    used_q_texts = set()

    for topic_obj in topic_results:
        kw_parts = topic_obj["raw_term"].split()
        matching_qs = [q for q in all_questions if all(p in q["text"].lower() for p in kw_parts)]

        if matching_qs:
            for q in matching_qs[:2]:
                if q["text"] in used_q_texts:
                    continue
                used_q_texts.add(q["text"])
                q_prob = min(96, max(40, topic_obj["probability"] + (4 if q["marks"] else 0)))
                predicted_questions.append({
                    "question": q["text"],
                    "topic": topic_obj["topic"],
                    "type": classify_question_type(q["text"]),
                    "probability": q_prob,
                    "estimated_marks": f"{q['marks']} Marks" if q["marks"] else "8–15 Marks",
                    "source": q["doc_name"],
                    "reasoning": topic_obj["reason"],
                })
        else:
            synthesized = f"Explain the core principles of {topic_obj['topic']} and discuss its practical applications with relevant examples."
            predicted_questions.append({
                "question": synthesized,
                "topic": topic_obj["topic"],
                "type": "Essay / Conceptual",
                "probability": max(42, topic_obj["probability"] - 6),
                "estimated_marks": "10–15 Marks",
                "source": "Topic Synthesis",
                "reasoning": f"High keyword emphasis ({topic_obj['mentions']} mentions) detected in uploaded material.",
            })

    predicted_questions.sort(key=lambda x: x["probability"], reverse=True)
    predicted_questions = predicted_questions[:15]

    trend_datasets = [
        {"label": t["topic"], "data": t["doc_hits"]}
        for t in topic_results[:5]
    ]

    return {
        "summary": {
            "documents_analyzed": num_docs,
            "ocr_documents": ocr_count,
            "questions_extracted": len(all_questions),
            "topics_identified": len(topic_results),
            "top_topic": topic_results[0]["topic"],
            "top_probability": topic_results[0]["probability"],
        },
        "topics": topic_results,
        "predicted_questions": predicted_questions,
        "trend_series": {
            "labels": [d["name"][:24] for d in documents],
            "datasets": trend_datasets,
        },
        "engine": "Built-in NLP + Auto-OCR",
    }


def enhance_with_gemini(documents, nlp_result, api_key: str):
    combined_snippets = [
        f"=== DOCUMENT: {doc['name']} ===\n{doc['text'][:6000]}"
        for doc in documents
    ]
    corpus = "\n\n".join(combined_snippets)[:24000]

    prompt = (
        "You are an expert academic exam analyst. Analyze the provided past papers / study materials.\n"
        "Return ONLY valid JSON with this exact schema:\n"
        "{\n"
        '  "topics": [{"topic": "string", "probability": 85, "weightage": 25, "reason": "string"}],\n'
        '  "predicted_questions": [\n'
        '    {"question": "string", "topic": "string", "type": "Essay / Conceptual | Calculation / Problem Solving | Comparison / Analysis | Definition / Short Answer | Application / Design", "probability": 88, "estimated_marks": "10 Marks", "reasoning": "string"}\n'
        "  ]\n"
        "}\n"
        "Provide 6 to 8 topics whose weightage sums to 100, and 8 to 12 realistic estimated exam questions ranked by probability (35-95).\n\n"
        f"MATERIALS:\n{corpus}"
    )

    endpoint = f"https://generativelanguage.googleapis.com/v1beta/models/gemini-3.8-flash:generateContent?key={api_key.strip()}"
    payload = {
        "contents": [{"parts": [{"text": prompt}]}],
        "generationConfig": {"responseMimeType": "application/json", "temperature": 0.3},
    }

    resp = requests.post(endpoint, json=payload, timeout=35)
    if resp.status_code >= 400:
        raise RuntimeError(f"Gemini API HTTP {resp.status_code}: {resp.text[:200]}")

    data = resp.json()
    raw_text = data["candidates"][0]["content"]["parts"][0]["text"]
    parsed = json.loads(raw_text)

    if parsed.get("topics") and parsed.get("predicted_questions"):
        topics = parsed["topics"][:8]
        existing_hits = {t["topic"].lower(): t.get("doc_hits", [1] * len(documents)) for t in nlp_result["topics"]}
        for t in topics:
            t["probability"] = int(min(98, max(20, t.get("probability", 65))))
            t["weightage"] = int(max(1, t.get("weightage", 15)))
            t["mentions"] = t.get("mentions", "-")
            t["docs_present"] = t.get("docs_present", len(documents))
            t["doc_hits"] = existing_hits.get(t["topic"].lower(), [1] * len(documents))

        total_w = sum(t["weightage"] for t in topics) or 1
        acc = 0
        for i, t in enumerate(topics):
            if i == len(topics) - 1:
                t["weightage"] = max(1, 100 - acc)
            else:
                t["weightage"] = max(1, round((t["weightage"] / total_w) * 100))
                acc += t["weightage"]

        nlp_result["topics"] = sorted(topics, key=lambda x: x["probability"], reverse=True)
        for pq in parsed["predicted_questions"]:
            pq.setdefault("source", "Gemini AI Analysis")
        nlp_result["predicted_questions"] = sorted(
            parsed["predicted_questions"], key=lambda x: x.get("probability", 50), reverse=True
        )
        nlp_result["summary"]["topics_identified"] = len(nlp_result["topics"])
        nlp_result["summary"]["top_topic"] = nlp_result["topics"][0]["topic"]
        nlp_result["summary"]["top_probability"] = nlp_result["topics"][0]["probability"]
        nlp_result["engine"] = "Gemini 3.8 Flash + OCR"

    return nlp_result


# ---------------------------------------------------------------------------
# Routes
# ---------------------------------------------------------------------------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/analyze", methods=["POST"])
def api_analyze():
    drive_links_raw = request.form.get("drive_links", "")
    pasted_text = request.form.get("pasted_text", "").strip()
    gemini_key = (request.form.get("gemini_key", "") or os.environ.get("GEMINI_API_KEY", "")).strip()
    ocr_key = (request.form.get("ocr_key", "") or os.environ.get("OCR_SPACE_API_KEY", "")).strip()
    uploaded_files = request.files.getlist("files")

    documents = []
    warnings = []

    # 1. Fetch Google Drive Folders, Files, or Direct URLs (with automatic OCR for scanned PDFs)
    links = [ln.strip() for ln in drive_links_raw.splitlines() if ln.strip()]
    for url in links:
        if extract_folder_id(url):
            folder_docs, folder_warnings = fetch_drive_folder(url, gemini_key=gemini_key, ocr_key=ocr_key)
            documents.extend(folder_docs)
            warnings.extend(folder_warnings)
        else:
            doc, err_list = fetch_remote_file(url, gemini_key=gemini_key, ocr_key=ocr_key)
            if err_list:
                warnings.extend(err_list)
            if doc:
                documents.append(doc)

    # 2. Parse local uploaded files (also with automatic OCR)
    for f in uploaded_files:
        if not f or not f.filename:
            continue
        raw_bytes = f.read()
        text, ocr_method, ocr_notice = extract_text_and_ocr(
            raw_bytes, f.filename, f.content_type or "", gemini_key=gemini_key, ocr_key=ocr_key
        )
        if ocr_notice:
            warnings.append(ocr_notice)
        if text and len(text.strip()) >= 30:
            documents.append({"name": f.filename, "source": "Uploaded File", "text": text, "ocr_method": ocr_method})
        else:
            warnings.append(f"Could not extract readable text from '{f.filename}'.")

    # 3. Optional pasted text
    if pasted_text and len(pasted_text) >= 30:
        documents.append({"name": "Pasted Notes / Questions", "source": "Manual Input", "text": pasted_text, "ocr_method": None})

    if not documents:
        return jsonify({
            "error": "No readable documents were loaded. Make sure your Google Drive folder/file is set to 'Anyone with the link'.",
            "warnings": warnings,
        }), 400

    result = analyze_with_nlp(documents)

    if gemini_key:
        try:
            result = enhance_with_gemini(documents, result, gemini_key)
        except Exception as exc:
            warnings.append(f"Gemini AI question refinement skipped ({exc}). Showing NLP prediction instead.")

    result["warnings"] = warnings
    return jsonify(result)


@app.route("/api/demo", methods=["GET"])
def api_demo():
    demo_docs = [
        {
            "name": "Past_Paper_2023.txt",
            "source": "Demo Drive Link 1",
            "ocr_method": None,
            "text": """
            Q1. Explain the OSI 7-layer network model and compare TCP vs UDP transport protocols. [15 marks]
            Q2. Calculate the shortest path using Dijkstra's routing algorithm for the given weighted graph. [15 marks]
            Q3. Discuss database normalization up to Third Normal Form (3NF) with suitable examples. [10 marks]
            Q4. Evaluate symmetric encryption vs asymmetric public-key cryptography in network security. [10 marks]
            """,
        },
        {
            "name": "Past_Paper_2024.txt",
            "source": "Demo Drive Link 2",
            "ocr_method": None,
            "text": """
            Q1. Describe TCP congestion control mechanisms including slow start and congestion avoidance. [15 marks]
            Q2. Explain ACID properties in database transactions and discuss deadlock prevention. [15 marks]
            Q3. Design a normalized relational schema (1NF to BCNF) for a hospital management system. [15 marks]
            Q4. Compare symmetric key cryptography (AES) and RSA public-key cryptography. [10 marks]
            """,
        },
        {
            "name": "Past_Paper_2025.txt",
            "source": "Demo Drive Link 3",
            "ocr_method": None,
            "text": """
            Q1. Analyze how DNS resolution works and explain HTTP/2 multiplexing advantages. [10 marks]
            Q2. Explain deadlock detection and concurrency control using two-phase locking in database systems. [15 marks]
            Q3. Calculate subnet masks and CIDR IP addressing blocks for an enterprise network. [15 marks]
            Q4. Discuss public-key cryptography digital signatures and TLS handshake security. [15 marks]
            """,
        },
    ]
    result = analyze_with_nlp(demo_docs)
    result["warnings"] = []
    return jsonify(result)


if __name__ == "__main__":
    app.run(debug=True, host="0.0.0.0", port=5000)
