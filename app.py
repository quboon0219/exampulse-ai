import csv
import io
import json
import math
import os
import re
from collections import Counter, defaultdict
from urllib.parse import parse_qs, urlparse

import requests
from docx import Document
from flask import Flask, jsonify, render_template, request
from pypdf import PdfReader

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 32 * 1024 * 1024  # 32 MB max upload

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


# ---------------------------------------------------------------------------
# Google Drive & Document Fetching Helpers
# ---------------------------------------------------------------------------

def parse_google_drive_url(url: str):
    """Identify Google Drive/Docs/Slides ID and return download URL + type."""
    url = url.strip()
    if not url:
        return None

    # Google Docs
    doc_match = re.search(r"docs\.google\.com/document/d/([a-zA-Z0-9_-]+)", url)
    if doc_match:
        file_id = doc_match.group(1)
        return {
            "id": file_id,
            "kind": "gdoc",
            "download_url": f"https://docs.google.com/document/d/{file_id}/export?format=txt",
            "label": f"GoogleDoc_{file_id[:6]}.txt",
        }

    # Google Slides
    slide_match = re.search(r"docs\.google\.com/presentation/d/([a-zA-Z0-9_-]+)", url)
    if slide_match:
        file_id = slide_match.group(1)
        return {
            "id": file_id,
            "kind": "gslide",
            "download_url": f"https://docs.google.com/presentation/d/{file_id}/export/pdf",
            "label": f"GoogleSlides_{file_id[:6]}.pdf",
        }

    # Google Sheets
    sheet_match = re.search(r"docs\.google\.com/spreadsheets/d/([a-zA-Z0-9_-]+)", url)
    if sheet_match:
        file_id = sheet_match.group(1)
        return {
            "id": file_id,
            "kind": "gsheet",
            "download_url": f"https://docs.google.com/spreadsheets/d/{file_id}/export?format=csv",
            "label": f"GoogleSheet_{file_id[:6]}.csv",
        }

    # Folder detection (inform user clearly)
    if "drive.google.com/drive/folders/" in url:
        return {"error": "Folder links cannot be fetched without OAuth. Please share individual file links (one per line)."}

    # Standard Google Drive File URLs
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

    # Direct public file URL fallback (e.g., direct .pdf / .txt URL)
    parsed = urlparse(url)
    if parsed.scheme in ("http", "https"):
        name = os.path.basename(parsed.path) or "RemoteFile"
        return {
            "id": None,
            "kind": "direct",
            "download_url": url,
            "label": name,
        }

    return {"error": f"Invalid URL format: {url}"}


def fetch_remote_file(url: str):
    """Download file from Google Drive or public URL, handling confirmation tokens."""
    meta = parse_google_drive_url(url)
    if not meta:
        return None, "Empty URL"
    if "error" in meta:
        return None, meta["error"]

    session = requests.Session()
    headers = {"User-Agent": "Mozilla/5.0 (compatible; ExamPulseAnalyzer/1.0)"}

    try:
        resp = session.get(meta["download_url"], headers=headers, timeout=25, allow_redirects=True)
    except requests.RequestException as exc:
        return None, f"Network error fetching {url}: {exc}"

    # Handle Google Drive virus scan confirmation HTML page for larger files
    content_type = resp.headers.get("Content-Type", "").lower()
    if "text/html" in content_type and meta["kind"] == "gdrive":
        html_text = resp.text
        if "accounts.google.com" in resp.url or "Sign in" in html_text[:2000]:
            return None, f"Access denied for {url}. Set Google Drive sharing to 'Anyone with the link can view'."

        # Look for confirmation token / form action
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
        return None, f"HTTP {resp.status_code} when fetching {url}. Ensure the file is public."

    if "text/html" in content_type and not resp.content.startswith((b"%PDF", b"PK\x03\x04")):
        if "accounts.google.com" in resp.url or "ServiceLogin" in resp.text[:3000]:
            return None, f"File is private ({url}). Please enable 'Anyone with the link'."
        return None, f"URL returned an HTML webpage instead of a document ({url})."

    # Extract filename if provided
    disp = resp.headers.get("Content-Disposition", "")
    filename_match = re.search(r'filename\*?=(?:UTF-8\'\')?"?([^";\n]+)"?', disp, re.IGNORECASE)
    filename = filename_match.group(1).strip() if filename_match else meta["label"]

    text = extract_text_from_bytes(resp.content, filename, content_type)
    if not text or len(text.strip()) < 30:
        return None, f"Could not extract readable text from {filename} (it may be a scanned image PDF)."

    return {"name": filename, "source": url, "text": text}, None


def extract_text_from_bytes(data: bytes, filename: str = "", content_type: str = "") -> str:
    """Extract plain text from PDF, DOCX, or TXT bytes using magic bytes + extension."""
    lower_name = filename.lower()

    # PDF magic bytes or extension
    if data.startswith(b"%PDF") or lower_name.endswith(".pdf") or "pdf" in content_type:
        reader = PdfReader(io.BytesIO(data))
        pages = []
        for page in reader.pages:
            txt = page.extract_text() or ""
            if txt.strip():
                pages.append(txt)
        return "\n".join(pages)

    # DOCX (ZIP magic bytes)
    if data.startswith(b"PK\x03\x04") or lower_name.endswith(".docx") or "wordprocessingml" in content_type:
        doc = Document(io.BytesIO(data))
        parts = [p.text for p in doc.paragraphs if p.text.strip()]
        for table in doc.tables:
            for row in table.rows:
                row_text = " | ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                if row_text:
                    parts.append(row_text)
        return "\n".join(parts)

    # Plain text / CSV fallback
    for encoding in ("utf-8", "latin-1", "cp1252"):
        try:
            return data.decode(encoding)
        except UnicodeDecodeError:
            continue
    return data.decode("utf-8", errors="ignore")


# ---------------------------------------------------------------------------
# Built-in NLP Question Extraction & Probability Forecasting Engine
# ---------------------------------------------------------------------------

def clean_line(text: str) -> str:
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_questions_from_text(text: str):
    """Extract candidate exam questions from raw document text."""
    lines = [clean_line(ln) for ln in text.splitlines() if clean_line(ln)]
    merged_chunks = []
    current = ""

    question_start_re = re.compile(
        r"^(?:Q(?:uestion)?\s*\d+[\).:\-]?|\d{1,2}[\).]\s+|\([a-zA-Z0-9]{1,3}\)\s+|[ivxIVX]{1,4}[\).]\s+)"
    )

    for ln in lines:
        # Skip boilerplate headers/footers
        if re.match(r"^(page\s+\d+|confidential|end of paper|section\s+[a-z0-9]+|instructions?:)", ln, re.I):
            continue

        if question_start_re.match(ln):
            if current:
                merged_chunks.append(current)
            current = ln
        elif current:
            # Join continuation lines up to reasonable length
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

    # Also split paragraphs into sentences ending in '?' or starting with command verbs
    candidates = []
    seen = set()

    for chunk in merged_chunks:
        # Clean leading numbering for display while preserving context
        stripped = re.sub(
            r"^(?:Q(?:uestion)?\s*\d+[\).:\-]?\s*|\d{1,2}[\).]\s+|\([a-zA-Z0-9]{1,3}\)\s+|[ivxIVX]{1,4}[\).]\s+)",
            "",
            chunk,
        ).strip()

        # Remove trailing mark annotations like [10 marks] or (15m)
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
    """Extract meaningful domain topics across all analyzed documents."""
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

    # Score candidate topic terms using frequency * document spread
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
        # Skip single words already well represented in top bigrams
        if any(word in bg and topic_scores[bg]["freq"] >= freq * 0.55 for bg in list(topic_scores)):
            continue
        doc_presence = sum(1 for c in doc_token_counts if c[word] > 0)
        score = freq * 0.85 * (1.0 + (doc_presence / num_docs) * 1.4)
        topic_scores[word] = {"score": score, "freq": freq, "doc_presence": doc_presence}

    ranked = sorted(topic_scores.items(), key=lambda x: x[1]["score"], reverse=True)
    # Deduplicate overlapping terms and keep top 8 topics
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
    """Run statistical NLP question estimation and generate chart-ready metrics."""
    num_docs = len(documents)
    all_questions = []
    per_doc_questions = []

    for idx, doc in enumerate(documents):
        qs = extract_questions_from_text(doc["text"])
        per_doc_questions.append({"doc": doc["name"], "questions": qs})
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
                "questions_extracted": len(all_questions),
                "topics_identified": 0,
                "top_topic": "N/A",
                "top_probability": 0,
            },
            "topics": [],
            "predicted_questions": [],
            "trend_series": {"labels": [d["name"] for d in documents], "datasets": []},
            "engine": "Built-in NLP Trend Analyzer",
        }

    max_raw_score = max(info["score"] for _, info in selected_topics) or 1.0
    topic_results = []

    for term, info in selected_topics:
        terms = term.split()
        # Calculate per-document appearance intensity
        doc_hits = []
        for idx, counts in enumerate(doc_token_counts):
            hit_count = min(counts[w] for w in terms) if len(terms) > 1 else counts[terms[0]]
            doc_hits.append(hit_count)

        # Recency & cycle bonus: appeared in recent docs OR recurring across >50% of docs
        docs_present = sum(1 for h in doc_hits if h > 0)
        presence_ratio = docs_present / num_docs
        norm_score = info["score"] / max_raw_score

        # Realistic probability range: 38% to 95%
        probability = round(min(95, max(38, 36 + (norm_score * 38) + (presence_ratio * 21))))

        # Recurrence trend description
        if num_docs > 1:
            if doc_hits[-1] == 0 and docs_present >= 1:
                reason = f"Due for rotation: appeared in {docs_present}/{num_docs} earlier papers but skipped the latest."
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

    # Sort topics by probability descending
    topic_results.sort(key=lambda t: t["probability"], reverse=True)

    # Normalize distribution weightage (%) so doughnut chart sums cleanly to 100%
    total_prob = sum(t["probability"] for t in topic_results) or 1
    running_sum = 0
    for i, t in enumerate(topic_results):
        if i == len(topic_results) - 1:
            t["weightage"] = max(1, 100 - running_sum)
        else:
            w = round((t["probability"] / total_prob) * 100)
            t["weightage"] = w
            running_sum += w

    # Map extracted questions to topics and score predicted questions
    predicted_questions = []
    used_q_texts = set()

    for topic_obj in topic_results:
        kw_parts = topic_obj["raw_term"].split()
        matching_qs = []
        for q in all_questions:
            q_low = q["text"].lower()
            if all(p in q_low for p in kw_parts):
                matching_qs.append(q)

        if matching_qs:
            # Take up to 2 strongest matching questions per topic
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
            # Synthesize a predicted question template if document was lecture notes/syllabus without '?' lines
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

    # Build trend chart data (top 5 topics across documents)
    trend_datasets = []
    for t in topic_results[:5]:
        trend_datasets.append({
            "label": t["topic"],
            "data": t["doc_hits"],
        })

    return {
        "summary": {
            "documents_analyzed": num_docs,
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
        "engine": "Built-in NLP Trend Analyzer",
    }


def enhance_with_gemini(documents, nlp_result, api_key: str):
    """Optionally refine predicted questions & topic probabilities using Gemini 3.8 Flash."""
    combined_snippets = []
    for doc in documents:
        combined_snippets.append(f"=== DOCUMENT: {doc['name']} ===\n{doc['text'][:6000]}")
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
        # Preserve doc_hits for trend chart by matching or falling back
        existing_hits = {t["topic"].lower(): t.get("doc_hits", [1] * len(documents)) for t in nlp_result["topics"]}
        for t in topics:
            t["probability"] = int(min(98, max(20, t.get("probability", 65))))
            t["weightage"] = int(max(1, t.get("weightage", 15)))
            t["mentions"] = t.get("mentions", "-")
            t["docs_present"] = t.get("docs_present", len(documents))
            t["doc_hits"] = existing_hits.get(t["topic"].lower(), [1] * len(documents))

        # Re-normalize weightage to 100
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
        nlp_result["engine"] = "Gemini 3.8 Flash + Trend Engine"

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
    gemini_key = request.form.get("gemini_key", "").strip()
    uploaded_files = request.files.getlist("files")

    documents = []
    warnings = []

    # 1. Fetch Google Drive / URL links
    links = [ln.strip() for ln in drive_links_raw.splitlines() if ln.strip()]
    for url in links:
        doc, err = fetch_remote_file(url)
        if err:
            warnings.append(err)
        elif doc:
            documents.append(doc)

    # 2. Parse local uploaded files
    for f in uploaded_files:
        if not f or not f.filename:
            continue
        raw_bytes = f.read()
        text = extract_text_from_bytes(raw_bytes, f.filename, f.content_type or "")
        if text and len(text.strip()) >= 30:
            documents.append({"name": f.filename, "source": "Uploaded File", "text": text})
        else:
            warnings.append(f"Could not extract text from uploaded file '{f.filename}'.")

    # 3. Optional pasted text
    if pasted_text and len(pasted_text) >= 30:
        documents.append({"name": "Pasted Notes / Questions", "source": "Manual Input", "text": pasted_text})

    if not documents:
        return jsonify({
            "error": "No readable documents were loaded. Check your Google Drive link sharing ('Anyone with the link') or upload a PDF/DOCX/TXT file.",
            "warnings": warnings,
        }), 400

    result = analyze_with_nlp(documents)

    if gemini_key:
        try:
            result = enhance_with_gemini(documents, result, gemini_key)
        except Exception as exc:
            warnings.append(f"Gemini AI enhancement skipped ({exc}). Showing built-in NLP prediction instead.")

    result["warnings"] = warnings
    return jsonify(result)


@app.route("/api/demo", methods=["GET"])
def api_demo():
    """Return analysis of realistic sample past-year papers so users can preview immediately."""
    demo_docs = [
        {
            "name": "Past_Paper_2023.txt",
            "source": "Demo Drive Link 1",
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
