import os
import io
import math
import re
import json
import time
import base64
import urllib.parse
import urllib.request
import urllib.error
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from http.server import ThreadingHTTPServer, BaseHTTPRequestHandler

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None

# ==========================================================
# GROQ API KEY
# ==========================================================
API_KEY = ""

RISK_RUBRIC = [
    ("Forced Arbitration & Class-Action Waiver", 20, "binding arbitration waive right to sue class action lawsuit jury trial dispute"),
    ("Auto-Renewal & No-Refund Policy", 15, "automatic renewal subscription charge non-refundable no refunds cancel billing"),
    ("Liability Cap & Warranty Disclaimers", 15, "limitation of liability as is without warranty damages indemnification"),
    ("Unilateral Changes & Termination", 15, "modify change terms without notice suspend terminate delete account"),
    ("Data Collection & Third-Party Sharing", 15, "personal data share third party advertisers tracking cookies profiling sell"),
    ("User Content & IP License", 10, "perpetual royalty-free irrevocable license user content feedback"),
    ("Pricing & Fee Changes", 10, "price change fees charges billing payment increase"),
]

LANG_CODE_MAP = {
    "english": "en", "hindi": "hi", "spanish": "es", "french": "fr",
    "german": "de", "japanese": "ja", "arabic": "ar", "chinese": "zh-CN",
    "portuguese": "pt", "italian": "it", "russian": "ru", "korean": "ko",
    "kannada": "kn", "tamil": "ta", "telugu": "te", "malayalam": "ml",
    "marathi": "mr", "bengali": "bn", "gujarati": "gu", "punjabi": "pa",
    "urdu": "ur", "dutch": "nl", "turkish": "tr", "vietnamese": "vi",
    "thai": "th", "indonesian": "id", "polish": "pl", "greek": "el",
    "hebrew": "iw", "swedish": "sv", "nepali": "ne", "sinhala": "si"
}

CODE_TO_NAME = {
    "en": "English", "hi": "Hindi", "es": "Spanish", "fr": "French",
    "de": "German", "ja": "Japanese", "ar": "Arabic", "zh-CN": "Chinese",
    "zh": "Chinese", "pt": "Portuguese", "it": "Italian", "ru": "Russian",
    "ko": "Korean", "kn": "Kannada", "ta": "Tamil", "te": "Telugu",
    "ml": "Malayalam", "mr": "Marathi", "bn": "Bengali", "gu": "Gujarati",
    "pa": "Punjabi", "ur": "Urdu", "nl": "Dutch", "tr": "Turkish"
}

CANDIDATE_MODELS_CACHE = None
ACTIVE_VISION_CACHE = None
ACTIVE_WHISPER_CACHE = None
VALID_LANG_CACHE = {lang: True for lang in LANG_CODE_MAP}
TRANSLATION_CACHE = {}
AUDIT_CACHE = {}
RUBRIC_TRANS_CACHE = {}

def get_api_key():
    return os.getenv("GROQ_API_KEY") or API_KEY

def groq_request(endpoint, payload=None):
    url = f"https://api.groq.com/openai/v1/{endpoint}"
    headers = {
        "Authorization": f"Bearer {get_api_key()}",
        "Content-Type": "application/json",
        "User-Agent": "PolicyGuard/2.5"
    }
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if data else "GET")
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))

def get_model_list():
    models_data = groq_request("models")
    return [m["id"] for m in models_data.get("data", [])]

def get_candidate_models():
    global CANDIDATE_MODELS_CACHE
    if CANDIDATE_MODELS_CACHE:
        return CANDIDATE_MODELS_CACHE
    all_models = get_model_list()
    # Put fastest 8b/instant models first for sub-second responses
    fast_models = [
        m for m in all_models
        if any(k in m.lower() for k in ["8b", "instant", "gemma"])
        and not any(skip in m.lower() for skip in ["guard", "vision", "whisper", "tts", "audio", "orpheus"])
    ]
    other_models = [
        m for m in all_models
        if any(brand in m.lower() for brand in ["llama", "mixtral", "deepseek"])
        and m not in fast_models
        and not any(skip in m.lower() for skip in ["guard", "vision", "whisper", "tts", "audio", "orpheus"])
    ]
    qwen_models = [
        m for m in all_models
        if "qwen" in m.lower()
        and not any(skip in m.lower() for skip in ["guard", "vision", "whisper", "tts", "audio"])
    ]
    combined = fast_models + other_models + qwen_models
    CANDIDATE_MODELS_CACHE = combined if combined else all_models
    return CANDIDATE_MODELS_CACHE

def get_active_vision_model():
    global ACTIVE_VISION_CACHE
    if ACTIVE_VISION_CACHE:
        return ACTIVE_VISION_CACHE
    all_models = get_model_list()
    vision_models = [m for m in all_models if "vision" in m.lower() or "llama-4" in m.lower()]
    if not vision_models:
        raise RuntimeError("No vision model available on this Groq account.")
    ACTIVE_VISION_CACHE = vision_models[0]
    return ACTIVE_VISION_CACHE

def get_active_whisper_model():
    global ACTIVE_WHISPER_CACHE
    if ACTIVE_WHISPER_CACHE:
        return ACTIVE_WHISPER_CACHE
    all_models = get_model_list()
    whisper_models = [m for m in all_models if "whisper" in m.lower()]
    if not whisper_models:
        raise RuntimeError("No Whisper audio model available on this Groq account.")
    ACTIVE_WHISPER_CACHE = whisper_models[0]
    return ACTIVE_WHISPER_CACHE

def call_groq_chat(messages, temperature=0.2, max_tokens=600):
    candidates = get_candidate_models()
    last_error = None

    for attempt in range(2):
        for idx, model_id in enumerate(candidates):
            try:
                resp = groq_request("chat/completions", {
                    "model": model_id,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens
                })
                # Promote working model to front of list so next call is instant
                if idx > 0:
                    candidates.insert(0, candidates.pop(idx))
                return resp["choices"][0]["message"]["content"]
            except urllib.error.HTTPError as e:
                err_body = e.read().decode("utf-8", errors="ignore")
                last_error = f"Groq API error ({e.code}): {err_body}"
                if e.code in (429, 400, 404, 503):
                    continue
                raise RuntimeError(last_error)
        if attempt == 0:
            time.sleep(3)
    raise RuntimeError(last_error or "Rate limit reached. Please wait a few seconds and try again.")

def google_translate_with_lang(text, target_lang_code="en"):
    """Fast HTTP call to Google Translate returning (translated_text, detected_source_code)."""
    if not text.strip():
        return text, "en"
    params = urllib.parse.urlencode({
        "client": "gtx",
        "sl": "auto",
        "tl": target_lang_code,
        "dt": "t",
        "q": text
    })
    url = f"https://translate.googleapis.com/translate_a/single?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"})
    with urllib.request.urlopen(req, timeout=10) as resp:
        data = json.loads(resp.read().decode("utf-8"))
        translated = "".join([part[0] for part in data[0] if part and part[0]])
        src_code = data[2] if len(data) > 2 and isinstance(data[2], str) else "en"
        return translated, src_code

def google_translate_text(text, target_lang_code):
    key = (text[:120], len(text), target_lang_code)
    if key in TRANSLATION_CACHE:
        return TRANSLATION_CACHE[key]
    translated, _ = google_translate_with_lang(text, target_lang_code)
    TRANSLATION_CACHE[key] = translated
    return translated

def detect_language_fast(sample_text):
    """Detects document language in ~100ms via Google Translate (0 LLM tokens)."""
    snippet = sample_text[:250].strip()
    if not snippet:
        return "English"
    try:
        _, src_code = google_translate_with_lang(snippet, "en")
        return CODE_TO_NAME.get(src_code, CODE_TO_NAME.get(src_code.split("-")[0], "English"))
    except Exception:
        return "English"

def extract_image_text(b64_data, mime_type):
    vision_model = get_active_vision_model()
    try:
        resp = groq_request("chat/completions", {
            "model": vision_model,
            "messages": [
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "text",
                            "text": "Transcribe ALL readable text from this legal document or screenshot verbatim. Preserve paragraph breaks. Do not add commentary."
                        },
                        {
                            "type": "image_url",
                            "image_url": {"url": f"data:{mime_type};base64,{b64_data}"}
                        }
                    ]
                }
            ],
            "temperature": 0.1
        })
        return resp["choices"][0]["message"]["content"].strip()
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"Groq Vision error ({e.code}): {err_body}")

def transcribe_audio_bytes(audio_bytes, filename="recording.webm"):
    model_id = get_active_whisper_model()
    boundary = "----PolicyGuardBoundary7MA4YWxkTrZu0gW"
    parts = [
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"model\"\r\n\r\n{model_id}\r\n".encode("utf-8"),
        f"--{boundary}\r\nContent-Disposition: form-data; name=\"file\"; filename=\"{filename}\"\r\nContent-Type: application/octet-stream\r\n\r\n".encode("utf-8") + audio_bytes + b"\r\n",
        f"--{boundary}--\r\n".encode("utf-8")
    ]
    body = b"".join(parts)
    req = urllib.request.Request(
        "https://api.groq.com/openai/v1/audio/transcriptions",
        data=body,
        headers={
            "Authorization": f"Bearer {get_api_key()}",
            "Content-Type": f"multipart/form-data; boundary={boundary}",
            "User-Agent": "PolicyGuard/2.5"
        },
        method="POST"
    )
    try:
        with urllib.request.urlopen(req, timeout=30) as resp:
            return json.loads(resp.read().decode("utf-8")).get("text", "").strip()
    except urllib.error.HTTPError as e:
        err_body = e.read().decode("utf-8", errors="ignore")
        raise RuntimeError(f"Groq Whisper error ({e.code}): {err_body}")

def split_into_sections(raw_text):
    raw_sections = raw_text.strip().split("\n\n")
    if len(raw_sections) <= 2 and len(raw_text) > 800:
        raw_sections = [line for line in raw_text.strip().split("\n") if len(line.strip()) > 30]

    sections = []
    for i, sec in enumerate(raw_sections):
        cleaned = sec.strip()
        if cleaned:
            header_match = re.search(r"\[(.*?)\]", cleaned)
            if header_match:
                header = header_match.group(1)
            else:
                first_line = cleaned.split("\n")[0].strip()
                header = first_line[:65] if first_line else f"Section {i+1}"
            body = re.sub(r"^\[.*?\]\s*", "", cleaned).strip()
            sections.append({"id": i, "header": header, "text": cleaned, "body": body})
    return sections

def tokenize(text):
    words = re.findall(r"\w+", text.lower())
    if len(words) < 5 and len(text.strip()) > 15:
        cleaned = re.sub(r"\s+", "", text.lower())
        return [cleaned[i:i+3] for i in range(max(1, len(cleaned) - 2))]
    return words

def score_similarity(query_words, section_words):
    q_vec = Counter(query_words)
    s_vec = Counter(section_words)
    intersection = set(q_vec.keys()) & set(s_vec.keys())
    numerator = sum(q_vec[word] * s_vec[word] for word in intersection)
    q_norm = math.sqrt(sum(count ** 2 for count in q_vec.values()))
    s_norm = math.sqrt(sum(count ** 2 for count in s_vec.values()))
    if q_norm == 0 or s_norm == 0:
        return 0.0
    return numerator / (q_norm * s_norm)

def find_relevant_clauses(query, sections, top_k=1):
    q_tokens = tokenize(query)
    scored = []
    for section in sections:
        s_tokens = tokenize(section["text"])
        score = score_similarity(q_tokens, s_tokens)
        scored.append((score, section))
    scored.sort(key=lambda item: item[0], reverse=True)
    return scored[:top_k]

def is_valid_language(lang_name):
    cleaned = lang_name.strip()
    if not cleaned or len(cleaned) < 2 or not re.fullmatch(r"[A-Za-z\s\-]+", cleaned):
        return False
    key = cleaned.lower()
    if key in VALID_LANG_CACHE:
        return VALID_LANG_CACHE[key]
    try:
        ans = call_groq_chat([
            {"role": "system", "content": "Is the user input a real, recognized human language (not fictional, not gibberish)? Reply ONLY with YES or NO."},
            {"role": "user", "content": cleaned}
        ], temperature=0.0, max_tokens=8)
        valid = ans.strip().upper().startswith("YES")
    except Exception:
        valid = False
    VALID_LANG_CACHE[key] = valid
    return valid

def resolve_lang_code(target_language):
    low = target_language.strip().lower()
    if low in LANG_CODE_MAP:
        return LANG_CODE_MAP[low]
    try:
        code_resp = call_groq_chat([
            {"role": "system", "content": "Reply with ONLY the 2-letter ISO-639-1 language code for the given language (e.g., en, fr, hi, kn, ta, de)."},
            {"role": "user", "content": target_language}
        ], temperature=0.0, max_tokens=8).strip().lower()
        if re.fullmatch(r"[a-z]{2}(?:-[a-zA-Z]{2})?", code_resp):
            LANG_CODE_MAP[low] = code_resp
            return code_resp
    except Exception:
        pass
    return "en"

def translate_query(query_text, target_language):
    if target_language.lower() == "english":
        return query_text
    target_code = resolve_lang_code(target_language)
    try:
        return google_translate_text(query_text, target_code)
    except Exception:
        return query_text

def translate_sections(sections, target_language):
    """Translates all clauses concurrently in parallel threads (~1-2 seconds total)."""
    target_code = resolve_lang_code(target_language)

    def translate_single(sec):
        try:
            combined = f"{sec['header']}\n<<<SEP>>>\n{sec['body']}"
            trans = google_translate_text(combined, target_code)
            if "<<<SEP>>>" in trans:
                parts = trans.split("<<<SEP>>>", 1)
                nh, nb = parts[0].strip(), parts[1].strip()
            else:
                lines = trans.split("\n", 1)
                nh = lines[0].strip()
                nb = lines[1].strip() if len(lines) > 1 else trans.strip()
            return {"id": sec["id"], "header": nh, "body": nb, "text": f"{nh}\n{nb}"}
        except Exception:
            return sec

    with ThreadPoolExecutor(max_workers=10) as pool:
        return list(pool.map(translate_single, sections))

def run_audit(sections, doc_language, output_language):
    cache_key = (sections[0]["text"][:100] if sections else "", len(sections), output_language.lower())
    if cache_key in AUDIT_CACHE:
        return AUDIT_CACHE[cache_key]

    rubric_queries = [q for _, _, q in RISK_RUBRIC]
    if doc_language.lower() != "english":
        lang_key = doc_language.lower()
        if lang_key not in RUBRIC_TRANS_CACHE:
            with ThreadPoolExecutor(max_workers=7) as pool:
                RUBRIC_TRANS_CACHE[lang_key] = list(pool.map(lambda q: translate_query(q, doc_language), rubric_queries))
        rubric_queries = RUBRIC_TRANS_CACHE[lang_key]

    flagged_clauses = {}
    flagged_ids = []
    for query in rubric_queries:
        matches = find_relevant_clauses(query, sections, top_k=2)
        for score, clause in matches:
            if score > 0.03 and clause["header"] not in flagged_clauses:
                flagged_clauses[clause["header"]] = clause["text"]
                flagged_ids.append(clause["id"])

    if not flagged_clauses:
        for sec in sections[:6]:
            flagged_clauses[sec["header"]] = sec["text"]
            flagged_ids.append(sec["id"])

    combined_clauses = "\n\n".join(flagged_clauses.values())[:7500]
    category_list = "\n".join([f"- {name}" for name, _, _ in RISK_RUBRIC])

    system_instruction = (
        f"You are a strict consumer protection auditor. Evaluate the clauses against the 7 risk categories.\n"
        f"Write the SUMMARY and each 1-sentence reason in **{output_language}**. "
        f"Keep `SUMMARY:`, `RATINGS:`, the English category names, and `NONE`/`MODERATE`/`SEVERE` exact.\n\n"
        "Format:\n"
        f"SUMMARY: <1 concise sentence in {output_language}>\n"
        "RATINGS:\n"
        f"1. Forced Arbitration & Class-Action Waiver | <NONE or MODERATE or SEVERE> | <short reason in {output_language}>\n"
        f"2. Auto-Renewal & No-Refund Policy | <NONE or MODERATE or SEVERE> | <short reason in {output_language}>\n"
        f"3. Liability Cap & Warranty Disclaimers | <NONE or MODERATE or SEVERE> | <short reason in {output_language}>\n"
        f"4. Unilateral Changes & Termination | <NONE or MODERATE or SEVERE> | <short reason in {output_language}>\n"
        f"5. Data Collection & Third-Party Sharing | <NONE or MODERATE or SEVERE> | <short reason in {output_language}>\n"
        f"6. User Content & IP License | <NONE or MODERATE or SEVERE> | <short reason in {output_language}>\n"
        f"7. Pricing & Fee Changes | <NONE or MODERATE or SEVERE> | <short reason in {output_language}>"
    )

    raw_output = call_groq_chat([
        {"role": "system", "content": system_instruction},
        {"role": "user", "content": f"Categories:\n{category_list}\n\nClauses:\n{combined_clauses}"}
    ], temperature=0.1, max_tokens=500)

    summary_match = re.search(r"SUMMARY:\s*(.+)", raw_output)
    summary = summary_match.group(1).strip() if summary_match else "Review the highlighted clauses in the document viewer."

    total_score = 0
    findings = []
    for name, max_pts, _ in RISK_RUBRIC:
        pattern = re.compile(rf"{re.escape(name)}\s*\|\s*(NONE|MODERATE|SEVERE)\s*\|\s*(.+)", re.IGNORECASE)
        match = pattern.search(raw_output)
        if match:
            level = match.group(1).upper()
            reason = match.group(2).strip()
            pts = max_pts if level == "SEVERE" else (round(max_pts * 0.6) if level == "MODERATE" else 0)
            total_score += pts
            if pts > 0:
                findings.append({"category": name, "level": level, "points": pts, "reason": reason})

    risk_score = min(100, total_score)
    if risk_score < 25:
        verdict = "Safe"
    elif risk_score < 50:
        verdict = "Caution"
    elif risk_score < 75:
        verdict = "High Risk"
    else:
        verdict = "Severe Risk"

    res = {
        "score": risk_score,
        "verdict": verdict,
        "summary": summary,
        "findings": findings,
        "flagged_ids": flagged_ids
    }
    AUDIT_CACHE[cache_key] = res
    return res

def answer_question(user_question, context_clause, output_language):
    system_instruction = (
        f"You are an expert consumer rights advocate. Write your ENTIRE response in **{output_language}**.\n"
        "1. Base your answer STRICTLY on the provided policy clause.\n"
        f"2. Start with a direct 1-sentence answer in {output_language}.\n"
        f"3. Provide a 2-sentence plain-language explanation in {output_language} and quote the supporting phrase.\n"
        f"4. End with 'Risk Level: Low / Medium / High'."
    )
    user_prompt = f"Relevant Policy Clause:\n{context_clause['text']}\n\nUser Question:\n{user_question}"
    return call_groq_chat([
        {"role": "system", "content": system_instruction},
        {"role": "user", "content": user_prompt}
    ], temperature=0.2, max_tokens=300)

class PolicyGuardHandler(BaseHTTPRequestHandler):
    def log_message(self, format, *args):
        pass  # Suppress slow console logging on every HTTP request

    def _send_json(self, data, status=200):
        body = json.dumps(data).encode("utf-8")
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path == "/" or self.path == "/index.html":
            with open(os.path.join(os.path.dirname(__file__), "index.html"), "rb") as f:
                content = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(content)
        else:
            self.send_error(404)

    def do_POST(self):
        length = int(self.headers.get("Content-Length", 0))
        payload = json.loads(self.rfile.read(length).decode("utf-8")) if length else {}

        try:
            if self.path == "/api/index":
                raw_text = payload.get("text", "").strip()
                if not raw_text:
                    self._send_json({"error": "Please paste policy text or upload a file first."}, status=400)
                    return
                sections = split_into_sections(raw_text)
                lang = detect_language_fast(raw_text)
                self._send_json({"text": raw_text, "sections": sections, "language": lang, "words": len(raw_text.split())})

            elif self.path == "/api/upload":
                filename = payload.get("filename", "").lower()
                b64_data = payload.get("data", "")
                raw_bytes = base64.b64decode(b64_data)

                if filename.endswith(".pdf"):
                    if not PdfReader:
                        self._send_json({"error": "PDF support requires pypdf (python -m pip install pypdf)."}, status=400)
                        return
                    reader = PdfReader(io.BytesIO(raw_bytes))
                    raw_text = "\n\n".join([(p.extract_text() or "") for p in reader.pages]).strip()
                elif filename.endswith((".png", ".jpg", ".jpeg", ".webp")):
                    mime_type = "image/png" if filename.endswith(".png") else ("image/webp" if filename.endswith(".webp") else "image/jpeg")
                    raw_text = extract_image_text(b64_data, mime_type)
                elif filename.endswith((".mp3", ".wav", ".m4a", ".ogg", ".webm")):
                    raw_text = transcribe_audio_bytes(raw_bytes, filename)
                else:
                    raw_text = raw_bytes.decode("utf-8", errors="ignore").strip()

                if not raw_text:
                    self._send_json({"error": "Could not extract readable text from the uploaded file."}, status=400)
                    return

                sections = split_into_sections(raw_text)
                lang = detect_language_fast(raw_text)
                self._send_json({"text": raw_text, "sections": sections, "language": lang, "words": len(raw_text.split())})

            elif self.path == "/api/transcribe":
                b64_data = payload.get("data", "")
                filename = payload.get("filename", "recording.webm")
                audio_bytes = base64.b64decode(b64_data)
                transcript = transcribe_audio_bytes(audio_bytes, filename)
                self._send_json({"text": transcript})

            elif self.path == "/api/translate":
                sections = payload.get("sections", [])
                target_lang = payload.get("target_language", "English").strip()
                if not sections:
                    self._send_json({"error": "Please provide a policy document first."}, status=400)
                    return
                if not is_valid_language(target_lang):
                    self._send_json({"error": "Error: Invalid language"}, status=400)
                    return
                translated = translate_sections(sections, target_lang)
                self._send_json({"sections": translated, "language": target_lang})

            elif self.path == "/api/audit":
                raw_text = payload.get("text", "").strip()
                if not raw_text:
                    self._send_json({"error": "Please provide a policy document first."}, status=400)
                    return
                output_lang = payload.get("output_language", "English").strip()
                if not is_valid_language(output_lang):
                    self._send_json({"error": "Error: Invalid language"}, status=400)
                    return
                sections = split_into_sections(raw_text)
                doc_lang = payload.get("doc_language") or detect_language_fast(raw_text)
                result = run_audit(sections, doc_lang, output_language=output_lang)
                self._send_json(result)

            elif self.path == "/api/ask":
                raw_text = payload.get("text", "").strip()
                question = payload.get("question", "").strip()
                if not raw_text:
                    self._send_json({"error": "Please provide a policy document first."}, status=400)
                    return
                output_lang = payload.get("output_language", "English").strip()
                if not is_valid_language(output_lang):
                    self._send_json({"error": "Error: Invalid language"}, status=400)
                    return
                sections = split_into_sections(raw_text)
                doc_lang = payload.get("doc_language") or "English"
                search_q = translate_query(question, doc_lang)
                matches = find_relevant_clauses(search_q, sections, top_k=1)
                best_score, best_clause = matches[0]
                answer = answer_question(question, best_clause, output_lang)
                self._send_json({
                    "answer": answer,
                    "clause_id": best_clause["id"],
                    "clause_header": best_clause["header"],
                    "score": round(best_score, 2)
                })
        except Exception as e:
            self._send_json({"error": str(e)}, status=500)

if __name__ == "__main__":
    port = int(os.getenv("PORT", 8000))
    print(f"PolicyGuard multi-threaded server running at http://127.0.0.1:{port}")
    ThreadingHTTPServer(("0.0.0.0", port), PolicyGuardHandler).serve_forever()