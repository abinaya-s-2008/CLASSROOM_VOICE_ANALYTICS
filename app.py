from datetime import datetime, timedelta
import json
import os
import re

from flask import Flask, jsonify, render_template, request, send_from_directory
from flask_sqlalchemy import SQLAlchemy
from google import genai
from google.genai import types
from sqlalchemy import text
from werkzeug.utils import secure_filename

app = Flask(__name__)

app.config["SECRET_KEY"] = os.environ.get(
    "SECRET_KEY", "classroom_voice_analytics_secret_dev"
)
app.config["SQLALCHEMY_DATABASE_URI"] = (
    "sqlite:///" + os.path.join(app.instance_path, "classroom.db")
)
app.config["SQLALCHEMY_TRACK_MODIFICATIONS"] = False
app.config["UPLOAD_FOLDER"] = "uploads"
app.config["MAX_CONTENT_LENGTH"] = 100 * 1024 * 1024

ALLOWED_EXTENSIONS = {"wav", "mp3", "m4a", "ogg", "flac", "webm"}
VALID_MODES = {"Tamil", "English", "Tanglish"}

TANGLISH_NOTE = (
    "Note: Tamil and English word classification in Tanglish mode "
    "may not be perfectly accurate."
)

os.makedirs(app.instance_path, exist_ok=True)
os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

db = SQLAlchemy(app)


# ==========================================
# DATABASE MODEL
# ==========================================

class SessionRecord(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    source = db.Column(db.String(32), nullable=False, default="upload")
    mode = db.Column(db.String(32), nullable=False, default="Tanglish")
    created_at = db.Column(
        db.DateTime, nullable=False, default=datetime.utcnow
    )
    payload_json = db.Column(db.Text, nullable=False)

    def to_dict(self):
        data = json.loads(self.payload_json)
        data["id"] = self.id
        data["source"] = self.source
        data["mode"] = self.mode
        data["created_at"] = self.created_at.isoformat(timespec="seconds")

        if self.mode == "Tanglish":
            data.setdefault("disclaimer", TANGLISH_NOTE)
        else:
            data["disclaimer"] = ""

        return data


with app.app_context():
    db.create_all()


# ==========================================
# BASIC HELPERS
# ==========================================

def normalize_mode(mode):
    value = (mode or "Tanglish").strip().capitalize()
    return value if value in VALID_MODES else "Tanglish"


def allowed_file(filename):
    return (
        "." in filename
        and filename.rsplit(".", 1)[-1].lower() in ALLOWED_EXTENSIONS
    )


def mime_for_file(filename):
    ext = os.path.splitext(filename.lower())[1]

    return {
        ".wav": "audio/wav",
        ".mp3": "audio/mpeg",
        ".m4a": "audio/mp4",
        ".ogg": "audio/ogg",
        ".flac": "audio/flac",
        ".webm": "audio/webm",
    }.get(ext, "audio/wav")


def get_gemini_client():
    api_key = os.environ.get("GEMINI_API_KEY")

    if not api_key:
        raise RuntimeError(
            "GEMINI_API_KEY is missing. Set your Gemini API key in PowerShell."
        )

    return genai.Client(api_key=api_key)


def parse_gemini_json(raw):
    raw = (raw or "").strip()

    if raw.startswith("```"):
        raw = re.sub(
            r"^```(?:json)?\s*|\s*```$",
            "",
            raw,
            flags=re.S
        ).strip()

    return json.loads(raw)


def strip_tamil_unicode(text_value):
    cleaned = re.sub(r"[\u0B80-\u0BFF]+", "", text_value or "")
    return re.sub(r"\s+", " ", cleaned).strip()


# ==========================================
# WORD CLASSIFICATION
# ==========================================

def classify_tanglish_word(word):
    """
    Fallback classification.
    Gemini word_breakdown is preferred whenever available.
    """

    cleaned = re.sub(r"[^A-Za-z']", "", word or "").lower()

    if not cleaned:
        return "other"

    english_words = {
        "a", "an", "the", "is", "am", "are", "was", "were",
        "be", "been", "being", "do", "does", "did", "have",
        "has", "had", "can", "could", "will", "would",
        "shall", "should", "may", "might", "must",
        "good", "morning", "night", "evening", "afternoon",
        "hello", "hi", "hey", "ok", "okay", "thanks",
        "thank", "you", "your", "my", "our", "their",
        "class", "classes", "teacher", "student", "students",
        "notes", "note", "test", "exam", "exams", "project",
        "video", "audio", "file", "files", "lecture", "subject",
        "point", "points", "revision", "homework", "assignment",
        "answer", "answers", "question", "questions", "today",
        "tomorrow", "yesterday", "please", "submit", "upload",
        "open", "close", "start", "stop", "reset", "dashboard",
        "history", "settings", "voice", "word", "words", "count",
        "mode", "live", "record", "recording", "microphone",
        "chapter", "unit", "topic", "lab", "practical", "marks",
        "attendance", "break", "computer", "science", "python",
        "program", "programming", "data", "system", "software",
        "important", "example", "examples", "first", "second",
        "next", "last", "correct", "wrong", "right", "now",
        "here", "there", "what", "when", "where", "why",
        "how", "which", "who", "because", "but", "and",
        "or", "if", "then", "this", "that", "these", "those",
        "very", "more", "less", "some", "many", "any",
        "time", "work", "working", "done", "finish", "finished",
    }

    if cleaned in english_words:
        return "en"

    tamil_patterns = (
        "ungal", "ungalukku", "irukinga", "irukkinga",
        "irukingala", "irukku", "iruku",
        "irundhu", "irunthu", "pannunga",
        "panniten", "pannina", "pannitu", "pannalam",
        "sollunga", "sollu", "vanakkam",
        "epdi", "eppadi", "nalla", "saaptingala",
        "saptingala", "saptiya", "saptinga", "enna",
        "enga", "inge", "anga", "appo", "ippo",
        "illai", "illa", "venum", "vendam", "theriyum",
        "theriyala", "mudiyum", "mudiyadhu", "aagum",
        "aachu", "dhaan", "thaan", "kooda", "romba",
        "konjam", "ellam", "ellarum",
    )

    if any(cleaned.endswith(pattern) for pattern in tamil_patterns):
        return "ta"

    return "unknown"


def count_words_by_mode(text_value, mode, word_breakdown=None):
    raw_text = text_value or ""

    if mode == "Tamil":
        tokens = re.findall(r"[\u0B80-\u0BFF]+", raw_text)
        total = len(tokens)

        return {
            "total_words": total,
            "tamil_words": total,
            "english_words": 0,
            "tanglish_words": 0,
            "word_breakdown": [
                {"word": word, "lang": "ta"} for word in tokens
            ],
        }

    if mode == "English":
        tokens = re.findall(
            r"[A-Za-z]+(?:'[A-Za-z]+)?",
            raw_text
        )
        total = len(tokens)

        return {
            "total_words": total,
            "tamil_words": 0,
            "english_words": total,
            "tanglish_words": 0,
            "word_breakdown": [
                {"word": word, "lang": "en"} for word in tokens
            ],
        }

    breakdown = []

    if isinstance(word_breakdown, list):
        for item in word_breakdown:
            if not isinstance(item, dict):
                continue

            word = str(item.get("word") or "").strip()
            word = re.sub(r"[^A-Za-z']", "", word)

            if not word:
                continue

            lang = str(item.get("lang") or "").lower().strip()

            if lang not in {"ta", "en"}:
                lang = classify_tanglish_word(word)

            if lang == "unknown":
                lang = "ta"

            breakdown.append({
                "word": word,
                "lang": lang
            })

    if not breakdown:
        tokens = re.findall(
            r"[A-Za-z]+(?:'[A-Za-z]+)?|[\u0B80-\u0BFF]+",
            raw_text
        )

        for token in tokens:
            if re.search(r"[\u0B80-\u0BFF]", token):
                token_latin = strip_tamil_unicode(token)
                if not token_latin:
                    continue
                breakdown.append({
                    "word": token_latin,
                    "lang": "ta"
                })
            else:
                lang = classify_tanglish_word(token)

                if lang == "unknown":
                    lang = "ta"

                breakdown.append({
                    "word": token,
                    "lang": lang
                })

    tamil = sum(
        1 for item in breakdown if item["lang"] == "ta"
    )
    english = sum(
        1 for item in breakdown if item["lang"] == "en"
    )
    total = tamil + english

    return {
        "total_words": total,
        "tamil_words": tamil,
        "english_words": english,
        "tanglish_words": total,
        "word_breakdown": breakdown,
    }


# ==========================================
# GEMINI TANGLISH CONVERSION
# ==========================================

def convert_to_tanglish(text_in):
    client = get_gemini_client()

    prompt = f"""
You are an expert Tamil-English speech transcription and transliteration system.

Convert the input into natural Romanized Tanglish.

STRICT RULES:

1. Tamil spoken words must be written using English alphabets.
2. Never return Tamil Unicode characters.
3. Keep actual English words in English.
4. Do not translate the meaning into English.
5. Preserve the original spoken meaning and word order.
6. Do not add words that were not spoken.
7. Classify every output word:
  - "ta" = Tamil word written in English letters.
  - "en" = English word.
8. Return one word_breakdown item for every word in tanglish_text.
9. Return valid JSON only.

Examples:

Input: வணக்கம் எப்படி இருக்கீங்க
Output: vanakkam epdi irukinga

Input: நல்லா இருக்கேன் today class இருக்கு
Output: nalla iruken today class irukku

Input: இன்று homework submit பண்ணிட்டேன்
Output: indru homework submit panniten

JSON format:
{{
  "tanglish_text": "vanakkam epdi irukinga",
  "word_breakdown": [
    {{"word": "vanakkam", "lang": "ta"}},
    {{"word": "epdi", "lang": "ta"}},
    {{"word": "irukinga", "lang": "ta"}}
  ]
}}

Input text:
{text_in}
"""

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=prompt,
        config=types.GenerateContentConfig(
            temperature=0.1,
            response_mime_type="application/json",
        ),
    )

    data = parse_gemini_json(response.text)

    output = (data.get("tanglish_text") or "").strip()

    if not output:
        raise ValueError("Gemini returned an empty Tanglish transcript.")

    if re.search(r"[\u0B80-\u0BFF]", output):
        output = strip_tamil_unicode(output)

    if not output:
        raise ValueError("Gemini returned only Tamil script for Tanglish.")

    counts = count_words_by_mode(
        output,
        "Tanglish",
        data.get("word_breakdown")
    )

    return {
        "tanglish_text": output,
        "counts": counts,
    }


# ==========================================
# AUDIO ANALYSIS
# ==========================================

def analyze_audio_with_gemini(file_path, mode):
    client = get_gemini_client()

    with open(file_path, "rb") as file:
        audio_bytes = file.read()

    if mode == "Tamil":
        language_rule = (
            "Transcribe strictly in Tamil script. "
            "Do not use Romanized Tamil."
        )

    elif mode == "English":
        language_rule = (
            "Transcribe strictly in English using Latin letters."
        )

    else:
        language_rule = (
            "Transcribe strictly in Romanized Tanglish using Latin "
            "letters only. Never output Tamil Unicode. Keep English "
            "words in English and transliterate Tamil words naturally. "
            "Provide accurate per-word ta/en classification."
        )

    prompt = f"""
You are a classroom speech analyzer.

Language mode: {mode}

{language_rule}

Identify distinct speakers if possible.
Use Speaker 1, Speaker 2, etc.

Return valid JSON only in this format:

{{
  "total_speakers": 1,
  "spoken_text": "full transcript",
  "speakers": [
    {{"name": "Speaker 1", "words": 10}}
  ],
  "transcript": [
    {{"speaker": "Speaker 1", "text": "spoken sentence"}}
  ],
  "word_breakdown": [
    {{"word": "example", "lang": "en"}}
  ]
}}

For Tanglish mode, word_breakdown must contain every word.
"""

    response = client.models.generate_content(
        model="gemini-3.5-flash-lite",
        contents=[
            types.Part.from_bytes(
                data=audio_bytes,
                mime_type=mime_for_file(file_path)
            ),
            prompt,
        ],
        config=types.GenerateContentConfig(
            temperature=0.1,
            response_mime_type="application/json",
        ),
    )

    data = parse_gemini_json(response.text)

    lines = data.get("transcript") or []
    spoken_text = (data.get("spoken_text") or "").strip()

    if not spoken_text and lines:
        spoken_text = " ".join(
            (line.get("text") or "").strip()
            for line in lines
            if isinstance(line, dict)
        ).strip()

    word_breakdown = data.get("word_breakdown")

    if mode == "Tanglish" and (
        re.search(r"[\u0B80-\u0BFF]", spoken_text)
        or any(
            isinstance(line, dict)
            and re.search(r"[\u0B80-\u0BFF]", str(line.get("text") or ""))
            for line in lines
        )
    ):
        source_text = spoken_text or " ".join(
            (line.get("text") or "").strip()
            for line in lines
            if isinstance(line, dict)
        ).strip()
        try:
            converted = convert_to_tanglish(source_text)
            spoken_text = converted["tanglish_text"]
            word_breakdown = converted["counts"]["word_breakdown"]
            lines = [{"speaker": "Speaker 1", "text": spoken_text}]
        except Exception:
            spoken_text = strip_tamil_unicode(source_text)
            lines = (
                [{"speaker": "Speaker 1", "text": spoken_text}]
                if spoken_text else []
            )

    counts = count_words_by_mode(
        spoken_text,
        mode,
        word_breakdown
    )

    speakers = data.get("speakers") or []

    if not speakers and counts["total_words"]:
        speakers = [{
            "name": "Speaker 1",
            "words": counts["total_words"]
        }]

    payload = {
        "total_speakers": int(
            data.get("total_speakers") or len(speakers) or 1
        ),
        "total_words": counts["total_words"],
        "tamil_words": counts["tamil_words"],
        "english_words": counts["english_words"],
        "tanglish_words": counts["tanglish_words"],
        "word_breakdown": counts["word_breakdown"],
        "spoken_text": spoken_text,
        "speakers": speakers,
        "transcript": lines or (
            [{"speaker": "Speaker 1", "text": spoken_text}]
            if spoken_text else []
        ),
    }

    if mode == "Tanglish":
        payload["disclaimer"] = TANGLISH_NOTE

    return payload


# ==========================================
# MAIN PAGES
# ==========================================

@app.route("/")
def home():
    return render_template("index.html")


@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html")


@app.route("/live-monitoring")
def live_monitoring():
    return render_template("live_monitoring.html")


@app.route("/transcript")
def transcript():
    return render_template("transcript.html")


@app.route("/analytics")
def analytics():
    return render_template("analytics.html")


@app.route("/history")
def history():
    return render_template("history.html")


@app.route("/settings")
def settings():
    return render_template("settings.html")


# ==========================================
# AUDIO UPLOAD
# ==========================================

@app.route("/upload-audio", methods=["GET", "POST"])
def upload_audio():
    if request.method == "POST":

        files = (
            request.files.getlist("audio_files")
            or request.files.getlist("audio")
        )

        if not files:
            return jsonify({
                "success": False,
                "message": "No audio files selected."
            }), 400

        mode = normalize_mode(
            request.form.get("mode")
            or request.form.get("language")
        )

        source = (
            request.form.get("source") or "upload"
        ).strip().lower()

        saved = []

        for file in files:
            if (
                not file
                or not file.filename
                or not allowed_file(file.filename)
            ):
                continue

            filename = secure_filename(file.filename)

            base, ext = os.path.splitext(filename)
            candidate = filename
            counter = 1

            while os.path.exists(
                os.path.join(app.config["UPLOAD_FOLDER"], candidate)
            ):
                candidate = f"{base}_{counter}{ext}"
                counter += 1

            path = os.path.join(
                app.config["UPLOAD_FOLDER"], candidate
            )

            file.save(path)
            saved.append((candidate, path))

        if not saved:
            return jsonify({
                "success": False,
                "message": "No valid audio files."
            }), 400

        last_name, last_path = saved[-1]

        try:
            analysis = analyze_audio_with_gemini(
                last_path,
                mode
            )

            record = SessionRecord(
                source=source,
                mode=mode,
                payload_json=json.dumps(
                    analysis,
                    ensure_ascii=False
                ),
            )

            db.session.add(record)
            db.session.commit()

            return jsonify({
                "success": True,
                "files": [name for name, _ in saved],
                "message": "Audio analyzed and saved.",
                "session": record.to_dict(),
            })

        except Exception as exc:
            db.session.rollback()

            return jsonify({
                "success": False,
                "files": [name for name, _ in saved],
                "message": f"Saved {last_name}, analysis failed: {exc}",
            }), 500

    return render_template("upload_audio.html")


# ==========================================
# LIVE AUDIO PREVIEW API (NO DB SAVE)
# ==========================================

@app.route("/api/live-preview", methods=["POST"])
def api_live_preview():
    file = request.files.get("audio") or request.files.get("audio_files")

    if not file or not file.filename or not allowed_file(file.filename):
        return jsonify({
            "success": False,
            "message": "Invalid audio chunk."
        }), 400

    mode = normalize_mode(
        request.form.get("mode") or request.form.get("language")
    )

    ext = os.path.splitext(secure_filename(file.filename))[1].lower() or ".webm"
    temp_name = f"preview_{datetime.utcnow().strftime('%Y%m%d%H%M%S%f')}{ext}"
    temp_path = os.path.join(app.config["UPLOAD_FOLDER"], temp_name)

    try:
        file.save(temp_path)
        analysis = analyze_audio_with_gemini(temp_path, mode)
        return jsonify({
            "success": True,
            "analysis": analysis
        })
    except Exception as exc:
        return jsonify({
            "success": False,
            "message": str(exc)
        }), 500
    finally:
        if os.path.exists(temp_path):
            try:
                os.remove(temp_path)
            except OSError:
                pass


# ==========================================
# LIVE SESSION API
# ==========================================

@app.route("/api/live-session", methods=["POST"])
def api_live_session():
    body = request.get_json(silent=True) or {}

    mode = normalize_mode(body.get("mode"))
    text_in = (body.get("spoken_text") or "").strip()

    counts = count_words_by_mode(
        text_in,
        mode,
        body.get("word_breakdown")
    )

    payload = {
        "total_speakers": 1 if text_in else 0,
        "total_words": counts["total_words"],
        "tamil_words": counts["tamil_words"],
        "english_words": counts["english_words"],
        "tanglish_words": counts["tanglish_words"],
        "word_breakdown": counts["word_breakdown"],
        "spoken_text": text_in,
        "speakers": (
            [{"name": "Speaker 1", "words": counts["total_words"]}]
            if text_in else []
        ),
        "transcript": (
            [{"speaker": "Speaker 1", "text": text_in}]
            if text_in else []
        ),
    }

    if mode == "Tanglish":
        payload["disclaimer"] = TANGLISH_NOTE

    record = SessionRecord(
        source="live",
        mode=mode,
        payload_json=json.dumps(payload, ensure_ascii=False)
    )

    db.session.add(record)
    db.session.commit()

    return jsonify({
        "success": True,
        "session": record.to_dict()
    })


# ==========================================
# LIVE TANGLISH CONVERSION API
# ==========================================

@app.route("/api/tanglish-convert", methods=["POST"])
def api_tanglish_convert():
    body = request.get_json(silent=True) or {}
    text_in = (body.get("text") or "").strip()

    if not text_in:
        return jsonify({
            "success": True,
            "tanglish_text": "",
            "counts": count_words_by_mode("", "Tanglish")
        })

    try:
        result = convert_to_tanglish(text_in)

        return jsonify({
            "success": True,
            "tanglish_text": result["tanglish_text"],
            "counts": result["counts"],
        })

    except Exception as exc:
        app.logger.exception("Tanglish conversion failed")

        return jsonify({
            "success": False,
            "message": str(exc),
        }), 502


# ==========================================
# SESSION APIs
# ==========================================

@app.route("/api/last-session")
def api_last_session():
    record = SessionRecord.query.order_by(
        SessionRecord.id.desc()
    ).first()

    return jsonify(record.to_dict() if record else {})


@app.route("/api/sessions", methods=["GET"])
def api_sessions():
    period = (request.args.get("period") or "all").lower()

    query = SessionRecord.query
    now = datetime.utcnow()

    if period == "day":
        query = query.filter(
            SessionRecord.created_at >= now - timedelta(days=1)
        )

    elif period == "week":
        query = query.filter(
            SessionRecord.created_at >= now - timedelta(days=7)
        )

    records = query.order_by(
        SessionRecord.id.desc()
    ).all()

    return jsonify({
        "sessions": [record.to_dict() for record in records]
    })


@app.route("/api/sessions/<int:session_id>", methods=["DELETE"])
def api_delete_session(session_id):
    record = SessionRecord.query.get(session_id)

    if not record:
        return jsonify({
            "success": False,
            "message": "Session not found."
        }), 404

    db.session.delete(record)
    db.session.commit()

    return jsonify({
        "success": True,
        "deleted_id": session_id
    })


@app.route("/api/sessions", methods=["DELETE"])
def api_clear_sessions():
    period = (request.args.get("period") or "all").lower()

    query = SessionRecord.query
    now = datetime.utcnow()

    if period == "day":
        query = query.filter(
            SessionRecord.created_at >= now - timedelta(days=1)
        )

    elif period == "week":
        query = query.filter(
            SessionRecord.created_at >= now - timedelta(days=7)
        )

    deleted = query.delete(synchronize_session=False)

    if period == "all":
        try:
            db.session.execute(
                text(
                    "DELETE FROM sqlite_sequence "
                    "WHERE name = 'session_record'"
                )
            )
        except Exception:
            pass

    db.session.commit()

    return jsonify({
        "success": True,
        "deleted_count": deleted
    })


# ==========================================
# SERVE UPLOADED AUDIO
# ==========================================

@app.route("/uploads/<path:filename>")
def uploaded_file(filename):
    return send_from_directory(app.config["UPLOAD_FOLDER"], filename)


# ==========================================
# RUN APPLICATION
# ==========================================

if __name__ == "__main__":
    print("=" * 50)
    print("CLASSROOM VOICE ANALYTICS")
    print("Application starting...")
    print("=" * 50)

    app.run(
        host="0.0.0.0",
        port=5000,
        debug=True
    )