"""Bank Guard AI - privacy-first hardened prototype (Full Integrated Version).

Important security boundaries:
- Statement bytes and SMS texts are parsed locally. Raw descriptions, dates and amounts are NEVER
  sent to Hugging Face by this application.
- External AI is optional and OFF by default. With explicit opt-in, only a small
  aggregate of fixed category labels and counts is sent.
- Gradio's own upload cache is periodically cleaned with Blocks(delete_cache=...).
"""

from __future__ import annotations

import asyncio
import io
import json
import logging
import math
import os
import re
import shutil
import subprocess
import tempfile
import threading
import time
import wave
from collections import Counter, defaultdict, deque
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Optional

import gradio as gr
import numpy as np
import pandas as pd
import pdfplumber
import torch
import torch.nn.functional as F
from huggingface_hub import InferenceClient
from transformers import AutoModelForSequenceClassification, AutoTokenizer

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------
APP_TITLE = "Bank Guard AI"
MODEL = os.getenv("BG_HF_MODEL", "openai/gpt-oss-120b")
SHARE = True  # Set True for Google Colab live link testing

MAX_UPLOAD_BYTES = 10 * 1024 * 1024
MAX_PDF_PAGES = 30
MAX_ROWS = 10_000
MAX_COLUMNS = 100
MAX_CELL_CHARS = 2_048
MAX_DESCRIPTION_CHARS = 2_048
MAX_FLAGGED_ROWS = 500

RATE_LIMIT_MAX = 15
RATE_LIMIT_WINDOW_SECONDS = 10 * 60
GLOBAL_RATE_LIMIT_MAX = 60

HF_TIMEOUT_SECONDS = 25
HF_MAX_TOKENS = 650
LLM_CONCURRENCY = 2

FFMPEG_BIN = shutil.which("ffmpeg")  # MP3 -> WAV conversion for the natural-voice TTS
TTS_EDGE_VOICE = os.getenv("BG_TTS_VOICE", "pa-IN-GurpreetNeural")  # Punjabi neural voice (edge-tts)
TTS_LANG = os.getenv("BG_TTS_LANG", "pa")  # gTTS fallback language: pa / hi / en
AUDIO_TIMEOUT_SECONDS = 25
MAX_AUDIO_TEXT_CHARS = 550

logging.basicConfig(
    level=os.getenv("BG_LOG_LEVEL", "WARNING"),
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger("bank_guard_ai")


class StatementError(Exception):
    """A safe, user-displayable validation or processing error."""


# ---------------------------------------------------------------------------
# Load Local DistilBERT SMS Fraud Model from Google Drive
# ---------------------------------------------------------------------------
SMS_MODEL_PATH = os.getenv("BG_SMS_MODEL_PATH", "/content/drive/MyDrive/distilbert_sms_fraud")
_SMS_TOKENIZER = None
_SMS_MODEL = None

try:
    if not os.path.exists(SMS_MODEL_PATH) and os.path.exists("/content"):
        from google.colab import drive
        drive.mount("/content/drive")

    if os.path.exists(SMS_MODEL_PATH):
        _SMS_TOKENIZER = AutoTokenizer.from_pretrained(SMS_MODEL_PATH)
        _SMS_MODEL = AutoModelForSequenceClassification.from_pretrained(SMS_MODEL_PATH)
        _SMS_MODEL.eval()
        print("Local DistilBERT SMS Model loaded successfully!")
    else:
        print("DistilBERT model folder not found, running with Rule Engine only.")
except Exception as exc:
    logger.warning("Local SMS model load failed: %s", type(exc).__name__)


def _get_fraud_label_index() -> Optional[int]:
    """Return the model output index that explicitly represents Fraud.

    The function never assumes that class index 1 means Fraud. If the saved
    model config does not contain a recognizable label, set the environment
    variable BG_FRAUD_LABEL_INDEX after checking the original training labels.
    """
    if _SMS_MODEL is None:
        return None

    num_labels = int(getattr(_SMS_MODEL.config, "num_labels", 0) or 0)

    # Explicit override is useful when the training script used numeric labels.
    override = os.getenv("BG_FRAUD_LABEL_INDEX")
    if override is not None and override.strip():
        try:
            index = int(override.strip())
        except ValueError:
            logger.warning("BG_FRAUD_LABEL_INDEX must be an integer.")
            return None

        if 0 <= index < num_labels:
            return index

        logger.warning("BG_FRAUD_LABEL_INDEX is outside the model label range.")
        return None

    id2label = getattr(_SMS_MODEL.config, "id2label", {}) or {}
    fraud_names = {
        "fraud", "fraudulent", "scam", "phishing", "smishing", "fake"
    }
    matches: list[int] = []

    if isinstance(id2label, dict):
        for raw_index, raw_label in id2label.items():
            try:
                index = int(raw_index)
            except (TypeError, ValueError):
                continue

            label = str(raw_label).strip().lower().replace("-", "_").replace(" ", "_")
            if label in fraud_names and 0 <= index < num_labels:
                matches.append(index)

    # Accept only one explicit Fraud label. Generic LABEL_0/LABEL_1 values
    # are deliberately not interpreted because their meaning is unknown.
    matches = sorted(set(matches))
    return matches[0] if len(matches) == 1 else None


def _get_hf_token() -> Optional[str]:
    """Read the token from environment or Colab Secrets; never print it."""
    token = os.getenv("HF_TOKEN")
    if token:
        return token
    try:
        from google.colab import userdata  # type: ignore

        return userdata.get("HF_TOKEN")
    except Exception:
        return None


_HF_TOKEN = _get_hf_token()
_HF_CLIENT: Optional[InferenceClient] = None
if _HF_TOKEN:
    try:
        _HF_CLIENT = InferenceClient(
            model=MODEL,
            token=_HF_TOKEN,
            timeout=HF_TIMEOUT_SECONDS,
        )
    except Exception as exc:
        logger.warning("Hugging Face client initialization failed: %s", type(exc).__name__)
        _HF_CLIENT = None


# ---------------------------------------------------------------------------
# Request limiting (single process only)
# ---------------------------------------------------------------------------
_RATE_LOCK = threading.Lock()
_RATE_LOG: dict[str, deque[float]] = defaultdict(deque)
_GLOBAL_RATE_LOG: deque[float] = deque()
_LLM_SEMAPHORE = threading.BoundedSemaphore(LLM_CONCURRENCY)


def _session_id(request: Optional[gr.Request]) -> str:
    value = getattr(request, "session_hash", None) if request is not None else None
    return str(value or "anonymous")[:128]


def check_rate_limit(session_id: str) -> bool:
    """Per-session and global sliding-window limit for this Python process."""
    now = time.monotonic()
    cutoff = now - RATE_LIMIT_WINDOW_SECONDS

    with _RATE_LOCK:
        while _GLOBAL_RATE_LOG and _GLOBAL_RATE_LOG[0] <= cutoff:
            _GLOBAL_RATE_LOG.popleft()

        history = _RATE_LOG[session_id]
        while history and history[0] <= cutoff:
            history.popleft()

        if len(history) >= RATE_LIMIT_MAX:
            return False
        if len(_GLOBAL_RATE_LOG) >= GLOBAL_RATE_LIMIT_MAX:
            return False

        history.append(now)
        _GLOBAL_RATE_LOG.append(now)

        for key in list(_RATE_LOG):
            if not _RATE_LOG[key]:
                _RATE_LOG.pop(key, None)

        return True


def on_leave(request: gr.Request = None) -> None:
    """Drop per-session rate-limit state when the Gradio tab disconnects."""
    sid = _session_id(request)
    with _RATE_LOCK:
        _RATE_LOG.pop(sid, None)


# ---------------------------------------------------------------------------
# File validation and local parsing
# ---------------------------------------------------------------------------
DESC_NAMES = (
    "description",
    "narration",
    "particulars",
    "remarks",
    "details",
    "transaction remarks",
)
DEBIT_NAMES = (
    "debit",
    "withdrawal",
    "withdrawals",
    "withdrawal amt",
    "debit amount",
    "dr",
)


def validate_upload(data: object) -> bytes:
    """Validate the bytes received from gr.File(type='binary')."""
    if not isinstance(data, (bytes, bytearray)):
        raise StatementError("ਕਿਰਪਾ ਕਰਕੇ PDF ਜਾਂ CSV ਫਾਈਲ upload ਕਰੋ।")

    raw = bytes(data)
    if not raw:
        raise StatementError("ਫਾਈਲ ਖਾਲੀ ਹੈ।")
    if len(raw) > MAX_UPLOAD_BYTES:
        raise StatementError("ਫਾਈਲ 10 MB ਤੋਂ ਵੱਡੀ ਹੈ।")

    if raw.startswith(b"%PDF-"):
        return raw
    if b"\x00" in raw[: min(len(raw), 4096)]:
        raise StatementError("ਫਾਈਲ ਦਾ format ਸਹੀ ਨਹੀਂ ਹੈ।")
    return raw


def _find_col(columns, names):
    normalized = [(col, str(col).strip().lower()) for col in columns]
    for original, lowered in normalized:
        if lowered in names:
            return original
    for original, lowered in normalized:
        if any(name in lowered for name in names if len(name) > 3):
            return original
    return None


def _parse_amount(value: object) -> float:
    """Parse a debit value while preserving minus signs and parenthesized negatives."""
    raw = str(value).strip()
    if raw.lower() in {"", "-", "—", "–", "na", "n/a", "nan", "none"}:
        return 0.0

    negative = raw.startswith("(") and raw.endswith(")")
    if negative:
        raw = raw[1:-1]

    raw = re.sub(r"(?i)(?<![A-Z])(?:INR|RS\.?|DR\.?|CR\.?)(?![A-Z])", "", raw)
    raw = raw.replace("₹", "").replace(",", "").replace(" ", "")

    if not re.fullmatch(r"[+-]?(?:\d+(?:\.\d*)?|\.\d+)", raw):
        raise StatementError("Debit ਕਾਲਮ ਵਿੱਚ ਅਣਪਛਾਤੀ ਰਕਮ ਮਿਲੀ ਹੈ।")

    amount = float(raw)
    if not math.isfinite(amount):
        raise StatementError("Debit ਕਾਲਮ ਵਿੱਚ ਗਲਤ ਰਕਮ ਮਿਲੀ ਹੈ।")
    if negative:
        amount = -abs(amount)
    return amount


def _normalize(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty:
        raise StatementError("ਸਟੇਟਮੈਂਟ ਵਿੱਚ ਕੋਈ transaction row ਨਹੀਂ ਹੈ।")
    if len(frame.columns) > MAX_COLUMNS:
        raise StatementError("ਫਾਈਲ ਵਿੱਚ ਬਹੁਤ ਜ਼ਿਆਦਾ columns ਹਨ।")

    desc_col = _find_col(frame.columns, DESC_NAMES)
    debit_col = _find_col(frame.columns, DEBIT_NAMES)
    date_col = _find_col(frame.columns, ("date",))

    if desc_col is None or debit_col is None:
        raise StatementError(
            "Description ਅਤੇ Debit ਕਾਲਮ ਨਹੀਂ ਮਿਲੇ। ਬੈਂਕ statement ਦਾ supported format ਵਰਤੋ।"
        )

    descriptions = frame[desc_col].fillna("").astype(str)
    if descriptions.str.len().gt(MAX_DESCRIPTION_CHARS).any():
        raise StatementError("ਕਿਸੇ transaction description ਦੀ ਲੰਬਾਈ limit ਤੋਂ ਵੱਧ ਹੈ।")

    dates = (
        frame[date_col].fillna("").astype(str).str.slice(0, 64)
        if date_col is not None
        else pd.Series([""] * len(frame), index=frame.index)
    )
    amounts = frame[debit_col].map(_parse_amount)

    result = pd.DataFrame(
        {
            "Date": dates,
            "Description": descriptions.str.slice(0, MAX_DESCRIPTION_CHARS),
            "Debit": amounts,
        }
    )
    if len(result) > MAX_ROWS:
        raise StatementError("ਸਟੇਟਮੈਂਟ ਵਿੱਚ ਬਹੁਤ ਜ਼ਿਆਦਾ rows ਹਨ।")
    return result


def extract_transactions(data: bytes) -> pd.DataFrame:
    """Parse PDF/CSV from memory; no user-provided filesystem path is accepted."""
    raw = validate_upload(data)

    if raw.startswith(b"%PDF-"):
        frames: list[pd.DataFrame] = []
        last_header: Optional[list[str]] = None
        rows_seen = 0
        try:
            with pdfplumber.open(io.BytesIO(raw)) as pdf:
                if len(pdf.pages) > MAX_PDF_PAGES:
                    raise StatementError(
                        f"PDF ਵਿੱਚ {MAX_PDF_PAGES} ਤੋਂ ਵੱਧ pages ਹਨ।"
                    )

                for page in pdf.pages:
                    tables = page.extract_tables() or []
                    for table in tables:
                        if not table or len(table) < 2:
                            continue
                        rows_seen += len(table)
                        if rows_seen > MAX_ROWS + MAX_PDF_PAGES:
                            raise StatementError("PDF ਵਿੱਚ ਬਹੁਤ ਜ਼ਿਆਦਾ transaction rows ਹਨ।")

                        header = [str(cell or "")[:MAX_CELL_CHARS] for cell in table[0]]
                        candidate = None
                        try:
                            candidate = _normalize(
                                pd.DataFrame(table[1:], columns=header)
                            )
                            last_header = header
                        except (StatementError, ValueError):
                            if last_header and len(table[0]) == len(last_header):
                                candidate = _normalize(
                                    pd.DataFrame(table, columns=last_header)
                                )
                        if candidate is not None and not candidate.empty:
                            frames.append(candidate)
                            if sum(len(item) for item in frames) > MAX_ROWS:
                                raise StatementError("PDF ਵਿੱਚ ਬਹੁਤ ਜ਼ਿਆਦਾ transactions ਹਨ।")
        except StatementError:
            raise
        except Exception as exc:
            logger.warning("PDF parsing failed: %s", type(exc).__name__)
            raise StatementError("PDF ਪੜ੍ਹੀ ਨਹੀਂ ਜਾ ਸਕੀ। File encrypted ਜਾਂ malformed ਹੋ ਸਕਦੀ ਹੈ।") from None

        if not frames:
            raise StatementError("PDF ਵਿੱਚ supported transaction table ਨਹੀਂ ਮਿਲੀ।")
        return pd.concat(frames, ignore_index=True).head(MAX_ROWS)

    if b"\x00" in raw:
        raise StatementError("CSV ਵਿੱਚ invalid binary characters ਹਨ।")

    last_error = None
    for encoding in ("utf-8-sig", "cp1252"):
        try:
            frame = pd.read_csv(
                io.BytesIO(raw),
                dtype=str,
                keep_default_na=False,
                encoding=encoding,
                nrows=MAX_ROWS + 1,
                on_bad_lines="error",
            )
            if frame.shape[1] > MAX_COLUMNS:
                raise StatementError("CSV ਵਿੱਚ ਬਹੁਤ ਜ਼ਿਆਦਾ columns ਹਨ।")
            if len(frame) > MAX_ROWS:
                raise StatementError("CSV ਵਿੱਚ ਬਹੁਤ ਜ਼ਿਆਦਾ rows ਹਨ।")
            for column in frame.columns:
                if frame[column].astype(str).str.len().gt(MAX_CELL_CHARS).any():
                    raise StatementError("CSV ਵਿੱਚ ਬਹੁਤ ਵੱਡਾ cell ਮਿਲਿਆ ਹੈ।")
            return _normalize(frame)
        except StatementError:
            raise
        except UnicodeDecodeError as exc:
            last_error = exc
            continue
        except Exception as exc:
            logger.warning("CSV parsing failed: %s", type(exc).__name__)
            raise StatementError("CSV ਪੜ੍ਹੀ ਨਹੀਂ ਜਾ ਸਕੀ। Header ਅਤੇ rows ਚੈੱਕ ਕਰੋ।") from None

    logger.warning("CSV encoding could not be detected: %s", type(last_error).__name__ if last_error else "unknown")
    raise StatementError("CSV ਦੀ text encoding support ਨਹੀਂ ਹੈ। UTF-8 CSV export ਕਰੋ।")


# ---------------------------------------------------------------------------
# Local classification. Raw descriptions never leave this process.
# ---------------------------------------------------------------------------
CATEGORY_RULES = (
    ("SMS_ALERT_FEE", re.compile(r"\bSMS\b.{0,30}\b(?:FEE|CHG|CHARGE)\b|\b(?:FEE|CHG|CHARGE)\b.{0,30}\bSMS\b", re.I)),
    ("MINIMUM_BALANCE_FEE", re.compile(r"\bMIN\s*BAL\w*\b|\bNON[ -]?MAINT\w*\b", re.I)),
    ("MAINTENANCE_FEE", re.compile(r"\bMAINT(?:ENANCE)?\b", re.I)),
    ("AUTO_RENEWAL", re.compile(r"\bAUTO\s*RENEW\w*\b|\bRENEW(?:AL)?\b", re.I)),
    ("GST_CHARGE", re.compile(r"\bGST\b", re.I)),
    ("MANDATE_OR_ACH", re.compile(r"\bE[ -]?MANDATE\b|\bACH\b", re.I)),
    ("BANK_FEE_OR_CHARGE", re.compile(r"\bCHG\b|\bCHARGES?\b|\bFEES?\b|\bPENALTY\b", re.I)),
)
FLAG_PATTERN = re.compile(
    r"\b(?:CHG|CHARGES?|FEES?|PENALTY|AUTO\s*RENEW\w*|RENEW(?:AL)?|"
    r"E-?MANDATE|MIN\s*BAL\w*|NON-?MAINT\w*|MAINT(?:ENANCE)?|SMS|GST|ACH)\b",
    re.IGNORECASE,
)

CATEGORY_PUNJABI = {
    "SMS_ALERT_FEE": "SMS ਅਲਰਟ ਫੀਸ",
    "MINIMUM_BALANCE_FEE": "ਘੱਟੋ-ਘੱਟ ਬੈਲੈਂਸ ਚਾਰਜ",
    "MAINTENANCE_FEE": "ਖਾਤਾ/ਕਾਰਡ ਮੈਨਟੇਨੈਂਸ ਚਾਰਜ",
    "AUTO_RENEWAL": "ਆਟੋ-ਰੀਨਿਊਅਲ ਜਾਂ ਸਬਸਕ੍ਰਿਪਸ਼ਨ",
    "GST_CHARGE": "GST ਨਾਲ ਸੰਬੰਧਿਤ ਐਂਟਰੀ",
    "MANDATE_OR_ACH": "ACH / ਮੈਨਡੇਟ ਐਂਟਰੀ",
    "BANK_FEE_OR_CHARGE": "ਬੈਂਕ ਫੀਸ ਜਾਂ ਚਾਰਜ",
    "OTHER_FLAGGED": "ਹੋਰ ਜਾਂਚ ਵਾਲੀ ਐਂਟਰੀ",
}


def classify_transaction(description: str) -> str:
    text = str(description)[:MAX_DESCRIPTION_CHARS]
    for category, pattern in CATEGORY_RULES:
        if pattern.search(text):
            return category
    return "OTHER_FLAGGED"


def select_flagged(df: pd.DataFrame) -> pd.DataFrame:
    mask = df["Description"].str.contains(FLAG_PATTERN, na=False)
    flagged = df.loc[mask].copy()
    if len(flagged) > MAX_FLAGGED_ROWS:
        raise StatementError(
            f"{MAX_FLAGGED_ROWS} ਤੋਂ ਵੱਧ flagged entries ਹਨ। ਛੋਟੀ date range ਵਾਲੀ statement ਵਰਤੋ।"
        )
    if not flagged.empty:
        flagged["Category"] = flagged["Description"].map(classify_transaction)
    return flagged


def make_ai_aggregate(flagged: pd.DataFrame) -> list[dict[str, object]]:
    """Build only fixed category names and counts. Never add dates, amounts or text."""
    counts = Counter(flagged["Category"].tolist())
    allowed = set(CATEGORY_PUNJABI)
    return [
        {"category": name, "count": int(count)}
        for name, count in sorted(counts.items())
        if name in allowed
    ]


# ---------------------------------------------------------------------------
# Optional Hugging Face inference
# ---------------------------------------------------------------------------
SYSTEM_RULES = """You are Bank Guard AI, a cautious financial-information assistant.
You receive only a JSON list of fixed transaction category labels and counts.
These counts are automated flags, NOT proof of fraud, unauthorized activity,
or refund eligibility. Do not invent RBI rules, legal deadlines, bank policies,
amounts, account details, dates, names, or transaction identifiers. Do not ask
for personal or banking information. Explain the categories in Punjabi and
write a general English complaint email template with placeholders. Ask the
bank to verify the charges and applicable tariff/mandate. Use these exact
section markers:
###PUNJABI###
Punjabi explanation
###EMAIL###
General English complaint email
"""


def ask_llm_aggregate(aggregate: list[dict[str, object]]) -> Optional[str]:
    if _HF_CLIENT is None:
        return None
    if not _LLM_SEMAPHORE.acquire(blocking=False):
        return None

    try:
        safe_payload = json.dumps(aggregate, ensure_ascii=True, separators=(",", ":"))
        result = _HF_CLIENT.chat_completion(
            messages=[
                {"role": "system", "content": SYSTEM_RULES},
                {"role": "user", "content": "Explain these aggregate category counts only:\n" + safe_payload},
            ],
            max_tokens=HF_MAX_TOKENS,
            temperature=0.1,
        )
        if not result.choices:
            return None
        content = result.choices[0].message.content
        if not isinstance(content, str) or not content.strip():
            return None
        return content[:8_000]
    except Exception as exc:
        logger.warning("Hugging Face inference failed: %s", type(exc).__name__)
        return None
    finally:
        _LLM_SEMAPHORE.release()


def split_sections(text: str) -> tuple[str, str]:
    if "###EMAIL###" not in text:
        return text[:5_000].strip(), ""
    before, after = text.split("###EMAIL###", 1)
    punjabi = before.replace("###PUNJABI###", "").strip()
    return punjabi[:5_000], after.strip()[:5_000]


def build_local_report(aggregate: list[dict[str, object]]) -> tuple[str, str]:
    if not aggregate:
        return "ਕੋਈ flagged category ਨਹੀਂ ਮਿਲੀ।", ""

    lines = ["ਪੰਜਾਬੀ ਵਿਸ਼ਲੇਸ਼ਣ", ""]
    for item in aggregate:
        name = str(item["category"])
        count = int(item["count"])
        lines.append(f"- {CATEGORY_PUNJABI.get(name, 'ਹੋਰ ਜਾਂਚ ਵਾਲੀ ਐਂਟਰੀ')}: {count}")
    lines.extend(
        [
            "",
            "ਇਹ ਸਿਰਫ਼ keyword-based flags ਹਨ; ਇਹ ਆਪਣੇ ਆਪ ਵਿੱਚ fraud ਜਾਂ ਗਲਤ ਕਟੌਤੀ ਦਾ ਸਬੂਤ ਨਹੀਂ।",
            "ਬੈਂਕ ਤੋਂ charge ਦਾ ਕਾਰਨ, ਲਾਗੂ tariff ਅਤੇ mandate/consent ਦੀ ਪੁਸ਼ਟੀ ਲਵੋ।",
            "",
            "ENGLISH COMPLAINT EMAIL TEMPLATE",
            "Subject: Request to review debit charges in my account",
            "",
            "Dear Branch Manager,",
            "Please review the debit entries I have identified in my bank statement.",
            "Kindly confirm the description, applicable tariff, and any mandate or consent",
            "associated with these entries. If any debit is found to be incorrect or not",
            "authorized, please explain the dispute and reversal process under the applicable",
            "bank terms and regulatory directions.",
            "",
            "Regards,",
            "[Your name]",
            "[Last four digits of account number, only if the bank requires it]",
        ]
    )
    return "\n".join(lines), "\n".join(lines[: max(2, len(aggregate) + 2)])


# ---------------------------------------------------------------------------
# Natural-voice Punjabi TTS (edge-tts first, gTTS as fallback)
# NOTE: unlike eSpeak, these engines send the text to an online service.
# The text passed here is only the short report/alert sentence (category labels
# and counts, or a fixed SMS verdict) - never raw statement rows or SMS content.
# ---------------------------------------------------------------------------
def _run_with_timeout(fn, timeout: int):
    """Run fn in a worker thread so it has its own event loop and a hard time limit."""
    pool = ThreadPoolExecutor(max_workers=1)
    try:
        return pool.submit(fn).result(timeout=timeout)
    finally:
        pool.shutdown(wait=False)


def _tts_edge(text: str, mp3_path: str) -> None:
    import edge_tts  # type: ignore

    async def _go():
        await edge_tts.Communicate(text, TTS_EDGE_VOICE).save(mp3_path)

    asyncio.run(_go())


def _tts_gtts(text: str, mp3_path: str) -> None:
    from gtts import gTTS  # type: ignore

    gTTS(text=text, lang=TTS_LANG).save(mp3_path)


def text_to_punjabi_audio_offline(text: str):
    """Return an in-memory (sample_rate, ndarray) tuple; remove the temporary files.

    (Function name kept so the rest of the app is unchanged.)
    """
    if not FFMPEG_BIN or not text:
        return None

    clean = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", str(text))
    clean = re.sub(r"[#*`_]", "", clean)[:MAX_AUDIO_TEXT_CHARS]
    cut = max(clean.rfind("।"), clean.rfind("."))
    if cut > 150:
        clean = clean[: cut + 1]
    if not clean.strip():
        return None

    fd, mp3_path = tempfile.mkstemp(prefix="bankguard_tts_", suffix=".mp3")
    os.close(fd)
    fd, wav_path = tempfile.mkstemp(prefix="bankguard_tts_", suffix=".wav")
    os.close(fd)
    try:
        made = False
        for engine in (_tts_edge, _tts_gtts):
            try:
                _run_with_timeout(lambda e=engine: e(clean, mp3_path), AUDIO_TIMEOUT_SECONDS)
                if os.path.getsize(mp3_path) > 0:
                    made = True
                    break
            except Exception as exc:  # engine missing, offline, or voice unavailable
                logger.warning("TTS engine %s failed: %s", engine.__name__, type(exc).__name__)
        if not made:
            return None

        subprocess.run(
            [FFMPEG_BIN, "-y", "-loglevel", "error", "-i", mp3_path,
             "-ac", "1", "-ar", "24000", "-sample_fmt", "s16", wav_path],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=AUDIO_TIMEOUT_SECONDS,
            shell=False,
            close_fds=True,
        )

        with wave.open(wav_path, "rb") as wav:
            sample_rate = wav.getframerate()
            channels = wav.getnchannels()
            sample_width = wav.getsampwidth()
            frames = wav.readframes(wav.getnframes())

        dtype_by_width = {1: np.uint8, 2: np.int16, 4: np.int32}
        dtype = dtype_by_width.get(sample_width)
        if dtype is None:
            return None

        samples = np.frombuffer(frames, dtype=dtype).copy()
        if channels > 1:
            samples = samples.reshape(-1, channels).mean(axis=1).astype(np.int16)
        return sample_rate, samples

    except (subprocess.TimeoutExpired, subprocess.CalledProcessError, OSError, wave.Error, ValueError) as exc:
        logger.warning("Natural TTS failed: %s", type(exc).__name__)
        return None
    finally:
        for path in (mp3_path, wav_path):
            try:
                os.remove(path)
            except OSError:
                pass


# ---------------------------------------------------------------------------
# Tab 2 Workflow: Hybrid SMS Fraud Detection (India Rules + DistilBERT)
# ---------------------------------------------------------------------------
def run_sms_guard(sms_text: str, use_voice: bool, request: gr.Request = None):
    sid = _session_id(request)
    if not check_rate_limit(sid):
        return "Rate limit reached. ਕੁਝ ਸਮੇਂ ਬਾਅਦ ਦੁਬਾਰਾ ਕੋਸ਼ਿਸ਼ ਕਰੋ।", None

    text = str(sms_text or "").strip()[:MAX_DESCRIPTION_CHARS]
    if not text:
        return "ਕਿਰਪਾ ਕਰਕੇ ਜਾਂਚ ਲਈ SMS ਟੈਕਸਟ ਪੇਸਟ ਕਰੋ।", None

    text_lower = text.lower()

    # These are warning indicators, not proof that a message is fraudulent.
    danger_words = [
        "http", "bit.ly", "tinyurl", "kyc", "blocked",
        "suspended", "won", "prize", "lottery", "claim"
    ]
    has_danger = any(word in text_lower for word in danger_words)

    # A bank-alert-like format does not authenticate the sender.
    is_bank_alert_pattern = (
        bool(re.search(r"(rs\.?|inr)\s*[\d,]+", text_lower))
        and any(
            word in text_lower
            for word in ["debited", "credited", "upi", "a/c", "acct"]
        )
    )

    tts_msg = ""

    # Suspicious indicators should never be overridden by a low model score.
    if has_danger:
        result = (
            "⚠️ ਸ਼ੱਕੀ ਸੰਕੇਤ ਮਿਲੇ: SMS ਵਿੱਚ ਖਤਰੇ ਵਾਲੇ ਸ਼ਬਦ ਜਾਂ ਲਿੰਕ ਹਨ। "
            "ਇਸ ਨੂੰ ਸੁਰੱਖਿਅਤ ਨਾ ਮੰਨੋ; ਲਿੰਕ ਨਾ ਖੋਲ੍ਹੋ ਅਤੇ OTP/PIN ਸਾਂਝਾ ਨਾ ਕਰੋ।"
        )
        tts_msg = "ਸਾਵਧਾਨ! ਇਸ ਮੈਸੇਜ ਵਿੱਚ ਸ਼ੱਕੀ ਸੰਕੇਤ ਹਨ। ਲਿੰਕ ਨਾ ਖੋਲ੍ਹੋ ਅਤੇ ਓ ਟੀ ਪੀ ਸਾਂਝਾ ਨਾ ਕਰੋ।"

    elif _SMS_MODEL is None or _SMS_TOKENIZER is None:
        if is_bank_alert_pattern:
            result = (
                "ℹ️ ਬੈਂਕ ਅਲਰਟ ਵਰਗਾ ਪੈਟਰਨ ਮਿਲਿਆ ਹੈ, ਪਰ ਭੇਜਣ ਵਾਲੇ ਦੀ "
                "ਅਸਲੀਅਤ ਦੀ ਪੁਸ਼ਟੀ ਨਹੀਂ ਹੋਈ। Local DistilBERT ਮਾਡਲ ਲੋਡ ਨਹੀਂ ਹੈ।"
            )
        else:
            result = (
                "⚠️ Local DistilBERT ਮਾਡਲ ਲੋਡ ਨਹੀਂ ਹੋਇਆ। "
                "ਇਸ SMS ਨੂੰ Safe ਜਾਂ Fraud ਵਜੋਂ ਵਰਗੀਕ੍ਰਿਤ ਨਹੀਂ ਕੀਤਾ ਜਾ ਸਕਦਾ।"
            )
        tts_msg = "ਮਾਡਲ ਉਪਲਬਧ ਨਹੀਂ ਹੈ। ਮੈਸੇਜ ਦੀ ਪੁਸ਼ਟੀ ਨਹੀਂ ਹੋ ਸਕੀ।"

    else:
        fraud_index = _get_fraud_label_index()

        if fraud_index is None:
            result = (
                "⚠️ ਮਾਡਲ ਦੇ Fraud/Legitimate labels ਸਪੱਸ਼ਟ ਨਹੀਂ ਹਨ। "
                "Training label mapping ਦੀ ਪੁਸ਼ਟੀ ਹੋਣ ਤੱਕ ਨਤੀਜਾ ਨਹੀਂ ਦਿੱਤਾ ਜਾ ਸਕਦਾ।"
            )
            tts_msg = "ਮਾਡਲ ਦੇ ਲੇਬਲ ਸਪੱਸ਼ਟ ਨਹੀਂ ਹਨ। ਨਤੀਜੇ ਦੀ ਪੁਸ਼ਟੀ ਨਹੀਂ ਹੋ ਸਕੀ।"

        else:
            try:
                inputs = _SMS_TOKENIZER(
                    text,
                    return_tensors="pt",
                    truncation=True,
                    max_length=128,
                )

                with torch.no_grad():
                    outputs = _SMS_MODEL(**inputs)
                    probs = F.softmax(outputs.logits, dim=-1)

                if probs.ndim != 2 or fraud_index >= probs.shape[1]:
                    raise ValueError("Fraud label index does not match model output size")

                # This is a model score, not calibrated real-world certainty.
                fraud_score = float(probs[0][fraud_index].item()) * 100.0
                if not math.isfinite(fraud_score):
                    raise ValueError("Model returned a non-finite score")

                if fraud_score >= 50.0:
                    result = (
                        f"🚨 ਸੰਭਾਵੀ Fraud: ਮਾਡਲ score {fraud_score:.2f}% ਹੈ। "
                        "ਭੇਜਣ ਵਾਲੇ ਦੀ ਵੱਖਰੇ ਤਰੀਕੇ ਨਾਲ ਪੁਸ਼ਟੀ ਕਰੋ; ਲਿੰਕ ਨਾ ਖੋਲ੍ਹੋ "
                        "ਅਤੇ OTP/PIN ਸਾਂਝਾ ਨਾ ਕਰੋ।"
                    )
                    tts_msg = "ਸਾਵਧਾਨ! ਮਾਡਲ ਨੇ ਇਸ ਮੈਸੇਜ ਵਿੱਚ ਠੱਗੀ ਦੇ ਸੰਕੇਤ ਪਾਏ ਹਨ।"
                else:
                    result = (
                        f"ℹ️ ਮਾਡਲ ਨੇ Fraud ਦੇ ਘੱਟ ਸੰਕੇਤ ਪਾਏ। "
                        f"ਮਾਡਲ score: {fraud_score:.2f}%. "
                        "ਇਹ Safe ਹੋਣ ਦੀ ਗਾਰੰਟੀ ਨਹੀਂ ਹੈ; ਭੇਜਣ ਵਾਲੇ ਦੀ ਪੁਸ਼ਟੀ ਕਰੋ।"
                    )
                    if is_bank_alert_pattern:
                        result += (
                            " ਬੈਂਕ ਅਲਰਟ ਵਰਗਾ format ਹੈ, ਪਰ sender authenticate ਨਹੀਂ ਹੋਇਆ।"
                        )
                    tts_msg = (
                        "ਮਾਡਲ ਨੇ ਠੱਗੀ ਦੇ ਘੱਟ ਸੰਕੇਤ ਪਾਏ ਹਨ, "
                        "ਪਰ ਮੈਸੇਜ ਦੀ ਅਸਲੀਅਤ ਦੀ ਪੁਸ਼ਟੀ ਕਰੋ।"
                    )

            except Exception as exc:
                logger.exception("SMS model prediction failed: %s", type(exc).__name__)
                result = (
                    "⚠️ SMS ਮਾਡਲ ਤੋਂ ਨਤੀਜਾ ਨਹੀਂ ਮਿਲ ਸਕਿਆ। "
                    "ਕਿਰਪਾ ਕਰਕੇ ਬਾਅਦ ਵਿੱਚ ਦੁਬਾਰਾ ਕੋਸ਼ਿਸ਼ ਕਰੋ।"
                )
                tts_msg = "SMS ਦੀ ਜਾਂਚ ਪੂਰੀ ਨਹੀਂ ਹੋ ਸਕੀ।"

    audio = (
        text_to_punjabi_audio_offline(tts_msg)
        if (use_voice and tts_msg)
        else None
    )
    return result, audio


# ---------------------------------------------------------------------------
# Tab 1 Workflow: Bank Statement Audit
# ---------------------------------------------------------------------------
def run_bank_guard(
    uploaded_bytes,
    use_ai: bool,
    use_voice: bool,
    request: gr.Request = None,
):
    sid = _session_id(request)
    if not check_rate_limit(sid):
        return (
            "Rate limit reached. ਕੁਝ ਸਮੇਂ ਬਾਅਦ ਦੁਬਾਰਾ ਕੋਸ਼ਿਸ਼ ਕਰੋ।",
            pd.DataFrame(columns=["Date", "Category", "Debit"]),
            "",
            None,
        )

    try:
        transactions = extract_transactions(uploaded_bytes)

        flagged = select_flagged(transactions)
        if flagged.empty:
            empty = pd.DataFrame(columns=["Date", "Category", "Debit"])
            return (
                "ਕੋਈ matching charge keyword ਨਹੀਂ ਮਿਲਿਆ। ਇਹ fraud-free ਹੋਣ ਦੀ guarantee ਨਹੀਂ।",
                empty,
                "ਕੋਈ flagged entry ਨਹੀਂ ਮਿਲੀ।",
                None,
            )

        total = float(flagged["Debit"].sum())
        aggregate = make_ai_aggregate(flagged)

        display_table = flagged[["Date", "Category", "Debit"]].copy()
        display_table["Category"] = display_table["Category"].map(
            lambda value: CATEGORY_PUNJABI.get(value, "ਹੋਰ ਜਾਂਚ ਵਾਲੀ ਐਂਟਰੀ")
        )

        report_text, tts_text = build_local_report(aggregate)
        ai_note = ""
        if use_ai:
            if _HF_CLIENT is None:
                ai_note = "\n\n[AI ਵਰਤਿਆ ਨਹੀਂ ਗਿਆ: HF_TOKEN configured ਨਹੀਂ। Local report ਦਿੱਤੀ ਗਈ ਹੈ.]"
            else:
                ai_response = ask_llm_aggregate(aggregate)
                if ai_response:
                    punjabi, email = split_sections(ai_response)
                    if punjabi or email:
                        report_text = (
                            "ਪੰਜਾਬੀ ਵਿਸ਼ਲੇਸ਼ਣ\n" + (punjabi or "ਉਪਲਬਧ ਨਹੀਂ")
                            + "\n\nENGLISH EMAIL TEMPLATE\n" + (email or "ਉਪਲਬਧ ਨਹੀਂ")
                        )
                        tts_text = punjabi
                    else:
                        ai_note = "\n\n[AI response ਦਾ format ਪਛਾਣਿਆ ਨਹੀਂ ਗਿਆ; local report ਦਿੱਤੀ ਗਈ ਹੈ.]"
                else:
                    ai_note = "\n\n[AI service ਉਪਲਬਧ ਨਹੀਂ; local report ਦਿੱਤੀ ਗਈ ਹੈ.]"

        report_text += ai_note
        audio = text_to_punjabi_audio_offline(tts_text) if use_voice else None

        status = (
            f"Flagged entries: {len(flagged)} | "
            f"Net amount in selected Debit column: ₹{total:,.2f} | "
            "ਇਹ automated flags ਹਨ, fraud ਦਾ ਪੱਕਾ ਸਬੂਤ ਨਹੀਂ।"
        )
        return status, display_table, report_text, audio

    except StatementError as exc:
        return (
            str(exc),
            pd.DataFrame(columns=["Date", "Category", "Debit"]),
            "",
            None,
        )
    except Exception as exc:
        logger.error("Unexpected Bank Guard error: %s", type(exc).__name__)
        return (
            "ਅਣਉਮੀਦੀ ਗਲਤੀ ਆਈ। File format ਅਤੇ server logs ਚੈੱਕ ਕਰੋ।",
            pd.DataFrame(columns=["Date", "Category", "Debit"]),
            "",
            None,
        )
    finally:
        uploaded_bytes = None


# ---------------------------------------------------------------------------
# Gradio UI (Both Features Integrated)
# ---------------------------------------------------------------------------
with gr.Blocks(
    title=APP_TITLE,
    analytics_enabled=False,
    delete_cache=(60, 180),
) as demo:
    gr.Markdown(
        "# 🛡️ Bank Guard AI\n"
        "**Privacy-first prototype:** statement parsing, SMS fraud detection, and classification stay local. "
        "External AI is optional and OFF by default."
    )
    gr.Markdown(
        "⚠️ **Prototype notice:** Automated flags are not proof of fraud or refund eligibility."
    )

    with gr.Tabs():
        # TAB 1: Bank Statement Audit
        with gr.Tab("📄 ਬੈਂਕ ਸਟੇਟਮੈਂਟ ਜਾਂਚ (Statement Audit)"):
            file_in = gr.File(
                label="ਬੈਂਕ ਸਟੇਟਮੈਂਟ (.pdf / .csv, max 10 MB)",
                file_types=[".pdf", ".csv"],
                file_count="single",
                type="binary",
            )
            ai_opt_in = gr.Checkbox(
                label=(
                    "ਮੈਂ ਸਹਿਮਤ ਹਾਂ: ਸਿਰਫ਼ aggregate category counts external Hugging Face AI ਨੂੰ ਭੇਜੇ ਜਾਣ। "
                    "Dates, descriptions, account details ਅਤੇ amounts ਨਹੀਂ ਭੇਜੇ ਜਾਣਗੇ।"
                ),
                value=False,
            )
            voice_chk = gr.Checkbox(label="ਆਫਲਾਈਨ ਪੰਜਾਬੀ ਆਵਾਜ਼ ਬਣਾਓ (eSpeak-NG)", value=False)
            btn = gr.Button("🔍 ਸਟੇਟਮੈਂਟ ਜਾਂਚ ਸ਼ੁਰੂ ਕਰੋ", variant="primary")

            out_sum = gr.Textbox(label="ਸੰਖੇਪ", lines=2, interactive=False)
            out_tab = gr.Dataframe(
                label="ਜਾਂਚ ਲਈ flagged entries (raw description ਲੁਕਾਈ ਗਈ ਹੈ)",
                interactive=False,
            )
            out_ai = gr.Textbox(label="ਵਿਸ਼ਲੇਸ਼ਣ ਅਤੇ email draft", lines=18, interactive=False)
            out_audio = gr.Audio(label="ਪੰਜਾਬੀ ਆਡੀਓ ਰਿਪੋਰਟ", type="numpy")

            btn.click(
                fn=run_bank_guard,
                inputs=[file_in, ai_opt_in, voice_chk],
                outputs=[out_sum, out_tab, out_ai, out_audio],
                concurrency_limit=2,
                api_visibility="private",
                show_progress="minimal",
            )

        # TAB 2: Hybrid SMS Fraud Detector
        with gr.Tab("📩 SMS ਠੱਗੀ ਜਾਂਚ (DistilBERT AI)"):
            sms_in = gr.Textbox(
                label="ਬੈਂਕ ਜਾਂ ਸ਼ੱਕੀ SMS ਪੇਸਟ ਕਰੋ (ਕੋਈ ਡਾਟਾ ਸੇਵ ਨਹੀਂ ਹੁੰਦਾ)",
                lines=4,
                placeholder="ਇੱਥੇ ਬੈਂਕ ਜਾਂ UPI ਵਾਲਾ ਮੈਸੇਜ ਪੇਸਟ ਕਰੋ...",
            )
            sms_voice_chk = gr.Checkbox(label="ਆਫਲਾਈਨ ਪੰਜਾਬੀ ਆਵਾਜ਼ ਬਣਾਓ (eSpeak-NG)", value=False)
            sms_btn = gr.Button("🔍 SMS ਦੀ ਜਾਂਚ ਕਰੋ", variant="primary")
            sms_out = gr.Textbox(label="ਜਾਂਚ ਨਤੀਜਾ", lines=2, interactive=False)
            sms_audio = gr.Audio(label="ਪੰਜਾਬੀ ਆਡੀਓ ਅਲਰਟ", type="numpy")

            sms_btn.click(
                fn=run_sms_guard,
                inputs=[sms_in, sms_voice_chk],
                outputs=[sms_out, sms_audio],
                concurrency_limit=2,
                api_visibility="private",
                show_progress="minimal",
            )

    demo.unload(fn=on_leave)


demo.queue(max_size=10, default_concurrency_limit=2)


def _launch() -> None:
    username = os.getenv("BG_USERNAME")
    password = os.getenv("BG_PASSWORD")
    if bool(username) != bool(password):
        raise RuntimeError("Set both BG_USERNAME and BG_PASSWORD, or neither.")

    auth = (username, password) if username and password else None
    server_name = os.getenv("GRADIO_SERVER_NAME", "0.0.0.0" if SHARE else "127.0.0.1")

    demo.launch(
        share=SHARE,
        debug=False,
        show_error=False,
        max_file_size=MAX_UPLOAD_BYTES,
        max_threads=8,
        server_name=server_name,
        auth=auth,
        enable_monitoring=False,
    )


if __name__ == "__main__":
    _launch()
