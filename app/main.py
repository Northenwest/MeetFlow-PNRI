"""
MeetFlow — AI Meeting Summary (FastAPI, satu file)
==================================================
FastAPI + Supabase + Ollama. Backend, frontend (HTML/CSS/JS), dan konfigurasi ada di file ini.

Persiapan:
    pip install fastapi "uvicorn[standard]" python-multipart supabase ollama pydantic httpx python-dotenv
    pip install sherpa-onnx numpy        # deteksi pembicara offline (tanpa Hugging Face)
    # ffmpeg & ffprobe harus terpasang
    ollama pull <AUDIO_MODEL> ; ollama pull qwen3.5:9b ; ollama pull nomic-embed-text

Konfigurasi: buat file `.env` di folder yang sama (atau set environment variable):
    SUPABASE_URL=https://xxxx.supabase.co
    SUPABASE_PUBLISHABLE_KEY=sb_publishable_...
    SUPABASE_SECRET_KEY=sb_secret_...          # RAHASIA, jangan di-commit
    # opsional: SUPABASE_BUCKET, OLLAMA_HOST, AUDIO_MODEL, CHAT_MODEL, EMBED_MODEL, EMBED_DIM,
    #           SEGMENT_SECONDS, NUM_CTX, SUMMARY_LANGUAGE, AUTO_DIARIZE, MAX_SPEAKERS, DIARIZE_THRESHOLD

Jalankan (simpan sebagai main.py):
    uvicorn main:app --reload --port 8000     # atau: python main.py
Buka http://localhost:8000
"""
from __future__ import annotations

import base64
import datetime as dt
import hashlib
import importlib
import json
import io
import os
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import time
import uuid
import wave
import zipfile
from functools import lru_cache
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Literal, Optional

import httpx
from fastapi import BackgroundTasks, Depends, FastAPI, File, Form, Header, HTTPException, Query, UploadFile
from fastapi.responses import HTMLResponse, Response, StreamingResponse
from ollama import Client as OllamaClient
from pydantic import BaseModel, Field
from supabase import Client, create_client

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # python-dotenv opsional
    pass


# =====================================================================
# KONFIGURASI
# =====================================================================
class C:
    """Semua setting dibaca dari environment / .env."""
    # --- Supabase -----------------------------------------------------------
    SUPABASE_URL = os.getenv("SUPABASE_URL", "")
    SUPABASE_PUBLISHABLE_KEY = os.getenv("SUPABASE_PUBLISHABLE_KEY", "")
    SUPABASE_SECRET_KEY = os.getenv("SUPABASE_SECRET_KEY", "")  # JANGAN dibagikan / di-commit
    BUCKET = os.getenv("SUPABASE_BUCKET", "meeting-audio")

    # --- Ollama -------------------------------------------------------------
    # 0.0.0.0 adalah alamat bind server; untuk klien otomatis diganti 127.0.0.1
    OLLAMA_HOST = os.getenv("OLLAMA_HOST", "0.0.0.0:11434")
    AUDIO_MODEL = os.getenv("AUDIO_MODEL", "nemotron-3.5-bolt:e4b")
    CHAT_MODEL = os.getenv("CHAT_MODEL", "qwen3.5:9b")
    EMBED_MODEL = os.getenv("EMBED_MODEL", "nomic-embed-text")
    EMBED_DIM = int(os.getenv("EMBED_DIM", "768"))  # harus sama dengan vector(768) di SQL

    SEGMENT_SECONDS = int(os.getenv("SEGMENT_SECONDS", "30"))
    # Bila bahasa rapat = Indonesia tetapi hasil ASR terdeteksi berbahasa lain (Inggris/Mandarin/dll.):
    # ulangi dengan instruksi tegas, lalu (jika masih salah) terjemahkan ke Indonesia. 0 = matikan terjemahan.
    ASR_TRANSLATE_FALLBACK = os.getenv("ASR_TRANSLATE_FALLBACK", "1").lower() not in ("0", "false", "no", "off")
    # Deteksi pembicara otomatis (sherpa-onnx, offline, jalan di CPU, tanpa Hugging Face)
    AUTO_DIARIZE = os.getenv("AUTO_DIARIZE", "1").lower() not in ("0", "false", "no", "off")
    MAX_SPEAKERS = int(os.getenv("MAX_SPEAKERS", "8"))  # batas atas saat jumlah pembicara tidak diisi
    # Ambang pemisahan mode otomatis: naikkan (0.6-0.8) jika satu orang terpecah jadi beberapa pembicara,
    # turunkan (0.3-0.45) jika orang berbeda tergabung jadi satu.
    DIARIZE_THRESHOLD = float(os.getenv("DIARIZE_THRESHOLD", "0.5"))
    # Skor keyakinan identifikasi suara di bawah nilai ini dianggap rancu (abu-abu di halaman Transkrip)
    CONFIDENCE_MIN = float(os.getenv("CONFIDENCE_MIN", "0.3"))
    NUM_CTX = int(os.getenv("NUM_CTX", "16384"))
    SUMMARY_LANGUAGE = os.getenv("SUMMARY_LANGUAGE", "Bahasa Indonesia")

    LANGUAGES = {
        "id": "Indonesia",
        "en": "Inggris",
        "ms": "Melayu",
        "ja": "Jepang",
        "zh": "Mandarin",
        "ko": "Korea",
    }
    ITEM_STATUSES = ["open", "in_progress", "done", "cancelled"]


# =====================================================================
# KLIEN
# =====================================================================
def ollama_url() -> str:
    host = C.OLLAMA_HOST.strip()
    if not host.startswith(("http://", "https://")):
        host = "http://" + host
    return host.replace("0.0.0.0", "127.0.0.1")


@lru_cache(maxsize=1)
def get_db() -> Client:
    """Klien backend (secret key, melewati RLS). Semua query WAJIB difilter user_id."""
    if not C.SUPABASE_URL or not C.SUPABASE_SECRET_KEY:
        raise RuntimeError("SUPABASE_URL / SUPABASE_SECRET_KEY belum diisi. Salin .env.example menjadi .env.")
    return create_client(C.SUPABASE_URL, C.SUPABASE_SECRET_KEY)


def new_auth_client() -> Client:
    """Klien auth baru per-permintaan login (sesi user tidak boleh tercampur)."""
    if not C.SUPABASE_URL or not C.SUPABASE_PUBLISHABLE_KEY:
        raise RuntimeError("SUPABASE_URL / SUPABASE_PUBLISHABLE_KEY belum diisi. Salin .env.example menjadi .env.")
    return create_client(C.SUPABASE_URL, C.SUPABASE_PUBLISHABLE_KEY)


@lru_cache(maxsize=1)
def get_ollama() -> OllamaClient:
    return OllamaClient(host=ollama_url(), timeout=900)


# =====================================================================
# UTILITAS
# =====================================================================
def fmt_time(sec) -> str:
    if sec is None:
        return ""
    sec = int(sec)
    h, r = divmod(sec, 3600)
    m, s = divmod(r, 60)
    return f"{h:d}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def strip_think(text: str) -> str:
    return re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()


def safe_name(name: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]", "_", name)[:80] or "audio"


def insert_batches(table: str, rows: list[dict], size: int = 100) -> None:
    for i in range(0, len(rows), size):
        get_db().table(table).insert(rows[i:i + size]).execute()


def in_chunks(table: str, select: str, col: str, ids: list[str], size: int = 100, extra=None) -> list[dict]:
    """SELECT ... WHERE col IN (ids) dalam potongan agar URL tidak kepanjangan."""
    out: list[dict] = []
    for i in range(0, len(ids), size):
        q = get_db().table(table).select(select).in_(col, ids[i:i + size])
        if extra:
            q = extra(q)
        out.extend(q.execute().data)
    return out


# ---- cache singkat + paralel: mengurangi bolak-balik ke Supabase (sumber utama halaman terasa lambat) ----
_CACHE: dict = {}
_CACHE_LOCK = threading.Lock()
_CACHE_GEN = 0  # naik setiap data berubah, agar query lama tidak menimpa cache dengan data basi
_POOL = ThreadPoolExecutor(max_workers=8, thread_name_prefix="par")


def _cached(key, ttl: float, fn):
    now = time.time()
    with _CACHE_LOCK:
        hit = _CACHE.get(key)
        gen = _CACHE_GEN
    if hit and hit[0] > now:
        return hit[1]
    val = fn()
    with _CACHE_LOCK:
        if len(_CACHE) > 400:
            _CACHE.clear()
        if gen == _CACHE_GEN:
            _CACHE[key] = (now + ttl, val)
    return val


def bust_cache() -> None:
    """Panggil setiap kali data rapat/ringkasan/tugas berubah agar tampilan selalu segar."""
    global _CACHE_GEN
    with _CACHE_LOCK:
        _CACHE_GEN += 1
        _CACHE.clear()


def _par(*fns):
    """Jalankan beberapa query independen bersamaan, hasil berurutan sesuai argumen."""
    futs = [_POOL.submit(f) for f in fns]
    return [f.result() for f in futs]


# Proses berat di latar belakang (ffmpeg, diarization) dijalankan berprioritas rendah agar website tetap lancar.
def _lowprio_kwargs() -> dict:
    if os.name == "nt":
        return {"creationflags": 0x00004000}  # BELOW_NORMAL_PRIORITY_CLASS
    return {"preexec_fn": lambda: os.nice(10)}


def _run_low(*args, **kwargs):
    return subprocess.run(*args, **{**_lowprio_kwargs(), **kwargs})


def parse_dt(s) -> Optional[dt.datetime]:
    if not s:
        return None
    try:
        return dt.datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except ValueError:
        return None


def meeting_day(m: dict) -> Optional[dt.date]:
    d = parse_dt(m.get("meeting_date")) or parse_dt(m.get("created_at"))
    return d.date() if d else None


# =====================================================================
# MODEL PYDANTIC UNTUK OUTPUT TERSTRUKTUR
# =====================================================================
class ActionItemModel(BaseModel):
    task: str
    assignee: Optional[str] = None
    due_date: Optional[str] = Field(None, description="Format YYYY-MM-DD, null jika tidak disebut")
    priority: str = Field("medium", description="low | medium | high")


class SummaryModel(BaseModel):
    summary: str
    key_points: list[str]
    decisions: list[str]
    topics: list[str]
    action_items: list[ActionItemModel]


# =====================================================================
# OLLAMA: LLM, AUDIO, EMBEDDING
# =====================================================================
def llm_chat(messages: list[dict], fmt=None, stream: bool = False):
    kwargs = dict(
        model=C.CHAT_MODEL,
        messages=messages,
        options={"num_ctx": C.NUM_CTX, "temperature": 0.2},
        stream=stream,
    )
    if fmt is not None:
        kwargs["format"] = fmt
    client = get_ollama()
    try:
        return client.chat(think=False, **kwargs)
    except TypeError:  # ollama-python versi lama belum punya parameter think
        return client.chat(**kwargs)


def embed_texts(texts: list[str]) -> list[list[float]]:
    out: list[list[float]] = []
    for i in range(0, len(texts), 16):
        res = get_ollama().embed(model=C.EMBED_MODEL, input=texts[i:i + 16])
        out.extend(res["embeddings"] if isinstance(res, dict) else res.embeddings)
    if out and len(out[0]) != C.EMBED_DIM:
        raise ValueError(
            f"Dimensi embedding {len(out[0])} tidak sama dengan EMBED_DIM={C.EMBED_DIM}. "
            "Sesuaikan vector(...) di SQL dan variabel EMBED_DIM."
        )
    return out


def ffprobe_duration(path: Path) -> float:
    r = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration",
         "-of", "default=noprint_wrappers=1:nokey=1", str(path)],
        capture_output=True, text=True,
    )
    try:
        return float(r.stdout.strip())
    except ValueError:
        return 0.0


def split_audio(src: Path, out_dir: Path, seconds: int) -> list[Path]:
    """Konversi ke WAV mono 16 kHz lalu potong per `seconds` detik (video juga didukung: -vn)."""
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg tidak ditemukan. Pasang ffmpeg lalu jalankan ulang.")
    try:
        _run_low(
            ["ffmpeg", "-y", "-i", str(src), "-vn", "-ac", "1", "-ar", "16000",
             "-c:a", "pcm_s16le", "-f", "segment", "-segment_time", str(seconds),
             str(out_dir / "seg_%05d.wav")],
            check=True, capture_output=True,
        )
    except subprocess.CalledProcessError as e:
        tail = (e.stderr or b"").decode(errors="ignore")[-300:]
        raise RuntimeError(f"ffmpeg gagal membaca file: {tail}") from e
    return sorted(out_dir.glob("seg_*.wav"))


def compress_for_storage(data: bytes, name: str) -> tuple[bytes, str, str]:
    """Kecilkan audio (mono, 16 kHz, MP3 48 kbps ≈ 21 MB/jam) agar muat di batas ukuran Supabase Storage.
    Video otomatis menjadi audio saja. Jika ffmpeg gagal, kembalikan data asli."""
    if not shutil.which("ffmpeg"):
        return data, name, "application/octet-stream"
    with tempfile.TemporaryDirectory() as td:
        src, dst = Path(td) / ("in_" + safe_name(name)), Path(td) / "out.mp3"
        src.write_bytes(data)
        r = _run_low(["ffmpeg", "-y", "-i", str(src), "-vn", "-ac", "1", "-ar", "16000",
                            "-c:a", "libmp3lame", "-b:a", "48k", str(dst)], capture_output=True)
        if r.returncode != 0 or not dst.exists() or dst.stat().st_size == 0:
            return data, name, "application/octet-stream"
        return dst.read_bytes(), Path(safe_name(name)).stem + ".mp3", "audio/mpeg"


_ASR_DEBUG: dict = {}  # respons Ollama terakhir, untuk diagnosis jika transkrip kosong


# Nama bahasa (Inggris, untuk instruksi ke model audio) dan prompt pemandu dalam bahasa target.
_ASR_LANG_EN = {"id": "Indonesian", "en": "English", "ms": "Malay", "ja": "Japanese", "zh": "Chinese", "ko": "Korean"}
_ASR_PROMPTS = {
    "id": "Berikut transkrip percakapan rapat dalam Bahasa Indonesia.",
    "ms": "Berikut ialah transkrip perbualan mesyuarat dalam Bahasa Melayu.",
}
_ASR_STATS = {"retried": 0, "translated": 0}  # jumlah segmen yang dikoreksi bahasanya (untuk log)

_ID_WORDS = set("""yang dan di ke dari ini itu untuk dengan tidak akan pada adalah saya kita kami anda dia mereka bisa sudah
belum ada juga atau tapi tetapi karena jadi nanti kalau sama apa gimana bagaimana kenapa gak nggak ya iya oke sih deh dong
lah kan aja saja lagi banyak sekali masih harus mau udah bukan nah terus kemudian sebelum setelah dalam oleh agar supaya
punya bapak ibu rapat tolong silakan terima kasih sampai kapan siapa mana dulu lalu cuma hanya semua""".split())
_EN_WORDS = set("""the and is are was were to of in that this it for with on as you we they have has had be not but or so just
what yeah okay well like about would can will do does did there their then them from at by my your our me if when which who
how all thank thanks please right going""".split())


def _wrong_language(text: str, language: str) -> bool:
    """True jika bahasa Indonesia diharapkan tetapi teks jelas berbahasa/aksara lain."""
    if language != "id" or not text.strip():
        return False
    letters = [c for c in text if c.isalpha()]
    if not letters:
        return False
    if sum(1 for c in letters if ord(c) > 0x024F) / len(letters) > 0.3:  # CJK, Kiril, Arab, dst.
        return True
    words = re.findall(r"[a-zA-Z']+", text.lower())
    if len(words) < 3:
        return False
    idc = sum(w in _ID_WORDS for w in words)
    enc = sum(w in _EN_WORDS for w in words)
    return enc >= 2 and enc >= 0.25 * len(words) and enc > 1.5 * idc


def _asr_endpoint(path: Path, wav: bytes, language: str) -> str:
    """Jalur 1: endpoint OpenAI-compatible Ollama (file WAV). Bahasa dipaksa lewat `language` + `prompt`."""
    url = f"{ollama_url()}/v1/audio/transcriptions"
    prompt = _ASR_PROMPTS.get(language)

    def call(with_language: bool, with_prompt: bool) -> httpx.Response:
        data = {"model": C.AUDIO_MODEL, "response_format": "json", "temperature": "0"}
        if with_language:
            data["language"] = language
        if with_prompt and prompt:
            data["prompt"] = prompt
        return httpx.post(url, data=data, files={"file": (path.name, wav, "audio/wav")}, timeout=900)

    r = call(True, True)
    if r.status_code == 400 and prompt:  # sebagian versi menolak field prompt
        r = call(True, False)
    if r.status_code == 400:  # sebagian versi menolak field language; coba tanpa itu
        r = call(False, False)
    _ASR_DEBUG["endpoint /v1/audio/transcriptions"] = f"HTTP {r.status_code}: {r.text[:400]}"
    if r.status_code != 200:
        return ""
    try:
        return strip_think(r.json().get("text", ""))
    except ValueError:
        return strip_think(r.text)


def _asr_chat(wav: bytes, language: str = "id") -> str:
    """Jalur 2 (cadangan & koreksi bahasa): /api/chat dengan think=false dan instruksi bahasa yang tegas."""
    lang = _ASR_LANG_EN.get(language, "the original language")
    payload = {
        "model": C.AUDIO_MODEL,
        "stream": False,
        "think": False,
        "options": {"temperature": 0},
        "messages": [{
            "role": "user",
            "content": (f"Transcribe this audio exactly as spoken. The speakers are talking in {lang}. "
                        f"Write the transcript in {lang} only; do not translate and do not switch to another language. "
                        "Output only the spoken words."),
            "images": [base64.b64encode(wav).decode()],
        }],
    }
    r = httpx.post(f"{ollama_url()}/api/chat", json=payload, timeout=900)
    _ASR_DEBUG["fallback /api/chat"] = f"HTTP {r.status_code}: {r.text[:400]}"
    if r.status_code != 200:
        return ""
    return strip_think(r.json().get("message", {}).get("content", ""))


def _translate_to_id(text: str) -> str:
    """Pilihan terakhir: terjemahkan hasil ASR yang salah bahasa ke Bahasa Indonesia (pakai CHAT_MODEL)."""
    try:
        res = llm_chat([
            {"role": "system", "content": "Kamu penerjemah. Terjemahkan teks transkrip percakapan rapat berikut ke "
                                          "Bahasa Indonesia yang natural dan setia pada isi. Jangan menambah atau "
                                          "mengomentari. Keluarkan HANYA hasil terjemahannya."},
            {"role": "user", "content": text},
        ])
        out = strip_think(res.message.content).strip()
        return out or text
    except Exception:
        return text


def transcribe_wav(path: Path, language: str) -> str:
    wav = path.read_bytes()
    used_chat = False
    text = _asr_endpoint(path, wav, language)
    if not text.strip():
        text, used_chat = _asr_chat(wav, language), True
    if _wrong_language(text, language):  # mis. ucapan Indonesia keluar sebagai Inggris/Mandarin
        _ASR_STATS["retried"] += 1
        if not used_chat:
            alt = _asr_chat(wav, language)
            if alt.strip() and not _wrong_language(alt, language):
                return alt
            text = alt if alt.strip() else text
        if _wrong_language(text, language) and C.ASR_TRANSLATE_FALLBACK:
            _ASR_STATS["translated"] += 1
            text = _translate_to_id(text)
    return text


def transcribe_audio(data: bytes, filename: str, language: str, on_progress=None, turns=None):
    """Return (segments, total_duration_seconds).

    turns=None  : potong tetap per SEGMENT_SECONDS (tanpa label pembicara).
    turns=[...] : hasil diarize(); tiap giliran bicara ditranskripsi sendiri sehingga setiap segmen
                  hanya berisi SATU pembicara dan labelnya langsung akurat."""
    _ASR_DEBUG.clear()
    _ASR_STATS.update(retried=0, translated=0)
    suffix = Path(filename).suffix or ".audio"
    segments: list[dict] = []
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        src = tmp_dir / f"input{suffix}"
        src.write_bytes(data)
        if turns:
            samples = _decode_pcm(src)
            pieces = []
            for a, b, who in turns:
                for pa, pb, smp in _cut_turn(samples, a, b, C.SEGMENT_SECONDS):
                    if pb - pa >= 0.3:
                        pieces.append((who, pa, pb, smp))
            for i, (who, pa, pb, smp) in enumerate(pieces):
                wav_path = tmp_dir / f"turn_{i:05d}.wav"
                _write_wav(wav_path, smp)
                text = transcribe_wav(wav_path, language)
                wav_path.unlink(missing_ok=True)
                if text and text.strip().lower() not in ("[silence]", "silence"):
                    segments.append({
                        "segment_index": len(segments),
                        "start_sec": round(pa, 2),
                        "end_sec": round(pb, 2),
                        "speaker": f"Peserta {who}",
                        "text": text.strip(),
                    })
                if on_progress:
                    on_progress(i + 1, len(pieces))
            cursor = len(samples) / _SR
            try:  # tiap segmen = satu giliran; label angka diambil dari "Peserta N"
                own = [(s_["start_sec"], s_["end_sec"], int(s_["speaker"].split()[-1])) for s_ in segments]
                scored = annotate_segments(samples, own, segments)
                for s_ in segments:
                    s_.update(scored.get(s_["segment_index"], {}))
            except Exception as e:  # skor bersifat tambahan; transkrip tetap disimpan
                print(f"[skor suara] dilewati: {e}")
        else:
            parts = split_audio(src, tmp_dir, C.SEGMENT_SECONDS)
            if not parts:
                raise RuntimeError("Audio tidak bisa dibaca oleh ffmpeg.")
            cursor = 0.0
            for i, part in enumerate(parts):
                dur = ffprobe_duration(part)
                text = transcribe_wav(part, language)
                if text and text.strip().lower() not in ("[silence]", "silence"):
                    segments.append({
                        "segment_index": len(segments),
                        "start_sec": round(cursor, 2),
                        "end_sec": round(cursor + dur, 2),
                        "speaker": None,
                        "text": text.strip(),
                    })
                cursor += dur
                if on_progress:
                    on_progress(i + 1, len(parts))
    if not segments:
        detail = "\n".join(f"- {k}: {v}" for k, v in _ASR_DEBUG.items()) or "(tidak ada respons)"
        raise RuntimeError(
            f"Tidak ada ucapan yang terdeteksi oleh {C.AUDIO_MODEL}. "
            f"Respons Ollama terakhir:\n{detail}"
        )
    return segments, cursor


# =====================================================================
# RINGKASAN
# =====================================================================
def build_transcript_text(segments: list[dict]) -> str:
    lines = []
    for s in segments:
        ts = f"[{fmt_time(s.get('start_sec'))}] " if s.get("start_sec") is not None else ""
        spk = f"{s['speaker']}: " if s.get("speaker") else ""
        lines.append(f"{ts}{spk}{s['text']}")
    return "\n".join(lines)


def split_by_budget(text: str, budget: int) -> list[str]:
    pieces, buf, size = [], [], 0
    for line in text.splitlines():
        if size + len(line) > budget and buf:
            pieces.append("\n".join(buf))
            buf, size = [], 0
        buf.append(line)
        size += len(line) + 1
    if buf:
        pieces.append("\n".join(buf))
    return pieces


def generate_summary(transcript: str, title: str, participants: list[str], log=None) -> SummaryModel:
    budget = C.NUM_CTX * 2  # perkiraan karakter yang aman untuk input
    notes_text = transcript
    pieces = split_by_budget(transcript, budget)
    if len(pieces) > 1:  # map-reduce untuk rapat yang panjang
        notes = []
        for i, piece in enumerate(pieces, 1):
            if log:
                log(f"  meringkas bagian {i}/{len(pieces)}…")
            res = llm_chat([
                {"role": "system", "content": f"Buat catatan padat dalam {C.SUMMARY_LANGUAGE} dari bagian transkrip rapat: "
                 "poin penting, keputusan, serta tugas (siapa, apa, kapan). Jangan mengarang."},
                {"role": "user", "content": piece},
            ])
            notes.append(strip_think(res.message.content))
        notes_text = "\n\n".join(notes)[:budget]

    system = (
        f"Kamu adalah notulen rapat profesional. Tulis dalam {C.SUMMARY_LANGUAGE}. "
        "Gunakan hanya informasi dari transkrip; jangan mengarang. "
        "Jika penanggung jawab atau tenggat tidak disebut, isi null. "
        "Format due_date: YYYY-MM-DD. priority: low, medium, atau high. "
        "Transkrip dapat memuat label pembicara. Label generik seperti 'Peserta 1' atau 'Pembicara 1' BUKAN nama orang: "
        "jangan jadikan penanggung jawab kecuali nama aslinya disebut dalam percakapan atau ada di daftar peserta. "
        "Jika label berupa nama asli, nama itu boleh dipakai sebagai penanggung jawab."
    )
    user = (
        f"Judul rapat: {title}\n"
        f"Peserta: {', '.join(participants) if participants else '-'}\n\n"
        f"Transkrip:\n{notes_text}"
    )
    last_err = None
    for _ in range(2):
        res = llm_chat(
            [{"role": "system", "content": system}, {"role": "user", "content": user}],
            fmt=SummaryModel.model_json_schema(),
        )
        try:
            return SummaryModel.model_validate_json(strip_think(res.message.content))
        except Exception as e:  # coba sekali lagi
            last_err = e
    raise RuntimeError(f"Model gagal menghasilkan JSON yang valid: {last_err}")


def save_summary(meeting_id: str, s: SummaryModel) -> None:
    db = get_db()
    last = (db.table("meeting_summaries").select("version").eq("meeting_id", meeting_id)
            .order("version", desc=True).limit(1).execute().data)
    version = (last[0]["version"] + 1) if last else 1
    db.table("meeting_summaries").insert({
        "meeting_id": meeting_id,
        "version": version,
        "summary": s.summary,
        "key_points": s.key_points,
        "decisions": s.decisions,
        "topics": s.topics,
        "model": C.CHAT_MODEL,
        "prompt_version": "v1",
    }).execute()

    rows = []
    for it in s.action_items:
        due = None
        if it.due_date:
            try:
                due = dt.date.fromisoformat(it.due_date).isoformat()
            except ValueError:
                due = None
        rows.append({
            "meeting_id": meeting_id,
            "task": it.task,
            "assignee": it.assignee,
            "due_date": due,
            "priority": it.priority if it.priority in ("low", "medium", "high") else "medium",
        })
    db.table("action_items").delete().eq("meeting_id", meeting_id).execute()
    if rows:
        insert_batches("action_items", rows)
    bust_cache()


# =====================================================================
# EMBEDDING / RAG
# =====================================================================
def make_chunks(segments: list[dict], max_chars: int = 900) -> list[dict]:
    chunks, buf, size, start, end = [], [], 0, None, None
    for s in segments:
        if start is None:
            start = s.get("start_sec")
        buf.append(s["text"])
        size += len(s["text"])
        end = s.get("end_sec")
        if size >= max_chars:
            chunks.append({"content": "\n".join(buf), "start_sec": start, "end_sec": end})
            buf, size, start = [], 0, None
    if buf:
        chunks.append({"content": "\n".join(buf), "start_sec": start, "end_sec": end})
    return chunks


def save_chunks(meeting_id: str, segments: list[dict]) -> None:
    chunks = make_chunks(segments)
    if not chunks:
        return
    embeddings = embed_texts([c["content"] for c in chunks])
    db = get_db()
    db.table("transcript_chunks").delete().eq("meeting_id", meeting_id).execute()
    rows = [
        {"meeting_id": meeting_id, "chunk_index": i, "content": c["content"],
         "start_sec": c["start_sec"], "end_sec": c["end_sec"], "embedding": emb}
        for i, (c, emb) in enumerate(zip(chunks, embeddings))
    ]
    insert_batches("transcript_chunks", rows, size=50)


def retrieve_context(meeting_id: str, question: str) -> tuple[str, list[dict]]:
    """Cari kutipan relevan lewat pgvector; jika gagal, pakai transkrip penuh (dipotong)."""
    try:
        q_emb = embed_texts([question])[0]
        rows = get_db().rpc("match_transcript_chunks", {
            "query_embedding": q_emb, "p_meeting_id": meeting_id, "match_count": 6,
        }).execute().data or []
        if rows:
            text = "\n\n".join(
                f"[{fmt_time(r['start_sec'])}] {r['content']}" if r.get("start_sec") is not None else r["content"]
                for r in rows
            )
            return text, [{"chunk_id": r["id"], "similarity": r["similarity"]} for r in rows]
    except Exception:
        pass
    full = build_transcript_text(load_segments(meeting_id))
    return full[: C.NUM_CTX * 2], []


CHAT_SYSTEM = (
    "Kamu adalah asisten rapat. Jawab pertanyaan hanya berdasarkan ringkasan dan kutipan transkrip di bawah. "
    "Jawab dalam Bahasa Indonesia, ringkas dan jelas. Jika jawabannya tidak ada, katakan bahwa hal itu "
    "tidak ditemukan dalam rapat ini. Sebutkan perkiraan waktu [mm:ss] bila relevan."
)

GLOBAL_CHAT_SYSTEM = (
    "Kamu adalah asisten rapat. Jawab pertanyaan hanya berdasarkan ringkasan rapat-rapat di bawah "
    "(rapat terbaru lebih dulu). Jawab dalam Bahasa Indonesia, ringkas dan jelas, dan sebutkan judul rapat "
    "yang menjadi sumber. Jika jawabannya tidak ada, katakan bahwa hal itu tidak ditemukan."
)


def global_context(user_id: str, limit: int = 10) -> str:
    """Konteks lintas rapat: ringkasan, keputusan, dan tugas terbuka dari rapat terbaru."""
    meetings = [m for m in list_meetings(user_id) if m["status"] == "done"][:limit]
    if not meetings:
        return ""
    ids = [m["id"] for m in meetings]
    sums = in_chunks("meeting_summaries", "meeting_id,version,summary,key_points,decisions", "meeting_id", ids,
                     extra=lambda q: q.order("version", desc=True))
    latest: dict[str, dict] = {}
    for s in sums:
        latest.setdefault(s["meeting_id"], s)
    items = in_chunks("action_items", "meeting_id,task,assignee,due_date,status", "meeting_id", ids)
    parts = []
    for m in meetings:
        s = latest.get(m["id"])
        if not s:
            continue
        block = [f"### {m['title']} ({(m.get('meeting_date') or '')[:10]})", s["summary"]]
        if s.get("decisions"):
            block.append("Keputusan: " + "; ".join(s["decisions"]))
        its = [i for i in items if i["meeting_id"] == m["id"] and i["status"] in ("open", "in_progress")]
        if its:
            block.append("Tugas terbuka: " + "; ".join(
                f"{i['task']} (PIC {i['assignee'] or '-'}, tenggat {i['due_date'] or '-'})" for i in its))
        parts.append("\n".join(block))
    return "\n\n".join(parts)[: C.NUM_CTX * 2]


# =====================================================================
# DATABASE HELPERS
# =====================================================================
def set_status(meeting_id: str, status: str, error: Optional[str] = None, **extra) -> None:
    get_db().table("meetings").update(
        {"status": status, "error_message": error, **extra}
    ).eq("id", meeting_id).execute()
    st = PROGRESS.get(meeting_id)
    if st is not None:  # status ada di memori -> endpoint /progress tidak perlu query ke database
        st["status"], st["error_msg"] = status, error
    bust_cache()


LIST_COLS = "id,title,meeting_date,status,created_at,duration_seconds,participants,language"


def _summary_flags(ids: list[str]) -> set[str]:
    try:
        return {s["meeting_id"] for s in in_chunks("meeting_summaries", "meeting_id", "meeting_id", ids)}
    except Exception:
        return set(ids)  # gagal cek -> jangan tampilkan "Transkrip siap" yang salah


def list_meetings(user_id: str, with_summary: bool = False) -> list[dict]:
    """Daftar rapat (cache 20 dtk, dibersihkan otomatis saat ada perubahan).
    with_summary=True menambah penanda has_summary (1 query tambahan) - hanya untuk tampilan daftar."""
    def load():
        return (get_db().table("meetings").select(LIST_COLS)
                .eq("user_id", user_id).order("created_at", desc=True).execute().data)
    rows = [dict(r) for r in _cached(("meetings", user_id), 120, load)]
    if with_summary and rows:
        have = _cached(("sumflags", user_id), 120, lambda: _summary_flags([r["id"] for r in rows]))
        for r in rows:
            r["has_summary"] = r["id"] in have
    return rows


def get_meeting(user_id: str, meeting_id: str) -> Optional[dict]:
    rows = (get_db().table("meetings").select("*").eq("id", meeting_id)
            .eq("user_id", user_id).limit(1).execute().data)
    return rows[0] if rows else None


_SEG_COLS = "segment_index,start_sec,end_sec,speaker,text"
# Kolom opsional yang dibuat oleh migrasi_skor_suara.sql:
#   speaker_count (jumlah pembicara per sesi), speaker_confidence (skor suara 0..1), speaker_parts (waktu bicara per orang)
_SEG_EXTRA = ("speaker_count", "speaker_confidence", "speaker_parts")
_CONF_COLS = "speaker_confidence,speaker_parts"
_seg_avail: set = set()
_seg_probe_at = 0.0
_seg_lock = threading.Lock()


def seg_extras(force: bool = False) -> set:
    """Kolom opsional transcript_segments yang SUDAH ada di database.
    Setelah lengkap tidak pernah dicek lagi. Selama ada yang belum ada, dicek ulang paling cepat tiap 20 detik,
    jadi setelah migrasi SQL tidak perlu restart server dan tidak ada query gagal di setiap pemuatan transkrip."""
    global _seg_avail, _seg_probe_at
    if len(_seg_avail) == len(_SEG_EXTRA):
        return _seg_avail
    with _seg_lock:
        now = time.time()
        if not force and _seg_probe_at and now - _seg_probe_at < 20:
            return _seg_avail
        _seg_probe_at = now
        try:
            get_db().table("transcript_segments").select(",".join(_SEG_EXTRA)).limit(1).execute()
            _seg_avail = set(_SEG_EXTRA)
        except Exception as e:
            if not any(c in str(e) for c in _SEG_EXTRA):
                raise  # bukan soal kolom (mis. jaringan) -> jangan disamarkan
            found = set()
            for col in _SEG_EXTRA:  # sebagian migrasi mungkin sudah jalan: cek per kolom
                try:
                    get_db().table("transcript_segments").select(col).limit(1).execute()
                    found.add(col)
                except Exception as e2:
                    if col not in str(e2):
                        raise
            _seg_avail = found
        return _seg_avail


def has_conf_columns() -> bool:
    return set(_CONF_COLS.split(",")) <= seg_extras()


def load_segments(meeting_id: str) -> list[dict]:
    """Segmen transkrip + kolom opsional yang tersedia (satu query, tanpa percobaan gagal)."""
    have = seg_extras()
    cols = _SEG_COLS + "".join("," + c for c in _SEG_EXTRA if c in have)
    return (get_db().table("transcript_segments").select(cols)
            .eq("meeting_id", meeting_id).order("segment_index").execute().data)


# --- klip audio per sesi bicara ---------------------------------------
_CACHE_DIR = Path(tempfile.gettempdir()) / "meetflow_audio_cache"


def audio_source(meeting_id: str) -> Path:
    """Unduh audio asli dari Supabase Storage (di-cache sementara di disk) dan kembalikan path-nya."""
    db = get_db()
    rows = (db.table("audio_files").select("storage_path,original_name").eq("meeting_id", meeting_id)
            .limit(1).execute().data)
    if not rows:
        raise HTTPException(404, "Rapat ini tidak punya file audio (hanya transkrip teks).")
    path = rows[0]["storage_path"]
    suffix = Path(rows[0].get("original_name") or "").suffix or ".audio"
    _CACHE_DIR.mkdir(exist_ok=True)
    dest = _CACHE_DIR / (hashlib.sha1(path.encode()).hexdigest() + suffix)
    if not dest.exists():
        tmp = dest.with_name(dest.name + f".{uuid.uuid4().hex[:6]}.part")
        tmp.write_bytes(db.storage.from_(C.BUCKET).download(path))
        tmp.replace(dest)
        old = sorted((f for f in _CACHE_DIR.iterdir() if f != dest and f.suffix != ".part"),
                     key=lambda f: f.stat().st_mtime)
        for f in old[:-3]:  # simpan maksimal 4 audio terakhir
            f.unlink(missing_ok=True)
    return dest


def cut_clip(src: Path, start: float, end: Optional[float]) -> bytes:
    """Potong satu sesi bicara menjadi WAV mono 16 kHz."""
    if not shutil.which("ffmpeg"):
        raise RuntimeError("ffmpeg tidak ditemukan.")
    length = max(0.2, (end if end is not None else start + C.SEGMENT_SECONDS) - start)
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp) / "clip.wav"
        r = subprocess.run(
            ["ffmpeg", "-y", "-ss", f"{start:.2f}", "-t", f"{length:.2f}", "-i", str(src),
             "-vn", "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le", str(out)],
            capture_output=True,
        )
        if r.returncode != 0 or not out.exists():
            raise RuntimeError("ffmpeg gagal memotong audio: " + (r.stderr or b"").decode(errors="ignore")[-200:])
        return out.read_bytes()


def load_summary(meeting_id: str) -> Optional[dict]:
    rows = (get_db().table("meeting_summaries").select("*").eq("meeting_id", meeting_id)
            .order("version", desc=True).limit(1).execute().data)
    return rows[0] if rows else None


def load_items(meeting_id: str) -> list[dict]:
    return (get_db().table("action_items").select("*").eq("meeting_id", meeting_id)
            .order("created_at").execute().data)


def text_to_segments(text: str, max_chars: int = 1000) -> list[dict]:
    """Transkrip teks tanpa timestamp -> segmen berkelompok."""
    segs, buf, size = [], [], 0
    for line in (l.strip() for l in text.splitlines()):
        if not line:
            continue
        buf.append(line)
        size += len(line)
        if size >= max_chars:
            segs.append({"segment_index": len(segs), "start_sec": None, "end_sec": None,
                         "speaker": None, "text": "\n".join(buf)})
            buf, size = [], 0
    if buf:
        segs.append({"segment_index": len(segs), "start_sec": None, "end_sec": None,
                     "speaker": None, "text": "\n".join(buf)})
    return segs


# --- deteksi pembicara otomatis (speaker diarization) ------------------
# Offline & TANPA Hugging Face. Mesin: sherpa-onnx (ONNX Runtime, CPU). Model diunduh otomatis sekali
# dari GitHub Releases k2-fsa/sherpa-onnx ke ./models/diarization:
#   segmentasi = pyannote-segmentation-3.0 (ONNX)  |  embedding suara = 3D-Speaker CAM++ (zh+en)
# Alur: segmentasi (siapa bicara kapan, termasuk tumpang tindih) -> embedding -> clustering
#       -> giliran bicara -> pembersihan.
_DIAR_INFO: dict = {}  # diagnosis deteksi terakhir
_DIAR_HELP = "Deteksi pembicara butuh pustaka tambahan. Jalankan: pip install sherpa-onnx numpy"
_SR = 16000
_DIAR_DIR = Path(os.getenv("DIARIZE_MODEL_DIR", Path(__file__).resolve().parent / "models" / "diarization"))
_DIAR_SEG_URL = os.getenv(
    "DIARIZE_SEG_URL",
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-segmentation-models/"
    "sherpa-onnx-pyannote-segmentation-3-0.tar.bz2")
# (nama rilis "speaker-recongition-models" memang salah eja di repo aslinya)
_DIAR_EMB_URL = os.getenv(
    "DIARIZE_EMB_URL",
    "https://github.com/k2-fsa/sherpa-onnx/releases/download/speaker-recongition-models/"
    "3dspeaker_speech_campplus_sv_zh_en_16k-common_advanced.onnx")
_DIAR_THREADS = int(os.getenv("DIARIZE_THREADS", str(max(1, (os.cpu_count() or 2) // 2))))  # sisakan CPU untuk web
_diar_model_lock = threading.Lock()


def diarize_available() -> tuple[bool, str]:
    try:
        importlib.import_module("sherpa_onnx")
        importlib.import_module("numpy")
        return True, ""
    except Exception:
        return False, _DIAR_HELP


def _download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".part")
    with httpx.stream("GET", url, follow_redirects=True, timeout=600) as r:
        r.raise_for_status()
        with open(tmp, "wb") as f:
            for chunk in r.iter_bytes(1 << 20):
                f.write(chunk)
    tmp.replace(dest)


def _ensure_diar_models() -> tuple[Path, Path]:
    seg, emb = _DIAR_DIR / "segmentation.onnx", _DIAR_DIR / "embedding.onnx"
    with _diar_model_lock:
        if not seg.exists():
            arc = _DIAR_DIR / "segmentation.tar.bz2"
            _download_file(_DIAR_SEG_URL, arc)
            with tarfile.open(arc, "r:bz2") as tf:
                member = next(m for m in tf.getmembers() if m.name.endswith("model.onnx") and not m.name.endswith("int8.onnx"))
                with tf.extractfile(member) as s, open(seg, "wb") as d:
                    shutil.copyfileobj(s, d)
            arc.unlink(missing_ok=True)
        if not emb.exists():
            _download_file(_DIAR_EMB_URL, emb)
    return seg, emb


def _decode_pcm(src: Path):
    """Audio apa pun -> float32 mono 16 kHz. High-pass 80 Hz membuang dengung AC/rumble mikrofon."""
    import numpy as np
    r = _run_low(["ffmpeg", "-v", "error", "-i", str(src), "-vn", "-ac", "1", "-ar", str(_SR),
                        "-af", "highpass=f=80", "-f", "s16le", "-"], capture_output=True)
    if r.returncode != 0:
        raise RuntimeError("ffmpeg gagal membaca audio: " + (r.stderr or b"").decode(errors="ignore")[-200:])
    return np.frombuffer(r.stdout, dtype=np.int16).astype(np.float32) / 32768.0


def _write_wav(path: Path, samples) -> None:
    import numpy as np
    pcm = (np.clip(samples, -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as w:
        w.setnchannels(1)
        w.setsampwidth(2)
        w.setframerate(_SR)
        w.writeframes(pcm.tobytes())


# sherpa-onnx MEMEGANG GIL Python selama memproses: bila dijalankan di thread server, SELURUH website
# membeku sampai selesai (terukur: audio 57 dtk -> server diam ~6 dtk; audio 1 jam -> berpuluh menit).
# Karena itu diarization dijalankan di PROSES TERPISAH berprioritas rendah (dan bisa langsung di-kill saat dibatalkan).
_DIAR_WORKER = r'''
import json, sys
import numpy as np
import sherpa_onnx
raw, seg, emb, n_spk, thr, threads, out = sys.argv[1:8]
samples = np.fromfile(raw, dtype=np.float32)
cfg = sherpa_onnx.OfflineSpeakerDiarizationConfig(
    segmentation=sherpa_onnx.OfflineSpeakerSegmentationModelConfig(
        pyannote=sherpa_onnx.OfflineSpeakerSegmentationPyannoteModelConfig(model=seg, window_shift_ratio=0.1),
        num_threads=int(threads)),
    embedding=sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=emb, num_threads=int(threads)),
    clustering=sherpa_onnx.FastClusteringConfig(num_clusters=int(n_spk), threshold=float(thr)),
    min_duration_on=0.3, min_duration_off=0.4)
if not cfg.validate():
    sys.exit("Konfigurasi diarization tidak valid (cek file model).")
res = sherpa_onnx.OfflineSpeakerDiarization(cfg).process(samples).sort_by_start_time()
json.dump([[float(r.start), float(r.end), int(r.speaker)] for r in res], open(out, "w"))
'''
_DIAR_PROCS: dict[str, subprocess.Popen] = {}


def _kill_diar(mid: str) -> None:
    p = _DIAR_PROCS.get(mid)
    if p and p.poll() is None:
        try:
            p.kill()
        except Exception:
            pass


def _sherpa_turns(samples, n_speakers: Optional[int], threshold: float, mid: Optional[str] = None) -> list[list]:
    seg_model, emb_model = _ensure_diar_models()
    with tempfile.TemporaryDirectory() as td:
        raw, out = Path(td) / "pcm.f32", Path(td) / "turns.json"
        samples.astype("float32", copy=False).tofile(raw)
        cmd = [sys.executable, "-c", _DIAR_WORKER, str(raw), str(seg_model), str(emb_model),
               str(int(n_speakers) if n_speakers and n_speakers > 0 else -1), str(float(threshold)),
               str(_DIAR_THREADS), str(out)]
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, **_lowprio_kwargs())
        if mid:
            _DIAR_PROCS[mid] = proc
        try:
            _, err = proc.communicate()  # menunggu tanpa memegang GIL
        finally:
            if mid:
                _DIAR_PROCS.pop(mid, None)
        if mid and _is_cancelled(mid):
            raise Cancelled()
        if proc.returncode != 0 or not out.exists():
            raise RuntimeError("Proses deteksi pembicara gagal: " + (err or b"").decode(errors="ignore")[-300:])
        return json.loads(out.read_text())


# Skor keyakinan per bagian suara: bandingkan "sidik suara" (embedding) tiap bagian dengan rata-rata
# suara pembicaranya (tanpa dirinya sendiri) dan dengan pembicara lain. Ini PERKIRAAN, bukan akurasi terukur.
_SCORE_WORKER = r'''
import json, sys
import numpy as np
import sherpa_onnx
raw, emb_model, threads, inp, out = sys.argv[1:6]
samples = np.fromfile(raw, dtype=np.float32)
parts = json.load(open(inp))
ex = sherpa_onnx.SpeakerEmbeddingExtractor(
    sherpa_onnx.SpeakerEmbeddingExtractorConfig(model=emb_model, num_threads=int(threads)))
vecs = []
for a, b, who in parts:
    x = samples[int(a * 16000):int(b * 16000)]
    v = None
    if len(x) >= 6400:  # minimal 0,4 detik
        st = ex.create_stream()
        st.accept_waveform(sample_rate=16000, waveform=x)
        st.input_finished()
        if ex.is_ready(st):
            v = np.asarray(ex.compute(st), dtype=np.float32)
            v /= np.linalg.norm(v) + 1e-9
    vecs.append(v)
sums, counts, weights = {}, {}, {}
for (a, b, who), v in zip(parts, vecs):
    if v is not None:
        w = b - a
        sums[who] = sums.get(who, 0) + v * w
        counts[who] = counts.get(who, 0) + 1
        weights[who] = weights.get(who, 0) + w
unit = lambda v: v / (np.linalg.norm(v) + 1e-9)
scores = []
for (a, b, who), v in zip(parts, vecs):
    if v is None:
        scores.append(0.5)  # terlalu pendek untuk dinilai
        continue
    short = min(1.0, 0.7 + 0.15 * (b - a))  # suara < 2 detik kurang dapat dipercaya
    others = [float(v @ unit(s)) for k, s in sums.items() if k != who]
    if counts[who] < 2:
        scores.append(min(0.7, 0.7 * short))  # tidak ada pembanding suara orang yang sama
        continue
    own = float(v @ unit(sums[who] - v * (b - a)))
    margin = own - max(others + [0.35])
    scores.append(round(float(short / (1 + np.exp(-12 * margin))), 3))
json.dump(scores, open(out, "w"))
'''


def score_parts(samples, parts: list) -> list[float]:
    """parts = [(mulai, selesai, label_pembicara)] -> skor 0..1 per bagian."""
    _, emb_model = _ensure_diar_models()
    with tempfile.TemporaryDirectory() as td:
        raw, inp, out = Path(td) / "pcm.f32", Path(td) / "parts.json", Path(td) / "scores.json"
        samples.astype("float32", copy=False).tofile(raw)
        inp.write_text(json.dumps(parts))
        r = _run_low([sys.executable, "-c", _SCORE_WORKER, str(raw), str(emb_model),
                      str(_DIAR_THREADS), str(inp), str(out)], capture_output=True)
        if r.returncode != 0 or not out.exists():
            raise RuntimeError("Penilaian suara gagal: " + (r.stderr or b"").decode(errors="ignore")[-300:])
        return json.loads(out.read_text())


def annotate_segments(samples, turns: list, segments: list[dict]) -> dict[int, dict]:
    """Untuk tiap sesi: siapa bicara pada detik berapa (speaker_parts) + skor sesi (rata-rata berbobot durasi).
    `turns` = [(mulai, selesai, nomor_pembicara)]."""
    wanted: list[tuple[int, list]] = []
    flat: list = []
    for seg in segments:
        a, b = seg.get("start_sec"), seg.get("end_sec")
        if a is None or b is None or b <= a:
            continue
        cut = sorted([max(a, ta), min(b, tb), who] for ta, tb, who in turns if min(b, tb) - max(a, ta) >= 0.3)
        if cut:
            wanted.append((seg["segment_index"], cut))
            flat.extend(cut)
    if not flat:
        return {}
    scores = iter(score_parts(samples, flat))
    out: dict[int, dict] = {}
    for idx, cut in wanted:
        parts = [{"start": round(a, 2), "end": round(b, 2), "speaker": f"Peserta {w}",
                  "score": next(scores), "manual": False} for a, b, w in cut]
        total = sum(p["end"] - p["start"] for p in parts)
        conf = sum(p["score"] * (p["end"] - p["start"]) for p in parts) / total
        out[idx] = {"speaker_confidence": round(conf, 3), "speaker_parts": parts}
    return out


def _merge_turns(turns: list[list], max_gap: float) -> list[list]:
    out: list[list] = []
    for a, b, w in turns:
        if out and out[-1][2] == w and a - out[-1][1] <= max_gap:
            out[-1][1] = max(out[-1][1], b)
        else:
            out.append([a, b, w])
    return out


def _clean_turns(turns: list[list], total: float, merge_gap: float = 1.0,
                 tiny: float = 0.6, drop_below: float = 0.35) -> list[list]:
    """Gabung jeda pendek, serap giliran sangat pendek di antara pembicara yang sama (A, b, A -> A),
    buang yang terlalu pendek, lalu beri nomor 1,2,3 sesuai urutan kemunculan."""
    turns = _merge_turns(sorted(turns, key=lambda x: (x[0], x[1])), merge_gap)
    changed = True
    while changed:
        changed = False
        for i in range(1, len(turns) - 1):
            p, q, n = turns[i - 1], turns[i], turns[i + 1]
            if p[2] == n[2] != q[2] and (q[1] - q[0]) < tiny:
                turns[i - 1:i + 2] = [[p[0], n[1], p[2]]]
                changed = True
                break
    turns = [x for x in _merge_turns(turns, merge_gap) if (x[1] - x[0]) >= drop_below]
    order: dict[int, int] = {}
    for x in turns:
        order.setdefault(x[2], len(order) + 1)
        x[2] = order[x[2]]
        x[0], x[1] = max(0.0, x[0]), min(total, x[1])
    return turns


def diarize(src: Path, n_speakers: Optional[int] = None, max_speakers: Optional[int] = None,
            mid: Optional[str] = None) -> list[tuple[float, float, int]]:
    """Kembalikan giliran bicara [(mulai, selesai, nomor_pembicara)], nomor urut kemunculan (1, 2, …).

    n_speakers : isi jika jumlah pembicara PASTI diketahui (jauh lebih akurat); None = otomatis.
    max_speakers : batas atas saat otomatis (default C.MAX_SPEAKERS)."""
    ok, why = diarize_available()
    if not ok:
        raise RuntimeError(why)
    samples = _decode_pcm(src)
    total = len(samples) / _SR
    if total < 2:
        return [(0.0, total, 1)] if total > 0.3 else []
    raw = _sherpa_turns(samples, n_speakers, C.DIARIZE_THRESHOLD, mid)
    cap = int(max_speakers or C.MAX_SPEAKERS)
    found = len({w for _, _, w in raw})
    if not n_speakers and found > cap:  # terlalu banyak -> paksa ke batas atas
        raw = _sherpa_turns(samples, cap, C.DIARIZE_THRESHOLD, mid)
    turns = _clean_turns(raw, total)
    _DIAR_INFO.clear()
    _DIAR_INFO.update({"mentah": found, "akhir": len({w for _, _, w in turns})})
    return [(a, b, w) for a, b, w in turns]


def _quietest_point(samples, lo: int, hi: int) -> int:
    """Titik paling sunyi (jendela 50 ms) di [lo, hi) untuk memotong giliran panjang di sela kata."""
    hi = min(hi, len(samples))
    win = int(0.05 * _SR)
    if hi - lo <= win:
        return hi
    seg = samples[lo:hi]
    n = len(seg) // win
    if n == 0:
        return hi
    energy = (seg[: n * win].reshape(n, win) ** 2).mean(axis=1)
    return lo + int(energy.argmin()) * win + win // 2


def _cut_turn(samples, start: float, end: float, max_seconds: float, pad: float = 0.12):
    """Potong satu giliran jadi bagian <= max_seconds (di titik sunyi), dengan bantalan 0,12 dtk di tepi."""
    s, e = max(0, int(start * _SR)), min(len(samples), int(end * _SR))
    maxn, p = int(max_seconds * _SR), int(pad * _SR)
    out, cur = [], s
    while cur < e:
        nxt = e if e - cur <= maxn else _quietest_point(samples, cur + int(maxn * 0.6), cur + maxn)
        out.append((cur / _SR, nxt / _SR, samples[max(0, cur - p): min(len(samples), nxt + p)]))
        cur = nxt
    return out


def assign_speakers(turns: list, segments: list[dict]) -> dict[int, dict]:
    """Petakan giliran bicara ke tiap sesi transkrip: nama (urut muncul) + jumlah pembicara."""
    out: dict[int, dict] = {}
    for seg in segments:
        a, b = seg.get("start_sec"), seg.get("end_sec")
        if a is None or b is None or b <= a:
            continue
        ov: dict[int, float] = {}
        first: dict[int, float] = {}
        for ta, tb, who in turns:
            o = min(b, tb) - max(a, ta)
            if o > 0:
                ov[who] = ov.get(who, 0.0) + o
                first.setdefault(who, max(a, ta))
        if not ov:
            continue
        thr = max(0.8, 0.15 * (b - a))
        keep = [w for w, o in ov.items() if o >= thr] or [max(ov, key=ov.get)]
        keep.sort(key=lambda w: first[w])
        out[seg["segment_index"]] = {"speaker": ", ".join(f"Peserta {w}" for w in keep), "speaker_count": len(keep)}
    return out


# =====================================================================
# PIPELINE
# =====================================================================
class Cancelled(Exception):
    """Pengguna meminta proses dihentikan."""


def _is_cancelled(mid: str) -> bool:
    return bool((PROGRESS.get(mid) or {}).get("cancel"))


def _check_cancel(mid: str) -> None:
    if _is_cancelled(mid):
        raise Cancelled()


def _remove_storage(paths: list[str]) -> None:
    if paths:
        try:
            get_db().storage.from_(C.BUCKET).remove(paths)
        except Exception:
            pass


def purge_meeting(mid: str, user_id: str) -> None:
    """Hapus rapat beserta file audio di Storage (transkrip, ringkasan, dll. ikut terhapus oleh relasi DB)."""
    db = get_db()
    rows = db.table("audio_files").select("storage_path").eq("meeting_id", mid).execute().data
    _remove_storage([r["storage_path"] for r in rows])
    db.table("meetings").delete().eq("id", mid).eq("user_id", user_id).execute()
    bust_cache()


def summarize_meeting(meeting: dict, segments: list[dict], log) -> None:
    """TAHAP 2 - ringkasan + action items dari transkrip yang sudah tersimpan."""
    mid = meeting["id"]
    _check_cancel(mid)
    set_status(mid, "summarizing")
    log(f"📝 Membuat ringkasan dengan {C.CHAT_MODEL}…")
    summary = generate_summary(build_transcript_text(segments), meeting["title"],
                               meeting.get("participants") or [], log)
    _check_cancel(mid)  # dibatalkan saat LLM bekerja -> hasilnya dibuang, tidak disimpan
    save_summary(mid, summary)
    set_status(mid, "done")


def process_meeting(user_id, meeting, audio, transcript_text, log, on_progress, n_speakers=None,
                    auto_summary=False):
    """TAHAP 1 - transkrip (audio -> deteksi pembicara -> teks, atau teks langsung) + indeks tanya-jawab.
    Setelah selesai rapat berstatus 'done' dengan transkrip siap. Ringkasan (TAHAP 2) hanya dibuat jika
    auto_summary=True; selain itu pengguna memicunya sendiri dari halaman rapat (setelah mengecek transkrip
    dan memberi nama pembicara)."""
    db = get_db()
    mid = meeting["id"]
    stored = None
    audio_file_id = None
    try:
        _check_cancel(mid)
        if audio:
            data, name, mime = audio
            set_status(mid, "transcribing")
            log("⬆️ Mengompres & mengunggah audio ke Supabase Storage…")
            try:
                sdata, sname, smime = compress_for_storage(data, name)
                path = f"{user_id}/{mid}/{uuid.uuid4().hex[:8]}_{safe_name(sname)}"
                db.storage.from_(C.BUCKET).upload(
                    path, sdata, {"content-type": smime if smime != "application/octet-stream" else (mime or smime), "upsert": "true"})
                stored = (path, sname, smime, len(sdata))
            except Exception as e:
                log(f"⚠️ Audio tidak tersimpan di Storage ({str(e)[:160]}). Transkripsi tetap dilanjutkan; "
                    "klip & pemutar audio tidak tersedia. Naikkan batas ukuran file di Supabase (Storage → Settings).")
            _check_cancel(mid)
            turns = None
            if C.AUTO_DIARIZE and diarize_available()[0]:
                log("🗣️ Mendeteksi pembicara otomatis (pertama kali akan mengunduh model dari GitHub)…")
                try:
                    with tempfile.TemporaryDirectory() as td:
                        tmpa = Path(td) / ("a" + (Path(name).suffix or ".audio"))
                        tmpa.write_bytes(data)
                        turns = diarize(tmpa, n_speakers=n_speakers, mid=mid) or None
                    if turns:
                        log(f"✅ {len({w for _, _, w in turns})} pembicara, {len(turns)} giliran bicara.")
                except Cancelled:
                    raise
                except Exception as e:
                    turns = None
                    log(f"⚠️ Deteksi pembicara dilewati: {str(e)[:160]}")
            _check_cancel(mid)
            log(f"🎧 Transkripsi dengan {C.AUDIO_MODEL} "
                f"({'per giliran bicara' if turns else f'per {C.SEGMENT_SECONDS} detik'})…")
            segments, total = transcribe_audio(data, name, meeting["language"], on_progress, turns=turns)
            _check_cancel(mid)
            if _ASR_STATS["retried"]:
                log(f"🌐 {_ASR_STATS['retried']} segmen sempat keluar bukan Bahasa Indonesia → dikoreksi "
                    f"({_ASR_STATS['translated']} di antaranya diterjemahkan ke Indonesia).")
            if stored:
                af = db.table("audio_files").insert({
                    "meeting_id": mid, "storage_path": stored[0], "original_name": name,
                    "mime_type": stored[2], "size_bytes": stored[3], "duration_seconds": round(total, 2),
                }).execute().data[0]
                audio_file_id = af["id"]
            set_status(mid, "transcribing", duration_seconds=int(total))
        else:
            segments = text_to_segments(transcript_text or "")
            if not segments:
                raise RuntimeError("Transkrip kosong.")

        _check_cancel(mid)
        db.table("transcript_segments").delete().eq("meeting_id", mid).execute()
        skip = () if has_conf_columns() else tuple(_CONF_COLS.split(","))
        if skip and any("speaker_parts" in s for s in segments):
            log("⚠️ Skor suara belum tersimpan: jalankan migrasi SQL (migrasi_skor_suara.sql) di Supabase.")
        insert_batches("transcript_segments", [
            {**{k: v for k, v in s.items() if k not in skip}, "meeting_id": mid, "audio_file_id": audio_file_id}
            for s in segments
        ])

        _check_cancel(mid)
        set_status(mid, "embedding")
        log("🧮 Membuat indeks tanya-jawab…")
        try:
            save_chunks(mid, segments)
        except Exception as e:  # non-fatal: chat tetap jalan dengan transkrip penuh
            log(f"⚠️ Indeks tanya-jawab dilewati: {e}")

        if not auto_summary:  # bila lanjut ke ringkasan, status tidak "done" dulu agar halaman tidak melompat
            set_status(mid, "done")
        log("✅ Transkrip siap." + ("" if auto_summary else
            " Periksa transkrip & beri nama pembicara, lalu klik “Buat ringkasan” bila sudah siap."))
    except Cancelled:
        if stored and not audio_file_id:  # audio sudah terunggah tapi belum terdaftar di DB -> jangan jadi yatim
            _remove_storage([stored[0]])
        raise
    except Exception as e:
        set_status(mid, "failed", error=str(e)[:500])
        raise

    if auto_summary:  # transkrip sudah aman tersimpan; kegagalan ringkasan tidak menggagalkan rapat
        try:
            summarize_meeting(meeting, load_segments(mid), log)
            log("✅ Ringkasan selesai.")
        except Cancelled:
            raise
        except Exception as e:
            set_status(mid, "done")
            log(f"⚠️ Ringkasan gagal: {str(e)[:200]}. Transkrip tetap tersimpan — klik “Buat ringkasan” untuk mengulang.")
            raise


# Status proses di memori (dipolling oleh frontend). Hanya satu rapat diproses sekali waktu
# supaya Ollama (biasanya satu GPU) tidak kewalahan.
PROGRESS: dict[str, dict] = {}
_slot = threading.Semaphore(1)


def _new_progress(mid: str, uid: Optional[str] = None) -> dict:
    if len(PROGRESS) > 100:  # buang entri lama yang sudah selesai
        for k in [k for k, v in PROGRESS.items() if v["done"]][:50]:
            PROGRESS.pop(k, None)
    st = {"logs": [], "i": 0, "n": 0, "done": False, "error": None, "cancel": False, "delete": False,
          "cancelled": False, "uid": uid, "status": None, "error_msg": None, "deleted": False}
    PROGRESS[mid] = st
    return st


def _acquire_slot(mid: str, st: dict) -> bool:
    """Ambil giliran proses. Selama antre, pembatalan tetap bisa diproses (return False = dibatalkan)."""
    if _slot.acquire(blocking=False):
        return True
    st["logs"].append("⏳ Menunggu rapat lain selesai diproses…")
    while not _slot.acquire(timeout=1):
        if st.get("cancel"):
            return False
    return True


def _progress_cb(st: dict):
    def cb(i: int, n: int) -> None:
        st.update(i=i, n=n)
        if st.get("cancel"):  # dipanggil setelah tiap segmen -> berhenti di batas segmen berikutnya
            raise Cancelled()
    return cb


def _finish_cancel(user_id: str, meeting: dict, st: dict) -> None:
    """Bereskan setelah pembatalan: hapus rapat (+file) atau hanya hentikan dan kembalikan status yang aman."""
    mid = meeting["id"]
    st["cancelled"] = True
    try:
        if st.get("delete"):
            purge_meeting(mid, user_id)
            st["deleted"] = True
            st["logs"].append("🗑️ Proses dihentikan dan rapat beserta filenya dihapus.")
        elif load_segments(mid):
            set_status(mid, "done")  # transkrip sudah ada & utuh
            st["logs"].append("🛑 Proses dihentikan. Transkrip yang sudah ada tetap tersimpan.")
        else:
            set_status(mid, "failed", error="Dibatalkan oleh pengguna.")
            st["logs"].append("🛑 Proses dihentikan.")
    except Exception as e:
        st["error"] = f"Pembersihan setelah pembatalan gagal: {e}"


def run_pipeline(user_id: str, meeting: dict, audio, transcript_text, n_speakers=None, auto_summary=False) -> None:
    st = _new_progress(meeting["id"], user_id)
    if not _acquire_slot(meeting["id"], st):  # dibatalkan selagi mengantre
        _finish_cancel(user_id, meeting, st)
        st["done"] = True
        return
    try:
        process_meeting(user_id, meeting, audio, transcript_text, st["logs"].append,
                        _progress_cb(st), n_speakers, auto_summary)
    except Cancelled:
        _finish_cancel(user_id, meeting, st)
    except Exception as e:
        st["error"] = str(e)
    finally:
        st["done"] = True
        _slot.release()


def run_regenerate(meeting: dict) -> None:
    """TAHAP 2 mandiri: buat (atau buat ulang) ringkasan dari transkrip yang sudah ada."""
    mid = meeting["id"]
    st = _new_progress(mid, meeting.get("user_id"))
    if not _acquire_slot(mid, st):
        _finish_cancel(meeting["user_id"], meeting, st)
        st["done"] = True
        return
    try:
        segs = load_segments(mid)
        if not segs:
            raise RuntimeError("Tidak ada transkrip.")
        summarize_meeting(meeting, segs, st["logs"].append)
        st["logs"].append("✅ Selesai.")
    except Cancelled:
        _finish_cancel(meeting["user_id"], meeting, st)
    except Exception as e:
        set_status(mid, "done")  # transkrip tetap utuh; hanya ringkasan yang gagal
        st["logs"].append(f"⚠️ Ringkasan gagal: {str(e)[:200]}")
        st["error"] = f"Ringkasan gagal: {e}"
    finally:
        st["done"] = True
        _slot.release()


# =====================================================================
# EKSPOR
# =====================================================================
def summary_markdown(meeting: dict, summ: dict, items: list[dict]) -> str:
    lines = [f"# {meeting['title']}", ""]
    if meeting.get("meeting_date"):
        lines += [f"**Tanggal:** {meeting['meeting_date'][:10]}", ""]
    if meeting.get("participants"):
        lines += [f"**Peserta:** {', '.join(meeting['participants'])}", ""]
    lines += ["## Ringkasan", summ["summary"], "", "## Poin penting"]
    lines += [f"- {p}" for p in summ["key_points"]]
    lines += ["", "## Keputusan"] + [f"- {d}" for d in summ["decisions"]]
    lines += ["", "## Action items"]
    for it in items:
        lines.append(f"- [{'x' if it['status'] == 'done' else ' '}] {it['task']} "
                     f"(PIC: {it['assignee'] or '-'}, tenggat: {it['due_date'] or '-'}, prioritas: {it['priority']})")
    return "\n".join(lines)


# =====================================================================
# DASHBOARD
# =====================================================================
def _pct(cur: float, prev: float) -> Optional[int]:
    return None if not prev else round((cur - prev) / prev * 100)


def _window(pts: list[tuple[dt.date, float]], today: dt.date, start: int, end: int) -> float:
    """Jumlah nilai untuk tanggal d dengan today-start < d <= today-end."""
    lo, hi = today - dt.timedelta(days=start), today - dt.timedelta(days=end)
    return sum(v for d, v in pts if lo < d <= hi)


def _weekly(pts: list[tuple[dt.date, float]], today: dt.date, weeks: int = 8) -> list[float]:
    return [round(_window(pts, today, 7 * (weeks - i), 7 * (weeks - i - 1)), 2) for i in range(weeks)]


def _stat(total: float, pts, today) -> dict:
    cur, prev = _window(pts, today, 30, 0), _window(pts, today, 60, 30)
    return {"value": round(total, 1) if isinstance(total, float) else total,
            "delta": _pct(cur, prev), "spark": _weekly(pts, today)}


def analytics(user_id: str, rng: str, meetings: Optional[list[dict]] = None) -> dict:
    today = dt.date.today()
    days = [meeting_day(m) for m in (meetings if meetings is not None else list_meetings(user_id))]
    days = [d for d in days if d]
    labels: list[str] = []
    titles: list[str] = []
    values: list[int] = []
    if rng == "1y":
        for k in range(11, -1, -1):
            y, mth = today.year, today.month - k
            while mth <= 0:
                mth += 12
                y -= 1
            first = dt.date(y, mth, 1)
            labels.append(first.strftime("%b"))
            titles.append(first.strftime("%B %Y"))
            values.append(sum(1 for d in days if d.year == y and d.month == mth))
    elif rng == "90d":
        for k in range(12, -1, -1):
            end = today - dt.timedelta(days=7 * k)
            start = end - dt.timedelta(days=6)
            labels.append(start.strftime("%d %b"))
            titles.append(f"{start.strftime('%b %d')} – {end.strftime('%b %d')}")
            values.append(sum(1 for d in days if start <= d <= end))
    else:
        n = 30 if rng == "30d" else 7
        for k in range(n - 1, -1, -1):
            d = today - dt.timedelta(days=k)
            labels.append(d.strftime("%a") if n == 7 else d.strftime("%d %b"))
            titles.append(d.strftime("%a, %b %d"))
            values.append(sum(1 for x in days if x == d))
    return {"labels": labels, "titles": titles, "values": values}


def _user_items(user_id: str, ids: list[str]) -> list[dict]:
    return _cached(("items", user_id), 120, lambda: in_chunks("action_items", "*", "meeting_id", ids) if ids else [])


def _with_flags(rows: list[dict], all_rows: list[dict]) -> list[dict]:
    """Tambahkan has_summary hanya untuk beberapa rapat yang ditampilkan (bukan seluruh daftar)."""
    ids = tuple(r["id"] for r in rows)
    have = _cached(("sumflags3", ids), 120, lambda: _summary_flags(list(ids))) if ids else set()
    return [dict(r, has_summary=r["id"] in have) for r in rows]


def due_items(user_id: str, meetings: Optional[list[dict]] = None, items: Optional[list[dict]] = None) -> list[dict]:
    """Action item yang belum selesai, diurutkan menurut tenggat (tanpa tenggat di akhir)."""
    meetings = meetings if meetings is not None else list_meetings(user_id)
    titles = {m["id"]: m["title"] for m in meetings}
    if items is None:
        ids = list(titles)
        items = _user_items(user_id, ids)
    open_items = [dict(i, meeting_title=titles.get(i["meeting_id"], "")) for i in items
                  if i["status"] in ("open", "in_progress")]
    open_items.sort(key=lambda i: (i["due_date"] is None, i["due_date"] or ""))
    return open_items


def dashboard(user_id: str) -> dict:
    today = dt.date.today()
    meetings = list_meetings(user_id)
    ids = [m["id"] for m in meetings]
    items = _user_items(user_id, ids)

    pts_m = [(d, 1.0) for m in meetings if (d := meeting_day(m))]
    pts_h = [(d, (m.get("duration_seconds") or 0) / 3600) for m in meetings if (d := meeting_day(m))]

    def item_pts(pred):
        out = []
        for i in items:
            c = parse_dt(i.get("created_at"))
            if c and pred(i):
                out.append((c.date(), 1.0))
        return out

    done_pts = item_pts(lambda i: i["status"] == "done")
    pend_pts = item_pts(lambda i: i["status"] in ("open", "in_progress"))
    hours = sum(v for _, v in pts_h)

    upcoming = due_items(user_id, meetings, items)
    return {
        "stats": {
            "meetings": _stat(len(meetings), pts_m, today),
            "hours": _stat(float(hours), pts_h, today),
            "done": _stat(len(done_pts), done_pts, today),
            "pending": _stat(len(pend_pts), pend_pts, today),
        },
        "analytics": analytics(user_id, "7d", meetings),
        "recent": _with_flags(meetings[:3], meetings),
        "upcoming": upcoming[:3],
    }


# =====================================================================
# PENCARIAN
# =====================================================================
def _snippet(text: str, q: str, width: int = 70) -> str:
    i = text.lower().find(q.lower())
    if i < 0:
        return text[: width * 2]
    a, b = max(0, i - width), min(len(text), i + len(q) + width)
    return ("…" if a else "") + text[a:b].replace("\n", " ") + ("…" if b < len(text) else "")


def search_all(user_id: str, q: str) -> list[dict]:
    q = q.strip().replace("%", "").replace("_", " ")
    if len(q) < 2:
        return []
    like = f"%{q}%"
    meetings = list_meetings(user_id)
    by_id = {m["id"]: m for m in meetings}
    ids = list(by_id)
    hits: dict[str, list[dict]] = {}

    for m in meetings:
        if q.lower() in (m["title"] or "").lower():
            hits.setdefault(m["id"], []).append({"kind": "title", "snippet": m["title"], "start_sec": None})
    if ids:
        segs = in_chunks("transcript_segments", "meeting_id,start_sec,text", "meeting_id", ids,
                         extra=lambda x: x.ilike("text", like).limit(40))
        for s in segs[:60]:
            hits.setdefault(s["meeting_id"], []).append(
                {"kind": "transcript", "snippet": _snippet(s["text"], q), "start_sec": s["start_sec"]})
        sums = in_chunks("meeting_summaries", "meeting_id,summary", "meeting_id", ids,
                         extra=lambda x: x.ilike("summary", like).limit(40))
        seen = set()
        for s in sums:
            if s["meeting_id"] in seen:
                continue
            seen.add(s["meeting_id"])
            hits.setdefault(s["meeting_id"], []).append(
                {"kind": "summary", "snippet": _snippet(s["summary"], q), "start_sec": None})

    out = []
    for mid, ms in hits.items():
        m = by_id[mid]
        out.append({"id": mid, "title": m["title"], "meeting_date": m["meeting_date"],
                    "status": m["status"], "matches": ms[:4], "count": len(ms)})
    out.sort(key=lambda r: -r["count"])
    return out


# =====================================================================
# API (FASTAPI)
# =====================================================================
PROCESSING = ("uploaded", "transcribing", "summarizing", "embedding")
app = FastAPI(title="MeetFlow – AI Meeting Summary", version="1.0.0")



# =====================================================================
# AUTENTIKASI
# =====================================================================
_token_cache: dict[str, tuple[float, dict]] = {}


def current_user(authorization: Optional[str] = Header(None)) -> dict:
    if not authorization or not authorization.lower().startswith("bearer "):
        raise HTTPException(401, "Belum login")
    token = authorization[7:].strip()
    hit = _token_cache.get(token)
    now = time.time()
    if hit and hit[0] > now:
        return hit[1]
    try:
        res = get_db().auth.get_user(token)
        user = {"id": res.user.id, "email": res.user.email}
    except Exception:
        raise HTTPException(401, "Sesi tidak valid atau sudah berakhir")
    if len(_token_cache) > 500:
        _token_cache.clear()
    _token_cache[token] = (now + 300, user)
    return user


def owned_meeting(user: dict, mid: str) -> dict:
    m = get_meeting(user["id"], mid)
    if not m:
        raise HTTPException(404, "Rapat tidak ditemukan")
    return m


class Credentials(BaseModel):
    email: str
    password: str


class RefreshBody(BaseModel):
    refresh_token: str


def _session_payload(res) -> dict:
    return {
        "access_token": res.session.access_token,
        "refresh_token": res.session.refresh_token,
        "user": {"id": res.user.id, "email": res.user.email},
    }


@app.post("/api/auth/login")
def login(body: Credentials):
    """Satu form: jika akun belum ada, otomatis dibuat (langsung terkonfirmasi, tanpa email)."""
    email = body.email.strip().lower()
    if not email or "@" not in email:
        raise HTTPException(400, "Email tidak valid.")
    if len(body.password) < 6:
        raise HTTPException(400, "Password minimal 6 karakter.")
    auth = new_auth_client().auth
    try:
        res = auth.sign_in_with_password({"email": email, "password": body.password})
    except Exception:
        # Login gagal: coba buat akun baru yang otomatis terkonfirmasi (lewat admin API).
        try:
            get_db().auth.admin.create_user(
                {"email": email, "password": body.password, "email_confirm": True})
            res = auth.sign_in_with_password({"email": email, "password": body.password})
        except Exception as e:
            msg = str(e).lower()
            if any(k in msg for k in ("already", "registered", "exists")):
                raise HTTPException(401, "Password salah untuk email ini.")
            raise HTTPException(400, f"Gagal masuk/daftar: {e}")
    return _session_payload(res)


@app.post("/api/auth/refresh")
def refresh(body: RefreshBody):
    try:
        res = new_auth_client().auth.refresh_session(body.refresh_token)
        return _session_payload(res)
    except Exception:
        raise HTTPException(401, "Sesi berakhir, silakan login lagi.")


@app.get("/api/config")
def get_config(user: dict = Depends(current_user)):
    return {
        "user": user,
        "languages": C.LANGUAGES,
        "audio_model": C.AUDIO_MODEL,
        "chat_model": C.CHAT_MODEL,
        "embed_model": C.EMBED_MODEL,
        "segment_seconds": C.SEGMENT_SECONDS,
        "diarize": diarize_available()[0],
    }


# =====================================================================
# DASHBOARD, PENCARIAN, NOTIFIKASI
# =====================================================================
@app.get("/api/dashboard")
def api_dashboard(user: dict = Depends(current_user)):
    return dashboard(user["id"])


@app.get("/api/analytics")
def api_analytics(rng: Literal["7d", "30d", "90d", "1y"] = Query("7d", alias="range"),
                  user: dict = Depends(current_user)):
    return analytics(user["id"], rng)


@app.get("/api/search")
def api_search(q: str = "", user: dict = Depends(current_user)):
    return search_all(user["id"], q)


@app.get("/api/notifications")
def api_notifications(user: dict = Depends(current_user)):
    """Tugas belum selesai yang lewat tenggat atau jatuh tempo dalam 3 hari."""
    limit = (dt.date.today() + dt.timedelta(days=3)).isoformat()
    return [i for i in due_items(user["id"]) if i["due_date"] and i["due_date"] <= limit][:20]


# =====================================================================
# RAPAT
# =====================================================================
@app.get("/api/meetings")
def api_list_meetings(user: dict = Depends(current_user)):
    return list_meetings(user["id"], with_summary=True)


@app.post("/api/meetings", status_code=202)
def create_meeting(
    background: BackgroundTasks,
    title: str = Form(...),
    meeting_date: str = Form(""),
    language: str = Form("id"),
    participants: str = Form(""),
    transcript_text: str = Form(""),
    n_speakers: str = Form(""),
    auto_summary: str = Form("0"),
    audio: Optional[UploadFile] = File(None),
    user: dict = Depends(current_user),
):
    title = title.strip()
    if not title:
        raise HTTPException(400, "Isi judul rapat dulu.")
    if language not in C.LANGUAGES:
        language = "id"
    try:
        day = dt.date.fromisoformat(meeting_date) if meeting_date else dt.date.today()
    except ValueError:
        raise HTTPException(400, "Format tanggal harus YYYY-MM-DD.")

    audio_tuple = None
    if audio is not None and audio.filename:
        data = audio.file.read()
        if not data:
            raise HTTPException(400, "File audio kosong.")
        audio_tuple = (data, audio.filename, audio.content_type)
    elif not transcript_text.strip():
        raise HTTPException(400, "Unggah audio atau isi transkrip teks.")

    row = get_db().table("meetings").insert({
        "user_id": user["id"],
        "title": title,
        "meeting_date": dt.datetime.combine(day, dt.time(0, 0)).isoformat(),
        "language": language,
        "participants": [p.strip() for p in participants.split(",") if p.strip()],
    }).execute().data[0]

    try:
        n_spk = max(1, min(20, int(n_speakers))) if n_speakers.strip() else None
    except ValueError:
        n_spk = None
    background.add_task(run_pipeline, user["id"], row, audio_tuple, transcript_text, n_spk,
                        auto_summary.strip().lower() in ("1", "true", "yes", "on"))
    bust_cache()
    return row


@app.get("/api/meetings/{mid}")
def api_get_meeting(mid: str, user: dict = Depends(current_user)):
    m, summ = _par(lambda: owned_meeting(user, mid), lambda: load_summary(mid))
    return {"meeting": m, "summary": summ}


@app.get("/api/meetings/{mid}/progress")
def meeting_progress(mid: str, since: int = Query(0, ge=0), user: dict = Depends(current_user)):
    """Dipolling tiap beberapa detik. Selama proses aktif, jawabannya dari memori (tanpa query ke Supabase);
    `logs` hanya berisi baris baru sejak indeks `since`."""
    st = PROGRESS.get(mid)
    if st and not st["done"] and st.get("uid") == user["id"] and st.get("status"):
        status, err = st["status"], st["error"] or st.get("error_msg")
    else:
        if st and st.get("deleted") and st.get("uid") == user["id"]:
            raise HTTPException(404, "Rapat tidak ditemukan")
        m = owned_meeting(user, mid)
        status, err = m["status"], (st or {}).get("error") or m.get("error_message")
    logs = (st or {}).get("logs", [])
    return {
        "status": status,
        "error": err,
        "active": st is not None and not st["done"],
        "logs": logs[since:],
        "log_total": len(logs),
        "i": (st or {}).get("i", 0),
        "n": (st or {}).get("n", 0),
        "cancelling": bool(st and st.get("cancel") and not st["done"]),
        "cancelled": bool(st and st.get("cancelled")),
    }


@app.delete("/api/meetings/{mid}")
def delete_meeting(mid: str, user: dict = Depends(current_user)):
    owned_meeting(user, mid)
    st = PROGRESS.get(mid)
    if st and not st["done"]:  # masih berjalan: minta berhenti, pekerja yang menghapus setelah berhenti
        st["cancel"], st["delete"] = True, True
        st["logs"].append("🛑 Penghapusan diminta — menghentikan proses…")
        _kill_diar(mid)
        return {"ok": True, "pending": True}
    purge_meeting(mid, user["id"])
    PROGRESS.pop(mid, None)
    return {"ok": True}


@app.post("/api/meetings/{mid}/cancel")
def cancel_meeting(mid: str, delete: bool = Query(False), user: dict = Depends(current_user)):
    """Hentikan proses yang sedang berjalan (transkrip/ringkasan). delete=1 sekaligus menghapus rapat & file audionya.
    Berhenti di batas langkah berikutnya (selesai segmen yang sedang diproses)."""
    m = owned_meeting(user, mid)
    st = PROGRESS.get(mid)
    if st and not st["done"]:
        st["cancel"], st["delete"] = True, bool(delete)
        st["logs"].append("🛑 Pembatalan diminta — menunggu langkah yang sedang berjalan selesai…")
        _kill_diar(mid)  # deteksi pembicara kini proses terpisah -> bisa dihentikan seketika
        return {"ok": True, "pending": True}
    # tidak ada proses aktif (mis. server di-restart saat memproses, status macet): bereskan langsung
    if delete:
        purge_meeting(mid, user["id"])
        PROGRESS.pop(mid, None)
        return {"ok": True, "deleted": True}
    if m["status"] in PROCESSING:
        if load_segments(mid):
            set_status(mid, "done")
        else:
            set_status(mid, "failed", error="Dibatalkan oleh pengguna.")
    return {"ok": True}


@app.post("/api/meetings/{mid}/regenerate", status_code=202)
def regenerate(mid: str, background: BackgroundTasks, user: dict = Depends(current_user)):
    m = owned_meeting(user, mid)
    if m["status"] in PROCESSING and mid in PROGRESS and not PROGRESS[mid]["done"]:
        raise HTTPException(409, "Rapat ini sedang diproses.")
    if not load_segments(mid):
        raise HTTPException(400, "Tidak ada transkrip.")
    set_status(mid, "summarizing")
    background.add_task(run_regenerate, m)
    return {"ok": True}


@app.get("/api/meetings/{mid}/transcript")
def get_transcript(mid: str, user: dict = Depends(current_user)):
    def audio_info():
        try:
            rows = (get_db().table("audio_files").select("storage_path").eq("meeting_id", mid)
                    .limit(1).execute().data)
            if rows:
                signed = get_db().storage.from_(C.BUCKET).create_signed_url(rows[0]["storage_path"], 3600)
                return True, signed.get("signedURL") or signed.get("signedUrl")
        except Exception:
            pass
        return False, None

    # kepemilikan, segmen, dan URL audio tidak saling bergantung -> ambil bersamaan
    m, segs, (has_audio, audio_url) = _par(lambda: owned_meeting(user, mid), lambda: load_segments(mid), audio_info)
    return {"segments": segs, "audio_url": audio_url, "has_audio": has_audio,
            "participants": m.get("participants") or [], "confidence_min": C.CONFIDENCE_MIN}


class SpeakerPart(BaseModel):
    start: float = Field(ge=0)
    end: float = Field(ge=0)
    speaker: str = Field(min_length=1, max_length=120)
    score: Optional[float] = Field(None, ge=0, le=1)
    manual: bool = False
    w0: Optional[int] = Field(None, ge=0)  # kata pertama & terakhir yang diblok pengguna
    w1: Optional[int] = Field(None, ge=0)


class SpeakerRow(BaseModel):
    confidence: Optional[float] = Field(None, ge=0, le=1)
    parts: Optional[list[SpeakerPart]] = Field(None, max_length=200)
    text: Optional[str] = Field(None, max_length=20000)  # diisi hanya bila kata dikoreksi
    segment_index: int
    speaker: str = ""
    speaker_count: int = Field(1, ge=1, le=20)


class SpeakersBody(BaseModel):
    rows: list[SpeakerRow]


_reindex_lock = threading.Lock()


def reindex_transcript(mid: str) -> None:
    with _reindex_lock:  # cegah dua penyimpanan menulis indeks bersamaan
        try:
            save_chunks(mid, load_segments(mid))
        except Exception as e:  # indeks lama tetap ada bila Ollama sedang tidak aktif
            print(f"[indeks tanya-jawab] gagal diperbarui: {e}")


@app.put("/api/meetings/{mid}/speakers")
def save_speakers(mid: str, body: SpeakersBody, background: BackgroundTasks, user: dict = Depends(current_user)):
    """Simpan pembicara (boleh lebih dari satu, dipisah koma) dan jumlah pembicara per sesi bicara."""
    owned_meeting(user, mid)
    have = seg_extras()
    count_saved = "speaker_count" in have
    conf_saved = has_conf_columns()
    if any(p.end <= p.start for r in body.rows for p in (r.parts or [])):
        raise HTTPException(400, "Waktu selesai harus lebih besar dari waktu mulai.")

    local = threading.local()  # satu klien Supabase per thread: koneksinya tidak boleh dipakai bersamaan

    def save_row(r: SpeakerRow) -> None:
        sp = r.speaker.strip()[:120] or None
        payload: dict = {"speaker": sp}
        if count_saved:
            payload["speaker_count"] = r.speaker_count if sp else None
        if conf_saved:
            payload["speaker_confidence"] = r.confidence
            payload["speaker_parts"] = [p.model_dump() for p in r.parts] if r.parts else None
        if r.text and r.text.strip():
            payload["text"] = r.text.strip()
        for attempt in range(3):  # ulangi bila koneksi ke Supabase sempat terputus
            try:
                if not hasattr(local, "db"):
                    local.db = get_db()
                (local.db.table("transcript_segments").update(payload)
                 .eq("meeting_id", mid).eq("segment_index", r.segment_index).execute())
                return
            except Exception as e:
                if hasattr(local, "db"):
                    del local.db  # buat koneksi baru pada percobaan berikutnya
                if attempt == 2:
                    print(f"[simpan pembicara] sesi {r.segment_index} gagal: {e!r}")
                    raise HTTPException(500, f"Gagal menyimpan pembicara: {str(e)[:200]}")
                time.sleep(0.5 * (attempt + 1))

    rows = body.rows[:5000]
    list(_POOL.map(save_row, rows))
    if any(r.text for r in rows):
        background.add_task(reindex_transcript, mid)  # agar tanya-jawab memakai teks yang sudah dikoreksi
    return {"ok": True, "saved": len(body.rows), "count_saved": count_saved, "parts_saved": conf_saved}


def _segment_or_404(mid: str, idx: int) -> dict:
    for s in load_segments(mid):
        if s["segment_index"] == idx:
            return s
    raise HTTPException(404, "Sesi tidak ditemukan.")


DIAR: dict[str, dict] = {}
_diar_slot = threading.Semaphore(1)


class DiarizeBody(BaseModel):
    n_speakers: Optional[int] = Field(None, ge=1, le=20)


def _run_diarize(mid: str, n_speakers: Optional[int]) -> None:
    st = DIAR[mid]
    try:
        with _diar_slot:
            src = audio_source(mid)
            turns = diarize(src, n_speakers=n_speakers)
            segs = load_segments(mid)
            found = assign_speakers(turns, segs)
            try:
                for i, extra in annotate_segments(_decode_pcm(src), turns, segs).items():
                    if i in found:
                        names = [n.strip() for n in found[i]["speaker"].split(",")]
                        parts = [p for p in extra["speaker_parts"] if p["speaker"] in names]
                        if parts:
                            total = sum(p["end"] - p["start"] for p in parts)
                            found[i]["speaker_parts"] = parts
                            found[i]["speaker_confidence"] = round(
                                sum(p["score"] * (p["end"] - p["start"]) for p in parts) / total, 3)
            except Exception as e:
                print(f"[skor suara] dilewati: {e}")
            st["result"] = [{"segment_index": i, **v} for i, v in sorted(found.items())]
            st["speakers"] = len({w for _, _, w in turns})
            st["scores"] = {str(k): v for k, v in _DIAR_INFO.items()}
    except HTTPException as e:
        st["error"] = str(e.detail)
    except Exception as e:
        st["error"] = str(e)
    finally:
        st["done"] = True


@app.post("/api/meetings/{mid}/diarize")
def start_diarize(mid: str, body: DiarizeBody, background: BackgroundTasks, user: dict = Depends(current_user)):
    """Deteksi siapa yang berbicara di tiap sesi (jalan di latar belakang; hasilnya diambil lewat GET)."""
    owned_meeting(user, mid)
    ok, why = diarize_available()
    if not ok:
        raise HTTPException(501, why)
    if mid in DIAR and not DIAR[mid]["done"]:
        raise HTTPException(409, "Deteksi pembicara masih berjalan.")
    if len(DIAR) > 50:
        for k in [k for k, v in DIAR.items() if v["done"]][:25]:
            DIAR.pop(k, None)
    DIAR[mid] = {"done": False, "error": None, "result": None, "speakers": 0}
    background.add_task(_run_diarize, mid, body.n_speakers)
    return {"ok": True}


@app.get("/api/meetings/{mid}/diarize")
def diarize_status(mid: str, user: dict = Depends(current_user)):
    owned_meeting(user, mid)
    return DIAR.get(mid) or {"done": True, "error": None, "result": None, "speakers": 0, "idle": True}


@app.get("/api/meetings/{mid}/segments/{idx}/audio")
def segment_audio(mid: str, idx: int, user: dict = Depends(current_user)):
    """Klip audio satu sesi bicara (WAV)."""
    owned_meeting(user, mid)
    s = _segment_or_404(mid, idx)
    if s.get("start_sec") is None:
        raise HTTPException(400, "Sesi ini tidak punya penanda waktu (transkrip teks).")
    try:
        wav = cut_clip(audio_source(mid), s["start_sec"], s.get("end_sec"))
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, str(e))
    name = f"{idx + 1:03d}_{safe_name(s.get('speaker') or 'sesi')}_{fmt_time(s['start_sec']).replace(':', '-')}.wav"
    return Response(wav, media_type="audio/wav",
                    headers={"Content-Disposition": f'attachment; filename="{name}"',
                             "Cache-Control": "private, max-age=3600"})


@app.get("/api/meetings/{mid}/clips.zip")
def clips_zip(mid: str, user: dict = Depends(current_user)):
    """Semua klip audio per sesi bicara dalam satu ZIP (nama file memuat nomor, pembicara, waktu)."""
    m = owned_meeting(user, mid)
    segs = [s for s in load_segments(mid) if s.get("start_sec") is not None]
    if not segs:
        raise HTTPException(404, "Tidak ada sesi dengan penanda waktu.")
    try:
        src = audio_source(mid)
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w", zipfile.ZIP_STORED) as z:
            for s in segs:
                name = (f"{s['segment_index'] + 1:03d}_{safe_name(s.get('speaker') or 'tanpa-nama')}_"
                        f"{fmt_time(s['start_sec']).replace(':', '-')}.wav")
                z.writestr(name, cut_clip(src, s["start_sec"], s.get("end_sec")))
    except HTTPException:
        raise
    except Exception as e:
        raise HTTPException(500, str(e))
    return Response(buf.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": f'attachment; filename="{safe_name(m["title"])}_klip.zip"'})


def _download(content: str, filename: str, media: str) -> Response:
    return Response(content, media_type=f"{media}; charset=utf-8",
                    headers={"Content-Disposition": f'attachment; filename="{filename}"'})


@app.get("/api/meetings/{mid}/export/summary.md")
def export_summary(mid: str, user: dict = Depends(current_user)):
    m = owned_meeting(user, mid)
    summ = load_summary(mid)
    if not summ:
        raise HTTPException(404, "Belum ada ringkasan.")
    return _download(summary_markdown(m, summ, load_items(mid)),
                     f"{safe_name(m['title'])}.md", "text/markdown")


@app.get("/api/meetings/{mid}/export/transcript.txt")
def export_transcript(mid: str, user: dict = Depends(current_user)):
    m = owned_meeting(user, mid)
    segs = load_segments(mid)
    if not segs:
        raise HTTPException(404, "Belum ada transkrip.")
    text = build_transcript_text(segs)
    detail = [f"{fmt_time(p['start'])}-{fmt_time(p['end'])}  {p['speaker']}"
              for s_ in segs for p in (s_.get("speaker_parts") or [])]
    if detail:
        text += "\n\nRINCIAN WAKTU BICARA\n" + "\n".join(detail)
    return _download(text,
                     f"{safe_name(m['title'])}_transkrip.txt", "text/plain")


# =====================================================================
# ACTION ITEMS
# =====================================================================
@app.get("/api/meetings/{mid}/actions")
def meeting_actions(mid: str, user: dict = Depends(current_user)):
    _, items = _par(lambda: owned_meeting(user, mid), lambda: load_items(mid))
    return items


@app.get("/api/tasks")
def all_tasks(user: dict = Depends(current_user)):
    meetings = list_meetings(user["id"])
    titles = {m["id"]: m["title"] for m in meetings}
    ids = list(titles)
    items = [dict(i, meeting_title=titles.get(i["meeting_id"], "")) for i in _user_items(user["id"], ids)]
    items.sort(key=lambda i: (i["status"] in ("done", "cancelled"), i["due_date"] is None, i["due_date"] or ""))
    return items


class ActionPatch(BaseModel):
    status: Literal["open", "in_progress", "done", "cancelled"]


@app.patch("/api/actions/{aid}")
def patch_action(aid: str, body: ActionPatch, user: dict = Depends(current_user)):
    db = get_db()
    rows = db.table("action_items").select("id,meeting_id").eq("id", aid).limit(1).execute().data
    if not rows or not get_meeting(user["id"], rows[0]["meeting_id"]):
        raise HTTPException(404, "Action item tidak ditemukan")
    db.table("action_items").update({"status": body.status}).eq("id", aid).execute()
    bust_cache()
    return {"ok": True}


# =====================================================================
# TANYA-JAWAB (streaming teks biasa)
# =====================================================================
def _stream(messages: list[dict], on_done=None) -> StreamingResponse:
    def gen():
        parts: list[str] = []
        try:
            for part in llm_chat(messages, stream=True):
                t = part.message.content or ""
                parts.append(t)
                yield t
        except Exception as e:
            yield f"\n\n⚠️ Gagal menjawab: {e}"
            return
        if on_done:
            try:
                on_done(strip_think("".join(parts)))
            except Exception:
                pass

    return StreamingResponse(gen(), media_type="text/plain; charset=utf-8",
                             headers={"X-Accel-Buffering": "no", "Cache-Control": "no-cache"})


class ChatBody(BaseModel):
    question: str
    history: list[dict] = []  # hanya dipakai chat lintas rapat


def get_or_create_session(user_id: str, meeting_id: str) -> str:
    db = get_db()
    rows = (db.table("chat_sessions").select("id").eq("user_id", user_id)
            .eq("meeting_id", meeting_id).limit(1).execute().data)
    if rows:
        return rows[0]["id"]
    return db.table("chat_sessions").insert(
        {"user_id": user_id, "meeting_id": meeting_id, "title": "Tanya jawab rapat"}
    ).execute().data[0]["id"]


@app.get("/api/meetings/{mid}/chat")
def chat_history(mid: str, user: dict = Depends(current_user)):
    owned_meeting(user, mid)
    sid = get_or_create_session(user["id"], mid)
    return (get_db().table("chat_messages").select("role,content").eq("session_id", sid)
            .order("created_at").execute().data)


@app.post("/api/meetings/{mid}/chat")
def chat_meeting(mid: str, body: ChatBody, user: dict = Depends(current_user)):
    owned_meeting(user, mid)
    q = body.question.strip()
    if not q:
        raise HTTPException(400, "Pertanyaan kosong.")
    db = get_db()
    sid = get_or_create_session(user["id"], mid)
    history = (db.table("chat_messages").select("role,content").eq("session_id", sid)
               .order("created_at").execute().data)
    db.table("chat_messages").insert({"session_id": sid, "role": "user", "content": q}).execute()

    ctx, sources = retrieve_context(mid, q)
    summ = load_summary(mid)
    context = (f"## Ringkasan\n{summ['summary']}\n\n" if summ else "") + f"## Kutipan transkrip\n{ctx}"
    messages = (
        [{"role": "system", "content": f"{CHAT_SYSTEM}\n\n{context}"}]
        + [{"role": m["role"], "content": m["content"]} for m in history[-8:]]
        + [{"role": "user", "content": q}]
    )

    def save(answer: str):
        db.table("chat_messages").insert({
            "session_id": sid, "role": "assistant", "content": answer,
            "sources": sources, "model": C.CHAT_MODEL,
        }).execute()

    return _stream(messages, save)


@app.post("/api/chat")
def chat_global(body: ChatBody, user: dict = Depends(current_user)):
    """Tanya jawab lintas rapat: memakai ringkasan rapat-rapat terbaru (tidak disimpan di DB)."""
    q = body.question.strip()
    if not q:
        raise HTTPException(400, "Pertanyaan kosong.")
    ctx = global_context(user["id"])
    if not ctx:
        def empty():
            yield "Belum ada rapat yang selesai diproses, jadi belum ada yang bisa saya jawab."
        return StreamingResponse(empty(), media_type="text/plain; charset=utf-8")
    hist = [{"role": m.get("role"), "content": str(m.get("content", ""))}
            for m in body.history[-8:] if m.get("role") in ("user", "assistant")]
    messages = ([{"role": "system", "content": f"{GLOBAL_CHAT_SYSTEM}\n\n{ctx}"}]
                + hist + [{"role": "user", "content": q}])
    return _stream(messages)


# =====================================================================
# SISTEM: cek Ollama & tes audio
# =====================================================================
@app.get("/api/system/check")
def system_check(user: dict = Depends(current_user)):
    out = {"ollama": ollama_url(), "ok": False, "models": [], "error": None}
    try:
        names = set()
        for m in get_ollama().list()["models"]:
            try:
                names.add(m.model)
            except AttributeError:
                names.add(m["name"])
        out["ok"] = True
        for role, n in (("Audio", C.AUDIO_MODEL), ("Chat", C.CHAT_MODEL), ("Embedding", C.EMBED_MODEL)):
            out["models"].append({"role": role, "name": n, "available": n in names or f"{n}:latest" in names})
    except Exception as e:
        out["error"] = str(e)
    try:  # status migrasi database (kolom skor suara & jumlah pembicara)
        have = seg_extras(force=True)
        out["schema"] = {"columns": {c: (c in have) for c in _SEG_EXTRA}, "ok": len(have) == len(_SEG_EXTRA),
                         "migration": "migrasi_skor_suara.sql"}
    except Exception as e:
        out["schema"] = {"ok": False, "error": str(e)[:200]}
    return out


@app.post("/api/system/test-audio")
def test_audio(audio: UploadFile = File(...), language: str = Form("id"), user: dict = Depends(current_user)):
    data = audio.file.read()
    if not data:
        raise HTTPException(400, "File kosong.")
    try:
        segs, _ = transcribe_audio(data, audio.filename or "test.wav", language)
    except Exception as e:
        raise HTTPException(400, str(e))
    return {"text": " ".join(s["text"] for s in segs)}


# =====================================================================
# FRONTEND (HTML + CSS + JS dalam satu string)
# =====================================================================
INDEX_HTML = r'''<!doctype html>
<html lang="id">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>MeetFlow – AI Meeting Assistant</title>
<link rel="icon" href="data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 32 32'%3E%3Crect width='32' height='32' rx='9' fill='%236a4bf5'/%3E%3Cpath d='M9 12v8M13 8v16M17 11v10M21 9v14M25 13v6' stroke='white' stroke-width='2.4' stroke-linecap='round'/%3E%3C/svg%3E">
<link rel="preconnect" href="https://fonts.googleapis.com">
<link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>
<link href="https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap" rel="stylesheet">
<style>
:root{
  --bg1:#e8e4ff;--bg2:#f6f4ff;--card:rgba(255,255,255,.88);--card-b:rgba(255,255,255,.95);
  --text:#1c1940;--muted:#6d6a92;--line:rgba(110,92,230,.14);--p:#6a4bf5;--p2:#4b35d8;--pl:#efeaff;
  --green:#18b27a;--red:#ef4444;--orange:#f59e0b;--blue:#3b82f6;--input:#fff;
  --shadow:0 14px 38px rgba(91,75,240,.10);--r:22px;
}
[data-theme=dark]{
  --bg1:#0d0b22;--bg2:#171438;--card:rgba(33,29,76,.94);--card-b:rgba(130,115,255,.2);
  --text:#ecebff;--muted:#a3a0cc;--line:rgba(160,150,255,.16);--pl:rgba(106,75,245,.24);--input:rgba(255,255,255,.06);
  --shadow:0 14px 38px rgba(0,0,0,.4);
}
*{box-sizing:border-box}
html,body{margin:0}
body{font-family:Inter,ui-sans-serif,system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;color:var(--text);min-height:100vh;
  font-size:14px;-webkit-font-smoothing:antialiased}
body{background:var(--bg2)}
body::before{content:"";position:fixed;inset:0;z-index:-1;pointer-events:none;
  background:url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='160' height='160'%3E%3Cfilter id='n'%3E%3CfeTurbulence type='fractalNoise' baseFrequency='.85' numOctaves='2' stitchTiles='stitch'/%3E%3C/filter%3E%3Crect width='160' height='160' filter='url(%23n)' opacity='.18'/%3E%3C/svg%3E"),
  radial-gradient(rgba(125,105,240,.45) 1.2px,transparent 1.8px) 0 0/18px 18px,
  radial-gradient(1200px 600px at 80% -10%,rgba(150,125,255,.28),transparent 60%),
  linear-gradient(135deg,var(--bg1),var(--bg2) 48%,var(--bg1))}
a{color:inherit;text-decoration:none}
button,input,select,textarea{font:inherit;color:inherit}
button{cursor:pointer}
h1,h2,h3,h4,p{margin:0}
.ic{flex:none;vertical-align:middle}
.hidden{display:none!important}

/* ---------- shell ---------- */
.shell{display:grid;grid-template-columns:228px minmax(0,1fr);gap:22px;padding:14px 18px 14px 14px;min-height:100vh}
.sidebar{position:sticky;top:14px;height:calc(100vh - 28px);border-radius:26px;color:#fff;padding:22px 14px 14px;display:flex;flex-direction:column;
  background:radial-gradient(300px 260px at 20% 0%,rgba(150,130,255,.35),transparent 70%),linear-gradient(175deg,#4a3bc2 0%,#30267f 55%,#3a2fa6 100%);
  box-shadow:0 20px 50px rgba(60,40,170,.35);z-index:30}
.brand{display:flex;align-items:center;gap:10px;padding:0 8px 26px}
.brand b{font-size:19px;font-weight:700;letter-spacing:-.2px;display:block;line-height:1.1}
.brand small{font-size:10.5px;opacity:.75}
.nav{display:flex;flex-direction:column;gap:6px}
.nav a{display:flex;align-items:center;gap:12px;padding:12px 14px;border-radius:14px;font-weight:500;color:rgba(255,255,255,.88);transition:.15s}
.nav a:hover{background:rgba(255,255,255,.1)}
.nav a.active{background:linear-gradient(135deg,rgba(130,110,255,.75),rgba(105,80,235,.75));color:#fff;box-shadow:inset 0 0 0 1px rgba(255,255,255,.18),0 8px 18px rgba(30,15,120,.3)}
::view-transition-old(root),::view-transition-new(root){animation:none;mix-blend-mode:normal}
.me{margin-top:auto;display:flex;align-items:center;gap:10px;padding:14px 8px 4px;border-top:1px solid rgba(255,255,255,.12)}
.avatar{width:38px;height:38px;border-radius:50%;display:grid;place-items:center;font-weight:700;color:#fff;flex:none;
  background:linear-gradient(135deg,#a58bff,#6a4bf5);box-shadow:0 0 0 2px rgba(255,255,255,.5)}
.me div{min-width:0;flex:1}
.me b{display:block;font-size:12.5px;white-space:nowrap;overflow:hidden;text-overflow:ellipsis}
.me small{opacity:.7;font-size:11px;display:block;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.me button{background:none;border:0;color:#fff;opacity:.75;padding:6px;border-radius:8px}
.me button:hover{background:rgba(255,255,255,.12);opacity:1}

.main{min-width:0;padding-bottom:20px}
.topbar{display:flex;align-items:center;gap:14px;margin-bottom:18px}
.burger{display:none;border:0;background:var(--card);border-radius:12px;padding:10px;box-shadow:var(--shadow)}
.search{flex:1;max-width:560px;display:flex;align-items:center;gap:10px;background:var(--card);border:1px solid var(--card-b);border-radius:999px;padding:0 18px;height:50px;box-shadow:var(--shadow)}
.search input{flex:1;border:0;background:none;outline:none;min-width:0}
.search input::placeholder{color:var(--muted)}
.kbd{font-size:12px;color:var(--muted)}
.spacer{flex:1}
.icon-btn{position:relative;width:46px;height:46px;border-radius:50%;border:1px solid var(--card-b);background:var(--card);display:grid;place-items:center;box-shadow:var(--shadow)}
.icon-btn .badge{position:absolute;top:-3px;right:-3px;min-width:19px;height:19px;border-radius:99px;background:#ef4444;color:#fff;font-size:10.5px;font-weight:700;display:grid;place-items:center;padding:0 5px;border:2px solid #fff}
.rec-pill{display:flex;align-items:center;gap:8px;border-radius:99px;padding:8px 14px;background:#fff0f0;color:#c62828;font-weight:600;font-size:12.5px;border:1px solid #ffd1d1}
.rec-pill i{width:8px;height:8px;border-radius:50%;background:#ef4444;animation:blink 1s infinite}
@keyframes blink{50%{opacity:.25}}
.pop{position:absolute;right:0;top:54px;width:330px;background:var(--card-b);background:var(--input);border:1px solid var(--line);border-radius:18px;box-shadow:0 24px 60px rgba(40,20,140,.25);padding:12px;z-index:50;text-align:left}
[data-theme=dark] .pop{background:#201c4d}
.pop h4{padding:6px 8px 8px;font-size:13px}
.pop a{display:block;padding:9px 10px;border-radius:12px}
.pop a:hover{background:var(--pl)}
.pop small{color:var(--muted);display:block;margin-top:2px}
.pop-wrap{position:relative}

/* ---------- cards ---------- */
.card{background:var(--card);border:1px solid var(--card-b);border-radius:var(--r);box-shadow:var(--shadow);padding:20px;position:relative;min-width:0}
.card h3{font-size:16px;font-weight:700;display:flex;align-items:center;gap:10px}
.card-h{display:flex;align-items:center;justify-content:space-between;gap:10px;margin-bottom:14px}
.link{color:var(--p);font-weight:600;font-size:12.5px;display:inline-flex;gap:5px;align-items:center;background:none;border:0;padding:0}
.muted{color:var(--muted)}
.small{font-size:12px}

.dash{display:grid;grid-template-columns:repeat(12,minmax(0,1fr));gap:18px;grid-auto-flow:row dense}
.hero{grid-column:span 9;min-height:268px;overflow:hidden;padding:0;
  background:linear-gradient(120deg,rgba(255,255,255,.7),rgba(220,212,255,.75) 55%,rgba(200,188,255,.8))}
[data-theme=dark] .hero{background:linear-gradient(120deg,rgba(60,50,140,.55),rgba(40,34,110,.7))}
.ai-card{grid-column:span 3;overflow:hidden}
.stat{grid-column:span 3;display:flex;align-items:center;gap:14px;padding:18px;overflow:hidden}
.analytics{grid-column:span 5}
.recent{grid-column:span 4}
.upcoming{grid-column:span 3;grid-row:span 2;display:flex;flex-direction:column}
.quick{grid-column:span 5}
.banner{grid-column:span 4}

/* hero */
.hero-in{position:relative;display:grid;grid-template-columns:minmax(290px,1.2fr) minmax(260px,1.25fr) minmax(150px,.65fr);align-items:center;height:100%;padding:30px 30px 26px;gap:8px;min-height:268px}
.hero h1{font-size:clamp(26px,2.5vw,34px);white-space:nowrap;line-height:1.14;font-weight:800;letter-spacing:-.8px}
.hero h1 em{font-style:normal;background:linear-gradient(90deg,#6a4bf5,#4b35d8);-webkit-background-clip:text;background-clip:text;color:transparent;position:relative;display:inline-block}
.hero h1 em::after{content:"";position:absolute;left:0;right:-6px;bottom:-5px;height:7px;border-radius:99px;border-bottom:3px solid #6a4bf5;border-radius:0 0 60px 60px/0 0 12px 12px;opacity:.9}
.hero p.sub{margin:16px 0 18px;color:var(--muted);font-size:15px;line-height:1.5;max-width:300px}
.chips{display:flex;gap:6px;flex-wrap:wrap}
.chip{display:inline-flex;gap:5px;align-items:center;padding:6px 9px;white-space:nowrap;border-radius:99px;background:rgba(255,255,255,.7);border:1px solid var(--line);font-size:11.5px;font-weight:500}
[data-theme=dark] .chip{background:rgba(255,255,255,.08)}
.chip .ic{color:var(--p)}
.rec-core{display:flex;flex-direction:column;align-items:center;justify-content:center;gap:2px;position:relative;isolation:isolate}
.wave-row{display:flex;align-items:center;gap:0;justify-content:center;width:100%}
canvas.wave{width:clamp(70px,13vw,190px);height:88px;flex:1;max-width:190px}
.mic-btn{position:relative;width:104px;height:104px;border-radius:50%;border:0;display:grid;place-items:center;color:#fff;flex:none;
  background:radial-gradient(circle at 35% 25%,#8d74ff,#5035d8 70%);box-shadow:0 0 0 12px rgba(120,95,255,.14),0 0 0 26px rgba(120,95,255,.08),0 18px 40px rgba(80,50,220,.45);transition:.2s}
.mic-btn:hover{transform:scale(1.04)}
.mic-btn.rec::after{content:"";position:absolute;inset:-12px;border-radius:50%;background:rgba(120,95,255,.22);z-index:-1;pointer-events:none;animation:pulse 1.6s infinite}
@keyframes pulse{50%{transform:scale(1.35);opacity:0}}
.timer{font-size:22px;font-weight:800;letter-spacing:.5px;margin-top:16px;font-variant-numeric:tabular-nums}
.rec-label{display:flex;align-items:center;gap:7px;font-size:13px;font-weight:500}
.rec-label i{width:9px;height:9px;border-radius:50%;background:#ef4444;display:inline-block}
.rec-label.paused i{background:var(--orange)}
.rec-label.idle i{background:#a8a4d6}
.rec-actions{display:flex;gap:12px;margin-top:14px}
.btn{display:inline-flex;align-items:center;justify-content:center;gap:8px;border-radius:14px;border:1px solid var(--line);background:var(--input);padding:10px 18px;font-weight:600;transition:.15s}
.btn:hover{transform:translateY(-1px)}
.btn.primary{background:linear-gradient(135deg,#7a5cff,#4e38dc);color:#fff;border:0;box-shadow:0 10px 22px rgba(90,60,230,.35)}
.btn.danger{background:linear-gradient(135deg,#f65b5b,#e11d48);color:#fff;border:0;box-shadow:0 10px 22px rgba(225,29,72,.3)}
.btn.sm{padding:7px 12px;font-size:12.5px;border-radius:11px}
.btn:disabled{opacity:.5;cursor:not-allowed;transform:none}
.live-badge{position:absolute;top:18px;right:20px;display:flex;align-items:center;gap:7px;font-size:11.5px;padding:5px 11px;border-radius:99px;background:rgba(255,255,255,.8);border:1px solid var(--line);z-index:2}
.live-badge i{width:8px;height:8px;border-radius:50%;background:var(--green)}
.mic-art{width:100%;max-width:230px;justify-self:end;align-self:end;margin-bottom:-6px}

/* AI card */
.ai-card h3{color:var(--text);font-size:16px}
.ai-card .ask{margin-top:6px;background:#fff;border-radius:16px;padding:12px 12px 12px 14px;box-shadow:0 8px 22px rgba(90,60,230,.12);display:flex;gap:8px;align-items:flex-end;position:relative;z-index:1}
[data-theme=dark] .ai-card .ask{background:rgba(255,255,255,.08)}
.ask textarea{flex:1;border:0;background:none;resize:none;outline:none;min-height:42px;font-size:13px;line-height:1.35;color:var(--text)}
.ask textarea::placeholder{color:var(--muted)}
.go{width:34px;height:34px;border-radius:50%;border:0;background:linear-gradient(135deg,#7a5cff,#4e38dc);color:#fff;display:grid;place-items:center;flex:none}
.robot{position:absolute;right:6px;bottom:-4px;width:150px;pointer-events:none}

/* stats */
.stat .bub{width:52px;height:52px;border-radius:50%;display:grid;place-items:center;flex:none}
.bub.violet{background:#e6e0ff;color:#5b3fe0}.bub.green{background:#d9f5e8;color:#18b27a}.bub.blue{background:#dbe8ff;color:#3b6ff0}.bub.orange{background:#ffe9d1;color:#ef8a17}
[data-theme=dark] .bub{filter:brightness(.9)}
.stat .t b{font-size:26px;font-weight:800;line-height:1;display:block;letter-spacing:-.5px}
.stat .t span{display:block;color:var(--muted);font-size:12.5px;margin:4px 0 6px}
.delta{font-size:12px;font-weight:700;display:inline-flex;gap:2px;align-items:center}
.delta.up{color:var(--green)}.delta.down{color:var(--red)}.delta.flat{color:var(--muted)}
.stat .spark{flex:1;min-width:60px;height:56px;align-self:flex-end}
.stat .spark svg{width:100%;height:100%;display:block}

/* analytics */
.seg{display:flex;gap:4px;align-items:center}
.seg button{border:0;background:none;padding:6px 12px;border-radius:99px;font-weight:600;font-size:12.5px;color:var(--muted)}
.seg button.on{background:var(--pl);color:var(--p)}
.chart{position:relative;height:215px}
.chart svg{width:100%;height:100%;display:block;overflow:visible}
.tip{position:absolute;pointer-events:none;background:var(--input);border:1px solid var(--line);box-shadow:0 10px 26px rgba(60,40,170,.18);border-radius:12px;padding:7px 11px;font-size:12px;transform:translate(-50%,-115%);white-space:nowrap;z-index:5}
[data-theme=dark] .tip{background:#2a2566}
.tip b{display:flex;gap:6px;align-items:center;font-weight:600}
.tip b i{width:8px;height:8px;border-radius:50%;background:var(--p);display:inline-block}

/* lists */
.m-row{display:flex;gap:12px;align-items:center;padding:9px 0;cursor:pointer;border-radius:12px}
.m-row+.m-row{border-top:1px solid var(--line)}
.thumb{width:60px;height:50px;border-radius:12px;display:grid;place-items:center;color:#fff;flex:none}
.thumb.t0{background:linear-gradient(135deg,#8c7bff,#5a46d8)}.thumb.t1{background:linear-gradient(135deg,#f7a15b,#e0586f)}.thumb.t2{background:linear-gradient(135deg,#46c2a6,#3a7bd5)}
.m-row .t{flex:1;min-width:0}
.m-row b{display:block;font-size:13px;font-weight:600;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
.m-row small{color:var(--muted);display:flex;gap:6px;align-items:center;margin-top:4px;font-size:12px}
.st{font-size:10.5px;font-weight:600;border-radius:99px;padding:4px 9px;white-space:nowrap}
.st.done{background:#d9f5e8;color:#0f8a5b}.st.failed{background:#ffdede;color:#c62828}
.st.work{background:#e6e0ff;color:#5b3fe0}
.pr{font-size:10.5px;font-weight:600;border-radius:99px;padding:4px 10px}
.pr.high{background:#ffe3e3;color:#d33}.pr.medium{background:#dfe9ff;color:#3563d8}.pr.low{background:#e9eef2;color:#5f7083}
[data-theme=dark] .pr.low{background:rgba(255,255,255,.1);color:#cbd5e1}
.task-row{display:flex;align-items:flex-start;gap:12px;padding:11px 0}
.task-row+.task-row{border-top:1px solid var(--line)}
.circle{width:24px;height:24px;border-radius:50%;border:2px solid #cfc9f3;background:none;flex:none;display:grid;place-items:center;color:#fff;padding:0;margin-top:1px}
.circle:hover{border-color:var(--p)}
.circle.on{background:var(--green);border-color:var(--green)}
.task-row .t{flex:1;min-width:0}
.task-row b{display:block;font-weight:600;font-size:13px}
.task-row small{display:flex;gap:6px;align-items:center;color:var(--muted);margin-top:5px;font-size:12px}
.task-row .pr{margin-left:auto}
.cal-art{margin-top:auto;text-align:center;padding-top:10px}
.cal-art svg{width:150px}
.cal-art p{font-size:15px;font-weight:600;line-height:1.35;margin-top:4px}
.empty{color:var(--muted);text-align:center;padding:26px 10px;font-size:13px}

.qa-grid{display:grid;grid-template-columns:repeat(4,1fr);gap:12px}
.qa{border:1px solid var(--line);background:var(--input);border-radius:16px;padding:16px 6px;min-width:0;text-align:center;display:flex;flex-direction:column;align-items:center;gap:6px;transition:.15s}
.qa:hover{transform:translateY(-2px);box-shadow:var(--shadow)}
.qa b{font-size:12.5px;font-weight:600;line-height:1.2}.qa small{font-size:10.5px;color:var(--muted);line-height:1.25}
.qa.main{background:linear-gradient(145deg,#7a5cff,#4a35d6);color:#fff;border:0;box-shadow:0 12px 26px rgba(90,60,230,.4)}
.qa.main small{color:rgba(255,255,255,.8)}
.qa .ic{color:var(--p2)}.qa.main .ic{color:#fff}
.banner{background:linear-gradient(135deg,#2b2380,#1c1654 60%,#3a2c9a);color:#fff;border-radius:var(--r);padding:24px;position:relative;overflow:hidden;box-shadow:var(--shadow);display:flex;flex-direction:column;justify-content:center}
.banner h3{font-size:17px;margin-bottom:8px;max-width:210px}
.banner p{font-size:12.5px;opacity:.8;max-width:190px;line-height:1.45;margin-bottom:16px}
.banner .btn{background:#fff;color:#2b2380;border:0;align-self:flex-start}
.banner svg{position:absolute;right:-10px;bottom:-12px;width:170px;opacity:.95}

/* ---------- pages ---------- */
.page-h{display:flex;align-items:center;justify-content:space-between;gap:14px;margin-bottom:18px;flex-wrap:wrap}
.page-h h2{font-size:26px;font-weight:800;letter-spacing:-.5px}
.page-h .sub{color:var(--muted);margin-top:4px}
.stack{display:flex;flex-direction:column;gap:14px}
.list-card{display:flex;gap:14px;align-items:center;padding:16px 18px;cursor:pointer;transition:.15s}
.list-card:hover{transform:translateY(-2px)}
.list-card .t{flex:1;min-width:0}
.list-card b{font-size:15px;display:block}
.list-card small{color:var(--muted);margin-top:5px;display:block}
.tabs{display:flex;gap:6px;border-bottom:1px solid var(--line);margin:4px 0 18px;flex-wrap:wrap}
.tabs button{border:0;background:none;padding:11px 16px;font-weight:600;color:var(--muted);border-bottom:3px solid transparent;margin-bottom:-1px;display:flex;gap:8px;align-items:center}
.tabs button.on{color:var(--p);border-color:var(--p)}
.field{display:flex;flex-direction:column;gap:6px;margin-bottom:14px}
.field label{font-size:12.5px;font-weight:600;color:var(--muted)}
.field input,.field select,.field textarea,.sel{border:1px solid var(--line);background:var(--input);border-radius:13px;padding:11px 14px;outline:none;min-width:0}
.field input:focus,.field select:focus,.field textarea:focus{border-color:var(--p);box-shadow:0 0 0 3px rgba(106,75,245,.15)}
.sel{padding:8px 12px;border-radius:11px;font-size:12.5px}
.cols2{display:grid;grid-template-columns:1fr 1fr;gap:14px}
.drop{display:flex;flex-direction:column;align-items:center;gap:8px;border:2px dashed rgba(106,75,245,.35);border-radius:18px;padding:34px 16px;text-align:center;background:rgba(106,75,245,.04);cursor:pointer;color:var(--muted)}
.drop.over,.drop:hover{border-color:var(--p);background:rgba(106,75,245,.09)}
.drop b{color:var(--text)}
.drop input{display:none}
.note{font-size:12px;color:var(--muted);margin-top:10px;line-height:1.5}
.err{background:#ffe9e9;color:#b42318;border-radius:13px;padding:11px 14px;margin:10px 0;white-space:pre-wrap;font-size:13px}
[data-theme=dark] .err{background:rgba(239,68,68,.15);color:#fca5a5}
.prose p{line-height:1.65;margin-bottom:8px}
.prose ul{margin:6px 0 10px;padding-left:20px;line-height:1.65}
.prose h4{margin:10px 0 4px}
.prose code{background:var(--pl);padding:1px 6px;border-radius:6px;font-size:12.5px}
.sec{font-size:15px;font-weight:700;margin:20px 0 8px}
.tag{display:inline-block;background:var(--pl);color:var(--p);border-radius:99px;padding:4px 11px;font-size:12px;font-weight:600;margin:0 6px 6px 0}
.seg-line{display:flex;gap:12px;padding:8px 0;line-height:1.6}
.seg-line+.seg-line{border-top:1px dashed var(--line)}
.ts{font-family:ui-monospace,Menlo,monospace;font-size:12px;color:var(--p);background:var(--pl);border:0;border-radius:8px;padding:2px 8px;height:fit-content;margin-top:2px}
audio{width:100%;margin-bottom:12px}
.progress{height:9px;border-radius:99px;background:var(--pl);overflow:hidden;margin:12px 0}
.progress i{display:block;height:100%;border-radius:99px;background:linear-gradient(90deg,#8d74ff,#4e38dc);transition:width .4s}
.progress.ind i{width:35%;animation:ind 1.3s infinite ease-in-out}
@keyframes ind{0%{transform:translateX(-100%)}100%{transform:translateX(286%)}}
.logbox{font-family:ui-monospace,Menlo,monospace;font-size:12.5px;line-height:1.7;background:rgba(20,16,60,.06);border-radius:14px;padding:12px 14px;max-height:240px;overflow:auto}
.chat{display:flex;flex-direction:column;height:min(62vh,640px)}
.msgs{flex:1;overflow:auto;display:flex;flex-direction:column;gap:12px;padding:4px 4px 12px}
.bubble{max-width:82%;padding:11px 15px;border-radius:18px;line-height:1.55;word-wrap:break-word}
.bubble p{margin:0 0 6px}.bubble p:last-child{margin:0}
.bubble.user{align-self:flex-end;background:linear-gradient(135deg,#7a5cff,#4e38dc);color:#fff;border-bottom-right-radius:6px}
.bubble.assistant{align-self:flex-start;background:var(--input);border:1px solid var(--line);border-bottom-left-radius:6px}
.chat-in{display:flex;gap:10px;margin-top:6px}
.chat-in input{flex:1;border:1px solid var(--line);background:var(--input);border-radius:99px;padding:13px 20px;outline:none}
.chat-in input:focus{border-color:var(--p)}
.chat-in .go{width:46px;height:46px}
.filters{display:flex;gap:8px;flex-wrap:wrap}
.filters button{border:1px solid var(--line);background:var(--input);padding:7px 14px;border-radius:99px;font-weight:600;font-size:12.5px;color:var(--muted)}
.filters button.on{background:var(--p);color:#fff;border-color:var(--p)}
.hit{padding:8px 0;font-size:13px;line-height:1.5}
.hit mark{background:#ffe27a;color:#222;border-radius:4px;padding:0 2px}
.spinner{width:18px;height:18px;border-radius:50%;border:2.5px solid rgba(255,255,255,.4);border-top-color:#fff;animation:spin .8s linear infinite;display:inline-block}
.spinner.dk{border-color:var(--pl);border-top-color:var(--p)}
@keyframes spin{to{transform:rotate(360deg)}}
.skel{height:120px;border-radius:var(--r);background:var(--card);animation:sk 1.2s infinite}
@keyframes sk{50%{opacity:.5}}

/* transkrip + pembicara */
.spk-bar{display:flex;gap:14px;align-items:flex-start;justify-content:space-between;flex-wrap:wrap;margin-bottom:12px}
.spk-help{display:flex;gap:8px;align-items:flex-start;color:var(--muted);font-size:12.5px;line-height:1.55;max-width:640px}
.spk-help .ic{margin-top:2px;color:var(--p)}
.spk-help kbd{font-family:inherit;font-size:11px;border:1px solid var(--line);border-bottom-width:2px;border-radius:6px;padding:0 5px;background:var(--input)}
.spk-actions{display:flex;gap:8px;flex-wrap:wrap}
.spk-stats{display:flex;gap:8px;flex-wrap:wrap;align-items:center;padding:12px 14px;border-radius:14px;background:var(--pl);margin-bottom:6px}
.spk-sum{font-size:12.5px;margin-right:6px}
.spk-chip{display:inline-flex;gap:8px;align-items:center;background:var(--input);border:1px solid var(--line);border-radius:99px;padding:5px 12px;font-size:12px;color:var(--muted)}
.spk-chip b{color:var(--text)}
.spk-row{display:grid;grid-template-columns:78px minmax(0,1fr);gap:8px 14px;padding:14px 0;border-top:1px dashed var(--line)}
.spk-row{content-visibility:auto;contain-intrinsic-size:auto 130px}
.list-card{content-visibility:auto;contain-intrinsic-size:auto 84px}
.spk-row.has{background:linear-gradient(90deg,var(--pl),transparent 40%)}
.spk-time{display:flex;flex-direction:column;gap:6px;align-items:flex-start}
.spk-text{line-height:1.6}
.spk-ctrl{grid-column:2;display:flex;gap:8px;align-items:center;flex-wrap:wrap}
.spk-ctrl input{border:1px solid var(--line);background:var(--input);border-radius:11px;padding:8px 12px;outline:none;min-width:0}
.spk-ctrl input:focus{border-color:var(--p);box-shadow:0 0 0 3px rgba(106,75,245,.15)}
.spk-ctrl .spk{width:min(260px,100%)}
.spc-l{display:flex;gap:6px;align-items:center;font-size:12px;color:var(--muted)}
.spc-l .spc{width:64px}
.spk-ctrl input.sug{font-style:italic;color:var(--p);background:var(--pl);border-style:dashed}
.spk-row.low{background:rgba(128,128,140,.2);border-radius:10px}
.spk-row.low .spk-text,.spk-row.low .spk-text .dlg{color:var(--muted)}
.spk-row.low .spk-text,.spk-row.low .spk-text .dlg-n{filter:grayscale(1)}
.conf{display:inline-block;font-size:11px;font-weight:700;border-radius:99px;padding:3px 9px;background:#d9f5e8;color:#0f7a50}
.conf.low{background:#8b8b96;color:#fff}.conf.none{background:var(--pl);color:var(--muted)}
.tl{position:relative;height:8px;border-radius:99px;background:var(--pl);overflow:hidden;margin-top:8px}
.tl i{position:absolute;top:0;bottom:0}
.part-ed{grid-column:2;border:1px solid var(--line);border-radius:12px;padding:10px;background:var(--input)}
.part-line{display:flex;gap:6px;flex-wrap:wrap;align-items:center;margin-bottom:6px}
.part-line input{border:1px solid var(--line);background:var(--input);border-radius:9px;padding:6px 8px;min-width:0}
.part-line input[type=number]{width:84px}
.words{line-height:2.2;user-select:none;-webkit-user-select:none;max-height:220px;overflow:auto;margin-bottom:8px}
.words span{display:inline-block;padding:0 4px;margin:0 1px;border-radius:6px;cursor:pointer;border-bottom:3px solid var(--dc,transparent)}
.words span.sel-w{background:var(--p);color:#fff}
.spk-foot{display:flex;gap:10px;flex-wrap:wrap;margin-top:16px}

.spk-text{border-left:3px solid transparent;padding-left:10px;transition:border-color .2s}
.dlg{color:var(--dc);font-weight:500}
.dlg.sug-t{opacity:.6;font-style:italic}
.dlg-n{display:inline-block;font-size:11px;font-weight:700;color:#fff;background:var(--dc);border-radius:99px;padding:1px 9px;margin:0 6px 0 0;vertical-align:1px}
.dlg-n:not(:first-child){margin-left:6px}
.dlg-n.sug-t{opacity:.6}
.spk-chip .dot{width:9px;height:9px;border-radius:50%;display:inline-block}
.spk-chip[data-n]{cursor:pointer}.spk-chip[data-n]:hover{border-color:var(--p)}
.det{display:inline-flex;gap:8px;align-items:center}
.spc-n{width:70px;border:1px solid var(--line);background:var(--input);border-radius:11px;padding:6px 10px;outline:none}
/* modal + toast */
.modal-bg{position:fixed;inset:0;background:rgba(20,12,70,.45);z-index:100;display:grid;place-items:center;padding:20px}
.modal{width:min(520px,100%);background:var(--bg2);border-radius:24px;padding:26px;box-shadow:0 30px 80px rgba(20,10,90,.4);max-height:92vh;overflow:auto}
[data-theme=dark] .modal{background:#1b1745}
.modal h3{font-size:19px;margin-bottom:16px}
.modal .row{display:flex;gap:10px;justify-content:flex-end;margin-top:18px}
#toasts{position:fixed;right:20px;bottom:20px;display:flex;flex-direction:column;gap:10px;z-index:200}
.toast{background:#1f1a55;color:#fff;border-radius:14px;padding:12px 16px;box-shadow:0 14px 40px rgba(0,0,0,.3);max-width:360px;animation:tin .25s}
.toast.err{background:#b42318}
@keyframes tin{from{transform:translateY(10px);opacity:0}}

/* login */
.login{min-height:100vh;display:grid;place-items:center;padding:20px}
.login .card{width:min(430px,100%);padding:36px 34px;text-align:center}
.login h1{font-size:26px;margin:14px 0 6px;letter-spacing:-.5px}
.login form{margin-top:22px;text-align:left}
.login .btn{width:100%;padding:13px}

@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}

/* responsive */
@media (max-width:1280px){
  .hero{grid-column:span 12}.ai-card{grid-column:span 12;min-height:210px}
  .ai-card .ask{max-width:420px}
  .stat{grid-column:span 6}
  .analytics{grid-column:span 7}.recent{grid-column:span 5}.upcoming{grid-column:span 12;grid-row:auto}
  .quick{grid-column:span 7}.banner{grid-column:span 5}
}
@media (max-width:980px){
  .shell{grid-template-columns:1fr;padding:12px}
  .sidebar{position:fixed;left:12px;top:12px;bottom:12px;height:auto;width:250px;transform:translateX(-120%);transition:.25s}
  .sidebar.open{transform:none}
  .burger{display:block}
  .hero-in{grid-template-columns:1fr;text-align:center;justify-items:center}
  .hero p.sub{margin-left:auto;margin-right:auto}.chips{justify-content:center}
  .mic-art{display:none}
  .analytics,.recent,.quick,.banner{grid-column:span 12}
}
@media (max-width:620px){.stat{grid-column:span 12}.qa-grid{grid-template-columns:repeat(2,1fr)}.cols2{grid-template-columns:1fr}.hero h1{font-size:28px}}

</style>
</head>
<body>
<div id="app"></div>
<div id="toasts"></div>
<script>
'use strict';
/* =====================================================================
   MeetFlow – frontend (vanilla JS, tanpa build step)
   ===================================================================== */
const $ = (s, el = document) => el.querySelector(s);
const $$ = (s, el = document) => [...el.querySelectorAll(s)];
const esc = s => String(s ?? '').replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));

/* ---------- ikon (gaya Lucide, inline agar tanpa dependensi) ---------- */
const ICONS = {
  home: '<path d="m3 9 9-7 9 7v11a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2z"/><polyline points="9 22 9 12 15 12 15 22"/>',
  calendar: '<rect width="18" height="18" x="3" y="4" rx="2"/><path d="M16 2v4M8 2v4M3 10h18"/>',
  tasks: '<rect width="18" height="18" x="3" y="3" rx="2"/><path d="m9 12 2 2 4-4"/>',
  chat: '<circle cx="12" cy="12" r="10"/><circle cx="12" cy="12" r="1.2"/>',
  search: '<circle cx="11" cy="11" r="8"/><path d="m21 21-4.3-4.3"/>',
  settings: '<circle cx="12" cy="12" r="3"/><path d="M19.4 15a1.65 1.65 0 0 0 .33 1.82l.06.06a2 2 0 1 1-2.83 2.83l-.06-.06a1.65 1.65 0 0 0-1.82-.33 1.65 1.65 0 0 0-1 1.51V21a2 2 0 1 1-4 0v-.09a1.65 1.65 0 0 0-1-1.51 1.65 1.65 0 0 0-1.82.33l-.06.06a2 2 0 1 1-2.83-2.83l.06-.06a1.65 1.65 0 0 0 .33-1.82 1.65 1.65 0 0 0-1.51-1H3a2 2 0 1 1 0-4h.09a1.65 1.65 0 0 0 1.51-1 1.65 1.65 0 0 0-.33-1.82l-.06-.06a2 2 0 1 1 2.83-2.83l.06.06a1.65 1.65 0 0 0 1.82.33h0a1.65 1.65 0 0 0 1-1.51V3a2 2 0 1 1 4 0v.09a1.65 1.65 0 0 0 1 1.51h0a1.65 1.65 0 0 0 1.82-.33l.06-.06a2 2 0 1 1 2.83 2.83l-.06.06a1.65 1.65 0 0 0-.33 1.82v0a1.65 1.65 0 0 0 1.51 1H21a2 2 0 1 1 0 4h-.09a1.65 1.65 0 0 0-1.51 1z"/>',
  mic: '<path d="M12 2a3 3 0 0 0-3 3v7a3 3 0 0 0 6 0V5a3 3 0 0 0-3-3Z"/><path d="M19 10v2a7 7 0 0 1-14 0v-2"/><line x1="12" x2="12" y1="19" y2="22"/>',
  upload: '<path d="M4 14.9A7 7 0 1 1 15.7 8h1.8a4.5 4.5 0 0 1 2.5 8.2"/><path d="M12 12v9"/><path d="m16 16-4-4-4 4"/>',
  video: '<path d="m22 8-6 4 6 4V8Z"/><rect width="14" height="12" x="2" y="6" rx="2"/>',
  folder: '<path d="M20 20a2 2 0 0 0 2-2V8a2 2 0 0 0-2-2h-7.9a2 2 0 0 1-1.69-.9L9.6 3.9A2 2 0 0 0 7.93 3H4a2 2 0 0 0-2 2v13a2 2 0 0 0 2 2Z"/>',
  clock: '<circle cx="12" cy="12" r="10"/><polyline points="12 6 12 12 16 14"/>',
  bell: '<path d="M6 8a6 6 0 0 1 12 0c0 7 3 9 3 9H3s3-2 3-9"/><path d="M10.3 21a1.94 1.94 0 0 0 3.4 0"/>',
  sun: '<circle cx="12" cy="12" r="4"/><path d="M12 2v2M12 20v2M4.93 4.93l1.41 1.41M17.66 17.66l1.41 1.41M2 12h2M20 12h2M6.34 17.66l-1.41 1.41M19.07 4.93l-1.41 1.41"/>',
  moon: '<path d="M12 3a6 6 0 0 0 9 9 9 9 0 1 1-9-9Z"/>',
  right: '<path d="M5 12h14"/><path d="m12 5 7 7-7 7"/>',
  up: '<path d="m5 12 7-7 7 7"/><path d="M12 19V5"/>',
  down: '<path d="M12 5v14"/><path d="m19 12-7 7-7-7"/>',
  dots: '<circle cx="12" cy="12" r="1"/><circle cx="12" cy="5" r="1"/><circle cx="12" cy="19" r="1"/>',
  pause: '<rect x="14" y="4" width="4" height="16" rx="1"/><rect x="6" y="4" width="4" height="16" rx="1"/>',
  play: '<polygon points="6 3 20 12 6 21 6 3"/>',
  square: '<rect width="14" height="14" x="5" y="5" rx="2"/>',
  spark: '<path d="m12 3-1.9 5.8a2 2 0 0 1-1.3 1.3L3 12l5.8 1.9a2 2 0 0 1 1.3 1.3L12 21l1.9-5.8a2 2 0 0 1 1.3-1.3L21 12l-5.8-1.9a2 2 0 0 1-1.3-1.3Z"/>',
  zap: '<path d="M4 14a1 1 0 0 1-.78-1.63l9.9-10.2a.5.5 0 0 1 .86.46l-1.92 6.02A1 1 0 0 0 13 10h7a1 1 0 0 1 .78 1.63l-9.9 10.2a.5.5 0 0 1-.86-.46l1.92-6.02A1 1 0 0 0 11 14z"/>',
  trash: '<path d="M3 6h18"/><path d="M19 6v14a2 2 0 0 1-2 2H7a2 2 0 0 1-2-2V6m3 0V4a2 2 0 0 1 2-2h4a2 2 0 0 1 2 2v2"/>',
  download: '<path d="M21 15v4a2 2 0 0 1-2 2H5a2 2 0 0 1-2-2v-4"/><polyline points="7 10 12 15 17 10"/><line x1="12" x2="12" y1="15" y2="3"/>',
  refresh: '<path d="M3 12a9 9 0 0 1 9-9 9.75 9.75 0 0 1 6.74 2.74L21 8"/><path d="M21 3v5h-5"/><path d="M21 12a9 9 0 0 1-9 9 9.75 9.75 0 0 1-6.74-2.74L3 16"/><path d="M8 16H3v5"/>',
  plus: '<path d="M5 12h14"/><path d="M12 5v14"/>',
  logout: '<path d="M9 21H5a2 2 0 0 1-2-2V5a2 2 0 0 1 2-2h4"/><polyline points="16 17 21 12 16 7"/><line x1="21" x2="9" y1="12" y2="12"/>',
  alert: '<circle cx="12" cy="12" r="10"/><line x1="12" x2="12" y1="8" y2="12"/><line x1="12" x2="12.01" y1="16" y2="16"/>',
  file: '<path d="M15 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V7Z"/><path d="M14 2v4a2 2 0 0 0 2 2h4"/><path d="M10 9H8M16 13H8M16 17H8"/>',
  check: '<path d="M20 6 9 17l-5-5"/>',
  checkc: '<circle cx="12" cy="12" r="10"/><path d="m9 12 2 2 4-4"/>',
  menu: '<line x1="4" x2="20" y1="6" y2="6"/><line x1="4" x2="20" y1="12" y2="12"/><line x1="4" x2="20" y1="18" y2="18"/>',
  x: '<path d="M18 6 6 18"/><path d="m6 6 12 12"/>',
  msg: '<path d="M7.9 20A9 9 0 1 0 4 16.1L2 22Z"/>',
  list: '<line x1="8" x2="21" y1="6" y2="6"/><line x1="8" x2="21" y1="12" y2="12"/><line x1="8" x2="21" y1="18" y2="18"/><line x1="3" x2="3.01" y1="6" y2="6"/><line x1="3" x2="3.01" y1="12" y2="12"/><line x1="3" x2="3.01" y1="18" y2="18"/>',
  user: '<path d="M19 21v-2a4 4 0 0 0-4-4H9a4 4 0 0 0-4 4v2"/><circle cx="12" cy="7" r="4"/>',
};
const ic = (n, s = 18, cls = '') => `<svg class="ic ${cls}" width="${s}" height="${s}" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">${ICONS[n] || ''}</svg>`;
const LOGO = `<svg width="38" height="38" viewBox="0 0 38 38"><defs><linearGradient id="lg" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#b9a8ff"/><stop offset="1" stop-color="#7a5cff"/></linearGradient></defs><g fill="url(#lg)"><rect x="3" y="15" width="4.4" height="8" rx="2.2"/><rect x="10" y="8" width="4.4" height="22" rx="2.2"/><rect x="17" y="2" width="4.4" height="34" rx="2.2"/><rect x="24" y="9" width="4.4" height="20" rx="2.2"/><rect x="31" y="14" width="4.4" height="10" rx="2.2"/></g></svg>`;

/* ---------- state & util ---------- */
const S = { token: null, refresh: null, user: null, cfg: null, poll: null, range: '7d', tab: 'summary', notif: [] };
try { Object.assign(S, JSON.parse(localStorage.getItem('mf_auth') || '{}')); } catch { }
const saveAuth = () => localStorage.setItem('mf_auth', JSON.stringify({ token: S.token, refresh: S.refresh, user: S.user }));

const STATUS = {
  done: ['Completed', 'done'], failed: ['Failed', 'failed'], uploaded: ['Queued', 'work'],
  transcribing: ['Transcribing', 'work'], summarizing: ['Summarizing', 'work'], embedding: ['Embedding', 'work'],
};
const PROCESSING = ['uploaded', 'transcribing', 'summarizing', 'embedding'];
const ITEM_LABEL = { open: 'Terbuka', in_progress: 'Dikerjakan', done: 'Selesai', cancelled: 'Dibatalkan' };
const mChip = m => (m.status === 'done' && m.has_summary === false) ? '<span class="st work">Transkrip siap</span>' : stChip(m.status);
const stChip = s => { const [l, c] = STATUS[s] || [s, 'work']; return `<span class="st ${c}">${l}</span>`; };
const prChip = p => `<span class="pr ${esc(p)}">${{ high: 'High', medium: 'Medium', low: 'Low' }[p] || esc(p)}</span>`;

const pad = n => String(n).padStart(2, '0');
function fmtTime(sec) { if (sec == null) return ''; sec = Math.floor(sec); const h = Math.floor(sec / 3600), m = Math.floor(sec % 3600 / 60), s = sec % 60; return h ? `${h}:${pad(m)}:${pad(s)}` : `${pad(m)}:${pad(s)}`; }
function dur(sec) { if (!sec) return '—'; const m = Math.max(1, Math.round(sec / 60)); if (m < 60) return m + ' min'; const h = Math.floor(m / 60), r = m % 60; return r ? `${h}h ${r}m` : `${h}h`; }
function dateFmt(s) { if (!s) return '—'; const d = new Date(String(s).slice(0, 10) + 'T00:00:00'); return d.toLocaleDateString('en-US', { month: 'short', day: '2-digit', year: 'numeric' }); }
const today = () => { const d = new Date(); return `${d.getFullYear()}-${pad(d.getMonth() + 1)}-${pad(d.getDate())}`; };
const initials = e => (e || '?').slice(0, 2).toUpperCase();
const nameFromEmail = e => { const n = (e || '').split('@')[0].replace(/[._-]+/g, ' '); return n.replace(/\b\w/g, c => c.toUpperCase()) || 'User'; };

function inline(s) { return s.replace(/\*\*(.+?)\*\*/g, '<b>$1</b>').replace(/`(.+?)`/g, '<code>$1</code>'); }
function md(t) {
  const out = []; let list = false;
  for (const l of esc(t || '').split('\n')) {
    const li = l.match(/^\s*(?:[-*•]|\d+\.)\s+(.*)$/), h = l.match(/^#{1,4}\s+(.*)$/);
    if (li) { if (!list) { out.push('<ul>'); list = true; } out.push('<li>' + inline(li[1]) + '</li>'); continue; }
    if (list) { out.push('</ul>'); list = false; }
    if (h) out.push('<h4>' + inline(h[1]) + '</h4>'); else if (l.trim()) out.push('<p>' + inline(l) + '</p>');
  }
  if (list) out.push('</ul>');
  return out.join('');
}

function toast(msg, err = false) {
  const t = document.createElement('div'); t.className = 'toast' + (err ? ' err' : ''); t.textContent = msg;
  $('#toasts').appendChild(t); setTimeout(() => t.remove(), 4200);
}
function modal(html, onMount) {
  const bg = document.createElement('div'); bg.className = 'modal-bg';
  bg.innerHTML = `<div class="modal">${html}</div>`;
  bg.addEventListener('mousedown', e => { if (e.target === bg) bg.remove(); });
  document.body.appendChild(bg); onMount && onMount(bg); return bg;
}

/* ---------- cache GET (dibersihkan setiap ada perubahan data) ---------- */
const CACHE = new Map();
let cacheGen = 0, navSeq = 0;
const clearCache = () => { cacheGen++; CACHE.clear(); };
const CACHEABLE = /^\/(dashboard|meetings|tasks|notifications|analytics\?.*|meetings\/[\w-]+(\/(transcript|actions))?)$/;

async function api(path, opts = {}) {
  if (opts.method && opts.method !== 'GET') {
    clearCache();
    try { return await request(path, opts); } finally { clearCache(); }
  }
  if (!CACHEABLE.test(path)) return request(path, opts);
  let hit = CACHE.get(path);
  if (!hit || hit.until < Date.now()) {
    const gen = cacheGen;
    hit = { until: Date.now() + 30000, p: request(path, opts) };   // permintaan yang sama digabung
    CACHE.set(path, hit);
    hit.p.then(d => { const list = Array.isArray(d) ? d : d?.recent || [d?.meeting];
      if (gen === cacheGen && list.some(x => PROCESSING.includes(x?.status))) CACHE.delete(path); },
      () => { if (CACHE.get(path) === hit) CACHE.delete(path); });
  }
  return structuredClone(await hit.p);
}

/* untuk tampilan halaman: hasil diabaikan bila pengguna sudah pindah ke fitur lain */
async function page(path) {
  const seq = navSeq;
  try {
    const d = await api(path);
    if (seq !== navSeq) return new Promise(() => { });
    return d;
  } catch (e) {
    if (seq !== navSeq) return new Promise(() => { });
    throw e;
  }
}

async function request(path, opts = {}, retry = true) {
  const headers = { ...(opts.headers || {}) };
  if (S.token) headers.Authorization = 'Bearer ' + S.token;
  const init = { ...opts, headers };
  if (opts.json !== undefined) { headers['Content-Type'] = 'application/json'; init.body = JSON.stringify(opts.json); }
  const r = await fetch('/api' + path, init);
  if (r.status === 401 && retry && S.refresh && !path.startsWith('/auth/')) {
    if (await refreshSession()) return request(path, opts, false);
    logout(); throw new Error('Sesi berakhir, silakan login lagi.');
  }
  if (!r.ok) {
    let m = r.statusText;
    try { const j = await r.json(); m = j.detail || m; } catch { }
    throw new Error(typeof m === 'string' ? m : JSON.stringify(m));
  }
  return (r.headers.get('content-type') || '').includes('application/json') ? r.json() : r;
}
async function refreshSession() {
  try {
    const r = await fetch('/api/auth/refresh', { method: 'POST', headers: { 'Content-Type': 'application/json' }, body: JSON.stringify({ refresh_token: S.refresh }) });
    if (!r.ok) return false;
    const j = await r.json(); S.token = j.access_token; S.refresh = j.refresh_token; S.user = j.user; saveAuth(); return true;
  } catch { return false; }
}
async function download(path, fallback) {
  try {
    const r = await api(path); const blob = await r.blob();
    const cd = r.headers.get('content-disposition') || ''; const m = cd.match(/filename="([^"]+)"/);
    const a = document.createElement('a'); a.href = URL.createObjectURL(blob); a.download = m ? m[1] : fallback; a.click();
    setTimeout(() => URL.revokeObjectURL(a.href), 2000);
  } catch (e) { toast(e.message, true); }
}
function logout() {
  S.token = S.refresh = S.user = null; navSeq++; clearCache(); localStorage.removeItem('mf_auth'); clearPoll(); location.hash = ''; boot();
}
const clearPoll = () => { if (S.poll) { clearInterval(S.poll); S.poll = null; } if (S.cleanup) { S.cleanup(); S.cleanup = null; } };

/* ---------- login ---------- */
function loginView() {
  $('#app').innerHTML = `
  <div class="login"><div class="card">
    ${LOGO}
    <h1>MeetFlow</h1>
    <p class="muted">Masukkan email dan password. Jika belum punya akun, akan dibuatkan otomatis.</p>
    <form id="lf">
      <div class="field"><label>Email</label><input type="email" name="email" required autocomplete="username" placeholder="nama@email.com"></div>
      <div class="field"><label>Password (min. 6 karakter)</label><input type="password" name="pw" required minlength="6" autocomplete="current-password"></div>
      <div id="lerr"></div>
      <button class="btn primary" type="submit">Masuk / Daftar</button>
    </form>
  </div></div>`;
  $('#lf').onsubmit = async e => {
    e.preventDefault(); const f = e.target, btn = $('button', f);
    btn.disabled = true; btn.innerHTML = '<span class="spinner"></span>'; $('#lerr').innerHTML = '';
    try {
      const j = await api('/auth/login', { method: 'POST', json: { email: f.email.value, password: f.pw.value } });
      S.token = j.access_token; S.refresh = j.refresh_token; S.user = j.user; saveAuth(); boot();
    } catch (err) { $('#lerr').innerHTML = `<div class="err">${esc(err.message)}</div>`; btn.disabled = false; btn.textContent = 'Masuk / Daftar'; }
  };
}

/* ---------- shell ---------- */
const NAV = [['dashboard', 'Dashboard', 'home'], ['meetings', 'My Meetings', 'calendar'], ['tasks', 'Tasks', 'tasks'],
['chat', 'AI Chat', 'chat'], ['search', 'Search', 'search'], ['settings', 'Settings', 'settings']];

function shell() {
  const u = S.user || {};
  $('#app').innerHTML = `
  <div class="shell">
    <aside class="sidebar" id="sb">
      <div class="brand">${LOGO}<div><b>MeetFlow</b><small>AI Meeting Assistant</small></div></div>
      <nav class="nav">${NAV.map(([k, l, i]) => `<a href="#/${k}" data-nav="${k}">${ic(i, 20)}${l}</a>`).join('')}</nav>
      <div class="me"><div class="avatar">${esc(initials(u.email))}</div>
        <div><b>${esc(nameFromEmail(u.email))}</b><small>${esc(u.email || '')}</small></div>
        <button id="lo" title="Keluar">${ic('logout', 17)}</button></div>
    </aside>
    <div class="main">
      <header class="topbar">
        <button class="burger" id="bg">${ic('menu', 20)}</button>
        <form class="search" id="sf">${ic('search', 19)}<input id="sq" placeholder="Search meetings, topics, or keywords…" autocomplete="off"><span class="kbd">⌘ K</span></form>
        <div class="spacer"></div>
        <a class="rec-pill hidden" id="recpill" href="#/dashboard"><i></i><span id="recpilltime">00:00</span></a>
        <div class="pop-wrap"><button class="icon-btn" id="bell">${ic('bell', 21)}<span class="badge hidden" id="bbadge">0</span></button><div class="pop hidden" id="bpop"></div></div>
        <button class="icon-btn" id="theme"></button>
        <div class="avatar" style="width:48px;height:48px">${esc(initials(u.email))}</div>
      </header>
      <main id="view"></main>
    </div>
  </div>`;
  $('#lo').onclick = logout;
  $('#bg').onclick = () => $('#sb').classList.toggle('open');
  $('#sb').addEventListener('click', e => { if (e.target.closest('a')) $('#sb').classList.remove('open'); });
  $('#sf').onsubmit = e => { e.preventDefault(); const q = $('#sq').value.trim(); if (q) location.hash = '#/search?q=' + encodeURIComponent(q); };
  $('#theme').onclick = e => {
    const next = document.documentElement.dataset.theme === 'dark' ? 'light' : 'dark';
    if (!document.startViewTransition || matchMedia('(prefers-reduced-motion: reduce)').matches) return setTheme(next);
    const r = e.currentTarget.getBoundingClientRect(), x = r.left + r.width / 2, y = r.top + r.height / 2;
    const end = Math.hypot(Math.max(x, innerWidth - x), Math.max(y, innerHeight - y));
    document.startViewTransition(() => setTheme(next)).ready.then(() => document.documentElement.animate(
      { clipPath: [`circle(0 at ${x}px ${y}px)`, `circle(${end}px at ${x}px ${y}px)`] },
      { duration: 450, easing: 'ease-in-out', pseudoElement: '::view-transition-new(root)' })).catch(() => {});
  };
  setTheme(localStorage.getItem('mf_theme') || 'light');
  $('#bell').onclick = e => { e.stopPropagation(); $('#bpop').classList.toggle('hidden'); };
  document.addEventListener('click', e => { if (!e.target.closest('.pop-wrap')) $('#bpop')?.classList.add('hidden'); });
  loadNotifs();
}
function setTheme(t) {
  document.documentElement.dataset.theme = t; localStorage.setItem('mf_theme', t);
  const b = $('#theme'); if (b) b.innerHTML = ic(t === 'dark' ? 'moon' : 'sun', 21);
}
async function loadNotifs() {
  try {
    S.notif = await api('/notifications'); const b = $('#bbadge');
    b.textContent = S.notif.length; b.classList.toggle('hidden', !S.notif.length);
    const t = new Date().toISOString().slice(0, 10);
    $('#bpop').innerHTML = `<h4>Tugas mendekati tenggat</h4>` + (S.notif.length ? S.notif.map(i =>
      `<a href="#/meetings/${i.meeting_id}"><b>${esc(i.task)}</b><small>${i.due_date < t ? '⚠️ Lewat tenggat · ' : '📅 '}${dateFmt(i.due_date)} · ${esc(i.meeting_title)}</small></a>`).join('')
      : '<div class="empty">Tidak ada tugas yang mendesak 🎉</div>');
  } catch { }
}
document.addEventListener('keydown', e => {
  if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'k') { e.preventDefault(); $('#sq')?.focus(); }
});

/* ---------- router ---------- */
const ROUTES = [
  [/^#\/dashboard$/, 'dashboard', viewDashboard], [/^#\/meetings$/, 'meetings', viewMeetings],
  [/^#\/meetings\/([\w-]+)$/, 'meetings', viewMeeting], [/^#\/new$/, 'meetings', viewNew],
  [/^#\/tasks$/, 'tasks', viewTasks], [/^#\/chat$/, 'chat', viewChat],
  [/^#\/search(?:\?q=(.*))?$/, 'search', viewSearch], [/^#\/settings$/, 'settings', viewSettings],
];
async function route() {
  if (!S.token) return;
  clearPoll();
  const seq = ++navSeq;
  const h = location.hash || '#/dashboard';
  for (const [re, nav, fn] of ROUTES) {
    const m = h.match(re); if (!m) continue;
    $$('[data-nav]').forEach(a => a.classList.toggle('active', a.dataset.nav === nav));
    const v = $('#view'); window.scrollTo(0, 0);
    // kerangka loading hanya muncul bila memang lambat (tidak berkedip saat data sudah di-cache)
    const skel = setTimeout(() => { if (seq === navSeq) v.innerHTML = '<div class="skel"></div>'; }, 150);
    v.style.pointerEvents = 'none';
    const ready = () => { clearTimeout(skel); if (seq === navSeq) v.style.pointerEvents = ''; };
    const obs = new MutationObserver(() => { if (!v.firstElementChild?.classList.contains('skel')) { ready(); obs.disconnect(); } });
    obs.observe(v, { childList: true });
    try { await fn(...m.slice(1).map(x => x && decodeURIComponent(x))); }
    catch (e) { if (seq === navSeq) v.innerHTML = `<div class="card"><div class="err">${esc(e.message)}</div></div>`; }
    finally { ready(); }
    return;
  }
  location.hash = '#/dashboard';
}
window.addEventListener('hashchange', route);

/* =====================================================================
   PEREKAM SUARA (MediaRecorder)
   ===================================================================== */
const REC = { state: 'idle', mr: null, chunks: [], t0: 0, acc: 0, timer: null, stream: null, analyser: null, buf: null, raf: null, ctx: null, mime: '' };
const elapsed = () => REC.acc + (REC.state === 'recording' ? Date.now() - REC.t0 : 0);
const clock = ms => { const s = Math.floor(ms / 1000); return `${pad(Math.floor(s / 3600))}:${pad(Math.floor(s % 3600 / 60))}:${pad(s % 60)}`; };

async function recStart() {
  if (REC.state !== 'idle') return;
  if (!navigator.mediaDevices?.getUserMedia) { toast('Browser tidak mendukung perekaman (butuh HTTPS atau localhost).', true); return; }
  try { REC.stream = await navigator.mediaDevices.getUserMedia({ audio: true }); }
  catch (e) { toast('Mikrofon tidak bisa diakses: ' + e.message, true); return; }
  REC.mime = ['audio/webm;codecs=opus', 'audio/webm', 'audio/mp4', 'audio/ogg'].find(m => window.MediaRecorder && MediaRecorder.isTypeSupported(m)) || '';
  REC.chunks = []; REC.mr = new MediaRecorder(REC.stream, REC.mime ? { mimeType: REC.mime } : undefined);
  REC.mr.ondataavailable = e => e.data.size && REC.chunks.push(e.data);
  REC.mr.start(1000);
  try {
    REC.ctx = new (window.AudioContext || window.webkitAudioContext)();
    const src = REC.ctx.createMediaStreamSource(REC.stream); REC.analyser = REC.ctx.createAnalyser(); REC.analyser.fftSize = 128;
    src.connect(REC.analyser); REC.buf = new Uint8Array(REC.analyser.frequencyBinCount);
  } catch { }
  REC.state = 'recording'; REC.t0 = Date.now(); REC.acc = 0;
  REC.timer = setInterval(recTick, 250); recTick(); renderHero(); waveLoop();
}
function recPause() {
  if (REC.state === 'recording') { REC.mr.pause(); REC.acc += Date.now() - REC.t0; REC.state = 'paused'; }
  else if (REC.state === 'paused') { REC.mr.resume(); REC.t0 = Date.now(); REC.state = 'recording'; waveLoop(); }
  renderHero();
}
function recStop() {
  if (REC.state === 'idle') return;
  const total = elapsed();
  REC.mr.onstop = () => {
    const type = REC.mr.mimeType || REC.mime || 'audio/webm';
    const blob = new Blob(REC.chunks, { type });
    REC.stream.getTracks().forEach(t => t.stop()); try { REC.ctx.close(); } catch { }
    clearInterval(REC.timer); cancelAnimationFrame(REC.raf);
    REC.state = 'idle'; REC.analyser = null; REC.acc = 0; renderHero(); recTick();
    if (blob.size) saveRecordingModal(blob, total); else toast('Rekaman kosong.', true);
  };
  REC.mr.stop();
}
function recTick() {
  const t = clock(elapsed()); const a = $('#rtime'); if (a) a.textContent = t;
  const p = $('#recpill'); if (p) { p.classList.toggle('hidden', REC.state === 'idle'); $('#recpilltime').textContent = t.replace(/^00:/, ''); }
}
function waveLoop() {
  cancelAnimationFrame(REC.raf);
  let last = 0;
  const frame = t => {
    if (REC.state !== 'recording' || !$('canvas.wave')) return;  // tidak terlihat -> berhenti total
    if (t - last >= 40) { last = t; drawWaves(); }               // maks. ~25 fps
    REC.raf = requestAnimationFrame(frame);
  };
  drawWaves(); REC.raf = requestAnimationFrame(frame);
}
function drawWaves() {
  const live = REC.state === 'recording' && REC.analyser;
  if (live) REC.analyser.getByteFrequencyData(REC.buf);
  $$('canvas.wave').forEach((c, idx) => {
    const dpr = Math.min(window.devicePixelRatio || 1, 1.5), w = c.clientWidth, h = c.clientHeight;
    if (!w) return;
    const pw = Math.round(w * dpr), ph = Math.round(h * dpr);   // dibulatkan: kanvas tidak dialokasi ulang tiap frame
    if (c.width !== pw || c.height !== ph) { c.width = pw; c.height = ph; c._grad = null; }
    const g = c.getContext('2d'); g.setTransform(dpr, 0, 0, dpr, 0, 0); g.clearRect(0, 0, w, h);
    const bars = Math.max(14, Math.floor(w / 5.5)), step = w / bars, now = Date.now() / 260;
    if (!c._grad) { c._grad = g.createLinearGradient(0, 0, 0, h); c._grad.addColorStop(0, '#9a84ff'); c._grad.addColorStop(1, '#5a40e0'); }
    g.fillStyle = c._grad;
    for (let i = 0; i < bars; i++) {
      const near = idx === 0 ? i / (bars - 1) : 1 - i / (bars - 1);   // 1 = dekat tombol mic
      const env = Math.pow(near, 1.4);
      let a;
      if (live) { const k = Math.min(REC.buf.length - 1, Math.floor((1 - near) * REC.buf.length * .6) + 1); a = (REC.buf[k] / 255) * 1.15; }
      else if (REC.state === 'paused') a = 0.12;
      else a = .5 + .3 * Math.sin(i * .9 + idx * 2) + .15 * Math.sin(i * .37);
      const bh = Math.max(3, Math.min(h, a * h * (0.35 + env * .85) + 3 + (live ? Math.sin(now + i) * 2 : 0)));
      const x = i * step + step * .2, bw = step * .55, y = (h - bh) / 2;
      g.globalAlpha = .25 + env * .75;
      g.beginPath(); (g.roundRect ? g.roundRect(x, y, bw, bh, bw / 2) : g.rect(x, y, bw, bh)); g.fill();
    }
    g.globalAlpha = 1;
  });
}

function saveRecordingModal(blob, ms) {
  const ext = blob.type.includes('mp4') ? 'm4a' : blob.type.includes('ogg') ? 'ogg' : 'webm';
  const now = new Date(); const defTitle = `Rekaman ${now.toLocaleDateString('id-ID', { day: '2-digit', month: 'short', year: 'numeric' })} ${pad(now.getHours())}:${pad(now.getMinutes())}`;
  const url = URL.createObjectURL(blob);
  modal(`<h3>Simpan rekaman (${clock(ms)})</h3>
    <audio controls src="${url}"></audio>
    <form id="rf">${meetingFields(defTitle)}
      <div id="rerr"></div>
      <div class="row"><button type="button" class="btn" id="rdis">Buang</button><button class="btn primary" type="submit">${ic('zap', 16)} Buat transkrip</button></div></form>`, bg => {
    $('#rdis', bg).onclick = () => { bg.remove(); URL.revokeObjectURL(url); };
    $('#rf', bg).onsubmit = async e => {
      e.preventDefault(); const f = e.target; const fd = formData(f); fd.append('audio', blob, `rekaman.${ext}`);
      await submitMeeting(fd, $('button[type=submit]', f), $('#rerr', bg), bg);
    };
  });
}

/* =====================================================================
   FORM RAPAT (dipakai oleh halaman New Meeting & modal rekaman)
   ===================================================================== */
function meetingFields(title = '') {
  const langs = Object.entries(S.cfg?.languages || { id: 'Indonesia' });
  return `
    <div class="field"><label>Judul rapat</label><input name="title" required value="${esc(title)}" placeholder="mis. Rapat mingguan tim produk"></div>
    <div class="cols2">
      <div class="field"><label>Tanggal rapat</label><input type="date" name="meeting_date" value="${today()}"></div>
      <div class="field"><label>Bahasa percakapan</label><select name="language">${langs.map(([k, v]) => `<option value="${k}">${esc(v)}</option>`).join('')}</select></div>
    </div>
    <div class="field"><label>Jumlah pembicara (opsional)</label><input name="n_speakers" type="number" min="1" max="20" placeholder="otomatis"><small style="color:var(--muted,#888)">Jika Anda tahu berapa orang yang bicara, isi angkanya: pemisahan suara jadi jauh lebih akurat.</small></div>
    <div class="field"><label>Setelah transkrip selesai</label><select name="auto_summary">
      <option value="0">Berhenti di transkrip — ringkasan saya buat nanti (disarankan)</option>
      <option value="1">Langsung lanjut membuat ringkasan</option></select>
      <small style="color:var(--muted,#888)">Ringkasan selalu butuh transkrip, jadi transkrip dibuat lebih dulu. Dengan opsi pertama Anda bisa mengecek transkrip &amp; memberi nama pembicara sebelum ringkasan dibuat, sehingga nama masuk ke notulen.</small></div>`;
}
function formData(form) {
  const fd = new FormData();
  for (const n of ['title', 'meeting_date', 'language', 'n_speakers', 'auto_summary']) if (form.elements[n]) fd.append(n, form.elements[n].value);
  return fd;
}
async function submitMeeting(fd, btn, errBox, bg) {
  const old = btn.innerHTML; btn.disabled = true; btn.innerHTML = '<span class="spinner"></span> Mengunggah…'; errBox.innerHTML = '';
  try {
    const m = await api('/meetings', { method: 'POST', body: fd });
    bg?.remove(); location.hash = '#/meetings/' + m.id;
  } catch (e) { errBox.innerHTML = `<div class="err">${esc(e.message)}</div>`; btn.disabled = false; btn.innerHTML = old; }
}

/* =====================================================================
   GRAFIK
   ===================================================================== */
function smooth(pts, lo, hi) {
  let d = `M${pts[0][0]},${pts[0][1]}`;
  for (let i = 0; i < pts.length - 1; i++) {
    const p0 = pts[i - 1] || pts[i], p1 = pts[i], p2 = pts[i + 1], p3 = pts[i + 2] || p2;
    const cl = v => Math.max(lo, Math.min(hi, v));
    d += `C${p1[0] + (p2[0] - p0[0]) / 6},${cl(p1[1] + (p2[1] - p0[1]) / 6)} ${p2[0] - (p3[0] - p1[0]) / 6},${cl(p2[1] - (p3[1] - p1[1]) / 6)} ${p2[0]},${p2[1]}`;
  }
  return d;
}
function sparkline(vals, color, id) {
  const W = 120, H = 52, n = vals.length, max = Math.max(...vals, 1), min = Math.min(...vals);
  const rng = Math.max(max - min, 1);
  const pts = vals.map((v, i) => [i / (n - 1) * W, H - 6 - (v - min) / rng * (H - 16)]);
  const d = smooth(pts, 0, H);
  return `<svg viewBox="0 0 ${W} ${H}" preserveAspectRatio="none"><defs><linearGradient id="sp${id}" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="${color}" stop-opacity=".28"/><stop offset="1" stop-color="${color}" stop-opacity="0"/></linearGradient></defs>
  <path d="${d}L${W},${H}L0,${H}Z" fill="url(#sp${id})"/><path d="${d}" fill="none" stroke="${color}" stroke-width="2" stroke-linecap="round" vector-effect="non-scaling-stroke"/></svg>`;
}
function lineChart(el, d) {
  const W = el.clientWidth || 520, H = 215, pl = 30, pr = 14, pt = 16, pb = 30, n = d.values.length;
  const maxv = Math.max(...d.values, 0), top = Math.max(3, Math.ceil(maxv / 3) * 3);
  const X = i => pl + (W - pl - pr) * (n === 1 ? .5 : i / (n - 1)), Y = v => pt + (H - pt - pb) * (1 - v / top);
  const pts = d.values.map((v, i) => [X(i), Y(v)]);
  const line = smooth(pts, pt, H - pb), every = Math.ceil(n / 7);
  const ticks = [0, 1, 2, 3].map(k => top / 3 * k);
  el.innerHTML = `<svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">
    <defs><linearGradient id="ag" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#7a5cff" stop-opacity=".26"/><stop offset="1" stop-color="#7a5cff" stop-opacity="0"/></linearGradient></defs>
    ${ticks.map(t => `<line x1="${pl}" x2="${W - pr}" y1="${Y(t)}" y2="${Y(t)}" stroke="currentColor" stroke-opacity=".1"/><text x="${pl - 10}" y="${Y(t) + 4}" text-anchor="end" font-size="11" fill="currentColor" opacity=".6">${Math.round(t)}</text>`).join('')}
    <path d="${line}L${X(n - 1)},${H - pb}L${X(0)},${H - pb}Z" fill="url(#ag)"/>
    <path d="${line}" fill="none" stroke="#6a4bf5" stroke-width="2.6" stroke-linecap="round"/>
    ${pts.map((p, i) => n <= 14 ? `<circle cx="${p[0]}" cy="${p[1]}" r="4" fill="#6a4bf5" stroke="#fff" stroke-width="2"/>` : '').join('')}
    ${d.labels.map((l, i) => (i % every === 0 || i === n - 1 && (n - 1) % every > every / 2) ? `<text x="${X(i)}" y="${H - 8}" text-anchor="middle" font-size="11.5" fill="currentColor" opacity=".65">${esc(l)}</text>` : '').join('')}
    <circle id="hc" r="5.5" fill="#6a4bf5" stroke="#fff" stroke-width="2.5" opacity="0"/>
  </svg><div class="tip hidden" id="tip"></div>`;
  const svg = $('svg', el), tip = $('#tip', el), hc = $('#hc', el);
  svg.onmousemove = e => {
    const r = svg.getBoundingClientRect(), x = e.clientX - r.left;
    let i = Math.round((x - pl) / ((W - pl - pr) / Math.max(1, n - 1))); i = Math.max(0, Math.min(n - 1, i));
    hc.setAttribute('cx', pts[i][0]); hc.setAttribute('cy', pts[i][1]); hc.setAttribute('opacity', 1);
    tip.classList.remove('hidden'); tip.style.left = pts[i][0] + 'px'; tip.style.top = pts[i][1] + 'px';
    tip.innerHTML = `${esc(d.titles[i])}<b><i></i>${d.values[i]} meetings</b>`;
  };
  svg.onmouseleave = () => { tip.classList.add('hidden'); hc.setAttribute('opacity', 0); };
}

/* =====================================================================
   ILUSTRASI
   ===================================================================== */
const MIC_ART = `<svg class="mic-art" viewBox="0 0 260 230" fill="none"><defs>
  <linearGradient id="mb" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#7b6bd6"/><stop offset="1" stop-color="#2a1f7a"/></linearGradient>
  <linearGradient id="pf" x1="0" y1="0" x2="0" y2="1"><stop offset="0" stop-color="#f4f0ff"/><stop offset="1" stop-color="#c9bdff"/></linearGradient>
  <clipPath id="mc"><rect x="92" y="22" width="76" height="110" rx="38"/></clipPath></defs>
  <ellipse cx="130" cy="206" rx="112" ry="20" fill="#b9acff" opacity=".55"/><ellipse cx="130" cy="198" rx="96" ry="16" fill="url(#pf)"/><ellipse cx="130" cy="192" rx="62" ry="9" fill="#fff" opacity=".7"/>
  <rect x="123" y="132" width="14" height="60" rx="7" fill="#3b2f9e"/>
  <path d="M80 104a50 50 0 0 0 100 0" stroke="#4a3bb5" stroke-width="8" stroke-linecap="round"/>
  <rect x="92" y="22" width="76" height="110" rx="38" fill="url(#mb)"/>
  <g clip-path="url(#mc)" stroke="#a99cff" stroke-opacity=".45" stroke-width="1.6">${[34, 44, 54, 64, 74, 84, 94, 104, 114, 124].map(y => `<line x1="90" x2="170" y1="${y}" y2="${y}"/>`).join('')}${[104, 117, 130, 143, 156].map(x => `<line y1="20" y2="134" x1="${x}" x2="${x}"/>`).join('')}</g>
  <rect x="92" y="22" width="76" height="110" rx="38" stroke="#fff" stroke-opacity=".25" stroke-width="2"/>
  <g transform="translate(176 66) rotate(8)"><rect width="46" height="46" rx="12" fill="#fff" fill-opacity=".55" stroke="#fff" stroke-opacity=".8"/><path d="m23 10 3 9 9 3-9 3-3 9-3-9-9-3 9-3z" fill="#6a4bf5"/></g>
  <g transform="translate(40 40)"><rect width="38" height="38" rx="10" fill="#fff" fill-opacity=".5"/><path d="M10 13h18M10 19h18M10 25h12" stroke="#6a4bf5" stroke-width="2.4" stroke-linecap="round"/></g></svg>`;
const ROBOT_ART = `<svg class="robot" viewBox="0 0 160 140" fill="none"><defs>
  <linearGradient id="rh" x1="0" y1="0" x2="1" y2="1"><stop offset="0" stop-color="#fff"/><stop offset="1" stop-color="#d9d0ff"/></linearGradient></defs>
  <ellipse cx="80" cy="132" rx="52" ry="8" fill="#b9acff" opacity=".35"/>
  <rect x="40" y="98" width="80" height="40" rx="20" fill="url(#rh)"/>
  <path d="M80 20V8" stroke="#8d7bff" stroke-width="3" stroke-linecap="round"/><circle cx="80" cy="6" r="5" fill="#6a4bf5"/>
  <circle cx="34" cy="62" r="9" fill="#7a5cff"/><circle cx="126" cy="62" r="9" fill="#7a5cff"/>
  <rect x="36" y="20" width="88" height="82" rx="30" fill="url(#rh)" stroke="#cfc6ff"/>
  <rect x="46" y="34" width="68" height="52" rx="22" fill="#1d1a5c"/>
  <circle cx="64" cy="58" r="8" fill="#4da3ff"/><circle cx="96" cy="58" r="8" fill="#4da3ff"/><circle cx="66" cy="55" r="2.5" fill="#fff"/><circle cx="98" cy="55" r="2.5" fill="#fff"/>
  <path d="M70 72q10 8 20 0" stroke="#4da3ff" stroke-width="3" stroke-linecap="round"/>
  <g stroke="#6a4bf5" stroke-width="3" stroke-linecap="round"><path d="M18 30l-8-4M16 40l-9 0M24 20l-5-7"/></g></svg>`;
const CAL_ART = `<svg viewBox="0 0 180 150" fill="none"><ellipse cx="90" cy="140" rx="70" ry="8" fill="#b9acff" opacity=".3"/>
  <g transform="rotate(-6 80 70)"><rect x="30" y="22" width="110" height="100" rx="14" fill="#fff" stroke="#d6cdff" stroke-width="2"/><path d="M30 36a14 14 0 0 1 14-14h82a14 14 0 0 1 14 14v12H30z" fill="#7a5cff"/>
  <rect x="52" y="10" width="8" height="20" rx="4" fill="#4b35d8"/><rect x="110" y="10" width="8" height="20" rx="4" fill="#4b35d8"/>
  ${[0, 1, 2].flatMap(r => [0, 1, 2, 3].map(c => `<rect x="${42 + c * 24}" y="${58 + r * 20}" width="16" height="12" rx="3" fill="${(r + c) % 3 == 0 ? '#c9bdff' : '#ece8ff'}"/>`)).join('')}</g>
  <circle cx="122" cy="102" r="32" fill="#fff" stroke="#4b35d8" stroke-width="5"/><circle cx="122" cy="102" r="26" fill="#f4f1ff"/><path d="M122 86v17l11 7" stroke="#4b35d8" stroke-width="4" stroke-linecap="round" stroke-linejoin="round"/></svg>`;
const DOC_ART = `<svg viewBox="0 0 180 150" fill="none"><ellipse cx="100" cy="116" rx="62" ry="12" stroke="#9a86ff" stroke-width="3" opacity=".7"/><ellipse cx="100" cy="112" rx="48" ry="8" stroke="#6a4bf5" stroke-width="2" opacity=".5"/>
  <g transform="rotate(8 100 70)"><rect x="62" y="22" width="72" height="92" rx="10" fill="#fff"/><path d="M76 44h44M76 58h44M76 72h30" stroke="#a99cff" stroke-width="5" stroke-linecap="round"/><circle cx="116" cy="94" r="9" fill="#6a4bf5"/><path d="m112 94 3 3 6-6" stroke="#fff" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/></g></svg>`;

/* =====================================================================
   HALAMAN: DASHBOARD
   ===================================================================== */
function renderHero() {
  const h = $('#hero'); if (!h) return;
  const st = REC.state, live = st !== 'idle';
  h.innerHTML = `<div class="hero-in">
    ${live ? `<div class="live-badge"><i style="background:${st === 'paused' ? 'var(--orange)' : 'var(--green)'}"></i>${st === 'paused' ? 'Paused' : 'Live Recording'}</div>` : ''}
    <div>
      <h1>Turn Your Meetings<br>Into <em>Action</em></h1>
      <p class="sub">Record, summarize, and get insights with the power of AI.</p>
      <div class="chips"><span class="chip">${ic('checkc', 14)}Smart Summary</span><span class="chip">${ic('checkc', 14)}Action Items</span><span class="chip">${ic('checkc', 14)}Key Decisions</span></div>
    </div>
    <div class="rec-core">
      <div class="wave-row"><canvas class="wave"></canvas>
        <button class="mic-btn ${st === 'recording' ? 'rec' : ''}" id="micbtn" title="${live ? 'Stop & simpan' : 'Mulai merekam'}">${ic('mic', 44)}</button>
        <canvas class="wave"></canvas></div>
      <div class="timer" id="rtime">${clock(elapsed())}</div>
      <div class="rec-label ${live ? (st === 'paused' ? 'paused' : '') : 'idle'}"><i></i>${st === 'recording' ? 'Recording…' : st === 'paused' ? 'Paused' : 'Klik mic untuk mulai'}</div>
      ${live ? `<div class="rec-actions"><button class="btn" id="rpause">${ic(st === 'paused' ? 'play' : 'pause', 16)} ${st === 'paused' ? 'Resume' : 'Pause'}</button><button class="btn danger" id="rstop">${ic('square', 14)} Stop</button></div>` : ''}
    </div>
    ${MIC_ART}
  </div>`;
  $('#micbtn').onclick = () => REC.state === 'idle' ? recStart() : recStop();
  $('#rpause') && ($('#rpause').onclick = recPause); $('#rstop') && ($('#rstop').onclick = recStop);
  requestAnimationFrame(() => REC.state === 'recording' ? waveLoop() : drawWaves());
}

function statCards(s) {
  const defs = [
    ['meetings', 'Total Meetings', 'video', 'violet', '#6a4bf5', v => v],
    ['hours', 'Total Duration', 'clock', 'green', '#18b27a', v => v + ' h'],
    ['done', 'Completed Tasks', 'tasks', 'blue', '#3b6ff0', v => v],
    ['pending', 'Pending Tasks', 'alert', 'orange', '#f08a17', v => v]];
  return defs.map(([k, label, icon, col, hex, f], i) => {
    const x = s[k], dl = x.delta;
    const delta = dl == null ? '<span class="delta flat">—</span>' : `<span class="delta ${dl >= 0 ? 'up' : 'down'}">${ic(dl >= 0 ? 'up' : 'down', 13)}${Math.abs(dl)}%</span>`;
    return `<section class="card stat"><div class="bub ${col}">${ic(icon, 26)}</div><div class="t"><b>${f(x.value)}</b><span>${label}</span>${delta}</div><div class="spark">${sparkline(x.spark, hex, i)}</div></section>`;
  }).join('');
}

async function viewDashboard() {
  const d = await page('/dashboard'); S.dash = d; S.range = '7d';
  const rec = d.recent.map((m, i) => `
    <div class="m-row" onclick="location.hash='#/meetings/${m.id}'"><div class="thumb t${i % 3}">${ic('user', 24)}</div>
      <div class="t"><b>${esc(m.title)}</b><small>${ic('calendar', 13)}${dateFmt(m.meeting_date)} • ${dur(m.duration_seconds)}</small></div>${mChip(m)}<span class="muted">${ic('dots', 17)}</span></div>`).join('')
    || '<div class="empty">Belum ada rapat. Mulai rekam atau unggah audio.</div>';
  const up = d.upcoming.map(t => `
    <div class="task-row"><button class="circle" data-done="${t.id}" title="Tandai selesai"></button>
      <div class="t"><b>${esc(t.task)}</b><small>${ic('calendar', 13)}${dateFmt(t.due_date)}</small></div>${prChip(t.priority)}</div>`).join('')
    || '<div class="empty">Tidak ada tugas terbuka.</div>';

  $('#view').innerHTML = `
  <div class="dash">
    <section class="card hero" id="hero"></section>
    <section class="card ai-card">
      <h3><span style="color:var(--p)">${ic('spark', 24)}</span>MeetFlow AI</h3>
      <p class="muted" style="margin:8px 0 14px">Ask anything about your meetings…</p>
      <form class="ask" id="askf"><textarea id="askq" placeholder="What are the decisions from last week's meeting?" rows="2"></textarea><button class="go" type="submit">${ic('right', 17)}</button></form>
      ${ROBOT_ART}
    </section>
    ${statCards(d.stats)}
    <section class="card analytics"><div class="card-h"><h3><span style="color:var(--p)">${ic('list', 20)}</span>Meeting Analytics</h3>
      <div class="seg" id="rng">${[['7d', '7D'], ['30d', '30D'], ['90d', '90D'], ['1y', '1Y']].map(([k, l]) => `<button data-r="${k}" class="${k === '7d' ? 'on' : ''}">${l}</button>`).join('')}</div></div>
      <div class="chart" id="chart"></div></section>
    <section class="card recent"><div class="card-h"><h3>${ic('clock', 21)}Recent Meetings</h3><a class="link" href="#/meetings">See all ${ic('right', 14)}</a></div>${rec}</section>
    <section class="card upcoming"><div class="card-h"><h3>${ic('tasks', 21)}Upcoming Tasks</h3><a class="link" href="#/tasks">See all ${ic('right', 14)}</a></div>${up}
      <div class="cal-art">${CAL_ART}<p>“Great meetings.<br>Greater productivity.”</p></div></section>
    <section class="card quick"><div class="card-h"><h3><span style="color:var(--p)">${ic('zap', 20)}</span>Quick Actions</h3></div>
      <div class="qa-grid">
        <button class="qa main" id="qa-rec">${ic('mic', 26)}<b>Start Recording</b><small>Record a new meeting →</small></button>
        <button class="qa" id="qa-aud">${ic('upload', 26)}<b>Upload Audio</b><small>MP3, WAV, etc. →</small></button>
        <button class="qa" id="qa-vid">${ic('video', 26)}<b>Upload Video</b><small>MP4, MOV, etc. →</small></button>
        <button class="qa" onclick="location.hash='#/meetings'">${ic('folder', 26)}<b>View All Meetings</b><small>Browse history →</small></button>
      </div></section>
    <section class="banner"><h3>Let AI do the heavy lifting</h3><p>Get comprehensive meeting insights in seconds.</p><button class="btn" id="learn">Learn More ${ic('right', 15)}</button>${DOC_ART}</section>
  </div>`;

  renderHero(); recTick();
  const draw = () => S.dashAn && lineChart($('#chart'), S.dashAn);
  S.dashAn = d.analytics; draw();
  let rt; const onResize = () => { clearTimeout(rt); rt = setTimeout(() => { if ($('#chart')) { draw(); drawWaves(); } }, 120); };
  window.removeEventListener('resize', S._rs); S._rs = onResize; window.addEventListener('resize', onResize);
  $('#rng').onclick = async e => {
    const b = e.target.closest('button'); if (!b) return;
    $$('#rng button').forEach(x => x.classList.toggle('on', x === b));
    try { S.dashAn = await api('/analytics?range=' + b.dataset.r); draw(); } catch (er) { toast(er.message, true); }
  };
  $('#askf').onsubmit = e => { e.preventDefault(); const q = $('#askq').value.trim(); if (!q) return; sessionStorage.setItem('mf_q', q); location.hash = '#/chat'; };
  $('#askq').onkeydown = e => { if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); $('#askf').requestSubmit(); } };
  $$('[data-done]').forEach(b => b.onclick = async () => {
    b.classList.add('on'); b.innerHTML = ic('check', 14);
    try { await api('/actions/' + b.dataset.done, { method: 'PATCH', json: { status: 'done' } }); toast('Tugas ditandai selesai'); loadNotifs(); setTimeout(route, 500); }
    catch (er) { toast(er.message, true); b.classList.remove('on'); b.innerHTML = ''; }
  });
  $('#qa-rec').onclick = () => { $('#hero').scrollIntoView({ behavior: 'smooth' }); recStart(); };
  $('#qa-aud').onclick = () => { sessionStorage.setItem('mf_pick', 'audio'); location.hash = '#/new'; };
  $('#qa-vid').onclick = () => { sessionStorage.setItem('mf_pick', 'video'); location.hash = '#/new'; };
  $('#learn').onclick = () => modal(`<h3>Bagaimana MeetFlow bekerja</h3><div class="prose">
    <p><b>1. Transkripsi</b> — audio/video dipecah per ${S.cfg?.segment_seconds || 30} detik dengan ffmpeg lalu ditranskripsi oleh <code>${esc(S.cfg?.audio_model || '')}</code> lewat Ollama.</p>
    <p><b>2. Ringkasan</b> — <code>${esc(S.cfg?.chat_model || '')}</code> membuat ringkasan, poin penting, keputusan, dan action items.</p>
    <p><b>3. Tanya-jawab</b> — transkrip diindeks (pgvector) sehingga Anda bisa bertanya langsung tentang isi rapat.</p></div>
    <div class="row"><button class="btn primary" onclick="this.closest('.modal-bg').remove()">Mengerti</button></div>`);
}

/* =====================================================================
   HALAMAN: DAFTAR RAPAT
   ===================================================================== */
async function viewMeetings() {
  const ms = await page('/meetings');
  const row = m => `<div class="card list-card" onclick="location.hash='#/meetings/${m.id}'" data-t="${esc((m.title || '').toLowerCase())}">
    <div class="thumb t${(m.title || '').length % 3}">${ic('video', 22)}</div>
    <div class="t"><b>${esc(m.title)}</b><small>${dateFmt(m.meeting_date)} • ${dur(m.duration_seconds)}${(m.participants || []).length ? ' • ' + esc(m.participants.join(', ')) : ''}</small></div>${mChip(m)}</div>`;
  $('#view').innerHTML = `
    <div class="page-h"><div><h2>My Meetings</h2><div class="sub">${ms.length} rapat tersimpan</div></div>
      <div style="display:flex;gap:10px;align-items:center"><input class="sel" id="mf" placeholder="Filter judul…" style="min-width:200px;padding:11px 14px"><a class="btn primary" href="#/new">${ic('plus', 17)} New meeting</a></div></div>
    <div class="stack" id="ml">${ms.map(row).join('') || '<div class="card empty">Belum ada rapat. Klik “New meeting” untuk memulai.</div>'}</div>`;
  $('#mf').oninput = e => { const q = e.target.value.toLowerCase(); $$('#ml [data-t]').forEach(c => c.classList.toggle('hidden', !c.dataset.t.includes(q))); };
}

/* =====================================================================
   HALAMAN: RAPAT BARU
   ===================================================================== */
async function viewNew() {
  const pick = sessionStorage.getItem('mf_pick'); sessionStorage.removeItem('mf_pick');
  let mode = 'audio', file = null;
  $('#view').innerHTML = `
    <div class="page-h"><div><h2>Rapat baru</h2><div class="sub">Unggah audio/video rapat, atau tempel transkrip teks.</div></div></div>
    <div class="card" style="max-width:760px"><form id="nf">
      ${meetingFields()}
      <div class="tabs" style="margin-top:6px"><button type="button" data-m="audio" class="on">${ic('upload', 17)} Upload audio / video</button><button type="button" data-m="text">${ic('file', 17)} Transkrip teks</button></div>
      <div id="src"></div><div id="nerr"></div>
      <div class="row" style="display:flex;justify-content:flex-end;margin-top:16px"><button class="btn primary" type="submit">${ic('zap', 17)} Mulai</button></div>
    </form></div>`;
  const f = $('#nf'), src = $('#src');
  function drawSrc() {
    if (mode === 'audio') {
      src.innerHTML = `<label class="drop" id="dz">${ic('upload', 34)}<b id="fname">${file ? esc(file.name) : 'Tarik file ke sini atau klik untuk memilih'}</b>
        <span class="small">MP3, WAV, M4A, OGG, FLAC, WEBM, AAC, MP4, MOV</span>
        <input type="file" id="fi" accept="audio/*,video/*,.mp3,.wav,.m4a,.ogg,.flac,.webm,.aac,.mp4,.mov,.mkv"></label>
        <p class="note">Akurasi transkrip bahasa Indonesia bergantung pada model audio (<code>${esc(S.cfg?.audio_model || '')}</code>) — uji dulu dengan audio pendek di Settings. Alternatifnya, gunakan transkrip teks.</p>`;
      const dz = $('#dz'), fi = $('#fi');
      const set = fl => { file = fl; $('#fname').textContent = fl.name + ` (${(fl.size / 1048576).toFixed(1)} MB)`; if (!f.title.value.trim()) f.title.value = fl.name.replace(/\.[^.]+$/, ''); };
      fi.onchange = () => fi.files[0] && set(fi.files[0]);
      ['dragover', 'dragenter'].forEach(ev => dz.addEventListener(ev, e => { e.preventDefault(); dz.classList.add('over'); }));
      ['dragleave', 'drop'].forEach(ev => dz.addEventListener(ev, e => { e.preventDefault(); dz.classList.remove('over'); }));
      dz.addEventListener('drop', e => e.dataTransfer.files[0] && set(e.dataTransfer.files[0]));
      if (pick) { fi.accept = pick === 'video' ? 'video/*,.mp4,.mov,.mkv' : 'audio/*,.mp3,.wav,.m4a,.ogg,.flac,.aac'; }
    } else {
      src.innerHTML = `<div class="field"><label>Upload .txt / .md / .vtt / .srt</label><input type="file" id="ti" accept=".txt,.md,.vtt,.srt"></div>
        <div class="field"><label>…atau tempel transkrip di sini</label><textarea name="transcript_text" rows="9" id="tt"></textarea></div>`;
      $('#ti').onchange = async e => { if (e.target.files[0]) $('#tt').value = await e.target.files[0].text(); };
    }
  }
  drawSrc();
  $('.tabs', f).onclick = e => { const b = e.target.closest('button'); if (!b) return; mode = b.dataset.m; $$('.tabs button', f).forEach(x => x.classList.toggle('on', x === b)); drawSrc(); };
  f.onsubmit = async e => {
    e.preventDefault(); const fd = formData(f);
    if (mode === 'audio') { if (!file) return $('#nerr').innerHTML = '<div class="err">Unggah file audio dulu.</div>'; fd.append('audio', file, file.name); }
    else { const t = ($('#tt').value || '').trim(); if (!t) return $('#nerr').innerHTML = '<div class="err">Transkrip masih kosong.</div>'; fd.append('transcript_text', t); }
    await submitMeeting(fd, $('button[type=submit]', f), $('#nerr'));
  };
}

/* =====================================================================
   HALAMAN: DETAIL RAPAT
   ===================================================================== */
async function viewMeeting(id) {
  const d = await page('/meetings/' + id); const m = d.meeting;
  if (PROCESSING.includes(m.status)) return processingView(m);
  if (!d.summary && m.status === 'done' && S.tab === 'summary') S.tab = 'transcript';  // transkrip dulu
  const meta = [(m.status === 'done' && !d.summary) ? '<span class="st work">Transkrip siap</span>' : stChip(m.status), dateFmt(m.meeting_date), m.duration_seconds ? 'durasi ' + fmtTime(m.duration_seconds) : null, (m.participants || []).length ? 'peserta: ' + esc(m.participants.join(', ')) : null].filter(Boolean);
  $('#view').innerHTML = `
    <div class="page-h"><div><h2>${esc(m.title)}</h2><div class="sub" style="display:flex;gap:10px;align-items:center;flex-wrap:wrap">${meta.join(' <span>·</span> ')}</div></div>
      <button class="btn sm" id="del">${ic('trash', 15)} Hapus rapat</button></div>
    ${m.status === 'failed' && m.error_message ? `<div class="err">${esc(m.error_message)}</div>` : ''}
    ${m.status === 'done' && !d.summary ? `<div class="card" style="display:flex;gap:14px;align-items:center;justify-content:space-between;flex-wrap:wrap;margin-bottom:14px"><div><b>Transkrip sudah siap.</b><div class="small muted">Cek hasilnya dan beri nama pembicara dulu bila perlu, lalu buat ringkasan — nama pembicara akan ikut masuk ke notulen &amp; action items.</div></div><button class="btn primary" id="mksum">${ic('zap', 16)} Buat ringkasan</button></div>` : ''}
    <div class="card"><div class="tabs" id="tabs">${[['summary', 'Ringkasan', 'file'], ['transcript', 'Transkrip', 'list'], ['actions', 'Action items', 'tasks'], ['chat', 'Tanya jawab', 'msg']]
      .map(([k, l, i]) => `<button data-t="${k}" class="${S.tab === k ? 'on' : ''}">${ic(i, 17)}${l}</button>`).join('')}</div><div id="tabc"></div></div>`;
  const draw = () => ({ summary: tabSummary, transcript: tabTranscript, actions: tabActions, chat: tabChat }[S.tab])(m, d.summary).catch(e => $('#tabc').innerHTML = `<div class="err">${esc(e.message)}</div>`);
  $('#tabs').onclick = e => { const b = e.target.closest('button'); if (!b) return; if (S.cleanup) { S.cleanup(); S.cleanup = null; } navSeq++; S.tab = b.dataset.t; $$('#tabs button').forEach(x => x.classList.toggle('on', x === b)); draw(); };
  draw();
  if ($('#mksum')) $('#mksum').onclick = async () => { try { await api(`/meetings/${m.id}/regenerate`, { method: 'POST' }); route(); } catch (e) { toast(e.message, true); } };
  $('#del').onclick = () => modal(`<h3>Hapus rapat?</h3><p class="muted">“${esc(m.title)}” beserta transkrip, ringkasan, dan audionya akan dihapus permanen.</p>
    <div class="row"><button class="btn" onclick="this.closest('.modal-bg').remove()">Batal</button><button class="btn danger" id="cd">${ic('trash', 15)} Hapus</button></div>`, bg => {
    $('#cd', bg).onclick = async () => { try { await api('/meetings/' + id, { method: 'DELETE' }); bg.remove(); toast('Rapat dihapus'); location.hash = '#/meetings'; } catch (e) { toast(e.message, true); } };
  });
}

function processingView(m) {
  $('#view').innerHTML = `<div class="page-h"><div><h2>${esc(m.title)}</h2><div class="sub">Memproses rapat… halaman ini otomatis diperbarui.</div></div></div>
    <div class="card" style="max-width:760px"><div style="display:flex;align-items:center;gap:12px"><span class="spinner dk"></span><b id="pst">${esc(m.status)}</b></div>
    <div class="progress ind" id="pb"><i></i></div><div class="logbox" id="plog">Menunggu…</div><div id="perr"></div>
    <div style="display:flex;gap:10px;flex-wrap:wrap;margin-top:14px"><button class="btn sm" id="pstop">${ic('square', 14)} Hentikan proses</button><button class="btn sm danger" id="pdel">${ic('trash', 15)} Hentikan &amp; hapus rapat</button></div>
    <p class="small muted" style="margin-top:8px">Proses berhenti setelah langkah yang sedang berjalan selesai (mis. satu segmen audio). “Hapus” juga menghapus file audio di penyimpanan.</p></div>`;
  const label = { uploaded: 'Dalam antrean', transcribing: 'Transkripsi audio', summarizing: 'Membuat ringkasan', embedding: 'Menyiapkan indeks tanya-jawab' };
  let lines = [], busy = false;
  const tick = async () => {
    if (document.hidden || busy) return;  // tab tidak terlihat / permintaan sebelumnya belum selesai -> lewati
    busy = true;
    try {
      const seq = navSeq;
      const p = await api(`/meetings/${m.id}/progress?since=${lines.length}`);
      if (seq !== navSeq) return;
      $('#pst').textContent = label[p.status] || p.status;
      const pb = $('#pb'); if (p.n > 0 && p.status === 'transcribing') { pb.classList.remove('ind'); $('i', pb).style.width = (p.i / p.n * 100) + '%'; $('#pst').textContent += ` — segmen ${p.i}/${p.n}`; } else { pb.classList.add('ind'); $('i', pb).style.width = ''; }
      if (p.logs.length) { lines = lines.concat(p.logs); const lb = $('#plog'); lb.innerHTML = lines.map(esc).join('<br>'); lb.scrollTop = lb.scrollHeight; }
      if (!PROCESSING.includes(p.status)) { clearPoll(); clearCache(); loadNotifs(); if (p.cancelled) toast('Proses dihentikan'); else if (p.status === 'failed') toast('Pemrosesan gagal', true); else if (p.error) toast(p.error, true); route(); }
      else if (!p.active && !lines.length) $('#perr').innerHTML = '<div class="err">Tidak ada proses aktif untuk rapat ini (server mungkin di-restart). Klik “Hentikan proses” untuk membereskan status, atau “Hentikan &amp; hapus rapat”.</div>';
      else $('#perr').innerHTML = '';
    } catch (e) {
      if (/tidak ditemukan/i.test(e.message)) { clearPoll(); toast('Proses dihentikan & rapat dihapus'); location.hash = '#/meetings'; return; }  // sudah dihapus
      $('#perr').innerHTML = `<div class="err">${esc(e.message)}</div>`;
    } finally { busy = false; }
  };
  const sendCancel = async del => {
    $('#pstop').disabled = $('#pdel').disabled = true; $('#pst').textContent = 'Menghentikan…';
    try { await api(`/meetings/${m.id}/cancel${del ? '?delete=1' : ''}`, { method: 'POST' }); tick(); }
    catch (e) { $('#pstop').disabled = $('#pdel').disabled = false; toast(e.message, true); }
  };
  $('#pstop').onclick = () => sendCancel(false);
  $('#pdel').onclick = () => modal(`<h3>Hentikan &amp; hapus rapat?</h3><p class="muted">Proses dihentikan, lalu “${esc(m.title)}” beserta file audio, transkrip, dan ringkasannya dihapus permanen.</p>
    <div class="row"><button class="btn" onclick="this.closest('.modal-bg').remove()">Batal</button><button class="btn danger" id="cdd">${ic('trash', 15)} Hentikan &amp; hapus</button></div>`, bg => {
    $('#cdd', bg).onclick = () => { bg.remove(); sendCancel(true); };
  });
  const onVisible = () => { if (!document.hidden) tick(); };
  document.addEventListener('visibilitychange', onVisible);
  S.cleanup = () => document.removeEventListener('visibilitychange', onVisible);
  tick(); S.poll = setInterval(tick, 2000);
}

async function tabSummary(m, summ) {
  const c = $('#tabc');
  if (!summ) { c.innerHTML = `<div class="empty">Ringkasan belum dibuat.</div><div style="text-align:center">${regenBtn(true)}</div>`; return wireRegen(m); }
  c.innerHTML = `<div class="prose">${md(summ.summary)}</div>
    <h3 class="sec">Poin penting</h3><div class="prose"><ul>${(summ.key_points || []).map(p => `<li>${esc(p)}</li>`).join('')}</ul></div>
    <h3 class="sec">Keputusan</h3><div class="prose"><ul>${(summ.decisions || []).map(p => `<li>${esc(p)}</li>`).join('') || '<li class="muted">(tidak ada keputusan yang tercatat)</li>'}</ul></div>
    ${(summ.topics || []).length ? `<div style="margin-top:12px">${summ.topics.map(t => `<span class="tag">${esc(t)}</span>`).join('')}</div>` : ''}
    <p class="small muted" style="margin:10px 0 16px">Versi ${summ.version} · model ${esc(summ.model || '')}</p>
    <div style="display:flex;gap:10px;flex-wrap:wrap"><button class="btn sm" id="dlmd">${ic('download', 15)} Unduh notulen (.md)</button>${regenBtn()}</div>`;
  $('#dlmd').onclick = () => download(`/meetings/${m.id}/export/summary.md`, 'notulen.md'); wireRegen(m);
}
const regenBtn = first => `<button class="btn sm${first ? ' primary' : ''}" id="regen">${ic(first ? 'zap' : 'refresh', 15)} ${first ? 'Buat ringkasan' : 'Buat ulang ringkasan'}</button>`;
function wireRegen(m) {
  $('#regen').onclick = async () => {
    try { await api(`/meetings/${m.id}/regenerate`, { method: 'POST' }); route(); } catch (e) { toast(e.message, true); }
  };
}

async function tabTranscript(m) {
  const t = await page(`/meetings/${m.id}/transcript`); const c = $('#tabc');
  const segs = t.segments;
  if (!segs.length) { c.innerHTML = '<div class="empty">Belum ada transkrip.</div>'; return; }
  const names = v => String(v || '').split(',').map(x => x.trim()).filter(Boolean);
  const nCount = v => Math.max(1, names(v).length);
  const canClip = t.has_audio && segs.some(s => s.start_sec != null);

  /* state per sesi: confirmed = sudah diisi/diubah pengguna; selain itu hanya saran otomatis */
  const rows = segs.map(s => ({
    speaker: s.speaker || '', count: s.speaker_count || nCount(s.speaker), countManual: !!s.speaker_count,
    conf: s.speaker_confidence ?? null, parts: s.speaker_parts || null, changed: false,
    touched: false, confirmed: !!s.speaker, orig: s.speaker || '', origCount: s.speaker ? (s.speaker_count || nCount(s.speaker)) : 1,
  }));
  const dirty = r => r.changed || (r.touched && (r.speaker.trim() !== r.orig || (r.speaker.trim() && r.count !== r.origCount)));
  const MIN = t.confidence_min ?? 0.3;
  const verified = r => !!r.parts?.length && r.parts.every(p => p.manual);
  const low = r => !verified(r) && r.conf != null && r.conf < MIN;
  const timed = i => segs[i].start_sec != null && segs[i].end_sec != null;
  const wholePart = (i, name) => [{ start: segs[i].start_sec, end: segs[i].end_sec, speaker: name, score: null, manual: true }];
  /* pengguna mengetik nama: dianggap verifikasi manual */
  function setManual(i) {
    const r = rows[i], ns = names(r.speaker); r.conf = null; r.changed = true;
    if (!ns.length || !timed(i)) r.parts = null;
    else if (ns.length === 1) r.parts = wholePart(i, ns[0]);
    else if (r.parts && ns.every(n => r.parts.some(p => p.speaker === n)) && r.parts.every(p => ns.includes(p.speaker))) r.parts = r.parts.map(p => ({ ...p, score: null, manual: true }));
    else r.parts = null;                     // waktu per orang belum diketahui -> atur lewat "Atur waktu"
  }

  function recompute() {                      // isi otomatis sesi yang belum dikonfirmasi
    const hist = [];
    rows.forEach(r => {
      if (!r.confirmed) {
        const n = hist.length;
        if (n) { const pick = (n > 1 && hist[n - 2].sp !== hist[n - 1].sp) ? hist[n - 2] : hist[n - 1]; r.speaker = pick.sp; r.count = pick.c; }
        else { r.speaker = ''; r.count = 1; }
      }
      if (r.speaker.trim()) hist.push({ sp: r.speaker.trim(), c: r.count });
    });
  }
  const dur_ = i => (segs[i].start_sec != null && segs[i].end_sec != null) ? Math.max(0, segs[i].end_sec - segs[i].start_sec) : 0;

  c.innerHTML = `
    ${t.audio_url ? `<audio id="au" controls src="${esc(t.audio_url)}"></audio>` : ''}
    <div class="spk-bar">
      <div class="spk-help">${ic('user', 15)}<span>Isi pembicara pada satu sesi — sesi berikutnya <b>terisi otomatis sebagai saran</b> (huruf miring). Tekan <kbd>Enter</kbd> untuk menerima &amp; lanjut. Beberapa pembicara dalam satu sesi: pisahkan dengan koma. Klik nama pada chip statistik untuk mengganti nama pembicara di semua sesi.</span></div>
      <div class="spk-actions">${t.has_audio ? `<span class="det"><button class="btn sm primary" id="det" title="Deteksi otomatis siapa yang berbicara di tiap sesi (dari suara)">${ic('user', 15)} Deteksi pembicara otomatis</button><label class="spc-l" title="Kosongkan agar jumlah pembicara dideteksi otomatis">Jumlah <input class="spc-n" id="detn" type="number" min="1" max="20" placeholder="auto"></label></span>` : ''}<button class="btn sm" id="acc">${ic('checkc', 15)} Terima semua saran</button>
        <button class="btn sm primary" id="sv" disabled>${ic('check', 15)} Simpan pembicara</button></div>
    </div>
    <div class="spk-stats" id="stats"></div>
    <div class="small muted" id="confsum" style="margin:6px 0"></div>
    <datalist id="spl"></datalist>
    <div id="srows">${segs.map((s, i) => `
      <div class="spk-row" data-i="${i}">
        <div class="spk-time">${s.start_sec != null ? `<button class="ts" data-s="${s.start_sec}" title="Putar audio lengkap dari sini">${fmtTime(s.start_sec)}</button>` : ''}<span class="small muted">#${i + 1}</span></div>
        <div><div class="spk-text">${esc(s.text).replace(/\n/g, '<br>')}</div><div class="tl hidden"></div></div>
        <div class="spk-ctrl">
          <span class="conf none"></span><button class="btn sm hidden" data-ok title="Label pembicara sesi ini sudah benar">${ic('check', 14)} Sudah benar</button>
          <button class="btn sm" data-time>Edit kata / pembicara</button>
          <input class="spk" list="spl" placeholder="Siapa yang berbicara?" autocomplete="off" aria-label="Pembicara sesi ${i + 1}">
          <label class="spc-l">Jumlah <input class="spc" type="number" min="1" max="20" aria-label="Jumlah pembicara sesi ${i + 1}"></label>
          ${canClip && s.start_sec != null ? `<button class="btn sm" data-play title="Putar potongan audio sesi ini">${ic('play', 14)} Putar</button>
          <button class="btn sm" data-clip title="Unduh potongan audio sesi ini">${ic('download', 14)}</button>` : ''}
        </div>
      </div>`).join('')}</div>
    <div class="spk-foot"><button class="btn sm" id="dltx">${ic('download', 15)} Unduh transkrip (.txt)</button>
      ${canClip ? `<button class="btn sm" id="dlzip">${ic('download', 15)} Unduh semua klip audio (.zip)</button>` : ''}</div>`;

  const inputs = $$('.spk', c), counts = $$('.spc', c), texts = $$('.spk-text', c), rowEls = $$('.spk-row', c);
  const painted = [];                       // hanya sesi yang berubah yang digambar ulang
  let knownHtml = null, timer = null;
  const update = () => { clearTimeout(timer); recompute(); refresh(); };
  const updateSoon = () => { clearTimeout(timer); timer = setTimeout(update, 180); };
  function refresh() {
    rows.forEach((r, i) => {
      if (document.activeElement !== inputs[i]) inputs[i].value = r.speaker;
      if (document.activeElement !== counts[i]) counts[i].value = r.speaker.trim() ? r.count : '';
      const sug = !r.confirmed && r.speaker.trim();
      inputs[i].classList.toggle('sug', !!sug); counts[i].classList.toggle('sug', !!sug);
      rowEls[i].classList.toggle('has', !!r.speaker.trim() && !sug);
    });
    const known = new Set([...(t.participants || []), ...rows.filter(r => r.confirmed).flatMap(r => names(r.speaker))]);
    const opts = [...known].map(n => `<option value="${esc(n)}">`).join('');
    if (opts !== knownHtml) $('#spl', c).innerHTML = knownHtml = opts;
    rows.forEach((_, i) => { paint(i); paintConf(i); }); confSummary();
    stats(); $('#sv', c).disabled = !rows.some(dirty);
  }
  const PAL = ['#6a4bf5', '#e0457b', '#0f9d82', '#e08a00', '#2f80ed', '#a64dd6', '#d9534f', '#4d8a1f'];
  const cmap = new Map();
  const colorOf = n => { const k = n.toLowerCase(); if (!cmap.has(k)) cmap.set(k, PAL[cmap.size % PAL.length]); return cmap.get(k); };
  function paint(i) {                         // warnai teks sesi per pembicara / per dialog
    const r = rows[i], el = texts[i], ns = names(r.speaker), raw = segs[i].text || '';
    const sig = raw + ns.join('|') + (r.confirmed ? '+' : '-') + (r.parts || []).map(p => p.speaker + p.start + p.end + ':' + p.w0 + '-' + p.w1).join(';');
    if (painted[i] === sig) return;
    painted[i] = sig;
    if (!ns.length) { el.innerHTML = esc(raw).replace(/\n/g, '<br>'); el.style.borderLeftColor = ''; return; }
    const sug = !r.confirmed ? ' sug-t' : '';
    if (ns.length === 1) {
      const col = colorOf(ns[0]); el.style.borderLeftColor = col;
      el.innerHTML = `<span class="dlg${sug}" style="--dc:${col}">${esc(raw).replace(/\n/g, '<br>')}</span>`; return;
    }
    if (r.parts?.length && r.parts.every(p => p.w0 != null)) {
      const w = raw.trim().split(/\s+/);
      el.style.borderLeftColor = 'transparent';
      el.innerHTML = [...r.parts].sort((x, y) => x.w0 - y.w0).map(p => {
        const col = colorOf(p.speaker);
        return `<span class="dlg-n" style="--dc:${col}">${esc(p.speaker)}</span><span class="dlg" style="--dc:${col}">${esc(w.slice(p.w0, p.w1 + 1).join(' '))} </span>`;
      }).join('');
      return;
    }
    const parts = (raw.replace(/\s+/g, ' ').trim().match(/[^.!?…]+[.!?…]*\s*/g) || [raw]).map(x => x.trim()).filter(Boolean);
    let last = null, html = '';
    parts.forEach((txt, j) => {
      let who = ns[Math.min(ns.length - 1, Math.floor(j * ns.length / parts.length))];
      if (r.parts?.length) {
        const sum = r.parts.reduce((x, p) => x + p.end - p.start, 0); let at = (j + .5) / parts.length * sum;
        who = (r.parts.find(p => (at -= p.end - p.start) <= 0) || r.parts[r.parts.length - 1]).speaker;
      }
      const col = colorOf(who);
      if (who !== last) { html += `<span class="dlg-n${sug}" style="--dc:${col}">${esc(who)}</span>`; last = who; }
      html += `<span class="dlg${sug}" style="--dc:${col}">${esc(txt)} </span>`;
    });
    el.style.borderLeftColor = 'transparent'; el.innerHTML = html;
  }
  function paintConf(i) {
    const r = rows[i], row = rowEls[i], isLow = low(r);
    const sig = JSON.stringify([r.conf, r.parts, r.speaker]);
    if (row._sig === sig) return; row._sig = sig;
    row.classList.toggle('low', isLow);
    const b = $('.conf', row);
    b.className = 'conf' + (isLow ? ' low' : verified(r) ? '' : r.conf == null ? ' none' : '');
    b.textContent = verified(r) ? '✓ Diverifikasi Anda' : r.conf == null ? 'Belum dinilai' : `Keyakinan ${Math.round(r.conf * 100)}%${isLow ? ' · rancu' : ''}`;
    $('[data-ok]', row).classList.toggle('hidden', verified(r) || r.conf == null);
    const tl = $('.tl', row), a = segs[i].start_sec, len = segs[i].end_sec - a;
    tl.classList.toggle('hidden', !(r.parts?.length && len > 0));
    tl.innerHTML = r.parts?.length && len > 0 ? r.parts.map(p => {
      const gray = !p.manual && p.score != null && p.score < MIN;
      const label = `${p.speaker} ${fmtTime(p.start)}-${fmtTime(p.end)}${p.score != null ? ' · ' + Math.round(p.score * 100) + '%' : ''}`;
      return `<i title="${esc(label)}" style="left:${(p.start - a) / len * 100}%;width:${(p.end - p.start) / len * 100}%;background:${gray ? '#8b8b96' : colorOf(p.speaker)}"></i>`;
    }).join('') : '';
  }
  function confSummary() {
    const sc = rows.filter(r => r.conf != null && !verified(r)), ok = rows.filter(verified).length;
    const nLow = sc.filter(low).length;
    const avg = sc.length ? Math.round(sc.reduce((x, r) => x + r.conf, 0) / sc.length * 100) : null;
    const good = sc.length - nLow + ok;
    $('#confsum', c).textContent = sc.length || ok
      ? `Teridentifikasi yakin: ${good} dari ${rows.length} sesi (${Math.round(good / rows.length * 100)}%) · rancu (< ${Math.round(MIN * 100)}%): ${nLow} · diverifikasi: ${ok}${avg != null ? ' · rata-rata skor otomatis ' + avg + '%' : ''}. Skor adalah perkiraan kemiripan suara, bukan akurasi terukur.`
      : 'Belum ada skor suara. Klik "Deteksi pembicara otomatis" untuk menghitungnya.';
  }

  /* editor: koreksi kata, serta siapa berbicara dan kapan dalam satu sesi */
  function openEditor(i) {
    const row = rowEls[i], old = $('.part-ed', row);
    if (old) { old.remove(); return; }
    const a = segs[i].start_sec, b = segs[i].end_sec, hasTime = timed(i), box = document.createElement('div');
    box.className = 'part-ed';
    const words = (segs[i].text || '').trim().split(/\s+/).filter(Boolean);
    let list = !hasTime ? [] : (rows[i].parts?.length ? rows[i].parts : wholePart(i, names(rows[i].speaker)[0] || '')).map(p => ({ ...p }));
    let cum, total;
    const measure = () => { cum = [0]; words.forEach(w => cum.push(cum[cum.length - 1] + w.length + 1)); total = cum[words.length] || 1; };
    measure();
    const timeAt = k => Math.round((a + (b - a) * cum[k] / total) * 10) / 10;   // perkiraan waktu sebelum kata ke-k
    let owner = words.map((_, k) => {                                           // bagian (pembicara) pemilik tiap kata
      const byWord = list.find(p => p.w0 != null && k >= p.w0 && k <= p.w1);
      if (byWord || !hasTime) return byWord || null;
      const mid = a + (b - a) * (cum[k] + cum[k + 1]) / 2 / total;
      return list.find(p => mid >= p.start && mid < p.end) || list[list.length - 1] || null;
    });
    let sel = null, anchor = null, pick = '', textEdited = false, spkEdited = false, stopAt = null;
    const history = [];
    const au = () => hasTime ? $('#au', c) : null;
    const selText = () => sel ? words.slice(sel[0], sel[1] + 1).join(' ') : '';
    function markSel(prefill) {
      $$('.words span', box).forEach((el, k) => el.classList.toggle('sel-w', !!sel && k >= sel[0] && k <= sel[1]));
      $('.sel-info', box).textContent = sel ? `${sel[1] - sel[0] + 1} kata diblok` + (hasTime ? ` · perkiraan ${timeAt(sel[0])} – ${timeAt(sel[1] + 1)} dtk` : '') : 'Belum ada kata yang diblok.';
      if (prefill) $('[data-txt]', box).value = selText();
    }
    function extend(k) { sel = [Math.min(anchor, k), Math.max(anchor, k)]; markSel(true); }

    /* ---- koreksi teks: ganti / sisipkan / hapus ---- */
    function editWords(mode) {
      if (!sel) return toast('Blok dulu kata-katanya.', true);
      const [x, y] = sel, fresh = $('[data-txt]', box).value.trim().split(/\s+/).filter(Boolean);
      if (mode !== 'del' && !fresh.length) return toast('Ketik kata barunya.', true);
      if ((mode === 'before' || mode === 'after') && fresh.join(' ') === selText()) return toast('Ganti isi kotak dengan kata yang ingin disisipkan.', true);
      if (mode === 'del' && y - x + 1 >= words.length) return toast('Teks sesi tidak boleh kosong.', true);
      history.push({ words: [...words], owner: [...owner], list: list.map(p => ({ ...p })), textEdited, spkEdited });
      const at = mode === 'after' ? y + 1 : x, n = mode === 'rep' || mode === 'del' ? y - x + 1 : 0;
      const ins = mode === 'del' ? [] : fresh, own = owner[mode === 'after' ? y : x];
      words.splice(at, n, ...ins); owner.splice(at, n, ...ins.map(() => own));
      list = list.filter(p => {                       // geser rentang kata tiap bagian
        if (p.w0 == null) return true;
        const first = owner.indexOf(p); if (first < 0) return false;
        p.w0 = first; p.w1 = owner.lastIndexOf(p); return true;
      });
      textEdited = true; sel = anchor = null; measure(); render();
    }
    function undo() {
      const h = history.pop(); if (!h) return;
      words.splice(0, words.length, ...h.words);
      const map = new Map(); list = h.list.map((p, k) => { const q = { ...p }; map.set(k, q); return q; });
      owner = h.owner.map(o => o && (list.find(p => p.speaker === o.speaker && p.start === o.start) || null));
      ({ textEdited, spkEdited } = h); sel = anchor = null; measure(); render();
    }

    /* ---- tetapkan pembicara ke kata yang diblok ---- */
    function assign(name) {
      if (!sel) return toast('Blok dulu kata-katanya.', true);
      if (!name || name.includes(',')) return toast('Isi satu nama pembicara.', true);
      const who = owner.map(p => p?.speaker || '');
      for (let k = sel[0]; k <= sel[1]; k++) who[k] = name;
      list = []; owner = [];                          // susun ulang bagian dari kata yang berurutan
      who.forEach((n, k) => {
        let last = list[list.length - 1];
        if (last && last.speaker === n) last.w1 = k; else list.push(last = { speaker: n, w0: k, w1: k });
        owner.push(last);
      });
      list.forEach(p => { p.start = timeAt(p.w0); p.end = Math.max(timeAt(p.w1 + 1), p.start + .1); });
      spkEdited = true; sel = anchor = null; pick = ''; render();
    }

    function wordPanel() {
      const known = [...new Set([...(t.participants || []), ...rows.flatMap(r => names(r.speaker)), ...list.map(p => p.speaker).filter(Boolean)])];
      return `<div class="small muted">Blok kata: seret dengan mouse, atau ketuk kata pertama lalu kata terakhir.</div>
        <div class="words">${words.map((w, k) => { const n = owner[k]?.speaker || ''; return `<span data-w="${k}" style="--dc:${n ? colorOf(n) : 'transparent'}" title="${esc(n)}">${esc(w)}</span> `; }).join('')}</div>
        <div class="small sel-info" style="margin-bottom:6px"></div>
        <div class="part-line"><input data-txt placeholder="Kata yang benar / kata baru…" style="flex:1;min-width:180px">
          <button class="btn sm primary" data-edit="rep">Ganti</button><button class="btn sm" data-edit="before">Sisipkan sebelum</button>
          <button class="btn sm" data-edit="after">Sisipkan sesudah</button><button class="btn sm" data-edit="del">Hapus</button>
          <button class="btn sm" data-undo ${history.length ? '' : 'disabled'}>Urungkan</button></div>
        ${hasTime ? `<div class="part-line"><span class="small muted">Pembicara blok:</span>${known.map(n => `<button class="btn sm" data-who="${esc(n)}"><i style="width:9px;height:9px;border-radius:50%;background:${colorOf(n)}"></i>${esc(n)}</button>`).join('')}
          <input data-new placeholder="Nama lain…" value="${esc(pick)}"><button class="btn sm" data-assign>Tetapkan</button>
          ${au() ? '<button class="btn sm" data-hearsel>Dengar blok</button>' : ''}</div>` : ''}<hr style="border:0;border-top:1px solid var(--line)">`;
    }
    function render() {
      box.innerHTML = wordPanel() + (hasTime ? `<div class="small muted" style="margin-bottom:8px">Waktu dalam detik dari awal rekaman. Rentang sesi: ${a} – ${b}. “Ambil” memakai posisi pemutar audio.</div>`
        + list.map((p, k) => `<div class="part-line" data-k="${k}">
          <input data-f="speaker" list="spl" placeholder="Nama" value="${esc(p.speaker)}">
          <input data-f="start" type="number" step="0.1" min="${a}" max="${b}" value="${p.start}">${au() ? '<button class="btn sm" data-now="start">Ambil</button>' : ''} s/d
          <input data-f="end" type="number" step="0.1" min="${a}" max="${b}" value="${p.end}">${au() ? '<button class="btn sm" data-now="end">Ambil</button><button class="btn sm" data-hear>Dengar</button>' : ''}
          <button class="btn sm" data-rm title="Hapus bagian">✕</button></div>`).join('') : '')
        + `<div class="part-line">${hasTime ? '<button class="btn sm" data-add>+ Tambah bagian</button>' : ''}<button class="btn sm primary" data-apply>Terapkan</button></div>`;
      markSel();
    }
    const stopper = () => { if (stopAt != null && au() && au().currentTime >= stopAt) { au().pause(); stopAt = null; } };
    if (au()) au().addEventListener('timeupdate', stopper);
    const play = (from, to) => { stopAt = to; au().currentTime = from; au().play(); };

    box.addEventListener('pointerdown', e => {
      const w = e.target.closest('[data-w]'); if (!w) return;
      const k = +w.dataset.w;
      if (sel && sel[0] === sel[1] && anchor !== k) return extend(k);   // ketukan kedua = akhir blok
      anchor = k; extend(k);
    });
    box.addEventListener('pointerover', e => { const w = e.target.closest('[data-w]'); if (w && e.buttons === 1 && anchor != null) extend(+w.dataset.w); });
    box.onkeydown = e => { if (e.key === 'Enter' && 'txt' in e.target.dataset) editWords('rep'); };
    box.oninput = e => {
      if ('new' in e.target.dataset) { pick = e.target.value; return; }
      const f = e.target.dataset.f; if (!f) return;
      const p = list[+e.target.closest('[data-k]').dataset.k];
      p[f] = f === 'speaker' ? e.target.value : parseFloat(e.target.value); spkEdited = true;
    };
    function apply() {
      if (spkEdited) {
        if (!list.length) return toast('Minimal satu bagian.', true);
        if (list.some(p => !p.speaker.trim() || p.speaker.includes(','))) return toast('Isi satu nama pembicara di tiap bagian (tanpa koma).', true);
        if (list.some(p => !(p.start >= a - .05 && p.end <= b + .05 && p.end > p.start))) return toast(`Waktu harus di dalam ${a} – ${b} dan selesai > mulai.`, true);
      }
      const r = rows[i];
      if (textEdited) { segs[i].text = words.join(' '); r.textChanged = r.changed = true; }
      if (spkEdited) {
        r.parts = list.sort((x, y) => x.start - y.start).map(p => ({ start: p.start, end: p.end, speaker: p.speaker.trim(), score: null, manual: true, w0: p.w0 ?? null, w1: p.w1 ?? null }));
        const ns = [...new Set(r.parts.map(p => p.speaker))];
        r.speaker = ns.join(', '); r.count = ns.length; r.countManual = true; r.conf = null;
        r.confirmed = r.touched = r.changed = true;
      } else if (textEdited && r.parts?.some(p => p.w0 != null)) {   // hanya teks: posisi kata digeser, skor tetap
        r.parts = list.map(p => ({ ...p }));
        r.speaker = [...new Set(r.parts.map(p => p.speaker))].join(', ');
      }
      if (au()) au().removeEventListener('timeupdate', stopper);
      box.remove(); update();
      if (textEdited || spkEdited) toast('Diterapkan. Klik "Simpan pembicara" untuk menyimpan.');
    }
    box.onclick = e => {
      const btn = e.target.closest('button'); if (!btn) return;
      const d = btn.dataset, k = +btn.closest('[data-k]')?.dataset.k, p = list[k];
      if (d.edit) editWords(d.edit);
      else if ('undo' in d) undo();
      else if (d.who != null) assign(d.who);
      else if ('assign' in d) assign(pick.trim());
      else if ('hearsel' in d) { if (!sel) return toast('Blok dulu kata-katanya.', true); play(timeAt(sel[0]), timeAt(sel[1] + 1)); }
      else if (d.now) { p[d.now] = Math.round(Math.min(b, Math.max(a, au().currentTime)) * 10) / 10; spkEdited = true; render(); }
      else if ('hear' in d) play(p.start, p.end);
      else if ('rm' in d) { list.splice(k, 1); spkEdited = true; render(); }
      else if ('add' in d) {                          // bagi dua bagian terakhir
        const last = list[list.length - 1];
        list.forEach(q => { delete q.w0; delete q.w1; });
        if (last) { const mid = Math.round((last.start + last.end) * 5) / 10; list.push({ speaker: '', start: mid, end: last.end }); last.end = mid; }
        else list.push({ speaker: '', start: a, end: b });
        spkEdited = true; render();
      } else if ('apply' in d) apply();
    };
    render(); row.appendChild(box);
  }
  $('#srows', c).addEventListener('click', e => {
    const btn = e.target.closest('[data-time],[data-ok]'); if (!btn) return;
    const i = +btn.closest('.spk-row').dataset.i, r = rows[i];
    if ('time' in btn.dataset) return openEditor(i);
    r.parts = r.parts?.length ? r.parts.map(p => ({ ...p, manual: true })) : timed(i) ? wholePart(i, r.speaker.trim()) : null;
    r.conf = null; r.changed = r.touched = r.confirmed = true; update();
  });

  function stats() {
    const agg = new Map(); let total = 0, filled = 0;
    rows.forEach((r, i) => {
      if (!r.confirmed || !r.speaker.trim()) return; filled++;
      const ns = names(r.speaker);
      const share = n => r.parts?.length ? r.parts.filter(p => p.speaker === n).reduce((x, p) => x + p.end - p.start, 0) : dur_(i) / ns.length;
      ns.forEach(n => { const a = agg.get(n) || { n: 0, d: 0 }, d = share(n); a.n++; a.d += d; total += d; agg.set(n, a); });
    });
    const list = [...agg.entries()].sort((a, b) => b[1].d - a[1].d || b[1].n - a[1].n);
    $('#stats', c).innerHTML = list.length
      ? `<div class="spk-sum"><b>${list.length}</b> pembicara · <b>${filled}</b> dari ${segs.length} sesi terisi</div>` + list.map(([n, a]) =>
        `<span class="spk-chip" data-n="${esc(n)}" title="Klik untuk ganti nama"><i class="dot" style="background:${colorOf(n)}"></i><b>${esc(n)}</b>${a.n} sesi${total ? ` · ${fmtTime(a.d)} · ${Math.round(a.d / total * 100)}%` : ''}</span>`).join('')
      : `<div class="spk-sum muted">Belum ada pembicara yang diisi — statistik berapa banyak tiap orang berbicara akan muncul di sini.</div>`;
  }
  recompute(); refresh();

  inputs.forEach((inp, i) => {
    inp.addEventListener('input', () => {
      const r = rows[i]; r.touched = true; r.confirmed = true; r.speaker = inp.value;
      if (!r.countManual) r.count = nCount(inp.value);
      setManual(i);
      $('#sv', c).disabled = !rows.some(dirty);
      updateSoon();
    });
    inp.addEventListener('keydown', e => {
      if (e.key !== 'Enter') return; e.preventDefault();
      const r = rows[i]; if (r.speaker.trim() && !r.confirmed) { r.confirmed = true; r.touched = true; setManual(i); }
      r.touched = r.touched || r.confirmed; update();
      const nx = inputs[i + 1]; if (nx) { nx.focus(); nx.select(); nx.scrollIntoView({ block: 'center', behavior: 'smooth' }); }
    });
  });
  counts.forEach((inp, i) => inp.addEventListener('input', () => {
    const r = rows[i]; const v = Math.min(20, Math.max(1, parseInt(inp.value, 10) || 1));
    r.count = v; r.changed = true; r.countManual = true; r.touched = true; r.confirmed = true; $('#sv', c).disabled = !rows.some(dirty); updateSoon();
  }));
  $('#acc', c).onclick = () => { rows.forEach((r, i) => { if (!r.confirmed && r.speaker.trim()) { r.confirmed = true; r.touched = true; setManual(i); } }); recompute(); refresh(); };
  $('#sv', c).onclick = async e => {
    const btn = e.currentTarget;
    update();
    const send = rows.map((r, i) => ({ r, i })).filter(x => dirty(x.r));
    btn.disabled = true; btn.innerHTML = '<span class="spinner"></span> Menyimpan…';
    try {
      const res = await api(`/meetings/${m.id}/speakers`, { method: 'PUT', json: { rows: send.map(({ r, i }) => ({ segment_index: segs[i].segment_index, speaker: r.confirmed ? r.speaker.trim() : r.orig, speaker_count: r.count, confidence: r.conf, parts: r.parts, text: r.textChanged ? segs[i].text : null })) } });
      send.forEach(({ r }) => { r.textChanged = false; r.orig = r.confirmed ? r.speaker.trim() : r.orig; r.origCount = r.count; r.touched = r.changed = false; });
      if (res.parts_saved === false) toast('Skor & waktu bicara BELUM tersimpan: jalankan migrasi_skor_suara.sql di Supabase.', true);
      toast(`Pembicara tersimpan (${send.length} sesi)` + (res.count_saved === false ? ' — kolom speaker_count belum ada di database, jumlah belum tersimpan.' : ''), res.count_saved === false);
    } catch (er) { toast(er.message, true); }
    btn.innerHTML = `${ic('check', 15)} Simpan pembicara`; refresh();
  };

  /* ganti nama pembicara di semua sesi (klik chip) */
  $('#stats', c).onclick = e => {
    const chip = e.target.closest('.spk-chip'); if (!chip) return;
    const old = chip.dataset.n, nu = (prompt(`Ganti nama "${old}" di semua sesi menjadi:`, old) || '').trim();
    if (!nu || nu === old) return;
    rows.forEach(r => {
      const ns = names(r.speaker); if (!ns.some(x => x.toLowerCase() === old.toLowerCase())) return;
      r.speaker = ns.map(x => x.toLowerCase() === old.toLowerCase() ? nu : x).join(', '); r.touched = true; r.confirmed = true; r.changed = true;
      r.parts = r.parts?.map(p => p.speaker.toLowerCase() === old.toLowerCase() ? { ...p, speaker: nu } : p) || null;
    });
    const oc = cmap.get(old.toLowerCase()); if (oc) { cmap.delete(old.toLowerCase()); cmap.set(nu.toLowerCase(), oc); }
    recompute(); refresh();
  };

  /* deteksi pembicara otomatis dari suara */
  let diarTimer = null;
  const detBtn = $('#det', c);
  const detLabel = `${ic('user', 15)} Deteksi pembicara otomatis`;
  function applyDetected(res) {
    const byIdx = new Map(res.result.map(x => [x.segment_index, x]));
    let n = 0;
    rows.forEach((r, i) => { const x = byIdx.get(segs[i].segment_index); if (!x) return;
      r.speaker = x.speaker; r.count = x.speaker_count; r.conf = x.speaker_confidence ?? null; r.parts = x.speaker_parts || null; r.changed = true; r.countManual = true; r.confirmed = true; r.touched = true; n++; });
    recompute(); refresh();
    const asked = parseInt($('#detn', c).value, 10) || 0;
    if (res.speakers < 2 && !asked) toast('Hanya 1 pembicara terdeteksi. Jika sebenarnya lebih banyak, isi kolom "Jumlah" (mis. 4) lalu klik Deteksi lagi — itu memaksa pengelompokan sesuai jumlah tersebut.', true);
    else toast(`${res.speakers} pembicara terdeteksi di ${n} sesi. Ganti nama lewat chip, lalu simpan.`);
    if (!$('#sv', c).disabled) $('#sv', c).click();
  }
  let diarBusy = false;
  async function pollDiar() {
    if (diarBusy || document.hidden) return;
    diarBusy = true;
    try {
      const res = await api(`/meetings/${m.id}/diarize`);
      if (!res.done) return;
      clearInterval(diarTimer); diarTimer = null; detBtn.disabled = false; detBtn.innerHTML = detLabel;
      if (res.error) toast(res.error, true); else if (res.result && res.result.length) applyDetected(res); else toast('Tidak ada suara yang terdeteksi.', true);
    } catch (er) { clearInterval(diarTimer); diarTimer = null; detBtn.disabled = false; detBtn.innerHTML = detLabel; toast(er.message, true); }
    finally { diarBusy = false; }
  }
  if (detBtn) detBtn.onclick = async () => {
    if (rows.some(r => r.confirmed && r.speaker.trim()) && !confirm('Pengisian pembicara yang sudah ada akan ditimpa hasil deteksi. Lanjutkan?')) return;
    const nn = parseInt($('#detn', c).value, 10) || null;
    detBtn.disabled = true; detBtn.innerHTML = '<span class="spinner dk"></span> Mendeteksi… (bisa beberapa menit)';
    try { await api(`/meetings/${m.id}/diarize`, { method: 'POST', json: { n_speakers: nn } }); diarTimer = setInterval(pollDiar, 2000); }
    catch (er) { detBtn.disabled = false; detBtn.innerHTML = detLabel; toast(er.message, true); }
  };

  /* potongan audio per sesi */
  const urls = new Map(); let cur = null;
  const setBtn = (b, playing) => { if (b) b.innerHTML = playing ? `${ic('pause', 14)} Henti` : `${ic('play', 14)} Putar`; };
  const clipUrl = async i => {
    if (!urls.has(i)) { const r = await api(`/meetings/${m.id}/segments/${segs[i].segment_index}/audio`); urls.set(i, URL.createObjectURL(await r.blob())); }
    return urls.get(i);
  };
  const stopCur = () => { if (cur) { cur.audio.pause(); setBtn(cur.btn, false); cur = null; } };
  $$('[data-play]', c).forEach(b => b.onclick = async () => {
    const i = +b.closest('.spk-row').dataset.i;
    if (cur && cur.i === i) { stopCur(); return; }
    stopCur(); b.innerHTML = '<span class="spinner dk"></span>';
    try {
      const a = new Audio(await clipUrl(i)); cur = { i, audio: a, btn: b };
      a.onended = () => { setBtn(b, false); if (cur && cur.i === i) cur = null; };
      await a.play(); setBtn(b, true);
    } catch (er) { toast(er.message, true); setBtn(b, false); cur = null; }
  });
  $$('[data-clip]', c).forEach(b => b.onclick = () => { const i = +b.closest('.spk-row').dataset.i; download(`/meetings/${m.id}/segments/${segs[i].segment_index}/audio`, `sesi-${i + 1}.wav`); });
  $$('.ts', c).forEach(b => b.onclick = () => { const a = $('#au'); if (a) { a.currentTime = +b.dataset.s; a.play(); } });
  $('#dltx', c).onclick = () => download(`/meetings/${m.id}/export/transcript.txt`, 'transkrip.txt');
  const z = $('#dlzip', c); if (z) z.onclick = async () => { z.disabled = true; z.innerHTML = '<span class="spinner dk"></span> Memotong…'; await download(`/meetings/${m.id}/clips.zip`, 'klip.zip'); z.disabled = false; z.innerHTML = `${ic('download', 15)} Unduh semua klip audio (.zip)`; };
  S.cleanup = () => { clearTimeout(timer); stopCur(); if (diarTimer) { clearInterval(diarTimer); diarTimer = null; } urls.forEach(u => URL.revokeObjectURL(u)); };
}

function actionRow(it, showMeeting = false) {
  return `<div class="task-row" data-id="${it.id}"><button class="circle ${it.status === 'done' ? 'on' : ''}" data-toggle>${it.status === 'done' ? ic('check', 14) : ''}</button>
    <div class="t"><b style="${it.status === 'done' || it.status === 'cancelled' ? 'text-decoration:line-through;opacity:.6' : ''}">${esc(it.task)}</b>
      <small>${ic('user', 13)}${esc(it.assignee || '-')} · ${ic('calendar', 13)}${it.due_date ? dateFmt(it.due_date) : '-'}${showMeeting ? ` · <a class="link" href="#/meetings/${it.meeting_id}">${esc(it.meeting_title)}</a>` : ''}</small></div>
    ${prChip(it.priority)}
    <select class="sel" data-st>${['open', 'in_progress', 'done', 'cancelled'].map(s => `<option value="${s}" ${s === it.status ? 'selected' : ''}>${ITEM_LABEL[s]}</option>`).join('')}</select></div>`;
}
function wireActions(root, items, after) {
  const upd = async (id, st) => { try { await api('/actions/' + id, { method: 'PATCH', json: { status: st } }); loadNotifs(); after && after(); } catch (e) { toast(e.message, true); } };
  $$('[data-st]', root).forEach(s => s.onchange = () => upd(s.closest('.task-row').dataset.id, s.value));
  $$('[data-toggle]', root).forEach(b => b.onclick = () => { const it = items.find(i => i.id === b.closest('.task-row').dataset.id); upd(it.id, it.status === 'done' ? 'open' : 'done'); });
}
async function tabActions(m) {
  const items = await page(`/meetings/${m.id}/actions`); const c = $('#tabc');
  if (!items.length) { c.innerHTML = '<div class="empty">Tidak ada action item.</div>'; return; }
  c.innerHTML = items.map(i => actionRow(i)).join(''); wireActions(c, items, () => tabActions(m));
}

/* ---------- chat (dipakai tab rapat & halaman AI Chat) ---------- */
async function mountChat(el, { meetingId = null, autoSend = null } = {}) {
  el.innerHTML = `<div class="chat"><div class="msgs" id="msgs"></div><form class="chat-in" id="cf"><input id="ci" placeholder="Tanyakan sesuatu tentang ${meetingId ? 'rapat ini' : 'rapat-rapat Anda'}…" autocomplete="off"><button class="go" type="submit">${ic('right', 20)}</button></form></div>`;
  const box = $('#msgs', el), hist = [];
  const add = (role, html) => { const b = document.createElement('div'); b.className = 'bubble ' + role; b.innerHTML = html; box.appendChild(b); box.scrollTop = box.scrollHeight; return b; };
  if (meetingId) { (await page(`/meetings/${meetingId}/chat`)).forEach(m => add(m.role, m.role === 'user' ? esc(m.content) : md(m.content))); }
  if (!box.children.length) add('assistant', md(meetingId ? 'Halo! Tanyakan apa saja tentang rapat ini — misalnya keputusan, tugas, atau siapa yang membahas suatu topik.' : 'Halo! Saya bisa menjawab berdasarkan ringkasan rapat-rapat terbaru Anda. Pilih satu rapat di atas untuk tanya-jawab yang lebih rinci dari transkrip.'));
  let busy = false;
  async function send(q) {
    if (busy || !q.trim()) return; busy = true; $('#ci', el).value = '';
    add('user', esc(q)); const b = add('assistant', '<span class="spinner dk"></span>');
    try {
      const r = await api(meetingId ? `/meetings/${meetingId}/chat` : '/chat', { method: 'POST', json: meetingId ? { question: q } : { question: q, history: hist.slice(-8) } });
      const rd = r.body.getReader(), dec = new TextDecoder(); let acc = '';
      let pending = null;
      const paint = () => { pending = null; b.innerHTML = md(acc.replace(/<think>[\s\S]*?(<\/think>|$)/g, '')); box.scrollTop = box.scrollHeight; };
      for (; ;) { const { done, value } = await rd.read(); if (done) break; acc += dec.decode(value, { stream: true }); pending ??= setTimeout(paint, 100); }   // gambar maks. 10x/detik
      clearTimeout(pending); paint();
      hist.push({ role: 'user', content: q }, { role: 'assistant', content: acc });
    } catch (e) { b.innerHTML = `<span style="color:var(--red)">${esc(e.message)}</span>`; }
    busy = false;
  }
  $('#cf', el).onsubmit = e => { e.preventDefault(); send($('#ci', el).value); };
  if (autoSend) send(autoSend); else $('#ci', el).focus();
}
async function tabChat(m) { await mountChat($('#tabc'), { meetingId: m.id }); }

/* =====================================================================
   HALAMAN: TASKS, AI CHAT, SEARCH, SETTINGS
   ===================================================================== */
async function viewTasks() {
  const items = await page('/tasks'); let flt = 'active';
  const draw = () => {
    const list = items.filter(i => flt === 'all' || (flt === 'active' ? ['open', 'in_progress'].includes(i.status) : i.status === flt));
    $('#tl').innerHTML = list.map(i => actionRow(i, true)).join('') || '<div class="empty">Tidak ada tugas.</div>';
    wireActions($('#tl'), items, async () => { const fresh = await api('/tasks'); items.splice(0, items.length, ...fresh); draw(); });
  };
  $('#view').innerHTML = `<div class="page-h"><div><h2>Tasks</h2><div class="sub">Semua action items dari rapat Anda.</div></div>
    <div class="filters" id="ff">${[['active', 'Aktif'], ['done', 'Selesai'], ['cancelled', 'Dibatalkan'], ['all', 'Semua']].map(([k, l]) => `<button data-f="${k}" class="${k === flt ? 'on' : ''}">${l}</button>`).join('')}</div></div>
    <div class="card" id="tl"></div>`;
  $('#ff').onclick = e => { const b = e.target.closest('button'); if (!b) return; flt = b.dataset.f; $$('#ff button').forEach(x => x.classList.toggle('on', x === b)); draw(); };
  draw();
}

async function viewChat() {
  const ms = (await page('/meetings')).filter(m => m.status === 'done');
  const q = sessionStorage.getItem('mf_q'); sessionStorage.removeItem('mf_q');
  $('#view').innerHTML = `<div class="page-h"><div><h2>AI Chat</h2><div class="sub">Tanya jawab tentang rapat Anda.</div></div>
    <select class="sel" id="scope" style="padding:11px 14px;min-width:240px"><option value="">Semua rapat (berdasarkan ringkasan)</option>${ms.map(m => `<option value="${m.id}">${esc(m.title)}</option>`).join('')}</select></div>
    <div class="card" id="cc"></div>`;
  const mount = (auto) => mountChat($('#cc'), { meetingId: $('#scope').value || null, autoSend: auto });
  $('#scope').onchange = () => mount(null); await mount(q);
}

async function viewSearch(q = '') {
  $('#view').innerHTML = `<div class="page-h"><div><h2>Search</h2><div class="sub">Cari di judul, transkrip, dan ringkasan.</div></div></div>
    <form class="search" id="sf2" style="max-width:none;margin-bottom:18px">${ic('search', 19)}<input id="sq2" value="${esc(q)}" placeholder="Kata kunci…"></form><div id="sr"></div>`;
  const hl = (t, k) => esc(t).replace(new RegExp('(' + k.replace(/[.*+?^${}()|[\]\\]/g, '\\$&').replace(/&/g, '&amp;') + ')', 'ig'), '<mark>$1</mark>');
  const run = async term => {
    if (term.length < 2) { $('#sr').innerHTML = '<div class="card empty">Ketik minimal 2 karakter.</div>'; return; }
    $('#sr').innerHTML = '<div class="skel"></div>';
    const res = await page('/search?q=' + encodeURIComponent(term));
    $('#sr').innerHTML = res.length ? `<div class="stack">${res.map(r => `<div class="card"><div class="card-h" style="margin-bottom:6px"><h3><a href="#/meetings/${r.id}">${hl(r.title, term)}</a></h3>${stChip(r.status)}</div>
      <div class="small muted">${dateFmt(r.meeting_date)} · ${r.count} kecocokan</div>
      ${r.matches.map(h => `<div class="hit"><span class="tag">${{ title: 'Judul', transcript: 'Transkrip', summary: 'Ringkasan' }[h.kind]}${h.start_sec != null ? ' ' + fmtTime(h.start_sec) : ''}</span>${hl(h.snippet, term)}</div>`).join('')}</div>`).join('')}</div>`
      : '<div class="card empty">Tidak ada hasil.</div>';
  };
  $('#sf2').onsubmit = e => { e.preventDefault(); const t = $('#sq2').value.trim(); history.replaceState(null, '', '#/search?q=' + encodeURIComponent(t)); run(t).catch(er => toast(er.message, true)); };
  if (q) await run(q);
}

async function viewSettings() {
  const cfg = S.cfg || {};
  $('#view').innerHTML = `<div class="page-h"><div><h2>Settings</h2><div class="sub">Koneksi Ollama, model, dan tampilan.</div></div></div>
  <div class="dash">
    <section class="card" style="grid-column:span 6"><h3>${ic('settings', 20)} Ollama & model</h3>
      <div class="prose" style="margin:12px 0"><p class="small muted">Audio: <code>${esc(cfg.audio_model)}</code><br>Chat: <code>${esc(cfg.chat_model)}</code><br>Embedding: <code>${esc(cfg.embed_model)}</code></p></div>
      <button class="btn sm" id="chk">Cek koneksi</button><div id="chkr" style="margin-top:12px"></div></section>
    <section class="card" style="grid-column:span 6"><h3>${ic('mic', 20)} Tes dengar audio</h3>
      <p class="small muted" style="margin:10px 0">Unggah audio pendek (±30 detik) untuk memastikan model benar-benar mendengar audio.</p>
      <form id="tf"><div class="field"><input type="file" name="audio" accept="audio/*,video/*" required></div>
      <div class="field"><select name="language">${Object.entries(cfg.languages || {}).map(([k, v]) => `<option value="${k}">${esc(v)}</option>`).join('')}</select></div>
      <button class="btn sm" type="submit">Transkripsi uji</button></form><div id="tr" style="margin-top:12px"></div></section>
    <section class="card" style="grid-column:span 12"><h3>Akun & tampilan</h3>
      <p class="muted" style="margin:10px 0 14px">Masuk sebagai <b>${esc(S.user?.email)}</b></p>
      <div style="display:flex;gap:10px;flex-wrap:wrap"><button class="btn sm" id="tg">${ic('moon', 15)} Ganti tema</button><button class="btn sm danger" id="lo2">${ic('logout', 15)} Keluar</button></div></section>
  </div>`;
  $('#tg').onclick = () => $('#theme').click(); $('#lo2').onclick = logout;
  $('#chk').onclick = async () => {
    const b = $('#chkr'); b.innerHTML = '<span class="spinner dk"></span>'; let sh = '';
    try {
      const r = await api('/system/check');
      if (r.schema) sh = r.schema.error ? `<div class="err" style="margin-top:10px">Cek database gagal: ${esc(r.schema.error)}</div>`
        : `<div style="margin-top:14px"><b>Database · skor suara & jumlah pembicara</b>` + Object.entries(r.schema.columns).map(([k, v]) =>
          `<div style="margin:5px 0">${v ? '✅' : '❌ belum ada:'} <code>${esc(k)}</code></div>`).join('')
          + (r.schema.ok ? '' : `<div class="small muted">Jalankan <code>${esc(r.schema.migration)}</code> di Supabase → SQL Editor, lalu klik periksa lagi (tanpa restart).</div>`) + '</div>';
      b.innerHTML = r.ok ? r.models.map(m => `<div style="margin:5px 0">${m.available ? '✅' : '❌ belum di-pull:'} <b>${esc(m.role)}</b> · <code>${esc(m.name)}</code></div>`).join('') + `<div class="small muted">${esc(r.ollama)}</div>`
        : `<div class="err">Tidak bisa terhubung ke Ollama: ${esc(r.error)}</div>`;
    } catch (e) { b.innerHTML = `<div class="err">${esc(e.message)}</div>`; }
    b.insertAdjacentHTML('beforeend', sh);
  };
  $('#tf').onsubmit = async e => {
    e.preventDefault(); const f = e.target, b = $('button', f), out = $('#tr'); b.disabled = true; out.innerHTML = '<span class="spinner dk"></span> Memproses…';
    try { const r = await api('/system/test-audio', { method: 'POST', body: new FormData(f) }); out.innerHTML = `<div class="prose"><p>${esc(r.text) || '(kosong)'}</p></div>`; }
    catch (er) { out.innerHTML = `<div class="err">${esc(er.message)}</div>`; }
    b.disabled = false;
  };
}

/* ---------- boot ---------- */
async function boot() {
  if (!S.token) { loginView(); return; }
  try { S.cfg = await api('/config'); S.user = S.cfg.user; saveAuth(); }
  catch (e) { if (!S.token) return; $('#app').innerHTML = `<div class="login"><div class="card"><div class="err">${esc(e.message)}</div><button class="btn primary" onclick="logout()">Kembali</button></div></div>`; return; }
  shell(); route();
}
boot();

</script>
</body>
</html>
'''


@app.get("/", response_class=HTMLResponse, include_in_schema=False)
def index():
    return HTMLResponse(INDEX_HTML, headers={"Cache-Control": "no-cache"})


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="127.0.0.1", port=8000, reload=True)