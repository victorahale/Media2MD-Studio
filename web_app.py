#!/usr/bin/env python3
"""
Media2MD Studio - Web Server v1.2 (FastAPI, chuẩn bảo mật cho Google Cloud Run)
- Bảo vệ bằng mật khẩu môi trường APP_PASSWORD (không lưu mật khẩu trong mã nguồn)
- Ghi tệp upload theo từng khối 1 MB (streaming) + giới hạn dung lượng chống tràn RAM
- Streaming NDJSON giữ 100% CPU trên Cloud Run & tự ngủ về 0 đồng khi rảnh
"""

from __future__ import annotations

import hmac
import json
import os
import queue
import shutil
import subprocess
import tempfile
import threading
import time
import urllib.error
import urllib.request
import uuid
import zipfile
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import FastAPI, File, Form, Header, HTTPException, UploadFile
from fastapi.responses import FileResponse, HTMLResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

import converter_core as cc

APP_DIR = Path(__file__).resolve().parent
STATIC_DIR = APP_DIR / "static"
# Thư mục lưu tiến trình & kết quả (gắn volume Docker để không mất khi khởi động lại)
JOBS_ROOT = Path(os.environ.get("JOBS_DIR", "").strip() or (Path(tempfile.gettempdir()) / "media2md_web_jobs"))
JOBS_ROOT.mkdir(parents=True, exist_ok=True)
RETENTION_DAYS = float(os.environ.get("RETENTION_DAYS", "0"))  # 0 = lưu vĩnh viễn

APP_PASSWORD = os.environ.get("APP_PASSWORD", "").strip()
MAX_UPLOAD_MB = int(os.environ.get("MAX_UPLOAD_MB", "200"))
MAX_URLS_PER_JOB = int(os.environ.get("MAX_URLS_PER_JOB", "50"))
UPLOAD_CHUNK_SIZE = 1024 * 1024  # 1 MB / khối

# Tóm tắt bằng AI qua API tương thích OpenAI (Gemini, OpenAI, Claude, OpenRouter...)
SUMMARY_API_BASE = os.environ.get("SUMMARY_API_BASE", "").strip().rstrip("/")
SUMMARY_API_KEY = os.environ.get("SUMMARY_API_KEY", "").strip()
SUMMARY_MODEL = os.environ.get("SUMMARY_MODEL", "").strip()
SUMMARY_MAX_CHARS = int(os.environ.get("SUMMARY_MAX_CHARS", "150000"))
SUMMARY_ENABLED = bool(SUMMARY_API_BASE and SUMMARY_API_KEY and SUMMARY_MODEL)
# Giọng đọc AI (Gemini TTS) — dùng chung key Gemini; tắt bằng TTS_MODEL= (để trống)
TTS_MODEL = os.environ.get("TTS_MODEL", "gemini-3.8-flash-tts").strip()
TTS_VOICE = os.environ.get("TTS_VOICE", "Kore").strip() or "Kore"
TTS_STYLE = os.environ.get("TTS_STYLE", "Đọc bằng tiếng Việt, giọng tự nhiên, ấm áp, rõ ràng như người dẫn chương trình podcast.").strip()
TTS_API_BASE = os.environ.get("TTS_API_BASE", "https://generativelanguage.googleapis.com/v1beta").strip().rstrip("/")
# Key riêng cho giọng đọc (để trống = dùng chung SUMMARY_API_KEY)
TTS_API_KEY = os.environ.get("TTS_API_KEY", "").strip() or SUMMARY_API_KEY
GEMINI_TTS_OK = bool(TTS_MODEL and TTS_API_KEY and (os.environ.get("TTS_API_KEY", "").strip()
                                                    or "generativelanguage.googleapis.com" in SUMMARY_API_BASE
                                                    or os.environ.get("TTS_API_BASE")))
# Giọng dự phòng: Azure Speech (gói Free F0 miễn phí 0,5 triệu ký tự/tháng) — dùng khi Gemini hết lượt / lỗi
AZURE_SPEECH_KEY = os.environ.get("AZURE_SPEECH_KEY", "").strip()
AZURE_SPEECH_REGION = os.environ.get("AZURE_SPEECH_REGION", "").strip()
AZURE_SPEECH_VOICE = os.environ.get("AZURE_SPEECH_VOICE", "vi-VN-HoaiMyNeural").strip() or "vi-VN-HoaiMyNeural"
AZURE_OK = bool(AZURE_SPEECH_KEY and AZURE_SPEECH_REGION)
TTS_ENABLED = GEMINI_TTS_OK or AZURE_OK
SUMMARY_PROMPT = (
    "Bạn là trợ lý tóm tắt nội dung. Hãy đọc văn bản người dùng gửi (có thể là bản ghi lời nói từ video/audio, "
    "nên có thể có lỗi nhận dạng giọng nói) và tóm tắt bằng tiếng Việt, định dạng Markdown, theo cấu trúc:\n"
    "## Tóm tắt\n2–3 câu nêu nội dung chính.\n"
    "## Ý chính\nDanh sách gạch đầu dòng các ý quan trọng, mỗi ý 1–2 câu, theo thứ tự xuất hiện.\n"
    "## Số liệu & chi tiết đáng chú ý\nCon số, tên riêng, mốc thời gian, việc cần làm (bỏ mục này nếu không có).\n"
    "Chỉ dựa vào nội dung được cung cấp, không thêm thông tin bên ngoài. Bỏ qua phần YAML frontmatter nếu có."
)

app = FastAPI(title="Media2MD Studio Web", version="1.2.0")
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")


@dataclass
class WebJob:
    job_id: str
    work_dir: Path
    out_dir: Path
    status: str = "queued"  # queued | running | done | error | cancelled
    title: str = ""
    short_title: str = ""  # tiêu đề ngắn gọn do AI đặt (VD: Binh pháp Tôn Tử)
    category: str = ""  # chủ đề do người dùng đặt (VD: Học anh văn)
    sources: list[str] = field(default_factory=list)
    files: list[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    started_at: float = 0.0
    finished_at: float = 0.0
    progress: int = 0
    message: str = ""
    events: list[dict[str, Any]] = field(default_factory=list)
    cancel: threading.Event = field(default_factory=threading.Event)
    listeners: list[queue.Queue] = field(default_factory=list)
    params: dict[str, Any] = field(default_factory=dict)
    inputs: list[str] = field(default_factory=list)  # "uploads/<tên>" hoặc URL
    run: Any = None  # hàm thực thi (chỉ có khi tiến trình đang chờ / chạy trong phiên này)

    def meta(self) -> dict[str, Any]:
        return {
            "job_id": self.job_id, "status": self.status, "title": self.title, "short_title": self.short_title, "category": self.category, "sources": self.sources,
            "files": self.files, "created_at": self.created_at, "started_at": self.started_at,
            "finished_at": self.finished_at, "progress": self.progress, "message": self.message,
            "params": self.params, "inputs": self.inputs,
        }

    def save(self) -> None:
        try:
            tmp = self.work_dir / "job.json.tmp"
            tmp.write_text(json.dumps(self.meta(), ensure_ascii=False), encoding="utf-8")
            tmp.replace(self.work_dir / "job.json")
        except Exception:
            pass

    def emit(self, payload: dict[str, Any]) -> None:
        """Ghi sự kiện: lưu bộ nhớ + đĩa, đẩy tới mọi trình duyệt đang theo dõi."""
        with JOBS_LOCK:
            self.events.append(payload)
            listeners = list(self.listeners)
        try:
            with (self.work_dir / "events.jsonl").open("a", encoding="utf-8") as f:
                f.write(json.dumps(payload, ensure_ascii=False) + "\n")
        except Exception:
            pass
        for q in listeners:
            q.put(payload)


JOBS: dict[str, WebJob] = {}
JOBS_LOCK = threading.Lock()
JOB_QUEUE: "queue.Queue[str]" = queue.Queue()
WAITING: list[str] = []  # thứ tự các tiến trình đang chờ


def _verify_password(provided: str | None) -> None:
    if not APP_PASSWORD:
        return
    token = (provided or "").strip()
    if not token or not hmac.compare_digest(token, APP_PASSWORD):
        raise HTTPException(status_code=401, detail="Sai hoặc thiếu mật khẩu truy cập. Vui lòng nhập đúng mật khẩu ở đầu trang.")


def _cleanup_old_jobs() -> None:
    """Xoá tiến trình đã kết thúc quá RETENTION_DAYS ngày."""
    if RETENTION_DAYS <= 0:
        return
    limit = time.time() - RETENTION_DAYS * 86400
    with JOBS_LOCK:
        stale = [jid for jid, j in JOBS.items() if j.status in ("done", "error", "cancelled") and (j.finished_at or j.created_at) < limit]
        for jid in stale:
            job = JOBS.pop(jid, None)
            if job:
                shutil.rmtree(job.work_dir, ignore_errors=True)


def _load_jobs_from_disk() -> None:
    """Khi máy chủ khởi động: nạp lại lịch sử; tiến trình dở dang được đánh dấu bị gián đoạn."""
    for jf in sorted(JOBS_ROOT.glob("*/job.json")):
        try:
            m = json.loads(jf.read_text(encoding="utf-8"))
            work_dir = jf.parent
            job = WebJob(job_id=m["job_id"], work_dir=work_dir, out_dir=work_dir / "outputs")
            for k in ("status", "title", "short_title", "category", "sources", "files", "created_at", "started_at", "finished_at", "progress", "message", "params", "inputs"):
                if k in m:
                    setattr(job, k, m[k])
            ev_file = work_dir / "events.jsonl"
            if ev_file.exists():
                job.events = [json.loads(line) for line in ev_file.read_text(encoding="utf-8").splitlines() if line.strip()]
            if job.status in ("queued", "running"):
                job.status = "error"
                job.message = "Bị gián đoạn do máy chủ khởi động lại. Hãy chạy lại."
                job.finished_at = time.time()
                job.events.append({"type": "error", "message": job.message})
                job.save()
            JOBS[job.job_id] = job
        except Exception:
            continue
    _cleanup_old_jobs()


def _broadcast_positions() -> None:
    with JOBS_LOCK:
        waiting = [JOBS[j] for j in WAITING if j in JOBS]
    for pos, job in enumerate(waiting, 1):
        job.message = f"Đang chờ đến lượt · vị trí thứ {pos}"
        job.emit({"type": "queued", "position": pos, "message": job.message})


def _queue_worker() -> None:
    """Chạy lần lượt từng tiến trình để không giành CPU của nhau."""
    while True:
        job_id = JOB_QUEUE.get()
        with JOBS_LOCK:
            if job_id in WAITING:
                WAITING.remove(job_id)
            job = JOBS.get(job_id)
        _broadcast_positions()
        if not job or job.status != "queued" or not job.run:
            continue
        try:
            job.run()
        except Exception:
            pass
        finally:
            job.run = None


_load_jobs_from_disk()
threading.Thread(target=_queue_worker, daemon=True).start()


async def _save_upload_streaming(uf: UploadFile, dest: Path, max_bytes: int) -> None:
    written = 0
    with dest.open("wb") as out_f:
        while True:
            chunk = await uf.read(UPLOAD_CHUNK_SIZE)
            if not chunk:
                break
            written += len(chunk)
            if written > max_bytes:
                out_f.close()
                dest.unlink(missing_ok=True)
                raise HTTPException(
                    status_code=413,
                    detail=f"Tệp '{uf.filename}' vượt quá giới hạn cho phép ({MAX_UPLOAD_MB} MB/tệp).",
                )
            out_f.write(chunk)


class ScanChannelRequest(BaseModel):
    url: str
    max_items: int = 50


class SummarizeRequest(BaseModel):
    text: str
    job_id: str = ""
    file: str = ""
    force: bool = False


def _ai_cache_path(job_id: str, file: str, kind: str) -> Path | None:
    """Lưu bản tóm tắt / bản dịch cạnh kết quả để ai mở lại cũng xem được ngay."""
    if not job_id or not file:
        return None
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if not job:
        return None
    import hashlib
    d = job.work_dir / "ai"
    d.mkdir(exist_ok=True)
    return d / f"{hashlib.sha1(file.encode('utf-8')).hexdigest()[:16]}_{kind}.json"


def _ai_cached(req: "SummarizeRequest", kind: str, compute) -> dict[str, Any]:
    path = _ai_cache_path(req.job_id, req.file, kind)
    if path and path.exists() and not req.force:
        try:
            return {**json.loads(path.read_text(encoding="utf-8")), "cached": True}
        except Exception:
            pass
    result = compute()
    if path:
        try:
            path.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass
    return result


TRANSLATE_PROMPT = (
    "Bạn là biên dịch viên chuyên nghiệp. Dịch toàn bộ văn bản người dùng gửi sang tiếng Việt tự nhiên, dễ đọc. "
    "Văn bản có thể là bản ghi lời nói nên có lỗi nhận dạng giọng nói: hãy dịch theo ý đúng nhất. "
    "Giữ nguyên định dạng Markdown (tiêu đề, danh sách, xuống dòng, mốc thời gian dạng [00:00:00] nếu có). "
    "Giữ nguyên tên riêng, tên thương hiệu, thuật ngữ kỹ thuật phổ biến. "
    "Chỉ trả về bản dịch, không thêm lời giải thích hay bình luận."
)
TRANSLATE_CHUNK_CHARS = 12000


# Model dự phòng (cùng Gemini, hạn mức miễn phí riêng): model chính hết lượt thì dùng model nhẹ hơn
_FB = os.environ.get("SUMMARY_FALLBACK_MODEL")
SUMMARY_FALLBACK_MODEL = (_FB.strip() if _FB is not None else
                          ("gemini-2.5-flash-lite" if "generativelanguage.googleapis.com" in SUMMARY_API_BASE else ""))
if SUMMARY_FALLBACK_MODEL.lower() in ("none", "off", "0") or SUMMARY_FALLBACK_MODEL == SUMMARY_MODEL:
    SUMMARY_FALLBACK_MODEL = ""
_LLM_BLOCK: dict[str, float] = {}  # model → hết lượt ngày tới lúc nào


def _quota_reset_text() -> str:
    """Hạn mức ngày của Gemini làm mới lúc 0 giờ giờ Thái Bình Dương = 14–15 giờ chiều giờ Việt Nam."""
    try:
        from datetime import datetime, timedelta
        from zoneinfo import ZoneInfo
        pt = datetime.now(ZoneInfo("America/Los_Angeles"))
        nxt = (pt + timedelta(days=1)).replace(hour=0, minute=0, second=0, microsecond=0)
        return nxt.astimezone(ZoneInfo("Asia/Ho_Chi_Minh")).strftime("%H:%M")
    except Exception:
        return "14–15 giờ chiều"


def _call_llm(system_prompt: str, user_text: str, timeout: int = 180) -> str:
    models = [m for m in (SUMMARY_MODEL, SUMMARY_FALLBACK_MODEL) if m]
    last: HTTPException | None = None
    for i, model in enumerate(models):
        if time.time() < _LLM_BLOCK.get(model, 0) and i < len(models) - 1:
            continue  # model này đang hết lượt ngày: dùng luôn model dự phòng
        try:
            return _call_llm_model(model, system_prompt, user_text, timeout)
        except HTTPException as exc:
            last = exc
            if exc.status_code != 429:
                raise
            if "trong ngày" in str(exc.detail):
                _LLM_BLOCK[model] = time.time() + 1800
            if i < len(models) - 1:
                print(f"[ai] {model} hết lượt → chuyển sang {models[i + 1]}", flush=True)
    assert last is not None
    raise last


def _call_llm_model(model: str, system_prompt: str, user_text: str, timeout: int = 180) -> str:
    payload = json.dumps({
        "model": model,
        "messages": [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_text},
        ],
        "temperature": 0.3,
    }).encode("utf-8")
    request = urllib.request.Request(
        f"{SUMMARY_API_BASE}/chat/completions",
        data=payload,
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {SUMMARY_API_KEY}"},
        method="POST",
    )
    out = ""
    for attempt in range(3):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as resp:
                data = json.loads(resp.read().decode("utf-8"))
            out = (data["choices"][0]["message"]["content"] or "").strip()
            break
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="ignore")[:3000]
            if exc.code in (500, 502, 503, 504) and attempt < 2:  # Gemini quá tải tạm thời: chờ chút rồi thử lại
                time.sleep(4 * (attempt + 1))
                continue
            print(f"[ai] lỗi {exc.code}: {body[:400]}", flush=True)
            if exc.code == 429:
                daily = "perday" in body.lower().replace("_", "")
                raise HTTPException(status_code=429, detail="AI đã hết lượt " + (f"trong ngày của gói Gemini miễn phí — lượt mới có lại lúc {_quota_reset_text()} (giờ Việt Nam)." if daily else "tạm thời (giới hạn gói Gemini miễn phí) — đợi 1–2 phút rồi bấm lại."))
            if exc.code in (500, 502, 503, 504):
                raise HTTPException(status_code=503, detail="Máy chủ Gemini đang quá tải (không phải lỗi của bạn) — đợi ít phút rồi bấm lại.")
            raise HTTPException(status_code=502, detail=f"Dịch vụ AI báo lỗi {exc.code}: {body[:300]}")
        except HTTPException:
            raise
        except Exception as exc:
            raise HTTPException(status_code=502, detail=f"Không gọi được dịch vụ AI: {exc}")
    if not out:
        raise HTTPException(status_code=502, detail="Dịch vụ AI không trả về nội dung.")
    return out


def _require_ai(text: str) -> str:
    if not SUMMARY_ENABLED:
        raise HTTPException(status_code=400, detail="Chưa cấu hình AI (SUMMARY_API_BASE, SUMMARY_API_KEY, SUMMARY_MODEL).")
    text = (text or "").strip()
    if not text:
        raise HTTPException(status_code=400, detail="Không có nội dung để xử lý.")
    return text


def _split_frontmatter(text: str) -> tuple[str, str]:
    if text.startswith("---\n"):
        end = text.find("\n---", 4)
        if end != -1:
            nl = text.find("\n", end + 4)
            cut = len(text) if nl == -1 else nl + 1
            return text[:cut], text[cut:]
    return "", text


def _chunk_text(text: str, limit: int) -> list[str]:
    chunks: list[str] = []
    buf = ""
    for para in text.split("\n"):
        while len(para) > limit:  # đoạn quá dài: cắt cứng
            if buf:
                chunks.append(buf)
                buf = ""
            chunks.append(para[:limit])
            para = para[limit:]
        if len(buf) + len(para) + 1 > limit and buf:
            chunks.append(buf)
            buf = ""
        buf = f"{buf}\n{para}" if buf else para
    if buf.strip():
        chunks.append(buf)
    return chunks


SHORT_TITLE_PROMPT = (
    "Đặt một tiêu đề THẬT NGẮN bằng tiếng Việt (2–6 từ) cho video dưới đây, nêu đúng chủ đề chính, "
    "ví dụ: 'Binh pháp Tôn Tử', 'Học tiếng Anh giao tiếp', 'Bí quyết quản lý dòng tiền'. "
    "Không ghi lượt xem, tên nền tảng, dấu ngoặc kép hay dấu chấm cuối. Chỉ trả về đúng tiêu đề."
)


class ShortTitleRequest(BaseModel):
    summary: str = ""
    set: str | None = None  # người dùng tự đặt tên (rỗng = để AI đặt lại)


@app.post("/api/jobs/{job_id}/short-title")
def short_title(
    job_id: str,
    req: ShortTitleRequest,
    x_app_password: str | None = Header(default=None),
) -> dict[str, str]:
    """Tiêu đề ngắn cho video (tạo 1 lần từ bản tóm tắt rồi lưu lại, ai mở cũng thấy)."""
    _verify_password(x_app_password)
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Không tìm thấy tiến trình.")
    if req.set is not None:  # tự đổi tên
        job.short_title = " ".join(req.set.split())[:80]
        job.save()
        return {"short_title": job.short_title}
    if job.short_title or len(job.files) != 1:
        return {"short_title": job.short_title}
    return {"short_title": _make_short_title(job, _require_ai(req.summary))}


_SHORT_TRIED: dict[str, float] = {}


def _make_short_title(job: "WebJob", summary: str) -> str:
    """Gọi AI đặt tiêu đề ngắn (lỗi thì ghi nhật ký, 1 giờ sau mới thử lại cho video đó)."""
    if job.short_title:
        return job.short_title
    if time.time() - _SHORT_TRIED.get(job.job_id, 0) < 600:  # lỗi (vd. hết lượt) thì 10 phút sau thử lại
        return ""
    _SHORT_TRIED[job.job_id] = time.time()
    try:
        raw = _call_llm(SHORT_TITLE_PROMPT, f"Tên tệp / tiêu đề gốc: {job.title}\n\nTÓM TẮT:\n{summary[:3000]}", timeout=120)
    except HTTPException as exc:
        print(f"[title] Không đặt được tiêu đề ngắn cho {job.job_id}: {exc.detail}", flush=True)
        return ""
    lines = [x for x in raw.strip().splitlines() if x.strip()]
    t = " ".join(lines[0].split()).strip(" \"'“”*#.:-") if lines else ""
    if t.lower().startswith("tiêu đề"):
        t = t.split(":", 1)[-1].strip(" \"'“”*")
    if not (0 < len(t) <= 80):
        print(f"[title] AI trả tiêu đề không hợp lệ cho {job.job_id}: {raw[:120]!r}", flush=True)
        return ""
    job.short_title = t
    job.save()
    print(f"[title] {job.job_id}: {t}", flush=True)
    return t


def _short_title_backfill() -> None:
    """Chạy ngầm: đặt tiêu đề ngắn cho các video cũ đã có bản tóm tắt."""
    time.sleep(30)
    while True:
        try:
            if SUMMARY_ENABLED:
                with JOBS_LOCK:
                    todo = [j for j in JOBS.values() if j.status == "done" and not j.short_title and len(j.files) == 1]
                for job in todo:
                    cache = sorted((job.work_dir / "ai").glob("*_summary.json"), key=lambda p: p.stat().st_mtime)
                    if not cache:
                        continue
                    try:
                        summary = str(json.loads(cache[-1].read_text(encoding="utf-8")).get("summary") or "")
                    except Exception:
                        continue
                    if summary.strip():
                        _make_short_title(job, summary)
                        time.sleep(5)  # gọi từ từ, tránh chạm giới hạn mỗi phút
        except Exception as exc:
            print(f"[title] backfill: {exc}", flush=True)
        time.sleep(600)


threading.Thread(target=_short_title_backfill, daemon=True).start()


@app.post("/api/summarize")
def summarize(
    req: SummarizeRequest,
    x_app_password: str | None = Header(default=None),
) -> dict[str, Any]:
    _verify_password(x_app_password)
    text = _require_ai(req.text)

    def compute() -> dict[str, Any]:
        return {"summary": _call_llm(SUMMARY_PROMPT, text[:SUMMARY_MAX_CHARS]), "truncated": len(text) > SUMMARY_MAX_CHARS}

    return _ai_cached(req, "summary", compute)


@app.post("/api/translate")
def translate(
    req: SummarizeRequest,
    x_app_password: str | None = Header(default=None),
) -> dict[str, Any]:
    """Dịch toàn văn sang tiếng Việt (chia nhỏ văn bản dài, giữ nguyên frontmatter)."""
    _verify_password(x_app_password)
    text = _require_ai(req.text)

    def compute() -> dict[str, Any]:
        front, body = _split_frontmatter(text)
        parts = [_call_llm(TRANSLATE_PROMPT, chunk) for chunk in _chunk_text(body.strip(), TRANSLATE_CHUNK_CHARS)]
        translated = "\n\n".join(parts)
        return {"translation": (front + "\n" + translated) if front else translated}

    return _ai_cached(req, "translation", compute)


EXPLAIN_PROMPT = (
    "Bạn là trợ lý giải thích nội dung video cho người Việt. Người dùng gửi TOÀN VĂN (bản ghi lời nói, có thể có lỗi "
    "nhận dạng giọng nói) và MỘT Ý trích từ bản tóm tắt. Hãy giải thích ý đó cho dễ hiểu bằng tiếng Việt, CHỈ dựa vào toàn văn: "
    "nói rõ ý nghĩa, nêu ví dụ / câu chuyện / số liệu cụ thể có trong video liên quan tới ý đó. "
    "Viết ngắn gọn 3–6 câu hoặc vài gạch đầu dòng (Markdown, không dùng tiêu đề). "
    'Trả về DUY NHẤT một đối tượng JSON: {"explanation": "<markdown>", "quotes": ["<câu 1>", "<câu 2>"]}. '
    "quotes gồm 1–2 đoạn chép NGUYÊN VĂN, đúng từng chữ, từ toàn văn (mỗi đoạn 1–2 câu) liên quan nhất tới ý đó."
)
ASK_PROMPT = (
    "Bạn là trợ lý trả lời câu hỏi về một video cho người Việt. Người dùng gửi TOÀN VĂN (bản ghi lời nói, có thể có lỗi "
    "nhận dạng giọng nói) và một CÂU HỎI. Trả lời bằng tiếng Việt, ngắn gọn, dễ hiểu, CHỈ dựa vào toàn văn. "
    "Nếu video không nhắc tới điều được hỏi, nói rõ là video không đề cập (có thể gợi ý điều gần nhất mà video có nói). "
    'Trả về DUY NHẤT một đối tượng JSON: {"answer": "<markdown>", "quotes": ["<câu 1>", "<câu 2>"]}. '
    "quotes gồm 0–2 đoạn chép NGUYÊN VĂN, đúng từng chữ, từ toàn văn làm căn cứ cho câu trả lời."
)


def _llm_json(system_prompt: str, user_text: str) -> dict[str, Any]:
    raw = _call_llm(system_prompt, user_text)
    t = raw.strip()
    if t.startswith("```"):
        t = t.strip("`")
        t = t[t.find("\n") + 1:] if "\n" in t else t
    a, b = t.find("{"), t.rfind("}")
    if a != -1 and b > a:
        try:
            data = json.loads(t[a:b + 1])
            if isinstance(data, dict):
                return data
        except Exception:
            pass
    return {"_raw": raw}  # AI không trả JSON: dùng nguyên văn trả lời


def _clean_quotes(q: Any) -> list[str]:
    if not isinstance(q, list):
        return []
    return [str(x).strip() for x in q if str(x).strip()][:3]


class ExplainRequest(BaseModel):
    text: str
    point: str
    job_id: str = ""
    file: str = ""
    force: bool = False


class AskRequest(BaseModel):
    text: str
    question: str
    job_id: str = ""
    file: str = ""


@app.post("/api/explain")
def explain(
    req: ExplainRequest,
    x_app_password: str | None = Header(default=None),
) -> dict[str, Any]:
    """Giải thích chi tiết một ý trong bản tóm tắt, kèm trích đoạn gốc."""
    _verify_password(x_app_password)
    text = _require_ai(req.text)
    point = (req.point or "").strip()[:2000]
    if not point:
        raise HTTPException(status_code=400, detail="Thiếu ý cần giải thích.")
    import hashlib
    kind = "explain_" + hashlib.sha1(point.encode("utf-8")).hexdigest()[:12]
    sreq = SummarizeRequest(text=text, job_id=req.job_id, file=req.file, force=req.force)

    def compute() -> dict[str, Any]:
        data = _llm_json(EXPLAIN_PROMPT, f"TOÀN VĂN:\n{text[:SUMMARY_MAX_CHARS]}\n\nÝ CẦN GIẢI THÍCH:\n{point}")
        return {"explanation": str(data.get("explanation") or data.get("_raw") or "").strip(), "quotes": _clean_quotes(data.get("quotes"))}

    return _ai_cached(sreq, kind, compute)


def _qa_path(job_id: str, file: str) -> Path | None:
    return _ai_cache_path(job_id, file, "qa")


@app.get("/api/qa")
def qa_history(
    job_id: str = "",
    file: str = "",
    x_app_password: str | None = Header(default=None),
) -> dict[str, Any]:
    _verify_password(x_app_password)
    path = _qa_path(job_id, file)
    items: list[dict[str, Any]] = []
    if path and path.exists():
        try:
            items = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            items = []
    return {"items": items}


@app.post("/api/ask")
def ask(
    req: AskRequest,
    x_app_password: str | None = Header(default=None),
) -> dict[str, Any]:
    """Hỏi đáp tự do về nội dung video; lưu lại để lần sau mở vẫn thấy."""
    _verify_password(x_app_password)
    text = _require_ai(req.text)
    question = (req.question or "").strip()[:1000]
    if not question:
        raise HTTPException(status_code=400, detail="Hãy nhập câu hỏi.")
    data = _llm_json(ASK_PROMPT, f"TOÀN VĂN:\n{text[:SUMMARY_MAX_CHARS]}\n\nCÂU HỎI:\n{question}")
    item = {"question": question, "answer": str(data.get("answer") or data.get("_raw") or "").strip(),
            "quotes": _clean_quotes(data.get("quotes")), "at": time.time()}
    path = _qa_path(req.job_id, req.file)
    if path:
        try:
            items = json.loads(path.read_text(encoding="utf-8")) if path.exists() else []
            items.append(item)
            path.write_text(json.dumps(items[-50:], ensure_ascii=False), encoding="utf-8")
        except Exception:
            pass
    return item


class TtsQuotaError(Exception):
    """Gemini báo hết lượt (429). daily=True: hết lượt trong ngày; wait: số giây nên chờ (theo phút)."""
    def __init__(self, daily: bool, wait: float, raw: str):
        super().__init__(raw)
        self.daily, self.wait, self.raw = daily, wait, raw


def _parse_429(body: str) -> TtsQuotaError:
    import re as _re
    low = body.lower()
    daily = "perday" in low.replace("_", "").replace(" ", "") or "per day" in low or "daily" in low
    m = _re.search(r'"retryDelay"\s*:\s*"(\d+(?:\.\d+)?)s"', body) or _re.search(r"retry in (\d+(?:\.\d+)?)\s*s", low)
    wait = float(m.group(1)) if m else 30.0
    return TtsQuotaError(daily, wait, body[:400])


class TtsRequest(BaseModel):
    text: str
    job_id: str


# Giới hạn số ký tự đọc bằng Gemini mỗi tháng (0 = không giới hạn) — để key trả phí không vượt ngân sách
TTS_MONTHLY_CHARS = int(os.environ.get("TTS_MONTHLY_CHARS", "0") or 0)
_USAGE_LOCK = threading.Lock()


def _tts_usage(add: int = 0) -> int:
    """Số ký tự đã đọc bằng Gemini trong tháng này (lưu ở JOBS_DIR/tts_usage.json)."""
    path = JOBS_ROOT / "tts_usage.json"
    month = time.strftime("%Y-%m")
    with _USAGE_LOCK:
        try:
            d = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            d = {}
        if d.get("month") != month:
            d = {"month": month, "chars": 0}
        if add:
            d["chars"] = int(d.get("chars", 0)) + add
            path.write_text(json.dumps(d), encoding="utf-8")
        return int(d.get("chars", 0))


def _gemini_tts_wav(text: str) -> bytes:
    if TTS_MONTHLY_CHARS and _tts_usage() + len(text) > TTS_MONTHLY_CHARS:
        print(f"[tts] Đã dùng hết hạn mức tháng của Gemini ({_tts_usage()}/{TTS_MONTHLY_CHARS} ký tự)", flush=True)
        raise TtsQuotaError(True, 0, "đã dùng hết hạn mức ký tự tháng này (TTS_MONTHLY_CHARS)")
    wav = _gemini_tts_wav_raw(text)
    if TTS_MONTHLY_CHARS:
        _tts_usage(len(text))
    return wav


def _gemini_tts_wav_raw(text: str) -> bytes:
    """Gọi Gemini TTS (Interactions API), trả về WAV 24 kHz mono. Thử lại kiểu generateContent nếu cần."""
    import base64
    base = TTS_API_BASE
    headers = {"Content-Type": "application/json", "x-goog-api-key": TTS_API_KEY}
    content: dict[str, Any] = {"type": "text", "text": text}
    if TTS_STYLE:
        content["annotations"] = [{"type": "speech_metadata", "style": TTS_STYLE}]
    body = {
        "model": TTS_MODEL,
        "input": [{"type": "user_input", "content": [content]}],
        "response_format": {"type": "audio"},
        "generation_config": {"speech_config": [{"voice": TTS_VOICE}]},
    }
    last_err = ""
    try:
        req = urllib.request.Request(f"{base}/interactions", data=json.dumps(body).encode("utf-8"), headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        for step in data.get("steps", []) or []:
            for c in step.get("content", []) or []:
                if c.get("type") == "audio" and c.get("data"):
                    return base64.b64decode(c["data"])
        out = data.get("output_audio") or {}
        if out.get("data"):
            return base64.b64decode(out["data"])
        last_err = "Phản hồi không có âm thanh."
    except urllib.error.HTTPError as exc:
        body_txt = exc.read().decode('utf-8', errors='ignore')
        if exc.code == 429:
            raise _parse_429(body_txt)  # hết lượt: không thử cách gọi khác (cũng tính lượt)
        last_err = f"{exc.code}: {body_txt[:300]}"
    except Exception as exc:  # mất mạng / hết thời gian chờ
        last_err = str(exc)
    # Dự phòng: API generateContent (PCM 16-bit 24 kHz, không có header WAV)
    try:
        legacy = {
            "contents": [{"parts": [{"text": (TTS_STYLE + ": " if TTS_STYLE else "") + text}]}],
            "generationConfig": {"responseModalities": ["AUDIO"],
                                 "speechConfig": {"voiceConfig": {"prebuiltVoiceConfig": {"voiceName": TTS_VOICE}}}},
        }
        req = urllib.request.Request(f"{base}/models/{TTS_MODEL}:generateContent", data=json.dumps(legacy).encode("utf-8"), headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=180) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        pcm = base64.b64decode(data["candidates"][0]["content"]["parts"][0]["inlineData"]["data"])
        import io
        import wave
        buf = io.BytesIO()
        with wave.open(buf, "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(24000)
            w.writeframes(pcm)
        return buf.getvalue()
    except urllib.error.HTTPError as exc:
        body_txt = exc.read().decode('utf-8', errors='ignore')
        if exc.code == 429:
            raise _parse_429(body_txt)
        last_err += f" | {exc.code}: {body_txt[:300]}"
    except Exception as exc:
        last_err += f" | {exc}"
    raise HTTPException(status_code=502, detail=f"Gemini TTS báo lỗi: {last_err}")


def _azure_tts_wav(text: str) -> bytes:
    """Đọc bằng Azure Speech (giọng Neural tiếng Việt), trả về WAV 24 kHz mono."""
    from xml.sax.saxutils import escape
    ssml = (f"<speak version='1.0' xml:lang='vi-VN'><voice name='{AZURE_SPEECH_VOICE}'>"
            f"{escape(text)}</voice></speak>").encode("utf-8")
    url = os.environ.get("AZURE_SPEECH_ENDPOINT", "").strip() or f"https://{AZURE_SPEECH_REGION}.tts.speech.microsoft.com/cognitiveservices/v1"
    headers = {"Ocp-Apim-Subscription-Key": AZURE_SPEECH_KEY, "Content-Type": "application/ssml+xml",
               "X-Microsoft-OutputFormat": "riff-24khz-16bit-mono-pcm", "User-Agent": "TomTatVideo"}
    for attempt in range(5):
        try:
            req = urllib.request.Request(url, data=ssml, headers=headers, method="POST")
            with urllib.request.urlopen(req, timeout=180) as resp:
                return resp.read()
        except urllib.error.HTTPError as exc:
            body = exc.read().decode("utf-8", errors="ignore")[:300]
            if exc.code == 429 and attempt < 4:  # gói F0 giới hạn số lượt mỗi phút: chờ rồi thử lại
                try:
                    wait = float(exc.headers.get("Retry-After") or 10)
                except ValueError:
                    wait = 10.0
                time.sleep(min(60.0, wait + 1))
                continue
            if exc.code in (401, 403):
                raise HTTPException(status_code=502, detail="Azure Speech từ chối key (kiểm tra AZURE_SPEECH_KEY / AZURE_SPEECH_REGION).")
            raise HTTPException(status_code=502, detail=f"Azure Speech báo lỗi {exc.code}: {body}")
        except HTTPException:
            raise
        except Exception as exc:
            if attempt < 2:
                time.sleep(3)
                continue
            raise HTTPException(status_code=502, detail=f"Không gọi được Azure Speech: {exc}")
    raise HTTPException(status_code=502, detail="Azure Speech đang bận, thử lại sau.")


def _tts_wav_any(text: str) -> bytes:
    """Đọc 1 đoạn: ưu tiên Gemini, hết lượt / lỗi thì chuyển sang Azure (nếu có cấu hình)."""
    if GEMINI_TTS_OK and time.time() >= _TTS_DAILY_BLOCK["until"]:
        try:
            return _gemini_tts_wav(text)
        except TtsQuotaError as qe:
            if qe.daily:
                _TTS_DAILY_BLOCK["until"] = time.time() + TTS_RETRY_SECONDS
            if not AZURE_OK:
                raise
        except HTTPException:
            if not AZURE_OK:
                raise
    if AZURE_OK:
        return _azure_tts_wav(text)
    raise TtsQuotaError(True, 0, "đang tạm ngưng vì đã hết lượt trong ngày")


@app.post("/api/tts")
def tts(
    req: TtsRequest,
    x_app_password: str | None = Header(default=None),
) -> dict[str, Any]:
    """Tạo giọng đọc AI cho một đoạn văn (lưu lại theo nội dung, lần sau phát ngay)."""
    _verify_password(x_app_password)
    if not TTS_ENABLED:
        raise HTTPException(status_code=400, detail="Chưa bật giọng AI (cần key Gemini và TTS_MODEL).")
    text = " ".join((req.text or "").split())[:4000]
    if not text:
        raise HTTPException(status_code=400, detail="Không có nội dung để đọc.")
    with JOBS_LOCK:
        job = JOBS.get(req.job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Không tìm thấy tiến trình.")
    import hashlib
    name = hashlib.sha1(f"{TTS_MODEL}|{TTS_VOICE}|{TTS_STYLE}|{text}".encode("utf-8")).hexdigest()[:20] + ".m4a"
    tts_dir = job.work_dir / "ai" / "tts"
    tts_dir.mkdir(parents=True, exist_ok=True)
    target = tts_dir / name
    if not target.exists():
        wav = tts_dir / (name + ".wav")
        try:
            wav.write_bytes(_tts_wav_any(text))
        except TtsQuotaError as qe:
            raise HTTPException(status_code=429, detail=("Hết lượt giọng AI trong ngày" if qe.daily else "Giọng AI đang quá giới hạn mỗi phút") + f" (429). {qe.raw[:200]}")
        try:
            subprocess.run([cc._resolve_ffmpeg_bin(), "-y", "-i", str(wav), "-ac", "1", "-c:a", "aac", "-b:a", "64k",
                            "-movflags", "+faststart", "-loglevel", "error", str(target)], check=True, capture_output=True, timeout=300)
            wav.unlink(missing_ok=True)
        except Exception:
            target = wav  # không nén được thì phát WAV
    rel = f"tts/{target.name}"
    exp = int(time.time()) + 12 * 3600
    from urllib.parse import quote
    return {"url": f"/api/jobs/{req.job_id}/ai-audio/{quote(rel)}?exp={exp}&sig={_media_sig(req.job_id, 'ai/' + rel, exp)}"}


class TtsSummaryRequest(BaseModel):
    job_id: str
    chunks: list[str]
    check_only: bool = False  # chỉ hỏi đã xong chưa, không gọi Gemini
    slot: str = ""  # tệp + tab (vd. "bai.md|sum"): bài mới thay bài cũ cùng chỗ thì bỏ việc cũ


_TTS_LOCKS: dict[str, threading.Lock] = {}


def _to_pcm24k(wav_bytes: bytes) -> bytes:
    """Chuẩn hoá âm thanh về PCM 16-bit, 24 kHz, 1 kênh (để nối các đoạn)."""
    r = subprocess.run([cc._resolve_ffmpeg_bin(), "-loglevel", "error", "-i", "pipe:0", "-f", "s16le", "-ac", "1", "-ar", "24000", "pipe:1"],
                       input=wav_bytes, capture_output=True, check=True, timeout=300)
    return r.stdout


_TTS_DAILY_BLOCK = {"until": 0.0}  # hết lượt trong ngày: tạm ngưng gọi Gemini tới thời điểm này
TTS_RETRY_SECONDS = int(os.environ.get("TTS_RETRY_SECONDS", "3600"))  # hết lượt ngày: cứ mỗi 1 giờ thử lại 1 lần
_DAILY_MSG = ("Hết lượt giọng AI trong ngày của gói Gemini (429 · giới hạn theo ngày). "
              "Máy chủ sẽ tự tạo tiếp khi có lượt lại (khoảng 14–15 giờ chiều giờ VN), không cần bấm gì.")


def _silences(pcm: bytes) -> list[tuple[float, float]]:
    """Tìm các khoảng lặng (chỗ ngắt câu) trong âm thanh PCM 16-bit 24 kHz."""
    import re as _re
    r = subprocess.run([cc._resolve_ffmpeg_bin(), "-hide_banner", "-nostats", "-f", "s16le", "-ar", "24000", "-ac", "1", "-i", "pipe:0",
                        "-af", "silencedetect=n=-40dB:d=0.15", "-f", "null", "-"], input=pcm, capture_output=True, timeout=300)
    err = r.stderr.decode("utf-8", errors="ignore")
    starts = [float(x) for x in _re.findall(r"silence_start: (-?[\d.]+)", err)]
    ends = [float(x) for x in _re.findall(r"silence_end: ([\d.]+)", err)]
    return [(max(0.0, a), b) for a, b in zip(starts, ends)]


def _align_marks(pcm: bytes, est: list[float], lens: list[int] | None = None) -> list[float]:
    """Dời mốc bắt đầu từng câu về đúng chỗ ngắt nghỉ thật trong giọng đọc (để bấm câu nào đọc đúng câu đó).
    Chọn cho mỗi ranh giới câu một khoảng lặng sao cho độ dài từng câu khớp nhất với số chữ của câu đó."""
    import math
    n = len(est)
    if n < 2:
        return est
    try:
        sil = _silences(pcm)
    except Exception:
        return est
    total = len(pcm) / 2 / 24000
    if not lens:  # suy ra độ dài câu từ mốc ước lượng (tỉ lệ theo số chữ)
        lens = [max(1.0, (est[k + 1] if k + 1 < n else total) - est[k]) for k in range(n)]
    first, end = 0.0, total
    if sil and sil[0][0] <= 0.05:  # khoảng lặng đầu bài
        first, sil = max(0.0, sil[0][1] - 0.05), sil[1:]
    if sil and sil[-1][1] >= total - 0.05:  # khoảng lặng cuối bài
        end, sil = sil[-1][0], sil[:-1]
    cands = [(max(0.0, bnd - 0.08), bnd - a, a) for a, bnd in sil]  # (mốc câu sau, độ dài lặng, lúc bắt đầu lặng)
    m = len(cands)
    if m < n - 1:
        return est
    units = [float(x) + 12.0 for x in lens]
    speed = (end - first) / sum(units)

    def seg_cost(k: int, t0: float, t1: float) -> float:
        exp = units[k] * speed
        act = t1 - t0
        if act <= 0.15 or act > 4 * exp + 3 or act < 0.25 * exp - 1:
            return math.inf
        return 2.0 * abs(math.log(act / exp))

    INF = math.inf
    # dp[j]: chi phí tốt nhất khi ranh giới câu k đặt ở khoảng lặng j
    prev = [INF] * m
    back: list[list[int]] = []
    for j in range(m):
        c = seg_cost(0, first, cands[j][2])
        if c < INF:
            prev[j] = c - 4.0 * min(cands[j][1], 0.8)
    for k in range(2, n):
        cur = [INF] * m
        ch = [-1] * m
        for j in range(k - 1, m):
            bonus = 4.0 * min(cands[j][1], 0.8)
            for jp in range(j - 1, -1, -1):
                if prev[jp] == INF:
                    continue
                act = cands[j][2] - cands[jp][0]
                if act > 4 * units[k - 1] * speed + 3:
                    break
                c = prev[jp] + seg_cost(k - 1, cands[jp][0], cands[j][2])
                if c - bonus < cur[j]:
                    cur[j], ch[j] = c - bonus, jp
        back.append(ch)
        prev = cur
    best, bj = INF, -1
    for j in range(m):
        if prev[j] < INF:
            c = prev[j] + seg_cost(n - 1, cands[j][0], end)
            if c < best:
                best, bj = c, j
    if bj < 0:
        return est
    picks = [bj]
    for ch in reversed(back):
        picks.append(ch[picks[-1]])
    picks.reverse()
    out = [first] + [cands[j][0] for j in picks]
    for k in range(1, n):
        out[k] = max(out[k], out[k - 1] + 0.05)
    return [round(min(x, total), 2) for x in out]


_ALIGN_LOCK = threading.Lock()
_REALIGNING: set[str] = set()


def _norm_words(t: str) -> list[str]:
    import re as _re
    import unicodedata
    t = unicodedata.normalize("NFC", t.lower())
    return [w for w in _re.sub(r"[^\w\s]", " ", t).split() if w]


def _whisper_align(pcm: bytes, chunks: list[str]) -> list[float] | None:
    """Căn mốc câu chính xác: cho bộ nhận giọng nói nghe lại giọng AI, lấy thời điểm từng từ,
    rồi khớp với chữ của từng câu. Không tốn API (chạy trên VPS)."""
    import difflib
    import wave
    n = len(chunks)
    if n < 2:
        return None
    ours: list[str] = []
    owner: list[int] = []
    for ci, c in enumerate(chunks):
        ws = _norm_words(c)
        ours += ws
        owner += [ci] * len(ws)
    if not ours:
        return None
    vi = sum(ch in "ăâđêôơưáàảãạấầẩẫậắằẳẵặéèẻẽẹếềểễệíìỉĩịóòỏõọốồổỗộớờởỡợúùủũụứừửữựýỳỷỹỵ" for ch in " ".join(ours)) > len(ours) * 0.1
    with _ALIGN_LOCK:
        try:
            from faster_whisper import WhisperModel
            cache = getattr(cc, "_FASTER_WHISPER_CACHE", {})
            model = cache.get("large-v3-turbo")
            if model is None:
                model = WhisperModel("large-v3-turbo", device="auto", compute_type="int8")
                cache["large-v3-turbo"] = model
            with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as tf:
                tmp = tf.name
            with wave.open(tmp, "wb") as w:
                w.setnchannels(1)
                w.setsampwidth(2)
                w.setframerate(24000)
                w.writeframes(pcm)
            # Tắt các ngưỡng "bỏ đoạn" để Whisper không lặng lẽ bỏ qua nửa sau bài đọc
            segs, _ = model.transcribe(tmp, language="vi" if vi else None, word_timestamps=True, beam_size=1,
                                       condition_on_previous_text=False, vad_filter=True,
                                       no_speech_threshold=None, log_prob_threshold=None, compression_ratio_threshold=None)
            theirs: list[str] = []
            times: list[float] = []
            for sg in segs:
                for wd in (sg.words or []):
                    for piece in _norm_words(wd.word or ""):
                        theirs.append(piece)
                        times.append(float(wd.start))
        except Exception as exc:
            print(f"[tts] Không căn mốc bằng nhận giọng nói được: {exc}", flush=True)
            return None
        finally:
            try:
                os.unlink(tmp)
            except Exception:
                pass
    if not theirs:
        return None
    total = len(pcm) / 2 / 24000
    print(f"[tts] Whisper nghe được {len(theirs)} từ / văn bản {len(ours)} từ, tới giây {times[-1]:.0f}/{total:.0f}.", flush=True)
    return _marks_from_words(pcm, chunks, ours, owner, theirs, times)


def _marks_from_words(pcm: bytes, chunks: list[str], ours: list[str], owner: list[int],
                      theirs: list[str], times: list[float]) -> list[float] | None:
    import difflib
    n = len(chunks)
    total = len(pcm) / 2 / 24000
    sm = difflib.SequenceMatcher(None, ours, theirs, autojunk=False)
    match: dict[int, int] = {}
    for blk in sm.get_matching_blocks():
        for k in range(blk.size):
            match[blk.a + k] = blk.b + k
    first_word: dict[int, int] = {}
    for i, ci in enumerate(owner):
        first_word.setdefault(ci, i)
    sec_per_word = max(0.15, min(0.6, (times[-1] - times[0]) / max(1, len(theirs) - 1))) if len(theirs) > 1 else 0.3
    out: list[float | None] = [None] * n
    for ci in range(n):
        if ci not in first_word:
            continue
        start = first_word[ci]
        end = next((first_word[c] for c in range(ci + 1, n) if c in first_word), len(ours))
        guesses = []
        for k in range(start, end):
            if k in match:
                j = match[k]
                back = k - start
                if back == 0:
                    guesses.append(times[j])
                elif j - back >= 0 and back <= 6:
                    guesses.append(times[j - back])
                else:
                    guesses.append(times[j] - back * sec_per_word)
                if len(guesses) >= 3:
                    break
        if guesses:
            guesses.sort()
            out[ci] = max(0.0, guesses[len(guesses) // 2] - 0.12)
    # Loại mốc vô lý: giữ dãy tăng dần dài nhất, rồi bỏ mốc làm 1 đoạn nhanh / chậm bất thường so với số chữ
    hits = [k for k in range(n) if out[k] is not None]
    if hits:
        best_len, prev = [1] * len(hits), [-1] * len(hits)
        for x in range(len(hits)):
            for y in range(x):
                if out[hits[y]] < out[hits[x]] and best_len[y] + 1 > best_len[x]:
                    best_len[x], prev[x] = best_len[y] + 1, y
        x = max(range(len(hits)), key=lambda t: best_len[t])
        keep = set()
        while x != -1:
            keep.add(hits[x])
            x = prev[x]
        for k in hits:
            if k not in keep:
                out[k] = None
    clen = [len(c) + 1 for c in chunks]
    rate = total / max(1, sum(clen))
    cum = [0.0]
    for c in clen:
        cum.append(cum[-1] + c)
    for _ in range(n):
        anchors = [k for k in range(n) if out[k] is not None and k > 0]
        pts = [(0, 0.0)] + [(k, float(out[k])) for k in anchors] + [(n, total)]
        bad = None
        for (ka, ta), (kb, tb) in zip(pts, pts[1:]):
            exp = (cum[kb] - cum[ka]) * rate
            if tb - ta < 0.35 * exp - 0.5 or tb - ta > 3.0 * exp + 2.0:
                cand = [k for k in (ka, kb) if 0 < k < n]
                if cand:  # bỏ mốc lệch xa đường ước lượng hơn
                    bad = max(cand, key=lambda k: abs(float(out[k]) - cum[k] * rate))
                break
        if bad is None:
            break
        out[bad] = None
    out[0] = 0.0
    good = [k for k in range(n) if out[k] is not None]
    print(f"[tts] Căn mốc bằng nhận giọng nói: khớp {len(good)}/{n} câu.", flush=True)
    if len(good) < 2 and n > 3:
        return None
    # Câu chưa có mốc: căn theo chỗ ngắt nghỉ trong đoạn âm thanh giữa 2 mốc khớp gần nhất
    res = [float(x) if x is not None else 0.0 for x in out]
    bounds = good + [n]
    for a, b in zip(bounds, bounds[1:]):
        if b - a <= 1:
            continue
        t0 = float(out[a])
        t1 = float(out[b]) if b < n else total
        sl = pcm[int(t0 * 24000) * 2:int(t1 * 24000) * 2]
        dur = len(sl) / 2 / 24000
        span = cum[b] - cum[a] or 1
        est = [dur * (cum[k] - cum[a]) / span for k in range(a, b)]
        loc = _align_marks(sl, est, [len(chunks[k]) for k in range(a, b)]) if dur > 1 else est
        for i, k in enumerate(range(a, b)):
            if k != a:
                res[k] = t0 + loc[i]
    for k in range(1, n):
        res[k] = max(res[k], res[k - 1] + 0.05)
    return [round(min(x, total), 2) for x in res]


def _best_marks(pcm: bytes, est: list[float], chunks: list[str]) -> list[float]:
    return _whisper_align(pcm, chunks) or _align_marks(pcm, est, [len(c) for c in chunks])


def _tts_too_short(chars: int, dur: float) -> bool:
    """Gemini đôi khi đọc thiếu (âm thanh ngắn hơn nhiều so với số chữ). Giọng đọc thường ~15–18 ký tự/giây."""
    return chars > 200 and (dur <= 0 or chars / dur > 24)


def _summary_key(chunks: list[str]) -> str:
    import hashlib
    return hashlib.sha1(f"{TTS_MODEL}|{TTS_VOICE}|{TTS_STYLE}|".encode("utf-8") + "\n".join(chunks).encode("utf-8")).hexdigest()[:20]


def _build_summary_tts(tts_dir: Path, chunks: list[str]) -> tuple[Path, Path]:
    """Tạo trọn giọng AI cho bản tóm tắt (1 tệp liền mạch + mốc từng câu).
    Mỗi đoạn lưu riêng nên lỗi giữa chừng thì lần sau làm tiếp. Hết lượt ngày → TtsQuotaError(daily=True)."""
    import wave
    key = _summary_key(chunks)
    tts_dir.mkdir(parents=True, exist_ok=True)
    audio_path, meta_path = tts_dir / f"sum_{key}.m4a", tts_dir / f"sum_{key}.json"
    lock = _TTS_LOCKS.setdefault(key, threading.Lock())
    with lock:  # nhiều người bấm / chạy ngầm cùng lúc chỉ tạo 1 lần
        if audio_path.exists() and meta_path.exists():
            return audio_path, meta_path
        batches: list[list[int]] = []
        cur: list[int] = []
        size = 0
        for i, c in enumerate(chunks):
            if cur and size + len(c) > 2500:  # đoạn lớn = ít lượt gọi API hơn
                batches.append(cur)
                cur, size = [], 0
            cur.append(i)
            size += len(c) + 1
        if cur:
            batches.append(cur)
        pend_path = tts_dir / f"sum_{key}.pending.json"
        had_pending = pend_path.exists()
        gap = b"\x00\x00" * int(24000 * 0.3)  # nghỉ 0,3 giây giữa các đoạn

        def assemble(azure: bool) -> tuple[bytearray, list[float]]:
            pcm_all = bytearray()
            marks = [0.0] * len(chunks)
            for bi, idxs in enumerate(batches):
                text = " ".join(chunks[i] for i in idxs)
                part = tts_dir / f"sum_{key}_{'az_' if azure else ''}{bi}.pcm"
                if not part.exists():
                    if had_pending and not pend_path.exists():  # bài đã bị thay bằng bản tóm tắt mới: dừng, khỏi tốn lượt
                        for f in tts_dir.glob(f"sum_{key}_*.pcm"):
                            f.unlink(missing_ok=True)
                        raise HTTPException(status_code=409, detail="Bản tóm tắt này đã được thay bằng bản mới.")
                    if azure:
                        part.write_bytes(_to_pcm24k(_azure_tts_wav(text)))
                    else:
                        if time.time() < _TTS_DAILY_BLOCK["until"]:
                            raise TtsQuotaError(True, 0, "đang tạm ngưng vì đã hết lượt trong ngày")
                        def gen(t: str) -> bytes:
                            for attempt in range(4):
                                try:
                                    return _to_pcm24k(_gemini_tts_wav(t))
                                except TtsQuotaError as qe:
                                    if qe.daily:
                                        _TTS_DAILY_BLOCK["until"] = time.time() + TTS_RETRY_SECONDS
                                        raise
                                    if attempt == 3 or AZURE_OK:  # có Azure thì chuyển luôn, khỏi chờ
                                        raise
                                    time.sleep(min(65.0, qe.wait + 2))  # chờ đúng thời gian Gemini yêu cầu rồi làm tiếp
                            raise TtsQuotaError(False, 0, "quá giới hạn")

                        data = gen(text)
                        if _tts_too_short(len(text), len(data) / 2 / 24000):
                            # Gemini đọc thiếu: tách đoạn nhỏ (~800 ký tự) rồi đọc lại từng phần
                            print(f"[tts] Gemini đọc thiếu ({len(text)} ký tự / {len(data) / 48000:.0f} giây) → tách nhỏ đọc lại", flush=True)
                            groups: list[list[int]] = [[]]
                            for i in idxs:
                                if groups[-1] and sum(len(chunks[x]) + 1 for x in groups[-1]) + len(chunks[i]) > 800:
                                    groups.append([])
                                groups[-1].append(i)
                            small = b"\x00\x00" * int(24000 * 0.25)
                            data = small.join(gen(" ".join(chunks[x] for x in g)) for g in groups)
                        part.write_bytes(data)
                pcm = part.read_bytes()
                start = len(pcm_all) / 2 / 24000
                dur = len(pcm) / 2 / 24000
                total_chars = sum(len(chunks[i]) + 1 for i in idxs)
                acc = 0
                for i in idxs:
                    marks[i] = round(start + dur * acc / total_chars, 2)
                    acc += len(chunks[i]) + 1
                pcm_all += pcm + gap
            return pcm_all, marks

        # Cả bài dùng 1 giọng: Gemini trước; hết lượt / lỗi thì làm lại trọn bài bằng Azure (nếu có)
        use_azure = (not GEMINI_TTS_OK) or (AZURE_OK and (time.time() < _TTS_DAILY_BLOCK["until"]
                                                          or any(tts_dir.glob(f"sum_{key}_az_*.pcm"))))
        try:
            pcm_all, marks = assemble(use_azure)
        except (TtsQuotaError, HTTPException) as exc:
            if use_azure or not AZURE_OK or getattr(exc, "status_code", 0) == 409:
                raise
            print("[tts] Gemini không tạo được → chuyển sang Azure: " + str(getattr(exc, 'raw', '') or getattr(exc, 'detail', ''))[:160].replace("\n", " "), flush=True)
            use_azure = True
            pcm_all, marks = assemble(True)
        wav_tmp = tts_dir / f"sum_{key}.wav"
        with wave.open(str(wav_tmp), "wb") as w:
            w.setnchannels(1)
            w.setsampwidth(2)
            w.setframerate(24000)
            w.writeframes(bytes(pcm_all))
        subprocess.run([cc._resolve_ffmpeg_bin(), "-y", "-loglevel", "error", "-i", str(wav_tmp), "-ac", "1", "-c:a", "aac",
                        "-b:a", "64k", "-movflags", "+faststart", str(audio_path)], check=True, capture_output=True, timeout=600)
        wav_tmp.unlink(missing_ok=True)
        for f in tts_dir.glob(f"sum_{key}_*.pcm"):
            f.unlink(missing_ok=True)
        marks = _best_marks(bytes(pcm_all), marks, chunks)
        meta_path.write_text(json.dumps({"marks": marks, "duration": len(pcm_all) / 2 / 24000, "v": 5,
                                         "provider": "azure" if use_azure else "gemini", "full": True}), encoding="utf-8")
        (tts_dir / f"sum_{key}.pending.json").unlink(missing_ok=True)
        for f in (tts_dir / f"sum_{key}_prev.m4a", tts_dir / f"sum_{key}_prev.json"):
            f.unlink(missing_ok=True)  # đã có bản đủ: bỏ bản cũ bị thiếu
    return audio_path, meta_path


def _tts_background_worker() -> None:
    """Chạy ngầm: tự tạo tiếp giọng AI cho các bản tóm tắt còn dang dở (vd. hết lượt ngày) — không cần ai bấm nghe."""
    time.sleep(20)
    while True:
        try:
            if TTS_ENABLED and (AZURE_OK or time.time() >= _TTS_DAILY_BLOCK["until"]):
                for pend in sorted(JOBS_ROOT.glob("*/ai/tts/sum_*.pending.json"), key=lambda p: p.stat().st_mtime):
                    try:
                        info = json.loads(pend.read_text(encoding="utf-8"))
                    except Exception:
                        pend.unlink(missing_ok=True)
                        continue
                    if time.time() < float(info.get("next_try", 0)):
                        continue
                    if not pend.exists():
                        continue
                    try:
                        _build_summary_tts(pend.parent, info.get("chunks") or [])
                        print(f"[tts] Đã tạo xong giọng AI chạy ngầm: {pend.parent.parent.parent.name}", flush=True)
                    except TtsQuotaError as qe:
                        if qe.daily:
                            print("[tts] Hết lượt ngày, sẽ thử lại sau.", flush=True)
                            break
                        info["next_try"] = time.time() + 300
                    except Exception as exc:  # lỗi khác: thử lại sau 1 giờ, tối đa 24 lần
                        info["fails"] = int(info.get("fails", 0)) + 1
                        info["next_try"] = time.time() + 3600
                        print(f"[tts] Lỗi tạo giọng AI chạy ngầm: {exc}", flush=True)
                        if info["fails"] >= 24:
                            pend.unlink(missing_ok=True)
                            continue
                    if pend.exists():
                        pend.write_text(json.dumps(info, ensure_ascii=False), encoding="utf-8")
        except Exception as exc:
            print(f"[tts] worker: {exc}", flush=True)
        time.sleep(60)


threading.Thread(target=_tts_background_worker, daemon=True).start()


@app.post("/api/tts-summary")
def tts_summary(
    req: TtsSummaryRequest,
    x_app_password: str | None = Header(default=None),
) -> dict[str, Any]:
    """Tạo TRỌN giọng AI cho bản tóm tắt. Chưa xong được (hết lượt) thì ghi nhớ để máy chủ tự làm tiếp."""
    _verify_password(x_app_password)
    if not TTS_ENABLED:
        raise HTTPException(status_code=400, detail="Chưa bật giọng AI.")
    chunks = [" ".join(c.split()) for c in (req.chunks or []) if c and c.strip()][:5000]
    if not chunks:
        raise HTTPException(status_code=400, detail="Không có nội dung để đọc.")
    with JOBS_LOCK:
        job = JOBS.get(req.job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Không tìm thấy tiến trình.")
    tts_dir = job.work_dir / "ai" / "tts"
    tts_dir.mkdir(parents=True, exist_ok=True)
    key = _summary_key(chunks)
    old_meta = tts_dir / f"sum_{key}.json"
    if old_meta.exists() and not req.check_only:
        try:  # giọng AI tạo trước đây bị Gemini đọc thiếu (âm thanh quá ngắn so với chữ) → bỏ để tạo lại cho đủ
            om = json.loads(old_meta.read_text(encoding="utf-8"))
            if not om.get("full") and om.get("provider") != "azure" and _tts_too_short(sum(len(c) + 1 for c in chunks), float(om.get("duration") or 0)):
                print(f"[tts] Giọng AI cũ bị thiếu nội dung ({om.get('duration', 0):.0f} giây cho {sum(len(c) for c in chunks)} ký tự) → tạo lại", flush=True)
                # giữ bản cũ để vẫn nghe giọng AI trong lúc chờ tạo bản đủ (vd. đang hết lượt)
                old_meta.replace(tts_dir / f"sum_{key}_prev.json")
                (tts_dir / f"sum_{key}.m4a").replace(tts_dir / f"sum_{key}_prev.m4a")
                (tts_dir / f"sum_{key}.mp3").unlink(missing_ok=True)
        except Exception:
            pass
    pending = tts_dir / f"sum_{key}.pending.json"
    ready = (tts_dir / f"sum_{key}.m4a").exists() and (tts_dir / f"sum_{key}.json").exists()
    if not ready:
        if req.check_only:
            return {"pending": True}
        if req.slot:  # "Tóm tắt lại" ra bài mới → bỏ việc tạo giọng cho bài cũ (khỏi tốn lượt vô ích)
            for old in tts_dir.glob("sum_*.pending.json"):
                if old == pending:
                    continue
                try:
                    if json.loads(old.read_text(encoding="utf-8")).get("slot") == req.slot:
                        old.unlink(missing_ok=True)
                        for f in tts_dir.glob(old.name.replace(".pending.json", "_*.pcm")):
                            f.unlink(missing_ok=True)
                except Exception:
                    pass
        if not pending.exists():  # ghi nhớ việc cần làm: lỡ hết lượt thì máy chủ tự làm tiếp
            pending.write_text(json.dumps({"chunks": chunks, "slot": req.slot}, ensure_ascii=False), encoding="utf-8")
    prev_audio, prev_meta = tts_dir / f"sum_{key}_prev.m4a", tts_dir / f"sum_{key}_prev.json"
    using_prev = False
    try:
        audio_path, meta_path = _build_summary_tts(tts_dir, chunks)
        prev_audio.unlink(missing_ok=True)
        prev_meta.unlink(missing_ok=True)
    except TtsQuotaError as qe:
        if prev_audio.exists() and prev_meta.exists():  # chưa tạo lại được: tạm phát bản cũ (máy chủ sẽ tự tạo bản đủ sau)
            audio_path, meta_path, using_prev = prev_audio, prev_meta, True
        elif qe.daily and "tháng" in qe.raw:
            raise HTTPException(status_code=429, detail="Đã dùng hết hạn mức giọng AI đặt cho tháng này — tạm đọc bằng giọng máy, sang tháng sẽ tự dùng lại giọng AI.")
        elif qe.daily:
            raise HTTPException(status_code=429, detail=_DAILY_MSG)
        else:
            raise HTTPException(status_code=429, detail=f"Giọng AI đang quá giới hạn mỗi phút (429), máy chủ sẽ tự thử lại sau ít phút. {qe.raw[:200]}")
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    if not using_prev and meta.get("v") != 5 and len(meta.get("marks", [])) == len(chunks) and audio_path.name not in _REALIGNING:
        # Giọng AI tạo từ bản cũ: căn lại mốc câu ở chế độ chạy ngầm (1 lần, không tốn API) — vẫn nghe được ngay
        _REALIGNING.add(audio_path.name)

        def realign(audio_path=audio_path, meta_path=meta_path, chunks=chunks) -> None:
            try:
                m = json.loads(meta_path.read_text(encoding="utf-8"))
                r = subprocess.run([cc._resolve_ffmpeg_bin(), "-loglevel", "error", "-i", str(audio_path), "-f", "s16le", "-ac", "1", "-ar", "24000", "pipe:1"],
                                   capture_output=True, check=True, timeout=300)
                m["marks"] = _best_marks(r.stdout, m["marks"], chunks)
                m["v"] = 5
                meta_path.write_text(json.dumps(m), encoding="utf-8")
                print(f"[tts] Đã căn lại mốc câu: {audio_path.name}", flush=True)
            except Exception as exc:
                print(f"[tts] Căn lại mốc câu lỗi: {exc}", flush=True)
            finally:
                _REALIGNING.discard(audio_path.name)

        threading.Thread(target=realign, daemon=True).start()
    rel = f"tts/{audio_path.name}"
    exp = int(time.time()) + 12 * 3600
    from urllib.parse import quote
    return {"url": f"/api/jobs/{req.job_id}/ai-audio/{quote(rel)}?exp={exp}&sig={_media_sig(req.job_id, 'ai/' + rel, exp)}",
            "marks": meta["marks"], "duration": meta["duration"], "realigning": audio_path.name in _REALIGNING}


def _audio_response(target: Path, media_type: str, fmt: str, dl: str) -> FileResponse:
    """Phát trực tiếp, hoặc tải về dạng MP3 (chuyển đổi 1 lần rồi lưu lại)."""
    if fmt == "mp3":
        mp3 = target.with_suffix(".mp3")
        if not mp3.exists():
            tmp = mp3.with_suffix(".tmp.mp3")
            subprocess.run([cc._resolve_ffmpeg_bin(), "-y", "-loglevel", "error", "-i", str(target), "-vn", "-ac", "1",
                            "-c:a", "libmp3lame", "-b:a", "96k", str(tmp)], check=True, capture_output=True, timeout=1800)
            tmp.replace(mp3)
        name = cc.sanitize_filename(dl or target.stem) or "audio"
        return FileResponse(path=str(mp3), media_type="audio/mpeg", filename=name if name.lower().endswith(".mp3") else name + ".mp3")
    return FileResponse(path=str(target), media_type=media_type)


@app.get("/api/jobs/{job_id}/ai-audio/{file_path:path}")
def ai_audio(job_id: str, file_path: str, exp: int = 0, sig: str = "", fmt: str = "", dl: str = "") -> FileResponse:
    if exp < time.time() or not hmac.compare_digest(sig, _media_sig(job_id, "ai/" + file_path, exp)):
        raise HTTPException(status_code=403, detail="Liên kết âm thanh đã hết hạn. Hãy tải lại trang.")
    base = (JOBS_ROOT / job_id / "ai").resolve()
    target = (base / file_path).resolve()
    if not str(target).startswith(str(base)) or not target.is_file():
        raise HTTPException(status_code=404, detail="Không tìm thấy âm thanh.")
    return _audio_response(target, "audio/wav" if target.suffix == ".wav" else "audio/mp4", fmt, dl)


@app.get("/", response_class=HTMLResponse)
def home() -> HTMLResponse:
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Không tìm thấy giao diện static/index.html")
    return HTMLResponse(index_file.read_text(encoding="utf-8"))


@app.get("/api/auth")
def auth_check(x_app_password: str | None = Header(default=None)) -> dict[str, bool]:
    """Kiểm tra mật khẩu khi đăng nhập."""
    _verify_password(x_app_password)
    return {"ok": True}


@app.get("/api/health")
def health() -> dict[str, str]:
    return {"status": "ok", "service": "Media2MD Studio Web 1.2"}


@app.get("/api/config")
def public_config() -> dict[str, Any]:
    return {
        "require_password": bool(APP_PASSWORD),
        "max_upload_mb": MAX_UPLOAD_MB,
        "max_urls_per_job": MAX_URLS_PER_JOB,
        "summary_enabled": SUMMARY_ENABLED,
        "tts_enabled": TTS_ENABLED,
    }


@app.post("/api/scan-channel")
def scan_channel(
    req: ScanChannelRequest,
    x_app_password: str | None = Header(default=None),
) -> dict[str, Any]:
    _verify_password(x_app_password)
    url = req.url.strip()
    if not cc.is_url(url):
        raise HTTPException(status_code=400, detail="Đường dẫn không hợp lệ (cần bắt đầu bằng http:// hoặc https://).")
    limit = min(max(1, req.max_items), MAX_URLS_PER_JOB) if req.max_items > 0 else MAX_URLS_PER_JOB
    try:
        links = cc.fetch_channel_links(url, max_items=limit)
        return {"count": len(links), "links": links}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=f"Không quét được kênh: {cc.friendly_error_message(exc)}")


def _attach_runner(job: WebJob) -> None:
    """Gắn hàm thực thi cho tiến trình từ tham số đã lưu (dùng cho lần đầu và khi chạy lại)."""
    params = job.params or {}
    whisper_model = params.get("whisper_model", "large-v3-turbo-fast")
    out_dir = job.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    inputs: list[Path | str] = [job.work_dir / x if not cc.is_url(x) else x for x in job.inputs]
    sources = job.sources
    job_id = job.job_id
    output_format = params.get("output_format", "md")
    opts = cc.ConvertOptions(
        output_format=output_format if output_format in ("md", "txt", "both") else "both",
        language=params.get("language", "vi"),
        whisper_model="large-v3-turbo" if whisper_model == "large-v3-turbo-fast" else whisper_model,
        beam_size=5 if whisper_model == "large-v3-turbo" else 1,
        include_timestamps=bool(params.get("include_timestamps", False)),
        include_frontmatter=bool(params.get("include_frontmatter", True)),
        prefer_captions=bool(params.get("prefer_captions", False)),
        overwrite=True,
        cancel_check=lambda: job.cancel.is_set(),
        keep_media=True,
    )
    max_items = int(params.get("max_items", 50))
    effective_limit = min(max(1, max_items), MAX_URLS_PER_JOB) if max_items > 0 else MAX_URLS_PER_JOB
    model_label = {"large-v3-turbo-fast": "Chuẩn · turbo, beam 1", "large-v3-turbo": "Kỹ · turbo, beam 5", "small": "Nháp · small, beam 1"}.get(whisper_model, whisper_model)

    def _list_outputs() -> list[str]:
        return sorted([str(p.relative_to(out_dir)).replace("\\", "/") for p in out_dir.rglob("*")
                       if p.is_file() and ".media" not in p.relative_to(out_dir).parts])

    def _finish(status: str, payload: dict[str, Any]) -> None:
        job.files = _list_outputs()
        if job.files and all(cc.is_url(x) for x in sources):
            names = [Path(f).stem for f in job.files if f.endswith((".md", ".txt"))]
            uniq = list(dict.fromkeys(names))
            if uniq:
                job.title = uniq[0] + (f" (+{len(uniq) - 1})" if len(uniq) > 1 else "")
        job.status = status
        job.finished_at = time.time()
        job.message = payload.get("message", "")
        if status == "done":
            job.progress = 100
        job.save()
        job.emit({**payload, "job_id": job_id, "files": job.files})

    def _run() -> None:
        import re as _re
        job.status = "running"
        job.started_at = time.time()
        job.message = "Đang xử lý..."
        job.save()
        job.emit({"type": "started", "message": "Đến lượt — bắt đầu xử lý."})
        file_idx, file_total = [1], [max(1, len(inputs))]
        try:
            job.emit({"type": "log", "message": f"Đã nhận {len(inputs)} nguồn đầu vào (Chất lượng: {model_label})."})

            def _on_status(msg: str) -> None:
                m = _re.match(r"^\[(\d+)/(\d+)\]", msg)
                if m:
                    file_idx[0], file_total[0] = int(m.group(1)), int(m.group(2))
                pm = _re.match(r"^Đang chép lời: (\d+)%", msg)
                if pm:
                    job.progress = int(((file_idx[0] - 1) + int(pm.group(1)) / 100) / file_total[0] * 100)
                job.message = msg
                job.emit({"type": "log", "message": msg})

            def _on_progress(idx: int, total: int, res: cc.ConvertResult) -> None:
                status = "BỎ QUA" if res.skipped else (f"LỖI: {res.error}" if res.error else f"XONG ({res.elapsed_sec:.1f}s)")
                job.progress = int(idx / max(1, total) * 100)
                job.emit({"type": "progress", "completed": idx, "total": total,
                          "message": f"[{idx}/{total}] [{res.category.upper()}] {res.display_name} -> {status}"})

            cc.convert_batch(inputs, out_dir, opts, on_progress=_on_progress, max_items=effective_limit, on_status=_on_status)
            _finish("done", {"type": "done", "message": f"Hoàn tất! Đã tạo {len(_list_outputs())} tệp kết quả."})
        except cc.JobCancelled:
            _finish("cancelled", {"type": "cancelled", "message": f"Đã huỷ tiến trình. Giữ lại {len(_list_outputs())} tệp đã xong."})
        except Exception as exc:
            _finish("error", {"type": "error", "message": f"LỖI HỆ THỐNG: {cc.friendly_error_message(exc)}"})

    job.run = _run


def _enqueue(job: WebJob) -> None:
    with JOBS_LOCK:
        JOBS[job.job_id] = job
        WAITING.append(job.job_id)
    job.save()
    JOB_QUEUE.put(job.job_id)


@app.post("/api/convert-stream")
async def convert_stream(
    files: list[UploadFile] = File(default=[]),
    urls: str = Form(default=""),
    output_format: str = Form(default="both"),
    language: str = Form(default="vi"),
    whisper_model: str = Form(default="large-v3-turbo-fast"),
    include_timestamps: bool = Form(default=True),
    include_frontmatter: bool = Form(default=True),
    prefer_captions: bool = Form(default=True),
    max_items: int = Form(default=50),
    category: str = Form(default=""),
    x_app_password: str | None = Header(default=None),
) -> StreamingResponse:
    _verify_password(x_app_password)
    _cleanup_old_jobs()

    job_id = uuid.uuid4().hex[:12]
    work_dir = JOBS_ROOT / job_id
    upload_dir, out_dir = work_dir / "uploads", work_dir / "outputs"
    upload_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    max_bytes = MAX_UPLOAD_MB * 1024 * 1024
    inputs: list[Path | str] = []
    try:
        for uf in files:
            if not uf.filename:
                continue
            dest = upload_dir / Path(uf.filename).name
            await _save_upload_streaming(uf, dest, max_bytes)
            inputs.append(dest)
    except HTTPException:
        shutil.rmtree(work_dir, ignore_errors=True)
        raise

    url_list = [line.strip() for line in urls.splitlines() if line.strip() and cc.is_url(line.strip())]
    if len(url_list) > MAX_URLS_PER_JOB:
        shutil.rmtree(work_dir, ignore_errors=True)
        raise HTTPException(
            status_code=400,
            detail=f"Mỗi lần xử lý tối đa {MAX_URLS_PER_JOB} đường dẫn để đảm bảo ổn định máy chủ.",
        )
    inputs.extend(url_list)

    if not inputs:
        shutil.rmtree(work_dir, ignore_errors=True)
        raise HTTPException(status_code=400, detail="Hãy tải lên ít nhất 1 tệp hoặc dán ít nhất 1 đường dẫn hợp lệ.")

    sources = [Path(x).name if isinstance(x, Path) else str(x) for x in inputs]
    title = sources[0] + (f" (+{len(sources) - 1})" if len(sources) > 1 else "")
    job = WebJob(job_id=job_id, work_dir=work_dir, out_dir=out_dir, status="queued", title=title, sources=sources,
                 category=" ".join((category or "").split())[:60])

    params = {
        "output_format": output_format, "language": language, "whisper_model": whisper_model,
        "include_timestamps": include_timestamps, "include_frontmatter": include_frontmatter,
        "prefer_captions": prefer_captions, "max_items": max_items,
    }
    job.params = params
    job.inputs = [f"uploads/{x.name}" if isinstance(x, Path) else x for x in inputs]
    _attach_runner(job)
    ev_q: "queue.Queue[dict[str, Any]]" = queue.Queue()
    job.listeners.append(ev_q)
    job.emit({"type": "job", "job_id": job_id})
    _enqueue(job)
    _broadcast_positions()

    def _event_generator():
        try:
            while True:
                try:
                    item = ev_q.get(timeout=15)
                    yield (json.dumps(item, ensure_ascii=False) + "\n").encode("utf-8")
                    if item.get("type") in ("done", "error", "cancelled"):
                        break
                except queue.Empty:
                    yield (json.dumps({"type": "ping"}) + "\n").encode("utf-8")
        finally:
            with JOBS_LOCK:
                if ev_q in job.listeners:
                    job.listeners.remove(ev_q)

    return StreamingResponse(
        _event_generator(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


_SIZE_CACHE: dict[str, tuple[float, int]] = {}


def _job_size(job: WebJob) -> int:
    """Dung lượng thư mục của một lượt (byte), lưu tạm 60 giây cho nhẹ máy."""
    now = time.time()
    hit = _SIZE_CACHE.get(job.job_id)
    if hit and now - hit[0] < 60 and job.status not in ("running",):
        return hit[1]
    total = 0
    for f in job.work_dir.rglob("*"):
        try:
            if f.is_file():
                total += f.stat().st_size
        except OSError:
            pass
    _SIZE_CACHE[job.job_id] = (now, total)
    return total


@app.get("/api/jobs")
def list_jobs(
    limit: int = 50,
    x_app_password: str | None = Header(default=None),
) -> dict[str, Any]:
    """Danh sách tiến trình: đang chạy, đang chờ và lịch sử gần đây."""
    _verify_password(x_app_password)
    _cleanup_old_jobs()
    order = {"running": 0, "queued": 1}
    with JOBS_LOCK:
        jobs = list(JOBS.values())
        waiting = list(WAITING)
    jobs.sort(key=lambda j: (order.get(j.status, 2), waiting.index(j.job_id) if j.job_id in waiting else 0, -j.created_at))
    items = []
    for j in jobs[: max(1, min(limit, 2000))]:
        m = j.meta()
        m.pop("sources", None)
        m.pop("params", None)
        m["can_retry"] = j.status in ("cancelled", "error") and bool(j.inputs)
        m.pop("inputs", None)
        m["file_count"] = len(j.files)
        m["size"] = _job_size(j)
        m["position"] = waiting.index(j.job_id) + 1 if j.job_id in waiting else 0
        items.append(m)
    counts: dict[str, int] = {}
    for j in jobs:
        if j.category:
            counts[j.category] = counts.get(j.category, 0) + 1
    cats = [{"name": k, "count": v} for k, v in sorted(counts.items(), key=lambda x: x[0].lower())]
    try:
        du = shutil.disk_usage(JOBS_ROOT)
        disk = {"total": du.total, "used": du.used, "free": du.free}
    except Exception:
        disk = {}
    history_bytes = sum(_job_size(j) for j in jobs)
    return {"jobs": items, "retention_days": RETENTION_DAYS, "categories": cats, "total": len(jobs),
            "history_bytes": history_bytes, "disk": disk}


@app.get("/api/jobs/{job_id}/events")
def job_events(
    job_id: str,
    since: int = 0,
    x_app_password: str | None = Header(default=None),
) -> dict[str, Any]:
    """Lấy lại tiến độ của một tiến trình (dùng khi tải lại trang / mở từ lịch sử)."""
    _verify_password(x_app_password)
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Không tìm thấy tiến trình (có thể đã hết hạn).")
        reset = since > len(job.events)  # tiến trình đã được chạy lại: gửi lại từ đầu
        if reset:
            since = 0
        events = job.events[max(0, since):]
        return {"status": job.status, "title": job.title, "events": events, "next": since + len(events), "reset": reset}


@app.post("/api/jobs/{job_id}/cancel")
def cancel_job(
    job_id: str,
    x_app_password: str | None = Header(default=None),
) -> dict[str, Any]:
    _verify_password(x_app_password)
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Không tìm thấy tiến trình.")
        status = job.status
        if status == "running":
            job.cancel.set()
        elif status == "queued" and job_id in WAITING:
            WAITING.remove(job_id)
    if status == "queued":
        # Chưa chạy: huỷ ngay, máy chủ sẽ bỏ qua khi tới lượt
        job.status = "cancelled"
        job.finished_at = time.time()
        job.message = "Đã huỷ khi đang chờ."
        job.run = None
        job.save()
        job.emit({"type": "cancelled", "job_id": job_id, "files": [], "message": job.message})
        _broadcast_positions()
    return {"status": job.status}


@app.post("/api/jobs/{job_id}/retry")
def retry_job(
    job_id: str,
    x_app_password: str | None = Header(default=None),
) -> dict[str, Any]:
    """Chạy lại tiến trình đã huỷ / lỗi với cùng tệp, link và tuỳ chọn."""
    _verify_password(x_app_password)
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Không tìm thấy tiến trình.")
    if job.status not in ("cancelled", "error"):
        raise HTTPException(status_code=400, detail="Chỉ chạy lại được tiến trình đã huỷ hoặc bị lỗi.")
    if not job.inputs:
        raise HTTPException(status_code=400, detail="Tiến trình này không còn thông tin đầu vào để chạy lại.")
    missing = [x for x in job.inputs if not cc.is_url(x) and not (job.work_dir / x).exists()]
    if missing:
        raise HTTPException(status_code=400, detail="Tệp tải lên ban đầu không còn trên máy chủ. Hãy tải lên lại.")
    # Dọn kết quả cũ, đặt lại trạng thái
    shutil.rmtree(job.out_dir, ignore_errors=True)
    shutil.rmtree(job.work_dir / "ai", ignore_errors=True)
    (job.work_dir / "events.jsonl").unlink(missing_ok=True)
    with JOBS_LOCK:
        job.events = []
    job.cancel = threading.Event()
    job.status, job.files, job.progress, job.message = "queued", [], 0, "Đang chờ đến lượt"
    job.created_at, job.started_at, job.finished_at = time.time(), 0.0, 0.0
    job.short_title = ""
    if not all(cc.is_url(x) for x in job.sources):
        job.title = job.sources[0] + (f" (+{len(job.sources) - 1})" if len(job.sources) > 1 else "")
    _attach_runner(job)
    job.emit({"type": "job", "job_id": job_id})
    _enqueue(job)
    _broadcast_positions()
    return {"status": job.status, "job_id": job_id}


class CategoryRequest(BaseModel):
    category: str = ""


@app.post("/api/jobs/{job_id}/category")
def set_category(
    job_id: str,
    req: CategoryRequest,
    x_app_password: str | None = Header(default=None),
) -> dict[str, Any]:
    """Đặt / đổi / bỏ chủ đề cho một lượt chuyển đổi."""
    _verify_password(x_app_password)
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Không tìm thấy tiến trình.")
    job.category = " ".join((req.category or "").split())[:60]
    job.save()
    return {"category": job.category}


@app.delete("/api/jobs/{job_id}")
def delete_job(
    job_id: str,
    x_app_password: str | None = Header(default=None),
) -> dict[str, Any]:
    """Xoá một tiến trình đã kết thúc khỏi lịch sử (kèm toàn bộ tệp)."""
    _verify_password(x_app_password)
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Không tìm thấy tiến trình.")
        if job.status in ("queued", "running"):
            raise HTTPException(status_code=400, detail="Hãy huỷ tiến trình trước khi xoá.")
        JOBS.pop(job_id, None)
    shutil.rmtree(job.work_dir, ignore_errors=True)
    return {"deleted": job_id}


def _media_sig(job_id: str, rel: str, exp: int) -> str:
    key = (APP_PASSWORD or "media2md-no-password").encode("utf-8")
    return hmac.new(key, f"{job_id}|{rel}|{exp}".encode("utf-8"), "sha256").hexdigest()[:32]


@app.get("/api/jobs/{job_id}/media-info")
def media_info(
    job_id: str,
    file: str,
    x_app_password: str | None = Header(default=None),
) -> dict[str, Any]:
    """Thông tin nghe giọng gốc cho một tệp kết quả: mốc thời gian + đường dẫn âm thanh có chữ ký (hết hạn sau 12 giờ)."""
    _verify_password(x_app_password)
    out_dir = (JOBS_ROOT / job_id / "outputs").resolve()
    p = Path(file)
    side = (out_dir / p.parent / ".media" / f"{p.stem}.json").resolve()
    if not str(side).startswith(str(out_dir)) or not side.is_file():
        return {"available": False}
    try:
        data = json.loads(side.read_text(encoding="utf-8"))
    except Exception:
        return {"available": False}
    audio_rel = str((p.parent / ".media" / data.get("audio", "")).as_posix())
    if not (out_dir / audio_rel).is_file():
        return {"available": False}
    exp = int(time.time()) + 12 * 3600
    from urllib.parse import quote
    url = f"/api/jobs/{job_id}/media/{quote(audio_rel)}?exp={exp}&sig={_media_sig(job_id, audio_rel, exp)}"
    return {"available": True, "audio_url": url, "duration": data.get("duration", 0), "segments": data.get("segments", [])}


@app.get("/api/jobs/{job_id}/media/{file_path:path}")
def media_file(job_id: str, file_path: str, exp: int = 0, sig: str = "", fmt: str = "", dl: str = "") -> FileResponse:
    """Phát âm thanh gốc (hỗ trợ tua). Dùng chữ ký thay mật khẩu vì thẻ <audio> không gửi được header."""
    if exp < time.time() or not hmac.compare_digest(sig, _media_sig(job_id, file_path, exp)):
        raise HTTPException(status_code=403, detail="Liên kết âm thanh đã hết hạn. Hãy tải lại trang.")
    out_dir = (JOBS_ROOT / job_id / "outputs").resolve()
    target = (out_dir / file_path).resolve()
    if not str(target).startswith(str(out_dir)) or not target.is_file() or ".media" not in target.parts:
        raise HTTPException(status_code=404, detail="Không tìm thấy âm thanh.")
    return _audio_response(target, "audio/mp4", fmt, dl)


@app.get("/api/jobs/{job_id}/download/{file_path:path}")
def download_file(
    job_id: str,
    file_path: str,
    x_app_password: str | None = Header(default=None),
) -> FileResponse:
    _verify_password(x_app_password)
    out_dir = JOBS_ROOT / job_id / "outputs"
    target = (out_dir / file_path).resolve()
    if not str(target).startswith(str(out_dir.resolve())) or not target.is_file():
        raise HTTPException(status_code=404, detail="Không tìm thấy tệp cần tải.")
    return FileResponse(path=str(target), filename=target.name)


@app.get("/api/jobs/{job_id}/download-all")
def download_all_zip(
    job_id: str,
    x_app_password: str | None = Header(default=None),
) -> FileResponse:
    _verify_password(x_app_password)
    work_dir = JOBS_ROOT / job_id
    out_dir = work_dir / "outputs"
    if not out_dir.is_dir():
        raise HTTPException(status_code=404, detail="Không tìm thấy tiến trình.")
    with JOBS_LOCK:
        job = JOBS.get(job_id)
    short = cc.sanitize_filename(job.short_title) if job and job.short_title else ""
    zip_path = work_dir / f"Media2MD_{job_id}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        files = [f for f in sorted(out_dir.rglob("*")) if f.is_file() and ".media" not in f.relative_to(out_dir).parts]
        for f in files:
            arc = f"{short}{f.suffix}" if short and len(files) == 1 else str(f.relative_to(out_dir))
            zf.write(f, arcname=arc)
    name = f"{short or 'TomTatVideo_' + job_id}.zip"
    return FileResponse(path=str(zip_path), filename=name, media_type="application/zip")
