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
JOBS_ROOT = Path(tempfile.gettempdir()) / "media2md_web_jobs"
JOBS_ROOT.mkdir(parents=True, exist_ok=True)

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
    status: str = "queued"
    files: list[str] = field(default_factory=list)
    created_at: float = field(default_factory=time.time)
    events: list[dict[str, Any]] = field(default_factory=list)
    cancel: threading.Event = field(default_factory=threading.Event)


JOBS: dict[str, WebJob] = {}
JOBS_LOCK = threading.Lock()


def _verify_password(provided: str | None) -> None:
    if not APP_PASSWORD:
        return
    token = (provided or "").strip()
    if not token or not hmac.compare_digest(token, APP_PASSWORD):
        raise HTTPException(status_code=401, detail="Sai hoặc thiếu mật khẩu truy cập. Vui lòng nhập đúng mật khẩu ở đầu trang.")


def _cleanup_old_jobs(max_age_sec: int = 3600 * 3) -> None:
    now = time.time()
    with JOBS_LOCK:
        stale = [jid for jid, j in JOBS.items() if now - j.created_at > max_age_sec and j.status in ("done", "error", "cancelled")]
        for jid in stale:
            job = JOBS.pop(jid, None)
            if job:
                shutil.rmtree(job.work_dir, ignore_errors=True)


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


TRANSLATE_PROMPT = (
    "Bạn là biên dịch viên chuyên nghiệp. Dịch toàn bộ văn bản người dùng gửi sang tiếng Việt tự nhiên, dễ đọc. "
    "Văn bản có thể là bản ghi lời nói nên có lỗi nhận dạng giọng nói: hãy dịch theo ý đúng nhất. "
    "Giữ nguyên định dạng Markdown (tiêu đề, danh sách, xuống dòng, mốc thời gian dạng [00:00:00] nếu có). "
    "Giữ nguyên tên riêng, tên thương hiệu, thuật ngữ kỹ thuật phổ biến. "
    "Chỉ trả về bản dịch, không thêm lời giải thích hay bình luận."
)
TRANSLATE_CHUNK_CHARS = 12000


def _call_llm(system_prompt: str, user_text: str, timeout: int = 180) -> str:
    payload = json.dumps({
        "model": SUMMARY_MODEL,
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
    try:
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            data = json.loads(resp.read().decode("utf-8"))
        out = (data["choices"][0]["message"]["content"] or "").strip()
    except urllib.error.HTTPError as exc:
        body = exc.read().decode("utf-8", errors="ignore")[:300]
        raise HTTPException(status_code=502, detail=f"Dịch vụ AI báo lỗi {exc.code}: {body}")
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


@app.post("/api/summarize")
def summarize(
    req: SummarizeRequest,
    x_app_password: str | None = Header(default=None),
) -> dict[str, Any]:
    _verify_password(x_app_password)
    text = _require_ai(req.text)
    truncated = len(text) > SUMMARY_MAX_CHARS
    summary = _call_llm(SUMMARY_PROMPT, text[:SUMMARY_MAX_CHARS])
    return {"summary": summary, "truncated": truncated}


@app.post("/api/translate")
def translate(
    req: SummarizeRequest,
    x_app_password: str | None = Header(default=None),
) -> dict[str, Any]:
    """Dịch toàn văn sang tiếng Việt (chia nhỏ văn bản dài, giữ nguyên frontmatter)."""
    _verify_password(x_app_password)
    text = _require_ai(req.text)
    front, body = _split_frontmatter(text)
    parts = [_call_llm(TRANSLATE_PROMPT, chunk) for chunk in _chunk_text(body.strip(), TRANSLATE_CHUNK_CHARS)]
    translated = "\n\n".join(parts)
    if front:
        translated = front + "\n" + translated
    return {"translation": translated}


@app.get("/", response_class=HTMLResponse)
def home() -> HTMLResponse:
    index_file = STATIC_DIR / "index.html"
    if not index_file.exists():
        raise HTTPException(status_code=404, detail="Không tìm thấy giao diện static/index.html")
    return HTMLResponse(index_file.read_text(encoding="utf-8"))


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

    job = WebJob(job_id=job_id, work_dir=work_dir, out_dir=out_dir, status="running")
    with JOBS_LOCK:
        JOBS[job_id] = job

    opts = cc.ConvertOptions(
        output_format=output_format if output_format in ("md", "txt", "both") else "both",
        language=language,
        whisper_model="large-v3-turbo" if whisper_model == "large-v3-turbo-fast" else whisper_model,
        beam_size=5 if whisper_model == "large-v3-turbo" else 1,
        include_timestamps=include_timestamps,
        include_frontmatter=include_frontmatter,
        prefer_captions=prefer_captions,
        overwrite=True,
        cancel_check=job.cancel.is_set,
    )
    effective_limit = min(max(1, max_items), MAX_URLS_PER_JOB) if max_items > 0 else MAX_URLS_PER_JOB

    ev_q: queue.Queue[dict[str, Any] | None] = queue.Queue()

    def _emit(payload: dict[str, Any]) -> None:
        with JOBS_LOCK:
            job.events.append(payload)
        ev_q.put(payload)

    def _list_outputs() -> list[str]:
        return sorted([str(p.relative_to(out_dir)).replace("\\", "/") for p in out_dir.rglob("*") if p.is_file()])

    def _worker() -> None:
        try:
            _emit({"type": "job", "job_id": job_id})
            model_label = {"large-v3-turbo-fast": "Chuẩn · turbo, beam 1", "large-v3-turbo": "Kỹ · turbo, beam 5", "small": "Nháp · small, beam 1"}.get(whisper_model, whisper_model)
            _emit({"type": "log", "message": f"Đã nhận {len(inputs)} nguồn đầu vào (Chất lượng: {model_label})."})

            def _on_status(msg: str) -> None:
                _emit({"type": "log", "message": msg})

            def _on_progress(idx: int, total: int, res: cc.ConvertResult) -> None:
                status = "BỎ QUA" if res.skipped else (f"LỖI: {res.error}" if res.error else f"XONG ({res.elapsed_sec:.1f}s)")
                _emit({
                    "type": "progress",
                    "completed": idx,
                    "total": total,
                    "message": f"[{idx}/{total}] [{res.category.upper()}] {res.display_name} -> {status}",
                })

            cc.convert_batch(
                inputs,
                out_dir,
                opts,
                on_progress=_on_progress,
                max_items=effective_limit,
                on_status=_on_status,
            )
            out_files = _list_outputs()
            with JOBS_LOCK:
                job.files = out_files
                job.status = "done"
            _emit({"type": "done", "job_id": job_id, "files": out_files, "message": f"Hoàn tất! Đã tạo {len(out_files)} tệp kết quả."})
        except cc.JobCancelled:
            out_files = _list_outputs()
            with JOBS_LOCK:
                job.files = out_files
                job.status = "cancelled"
            _emit({"type": "cancelled", "job_id": job_id, "files": out_files, "message": f"Đã huỷ tiến trình. Giữ lại {len(out_files)} tệp đã xong."})
        except Exception as exc:
            with JOBS_LOCK:
                job.status = "error"
            _emit({"type": "error", "message": f"LỖI HỆ THỐNG: {cc.friendly_error_message(exc)}"})
        finally:
            ev_q.put(None)

    threading.Thread(target=_worker, daemon=True).start()

    def _event_generator():
        while True:
            try:
                item = ev_q.get(timeout=15)
                if item is None:
                    break
                yield (json.dumps(item, ensure_ascii=False) + "\n").encode("utf-8")
            except queue.Empty:
                yield (json.dumps({"type": "ping"}) + "\n").encode("utf-8")

    return StreamingResponse(
        _event_generator(),
        media_type="application/x-ndjson",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/api/jobs/{job_id}/events")
def job_events(
    job_id: str,
    since: int = 0,
    x_app_password: str | None = Header(default=None),
) -> dict[str, Any]:
    """Lấy lại tiến độ của một tiến trình (dùng khi tải lại trang)."""
    _verify_password(x_app_password)
    with JOBS_LOCK:
        job = JOBS.get(job_id)
        if not job:
            raise HTTPException(status_code=404, detail="Không tìm thấy tiến trình (có thể đã hết hạn).")
        events = job.events[max(0, since):]
        return {"status": job.status, "events": events, "next": since + len(events)}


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
        if job.status == "running":
            job.cancel.set()
        return {"status": job.status}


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
    zip_path = work_dir / f"Media2MD_{job_id}.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for f in sorted(out_dir.rglob("*")):
            if f.is_file():
                zf.write(f, arcname=str(f.relative_to(out_dir)))
    return FileResponse(path=str(zip_path), filename=f"Media2MD_{job_id}.zip", media_type="application/zip")
