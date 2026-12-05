#!/usr/bin/env python3
"""
Media2MD Studio - Core Conversion Engine (Cross-Platform: macOS, Windows, Linux Web Server)
Chuyển đổi Link Online (YouTube, Shorts, Playlist, TikTok, Facebook Reels), Video, Audio
và Tài liệu (PDF thường & PDF Scan OCR tiếng Việt, Ảnh chụp tài liệu, DOCX, XLSX, PPTX,
RTF, HTML, CSV, SRT, VTT, TXT, JSON) sang .md / .txt.
"""

from __future__ import annotations

import csv
import hashlib
import html
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
import wave
import xml.etree.ElementTree as ET
import zipfile
from dataclasses import dataclass, field
from html.parser import HTMLParser
from pathlib import Path
from typing import Callable, Iterable

if sys.platform != "win32":
    os.environ["PATH"] = "/opt/homebrew/bin:/usr/local/bin:" + os.environ.get("PATH", "")

VIDEO_EXTS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v", ".flv"}
AUDIO_EXTS = {".mp3", ".m4a", ".wav", ".aac", ".flac", ".ogg", ".opus", ".wma"}
DOC_EXTS = {
    ".pdf", ".docx", ".xlsx", ".pptx", ".rtf", ".doc",
    ".html", ".htm", ".csv", ".tsv", ".srt", ".vtt", ".txt", ".md", ".json",
}
IMAGE_DOC_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff", ".heic"}
FOLDER_SCAN_EXTS = VIDEO_EXTS | AUDIO_EXTS | DOC_EXTS
ALL_SUPPORTED_EXTS = FOLDER_SCAN_EXTS | IMAGE_DOC_EXTS

DEFAULT_WHISPER_MODEL = "large-v3-turbo"
DEFAULT_INITIAL_PROMPT = (
    "Nội dung tiếng Việt chuẩn chính tả, có dấu chấm phẩy rõ ràng. "
    "Thuật ngữ phổ biến: AI, Content, Viral, Marketing, TikTok, Facebook, YouTube, "
    "CapCut, Insight, Concept, Hook, Script, KPI, PDF, Markdown."
)

HALLUCINATION_PATTERNS = (
    re.compile(r"^các bạn hãy đăng ký kênh.*$", re.IGNORECASE),
    re.compile(r"^hãy đăng ký kênh để ủng hộ.*$", re.IGNORECASE),
    re.compile(r"^hãy subscribe cho kênh.*$", re.IGNORECASE),
    re.compile(r"^đăng ký kênh để không bỏ lỡ.*$", re.IGNORECASE),
    re.compile(r"^ghiền mì gõ.*$", re.IGNORECASE),
    re.compile(r"^la la school.*$", re.IGNORECASE),
)

SCANNER_WATERMARK_PATTERNS = (
    re.compile(r"^\s*scanned\s+(?:with|by)\s*$", re.IGNORECASE),
    re.compile(r"^\s*(?:cs\s+)?camscanner[™®]?\s*$", re.IGNORECASE),
    re.compile(r"^\s*scanned\s+(?:with|by)\s+(?:cs\s+)?(?:camscanner|tapscanner|genius\s+scan|adobe\s+scan).*$", re.IGNORECASE),
)

TESSDATA_FAST_BASE_URL = "https://github.com/tesseract-ocr/tessdata_fast/raw/main"


@dataclass
class ConvertOptions:
    output_format: str = "md"
    language: str = "vi"
    whisper_model: str = DEFAULT_WHISPER_MODEL
    include_timestamps: bool = True
    include_frontmatter: bool = True
    prefer_captions: bool = True
    initial_prompt: str = DEFAULT_INITIAL_PROMPT
    overwrite: bool = False
    cancel_check: Callable[[], bool] | None = None
    beam_size: int = 5  # 1 = nhanh (greedy), 5 = kỹ hơn
    keep_media: bool = False  # lưu âm thanh gốc + mốc thời gian để nghe lại giọng gốc


class JobCancelled(Exception):
    """Người dùng đã huỷ tiến trình."""


@dataclass
class ConvertResult:
    source: Path | str
    category: str
    outputs: list[Path] = field(default_factory=list)
    skipped: bool = False
    elapsed_sec: float = 0.0
    error: str | None = None
    preview: str = ""

    @property
    def display_name(self) -> str:
        return self.source.name if isinstance(self.source, Path) else str(self.source)


def is_url(value: str | Path) -> bool:
    s = str(value).strip().lower()
    return s.startswith("http://") or s.startswith("https://")


def sanitize_filename(name: str, max_len: int = 90) -> str:
    cleaned = re.sub(r'[\\/:*?"<>|\r\n\t]+', " ", name).strip()
    cleaned = re.sub(r"\s+", " ", cleaned).strip(" .-")
    return (cleaned or "video_online")[:max_len].strip(" .-")


def extract_youtube_id(url: str) -> str | None:
    patterns = (
        r"(?:youtube\.com/watch\?.*?v=)([A-Za-z0-9_-]{11})",
        r"(?:youtu\.be/)([A-Za-z0-9_-]{11})",
        r"(?:youtube\.com/shorts/)([A-Za-z0-9_-]{11})",
        r"(?:youtube\.com/live/)([A-Za-z0-9_-]{11})",
        r"(?:youtube\.com/embed/)([A-Za-z0-9_-]{11})",
    )
    for pat in patterns:
        m = re.search(pat, url)
        if m:
            return m.group(1)
    return None


def classify_file(path: Path) -> str:
    ext = path.suffix.lower()
    if ext in VIDEO_EXTS:
        return "video"
    if ext in AUDIO_EXTS:
        return "audio"
    if ext in DOC_EXTS or ext in IMAGE_DOC_EXTS:
        return "document"
    return "unsupported"


def format_timestamp(seconds: float) -> str:
    total = max(0, int(seconds))
    mins, secs = divmod(total, 60)
    hours, mins = divmod(mins, 60)
    return f"{hours:02d}:{mins:02d}:{secs:02d}" if hours > 0 else f"{mins:02d}:{secs:02d}"


def markdown_to_plain_text(md_text: str) -> str:
    text = re.sub(r"^---\n.*?\n---\n+", "", md_text, flags=re.S)
    text = re.sub(r"\[([^\]]+)\]\(([^)]+)\)", r"\1 (\2)", text)
    text = re.sub(r"^#{1,6}\s+", "", text, flags=re.M)
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"`([^`]+)`", r"\1", text)
    text = re.sub(r"^\|[\s:\-|]+\|\s*$", "", text, flags=re.M)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip() + "\n"


def _wrap_frontmatter(title: str, source_name: str, category: str, extra: dict[str, str] | None = None) -> str:
    lines = [
        "---",
        f'title: "{title.replace(chr(34), chr(39))}"',
        f'source_file: "{source_name.replace(chr(34), chr(39))}"',
        f'category: "{category}"',
    ]
    if extra:
        for k, v in extra.items():
            lines.append(f'{k}: "{str(v).replace(chr(34), chr(39))}"')
    lines.append("---\n")
    return "\n".join(lines) + "\n"


def _extract_docx(path: Path) -> str:
    ns = {"w": "http://schemas.openxmlformats.org/wordprocessingml/2006/main"}
    blocks: list[str] = []
    with zipfile.ZipFile(path, "r") as z:
        root = ET.fromstring(z.read("word/document.xml"))
    body = root.find("w:body", ns)
    if body is None:
        return ""
    for child in body:
        tag = child.tag.split("}")[-1]
        if tag == "p":
            style_el = child.find("./w:pPr/w:pStyle", ns)
            style = style_el.attrib.get(f"{{{ns['w']}}}val", "") if style_el is not None else ""
            line = "".join(t.text or "" for t in child.findall(".//w:t", ns)).strip()
            if not line:
                continue
            m = re.match(r"Heading(\d)", style, re.IGNORECASE)
            blocks.append(f"{'#' * min(6, int(m.group(1)) + 1)} {line}" if m else line)
        elif tag == "tbl":
            rows = []
            for tr in child.findall(".//w:tr", ns):
                cells = [
                    " ".join("".join(t.text or "" for t in p.findall(".//w:t", ns)).strip() for p in tc.findall(".//w:p", ns))
                    .strip()
                    .replace("|", "\\|")
                    for tc in tr.findall("./w:tc", ns)
                ]
                if any(cells):
                    rows.append(cells)
            if rows:
                w = max(len(r) for r in rows)
                norm = [r + [""] * (w - len(r)) for r in rows]
                tbl = ["| " + " | ".join(norm[0]) + " |", "| " + " | ".join(["---"] * w) + " |"]
                tbl.extend("| " + " | ".join(r) + " |" for r in norm[1:])
                blocks.append("\n".join(tbl))
    return "\n\n".join(blocks).strip()


def _extract_xlsx(path: Path) -> str:
    ns = {"main": "http://schemas.openxmlformats.org/spreadsheetml/2006/main"}
    sections: list[str] = []
    with zipfile.ZipFile(path, "r") as z:
        strings: list[str] = []
        if "xl/sharedStrings.xml" in z.namelist():
            sroot = ET.fromstring(z.read("xl/sharedStrings.xml"))
            strings = ["".join(t.text or "" for t in si.findall(".//main:t", ns)) for si in sroot.findall("main:si", ns)]
        wb_root = ET.fromstring(z.read("xl/workbook.xml"))
        rels_root = ET.fromstring(z.read("xl/_rels/workbook.xml.rels"))
        rid_map = {r.attrib["Id"]: r.attrib["Target"] for r in rels_root}
        for s in wb_root.findall(".//main:sheet", ns):
            name = s.attrib.get("name", "Sheet")
            rid = s.attrib.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id")
            target = "xl/" + rid_map[rid].lstrip("/")
            if target not in z.namelist():
                target = rid_map[rid].lstrip("/")
            sheet_root = ET.fromstring(z.read(target))
            rows_data: list[list[str]] = []
            for row in sheet_root.findall(".//main:sheetData/main:row", ns):
                vals: list[str] = []
                for c in row.findall("main:c", ns):
                    t = c.attrib.get("t")
                    v = c.find("main:v", ns)
                    is_el = c.find("main:is", ns)
                    val = ""
                    if t == "s" and v is not None:
                        val = strings[int(v.text)]
                    elif t == "inlineStr" and is_el is not None:
                        val = "".join(x.text or "" for x in is_el.findall(".//main:t", ns))
                    elif v is not None:
                        val = v.text or ""
                    vals.append(val.strip().replace("\n", " / ").replace("|", "\\|"))
                while vals and vals[-1] == "":
                    vals.pop()
                if any(vals):
                    rows_data.append(vals)
            if not rows_data:
                continue
            w = max(len(r) for r in rows_data)
            norm = [r + [""] * (w - len(r)) for r in rows_data]
            lines = [f"## Sheet: {name}\n", "| " + " | ".join(norm[0]) + " |", "| " + " | ".join(["---"] * w) + " |"]
            lines.extend("| " + " | ".join(r) + " |" for r in norm[1:])
            sections.append("\n".join(lines))
    return "\n\n".join(sections).strip()


def _extract_pptx(path: Path) -> str:
    ns = {"a": "http://schemas.openxmlformats.org/drawingml/2006/main"}
    sections: list[str] = []
    with zipfile.ZipFile(path, "r") as z:
        slides = sorted(
            [n for n in z.namelist() if re.match(r"ppt/slides/slide\d+\.xml$", n)],
            key=lambda x: int(re.search(r"(\d+)", x).group(1)),
        )
        for idx, sname in enumerate(slides, 1):
            root = ET.fromstring(z.read(sname))
            paras = ["".join(t.text or "" for t in p.findall(".//a:t", ns)).strip() for p in root.findall(".//a:p", ns)]
            paras = [p for p in paras if p]
            if paras:
                sections.append(f"## Slide {idx}\n\n" + "\n\n".join(paras))
    return "\n\n".join(sections).strip()


# ==============================================================================
# HỆ THỐNG ĐỌC PDF THƯỜNG + PDF SCAN (OCR ĐA NỀN TẢNG: macOS / Windows / Server)
# ==============================================================================

def _clean_scanned_page_text(raw: str) -> str:
    if not raw:
        return ""
    kept: list[str] = []
    for line in raw.splitlines():
        stripped = line.strip()
        if any(pat.match(stripped) for pat in SCANNER_WATERMARK_PATTERNS):
            continue
        kept.append(line.rstrip())
    cleaned = "\n".join(kept)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def _is_meaningful_pdf_text(text: str, has_images: bool = True) -> bool:
    cleaned = _clean_scanned_page_text(text)
    if not cleaned:
        return False
    without_pagenum = re.sub(r"^\s*(?:trang|page)?\s*\d+\s*$", "", cleaned, flags=re.IGNORECASE | re.MULTILINE)
    alnum_count = len(re.sub(r"[\W_]+", "", without_pagenum, flags=re.UNICODE))
    if not has_images:
        return alnum_count >= 1
    return alnum_count >= 25


_MACOS_VISION_SWIFT_SRC = r"""
import Foundation
import PDFKit
import Vision
import ImageIO
import CoreGraphics

struct LineItem {
    let text: String
    let minX: CGFloat
    let maxX: CGFloat
    let midY: CGFloat
    let height: CGFloat
}

func recognizeCGImage(_ cgImage: CGImage, langs: [String]) -> String {
    let req = VNRecognizeTextRequest()
    req.recognitionLevel = .accurate
    req.usesLanguageCorrection = true
    if #available(macOS 13.0, *) {
        if langs.first == "auto" {
            req.automaticallyDetectsLanguage = true
        } else {
            req.automaticallyDetectsLanguage = false
            req.recognitionLanguages = langs
        }
    } else {
        req.recognitionLanguages = langs.filter { $0 != "auto" }
    }
    let handler = VNImageRequestHandler(cgImage: cgImage, options: [:])
    do {
        try handler.perform([req])
    } catch {
        return ""
    }
    guard let results = req.results, !results.isEmpty else { return "" }

    var items: [LineItem] = []
    for obs in results {
        guard let top = obs.topCandidates(1).first else { continue }
        let s = top.string.trimmingCharacters(in: .whitespacesAndNewlines)
        if s.isEmpty { continue }
        let b = obs.boundingBox
        items.append(LineItem(text: s, minX: b.minX, maxX: b.maxX, midY: b.midY, height: b.height))
    }
    if items.isEmpty { return "" }

    items.sort { $0.midY > $1.midY }
    var lines: [[LineItem]] = []
    for item in items {
        if var lastLine = lines.last {
            let avgMidY = lastLine.map { $0.midY }.reduce(0, +) / CGFloat(lastLine.count)
            let avgH = max(0.008, lastLine.map { $0.height }.reduce(0, +) / CGFloat(lastLine.count))
            if abs(item.midY - avgMidY) <= avgH * 0.58 {
                lastLine.append(item)
                lines[lines.count - 1] = lastLine
                continue
            }
        }
        lines.append([item])
    }

    var outLines: [String] = []
    for line in lines {
        let sorted = line.sorted { $0.minX < $1.minX }
        var row = ""
        var prevMaxX: CGFloat? = nil
        for seg in sorted {
            if let px = prevMaxX {
                row += ((seg.minX - px) > 0.08) ? "    " : " "
            }
            row += seg.text
            prevMaxX = seg.maxX
        }
        outLines.append(row)
    }
    return outLines.joined(separator: "\n")
}

let args = CommandLine.arguments
guard args.count >= 4 else { exit(2) }
let mode = args[1]
let targetPath = args[2]
let langs = args[3].split(separator: ",").map { String($0) }
let fileURL = URL(fileURLWithPath: targetPath)

if mode == "image" {
    guard let src = CGImageSourceCreateWithURL(fileURL as CFURL, nil),
          let cgImg = CGImageSourceCreateImageAtIndex(src, 0, nil) else {
        exit(1)
    }
    print(recognizeCGImage(cgImg, langs: langs))
} else if mode == "pdf" {
    guard let doc = PDFDocument(url: fileURL) else { exit(1) }
    var indices: [Int] = []
    if args.count >= 5 && !args[4].isEmpty {
        indices = args[4].split(separator: ",").compactMap { Int($0) }
    } else {
        indices = Array(0..<doc.pageCount)
    }
    var outMap: [String: String] = [:]
    let scale: CGFloat = 240.0 / 72.0
    let colorSpace = CGColorSpaceCreateDeviceRGB()
    for idx in indices {
        guard idx >= 0, idx < doc.pageCount, let page = doc.page(at: idx) else { continue }
        let rect = page.bounds(for: .mediaBox)
        let w = Int(max(1, rect.width * scale))
        let h = Int(max(1, rect.height * scale))
        guard let ctx = CGContext(
            data: nil,
            width: w,
            height: h,
            bitsPerComponent: 8,
            bytesPerRow: 0,
            space: colorSpace,
            bitmapInfo: CGImageAlphaInfo.noneSkipLast.rawValue
        ) else { continue }
        ctx.setFillColor(CGColor(red: 1, green: 1, blue: 1, alpha: 1))
        ctx.fill(CGRect(x: 0, y: 0, width: w, height: h))
        ctx.saveGState()
        ctx.scaleBy(x: scale, y: scale)
        page.draw(with: .mediaBox, to: ctx)
        ctx.restoreGState()
        if let cgImg = ctx.makeImage() {
            outMap[String(idx)] = recognizeCGImage(cgImg, langs: langs)
        }
    }
    let data = try JSONSerialization.data(withJSONObject: outMap, options: [])
    if let s = String(data: data, encoding: .utf8) {
        print(s)
    }
}
"""


def _get_macos_vision_bin() -> Path | None:
    if sys.platform != "darwin":
        return None
    swiftc = shutil.which("swiftc")
    if not swiftc:
        return None
    src_hash = hashlib.sha256(_MACOS_VISION_SWIFT_SRC.encode("utf-8")).hexdigest()[:10]
    cache_dir = Path(tempfile.gettempdir()) / "media2md_ocr_bin"
    bin_path = cache_dir / f"vision_ocr_{src_hash}"
    if bin_path.is_file() and os.access(bin_path, os.X_OK):
        return bin_path
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
        mod_cache = cache_dir / "swift_mod_cache"
        mod_cache.mkdir(parents=True, exist_ok=True)
        src_path = cache_dir / f"vision_ocr_{src_hash}.swift"
        tmp_bin = cache_dir / f"vision_ocr_{src_hash}.tmp.{os.getpid()}"
        src_path.write_text(_MACOS_VISION_SWIFT_SRC, encoding="utf-8")
        subprocess.run(
            [swiftc, "-module-cache-path", str(mod_cache), "-O", str(src_path), "-o", str(tmp_bin)],
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        )
        os.chmod(tmp_bin, 0o755)
        tmp_bin.replace(bin_path)
        return bin_path
    except Exception:
        return None


def _vision_lang_arg(lang: str) -> str:
    if lang == "auto":
        return "auto,vi-VT,en-US"
    if lang == "en":
        return "en-US,vi-VT"
    return "vi-VT,en-US"


def _ocr_macos_vision_pdf(pdf_path: Path, page_indices: list[int], lang: str = "vi") -> dict[int, str]:
    bin_path = _get_macos_vision_bin()
    if not bin_path or not page_indices:
        return {}
    idx_arg = ",".join(str(i) for i in page_indices)
    try:
        res = subprocess.run(
            [str(bin_path), "pdf", str(pdf_path), _vision_lang_arg(lang), idx_arg],
            capture_output=True,
            text=True,
            check=True,
            timeout=max(60, 20 * len(page_indices)),
        )
        raw = json.loads(res.stdout.strip() or "{}")
        return {int(k): _clean_scanned_page_text(str(v)) for k, v in raw.items() if str(v).strip()}
    except Exception:
        return {}


def _ocr_macos_vision_image(img_path: Path, lang: str = "vi") -> str:
    bin_path = _get_macos_vision_bin()
    if not bin_path:
        return ""
    try:
        res = subprocess.run(
            [str(bin_path), "image", str(img_path), _vision_lang_arg(lang)],
            capture_output=True,
            text=True,
            check=True,
            timeout=45,
        )
        return _clean_scanned_page_text(res.stdout)
    except Exception:
        return ""


def _resolve_tesseract_bin() -> str | None:
    env_cmd = os.environ.get("TESSERACT_CMD", "").strip()
    if env_cmd and Path(env_cmd).is_file():
        return env_cmd
    found = shutil.which("tesseract")
    if found:
        return found
    candidates = [
        Path(r"C:\Program Files\Tesseract-OCR\tesseract.exe"),
        Path(r"C:\Program Files (x86)\Tesseract-OCR\tesseract.exe"),
    ]
    local_appdata = os.environ.get("LOCALAPPDATA", "")
    if local_appdata:
        candidates.append(Path(local_appdata) / "Programs" / "Tesseract-OCR" / "tesseract.exe")
    candidates.extend([
        Path("/opt/homebrew/bin/tesseract"),
        Path("/usr/local/bin/tesseract"),
        Path("/usr/bin/tesseract"),
    ])
    for c in candidates:
        if c.is_file():
            return str(c)
    return None


_TESS_LANGS_CACHE: dict[str, set[str]] = {}


def _get_installed_tesseract_langs(tess_bin: str) -> set[str]:
    if tess_bin in _TESS_LANGS_CACHE:
        return _TESS_LANGS_CACHE[tess_bin]
    langs: set[str] = set()
    try:
        res = subprocess.run([tess_bin, "--list-langs"], capture_output=True, text=True, timeout=10)
        out = (res.stdout or "") + "\n" + (res.stderr or "")
        for ln in out.splitlines():
            s = ln.strip()
            if s and " " not in s and ":" not in s and "/" not in s and "\\" not in s:
                langs.add(s)
    except Exception:
        pass
    _TESS_LANGS_CACHE[tess_bin] = langs
    return langs


def _ensure_cached_tessdata(codes: list[str], on_status: Callable[[str], None] | None = None) -> Path | None:
    cache_dir = Path(os.environ.get("MEDIA2MD_TESSDATA_DIR") or (Path.home() / ".cache" / "media2md" / "tessdata"))
    try:
        cache_dir.mkdir(parents=True, exist_ok=True)
    except Exception:
        cache_dir = Path(tempfile.gettempdir()) / "media2md_tessdata"
        cache_dir.mkdir(parents=True, exist_ok=True)

    sys_dirs = [
        Path("/opt/homebrew/share/tessdata"),
        Path("/usr/local/share/tessdata"),
        Path("/usr/share/tesseract-ocr/5/tessdata"),
        Path("/usr/share/tesseract-ocr/4.00/tessdata"),
        Path(r"C:\Program Files\Tesseract-OCR\tessdata"),
    ]
    for code in codes:
        dest = cache_dir / f"{code}.traineddata"
        if dest.is_file() and dest.stat().st_size > 100_000:
            continue
        copied = False
        for sdir in sys_dirs:
            cand = sdir / f"{code}.traineddata"
            if cand.is_file() and cand.stat().st_size > 100_000:
                shutil.copy2(cand, dest)
                copied = True
                break
        if copied:
            continue
        url = f"{TESSDATA_FAST_BASE_URL}/{code}.traineddata"
        if on_status:
            on_status(f"Đang tải gói ngôn ngữ OCR '{code}' (~4 MB, chỉ tải lần đầu)...")
        try:
            tmp_file = cache_dir / f"{code}.traineddata.tmp.{os.getpid()}"
            with urllib.request.urlopen(url, timeout=25) as resp, tmp_file.open("wb") as out_f:
                shutil.copyfileobj(resp, out_f)
            if tmp_file.stat().st_size > 100_000:
                tmp_file.replace(dest)
        except Exception:
            continue

    if all((cache_dir / f"{c}.traineddata").is_file() for c in codes):
        return cache_dir
    return None


def _resolve_tesseract_args(tess_bin: str, lang: str = "vi", on_status: Callable[[str], None] | None = None) -> list[str]:
    installed = _get_installed_tesseract_langs(tess_bin)
    wanted = ["eng"] if lang == "en" else ["vie", "eng"]
    if all(w in installed for w in wanted):
        return ["-l", "+".join(wanted)]
    cache_dir = _ensure_cached_tessdata(wanted, on_status=on_status)
    if cache_dir is not None:
        return ["--tessdata-dir", str(cache_dir), "-l", "+".join(wanted)]
    avail = [w for w in wanted if w in installed]
    if avail:
        return ["-l", "+".join(avail)]
    return []


def _ocr_tesseract_image(img_path: Path, lang: str = "vi", on_status: Callable[[str], None] | None = None) -> str:
    tess_bin = _resolve_tesseract_bin()
    if not tess_bin:
        return ""
    lang_args = _resolve_tesseract_args(tess_bin, lang=lang, on_status=on_status)
    cmd = [tess_bin, str(img_path), "stdout", *lang_args, "--psm", "6"]
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
    try:
        res = subprocess.run(
            cmd,
            capture_output=True,
            encoding="utf-8",
            errors="ignore",
            check=True,
            timeout=60,
            creationflags=creationflags,
        )
        return _clean_scanned_page_text(res.stdout)
    except Exception:
        return ""


def _build_windows_native_ocr_ps_script(img_path: Path, lang: str = "vi") -> str:
    win_lang = "en-US" if lang == "en" else "vi"
    escaped_path = str(img_path.resolve()).replace("'", "''")
    return (
        "[Console]::OutputEncoding = [System.Text.Encoding]::UTF8; "
        "Add-Type -AssemblyName System.Runtime.WindowsRuntime; "
        "$null = [Windows.Storage.StorageFile, Windows.Storage, ContentType = WindowsRuntime]; "
        "$null = [Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType = WindowsRuntime]; "
        "$null = [Windows.Graphics.Imaging.BitmapDecoder, Windows.Foundation, ContentType = WindowsRuntime]; "
        "$null = [Windows.Globalization.Language, Windows.Globalization, ContentType = WindowsRuntime]; "
        "$asTaskGeneric = ([System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object { "
        "$_.Name -eq 'AsTask' -and $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1' })[0]; "
        "function Await($WinRtTask, $ResultType) { "
        "$asTask = $asTaskGeneric.MakeGenericMethod($ResultType); "
        "$netTask = $asTask.Invoke($null, @($WinRtTask)); "
        "$netTask.Wait(-1) | Out-Null; return $netTask.Result }; "
        f"$file = Await ([Windows.Storage.StorageFile]::GetFileFromPathAsync('{escaped_path}')) ([Windows.Storage.StorageFile]); "
        "$stream = Await ($file.OpenAsync([Windows.Storage.FileAccessMode]::Read)) ([Windows.Storage.Streams.IRandomAccessStream]); "
        "$decoder = Await ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder]); "
        "$bitmap = Await ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap]); "
        f"$langObj = New-Object Windows.Globalization.Language('{win_lang}'); "
        "$engine = if ([Windows.Media.Ocr.OcrEngine]::IsLanguageSupported($langObj)) { "
        "[Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage($langObj) } else { "
        "[Windows.Media.Ocr.OcrEngine]::TryCreateFromUserProfileLanguages() }; "
        "if ($null -eq $engine) { exit 2 }; "
        "$ocrRes = Await ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult]); "
        "foreach ($ln in $ocrRes.Lines) { Write-Output $ln.Text }"
    )


def _ocr_windows_native_image(img_path: Path, lang: str = "vi") -> str:
    if sys.platform != "win32" and os.environ.get("MEDIA2MD_OCR_BACKEND") != "winocr":
        return ""
    ps_bin = shutil.which("powershell.exe") or shutil.which("powershell")
    if not ps_bin:
        return ""
    script = _build_windows_native_ocr_ps_script(img_path, lang=lang)
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
    try:
        res = subprocess.run(
            [ps_bin, "-NoProfile", "-NonInteractive", "-ExecutionPolicy", "Bypass", "-Command", script],
            capture_output=True,
            encoding="utf-8",
            errors="ignore",
            check=True,
            timeout=60,
            creationflags=creationflags,
        )
        return _clean_scanned_page_text(res.stdout)
    except Exception:
        return ""


def _ocr_image_file(img_path: Path, lang: str = "vi", on_status: Callable[[str], None] | None = None) -> str:
    backend_pref = os.environ.get("MEDIA2MD_OCR_BACKEND", "auto").strip().lower()

    if backend_pref in ("auto", "vision") and sys.platform == "darwin":
        txt = _ocr_macos_vision_image(img_path, lang=lang)
        if txt:
            return txt
        if backend_pref == "vision":
            return ""

    if backend_pref in ("auto", "tesseract", "win32"):
        txt = _ocr_tesseract_image(img_path, lang=lang, on_status=on_status)
        if txt:
            return txt
        if backend_pref == "tesseract":
            return ""

    if backend_pref in ("auto", "win32", "winocr"):
        txt = _ocr_windows_native_image(img_path, lang=lang)
        if txt:
            return txt

    return ""


def _extract_pdf(path: Path, lang: str = "vi", on_status: Callable[[str], None] | None = None) -> str:
    backend_pref = os.environ.get("MEDIA2MD_OCR_BACKEND", "auto").strip().lower()

    # Chiến lược 1: PyMuPDF (fitz) — chuẩn đa nền tảng (macOS, Windows, Linux Cloud Run)
    # Tự động kết hợp trích xuất chữ điện tử + render 300 DPI OCR cho các trang scan.
    try:
        try:
            import pymupdf as fitz
        except ImportError:
            import fitz  # type: ignore[no-redef]

        doc = fitz.open(str(path))
        total_pages = len(doc)
        if total_pages == 0:
            return ""

        page_texts: list[str] = []
        ocr_needed: list[int] = []
        for idx in range(total_pages):
            page = doc[idx]
            raw_txt = page.get_text("text") or ""
            cleaned = _clean_scanned_page_text(raw_txt)
            has_imgs = bool(page.get_images(full=False))
            page_texts.append(cleaned)
            if not _is_meaningful_pdf_text(cleaned, has_images=has_imgs):
                ocr_needed.append(idx)

        if ocr_needed:
            # Trên macOS: ưu tiên Apple Vision chạy batch siêu nhanh trên Neural Engine
            if backend_pref in ("auto", "vision") and sys.platform == "darwin":
                if on_status:
                    on_status(f"Phát hiện {len(ocr_needed)}/{total_pages} trang PDF scan — đang chạy Apple Vision OCR...")
                vision_map = _ocr_macos_vision_pdf(path, ocr_needed, lang=lang)
                still_missing: list[int] = []
                for idx in ocr_needed:
                    if vision_map.get(idx):
                        page_texts[idx] = vision_map[idx]
                    else:
                        still_missing.append(idx)
                ocr_needed = still_missing if backend_pref != "vision" else []

            # Trên Windows / Linux Server (hoặc fallback khi Vision bị chặn sandbox): render PNG 300 DPI + OCR
            if ocr_needed:
                mat = fitz.Matrix(300.0 / 72.0, 300.0 / 72.0)
                with tempfile.TemporaryDirectory(prefix="media2md_pdf_ocr_") as tmp_dir:
                    tmp_root = Path(tmp_dir)
                    for pos, idx in enumerate(ocr_needed, 1):
                        if on_status:
                            on_status(f"Đang OCR trang PDF scan {idx + 1}/{total_pages} ({pos}/{len(ocr_needed)})...")
                        pix = doc[idx].get_pixmap(matrix=mat, alpha=False)
                        img_file = tmp_root / f"page_{idx + 1}.png"
                        pix.save(str(img_file))
                        ocr_txt = _ocr_image_file(img_file, lang=lang, on_status=on_status)
                        if ocr_txt:
                            page_texts[idx] = ocr_txt
                        img_file.unlink(missing_ok=True)

        doc.close()
        sections = [f"## Trang {i + 1}\n\n{t}" for i, t in enumerate(page_texts) if t]
        if sections:
            return "\n\n".join(sections).strip()
    except ImportError:
        pass

    # Chiến lược 2 (khi chưa cài PyMuPDF): pypdf cho lớp text + fallback PDFKit/Vision (macOS) hoặc pdftoppm+Tesseract (Linux)
    page_texts_fallback: list[str] = []
    ocr_needed_fallback: list[int] = []
    total_fallback = 0
    try:
        from pypdf import PdfReader

        reader = PdfReader(str(path))
        total_fallback = len(reader.pages)
        for idx, p in enumerate(reader.pages):
            cleaned = _clean_scanned_page_text(p.extract_text() or "")
            page_texts_fallback.append(cleaned)
            if not _is_meaningful_pdf_text(cleaned, has_images=True):
                ocr_needed_fallback.append(idx)
        if total_fallback > 0 and not ocr_needed_fallback:
            return "\n\n".join(f"## Trang {i + 1}\n\n{t}" for i, t in enumerate(page_texts_fallback) if t).strip()
    except ImportError:
        pass

    if sys.platform == "darwin" and backend_pref in ("auto", "vision"):
        if total_fallback > 0 and ocr_needed_fallback:
            if on_status:
                on_status(f"Đang OCR {len(ocr_needed_fallback)}/{total_fallback} trang PDF scan bằng Apple Vision...")
            vision_map = _ocr_macos_vision_pdf(path, ocr_needed_fallback, lang=lang)
            for idx, txt in vision_map.items():
                if 0 <= idx < len(page_texts_fallback) and txt:
                    page_texts_fallback[idx] = txt
            sections = [f"## Trang {i + 1}\n\n{t}" for i, t in enumerate(page_texts_fallback) if t]
            if sections:
                return "\n\n".join(sections).strip()
        else:
            # Đọc toàn bộ PDF bằng Vision (khi không có cả PyMuPDF lẫn pypdf)
            bin_path = _get_macos_vision_bin()
            if bin_path:
                res = subprocess.run(
                    [str(bin_path), "pdf", str(path), _vision_lang_arg(lang), ""],
                    capture_output=True,
                    text=True,
                    timeout=180,
                )
                if res.returncode == 0 and res.stdout.strip():
                    raw_map = json.loads(res.stdout.strip())
                    ordered = sorted(((int(k), _clean_scanned_page_text(str(v))) for k, v in raw_map.items()), key=lambda x: x[0])
                    sections = [f"## Trang {i + 1}\n\n{t}" for i, t in ordered if t]
                    if sections:
                        return "\n\n".join(sections).strip()

    # Fallback Linux/Unix CLI: pdftotext -> pdftoppm + tesseract
    if shutil.which("pdftotext"):
        try:
            res = subprocess.run(["pdftotext", "-layout", str(path), "-"], capture_output=True, text=True, check=True)
            cleaned = _clean_scanned_page_text(res.stdout)
            if _is_meaningful_pdf_text(cleaned, has_images=True):
                return cleaned
        except Exception:
            pass

    if shutil.which("pdftoppm"):
        with tempfile.TemporaryDirectory(prefix="media2md_ppm_") as tmp_dir:
            prefix = Path(tmp_dir) / "page"
            subprocess.run(["pdftoppm", "-png", "-r", "300", str(path), str(prefix)], capture_output=True, check=True)
            pngs = sorted(Path(tmp_dir).glob("page*.png"))
            sections = []
            for idx, png in enumerate(pngs, 1):
                if on_status:
                    on_status(f"Đang OCR trang PDF scan {idx}/{len(pngs)}...")
                txt = _ocr_image_file(png, lang=lang, on_status=on_status)
                if txt:
                    sections.append(f"## Trang {idx}\n\n{txt}")
            if sections:
                return "\n\n".join(sections).strip()

    if page_texts_fallback and any(page_texts_fallback):
        return "\n\n".join(f"## Trang {i + 1}\n\n{t}" for i, t in enumerate(page_texts_fallback) if t).strip()

    raise RuntimeError(
        "File PDF này là bản scan (ảnh chụp không có lớp văn bản) nhưng máy chưa sẵn sàng bộ nhận diện OCR. "
        "Hãy cài thêm 'pymupdf' và 'Tesseract-OCR' (hoặc chạy lại file cài đặt của ứng dụng)."
    )


class _SimpleHTMLToMarkdown(HTMLParser):
    def __init__(self):
        super().__init__()
        self.parts: list[str] = []
        self._skip = False

    def handle_starttag(self, tag, attrs):
        t = tag.lower()
        if t in ("script", "style", "noscript"):
            self._skip = True
        elif t in ("h1", "h2", "h3", "h4", "h5", "h6"):
            self.parts.append(f"\n\n{'#' * int(t[1])} ")
        elif t in ("p", "div", "section", "article", "br"):
            self.parts.append("\n\n")
        elif t == "li":
            self.parts.append("\n- ")

    def handle_endtag(self, tag):
        t = tag.lower()
        if t in ("script", "style", "noscript"):
            self._skip = False
        elif t in ("h1", "h2", "h3", "h4", "h5", "h6", "p"):
            self.parts.append("\n\n")

    def handle_data(self, data):
        if not self._skip:
            self.parts.append(html.unescape(data))

    def get_text(self) -> str:
        raw = re.sub(r"[ \t]+\n", "\n", "".join(self.parts))
        return re.sub(r"\n{3,}", "\n\n", raw).strip()


def _extract_html(path: Path) -> str:
    p = _SimpleHTMLToMarkdown()
    p.feed(path.read_text(encoding="utf-8", errors="ignore"))
    return p.get_text()


def _extract_csv(path: Path) -> str:
    delim = "\t" if path.suffix.lower() == ".tsv" else ","
    rows = list(csv.reader(io.StringIO(path.read_text(encoding="utf-8-sig", errors="ignore")), delimiter=delim))
    rows = [[c.strip().replace("\n", " / ").replace("|", "\\|") for c in r] for r in rows if any(c.strip() for c in r)]
    if not rows:
        return ""
    w = max(len(r) for r in rows)
    norm = [r + [""] * (w - len(r)) for r in rows]
    lines = ["| " + " | ".join(norm[0]) + " |", "| " + " | ".join(["---"] * w) + " |"]
    lines.extend("| " + " | ".join(r) + " |" for r in norm[1:])
    return "\n".join(lines)


def _extract_subtitle(path: Path) -> str:
    lines = []
    for ln in path.read_text(encoding="utf-8-sig", errors="ignore").splitlines():
        s = ln.strip()
        if not s or s.upper() == "WEBVTT" or s.isdigit() or "-->" in s:
            continue
        s = re.sub(r"<[^>]+>", "", s)
        if s:
            lines.append(s)
    return "\n\n".join(" ".join(lines[i : i + 5]) for i in range(0, len(lines), 5))


def _extract_rtf_or_doc(path: Path) -> str:
    if sys.platform == "darwin" and Path("/usr/bin/textutil").is_file():
        res = subprocess.run(["/usr/bin/textutil", "-convert", "txt", "-stdout", str(path)], capture_output=True, text=True, check=True)
        return res.stdout.strip()
    if path.suffix.lower() == ".rtf":
        raw = path.read_text(encoding="utf-8", errors="ignore")
        txt = re.sub(r"\\par[d]?\b", "\n", raw)
        txt = re.sub(r"\\'[0-9a-fA-F]{2}", "", txt)
        txt = re.sub(r"\\[a-zA-Z]+-?\d*\s?", "", txt)
        txt = txt.replace("{", "").replace("}", "")
        return re.sub(r"\n{3,}", "\n\n", txt).strip()
    return path.read_text(encoding="utf-8-sig", errors="ignore").strip()


def _extract_document_body(
    path: Path,
    lang: str = "vi",
    on_status: Callable[[str], None] | None = None,
) -> str:
    ext = path.suffix.lower()
    if ext == ".docx":
        return _extract_docx(path)
    if ext == ".xlsx":
        return _extract_xlsx(path)
    if ext == ".pptx":
        return _extract_pptx(path)
    if ext == ".pdf":
        return _extract_pdf(path, lang=lang, on_status=on_status)
    if ext in IMAGE_DOC_EXTS:
        if on_status:
            on_status(f"Đang nhận diện chữ (OCR) từ ảnh {path.name}...")
        txt = _ocr_image_file(path, lang=lang, on_status=on_status)
        if not txt:
            raise RuntimeError(f"Không nhận diện được văn bản từ ảnh '{path.name}' (ảnh trống hoặc thiếu công cụ OCR).")
        return txt
    if ext in (".rtf", ".doc"):
        return _extract_rtf_or_doc(path)
    if ext in (".html", ".htm"):
        return _extract_html(path)
    if ext in (".csv", ".tsv"):
        return _extract_csv(path)
    if ext in (".srt", ".vtt"):
        return _extract_subtitle(path)
    if ext == ".json":
        obj = json.loads(path.read_text(encoding="utf-8", errors="ignore"))
        return "```json\n" + json.dumps(obj, ensure_ascii=False, indent=2) + "\n```"
    return path.read_text(encoding="utf-8-sig", errors="ignore").strip()


def _resolve_ffmpeg_bin() -> str:
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return "ffmpeg"


def _extract_audio_wav(media_path: Path, wav_path: Path) -> float:
    creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
    subprocess.run(
        [_resolve_ffmpeg_bin(), "-y", "-i", str(media_path), "-vn", "-acodec", "pcm_s16le", "-ar", "16000", "-ac", "1", "-loglevel", "error", str(wav_path)],
        check=True,
        creationflags=creationflags,
    )
    try:
        with wave.open(str(wav_path), "rb") as wf:
            return wf.getnframes() / float(wf.getframerate() or 16000)
    except Exception:
        return 0.0


def _map_mlx_whisper_model(model_name: str) -> str:
    if "/" in model_name:
        return model_name
    m = model_name.lower().strip()
    mapping = {
        "large-v3-turbo": "mlx-community/whisper-large-v3-turbo",
        "whisper-large-v3-turbo": "mlx-community/whisper-large-v3-turbo",
        "large-v3": "mlx-community/whisper-large-v3-mlx",
        "medium": "mlx-community/whisper-medium-mlx",
        "small": "mlx-community/whisper-small-mlx",
        "base": "mlx-community/whisper-base-mlx",
    }
    return mapping.get(m, f"mlx-community/whisper-{m}")


def _map_faster_whisper_model(model_name: str) -> str:
    m = model_name.lower()
    for key in ("large-v3-turbo", "large-v3", "medium", "small", "base"):
        if key in m:
            return key
    return "large-v3-turbo" if "turbo" in m else model_name


def _format_segments_markdown(segments: list[tuple[float, str]], include_timestamps: bool) -> str:
    paras, buf = [], []
    for _, txt in segments:
        clean = re.sub(r"\s+", " ", txt).strip()
        if not clean:
            continue
        buf.append(clean)
        if len(buf) >= 5:
            paras.append(" ".join(buf))
            buf = []
    if buf:
        paras.append(" ".join(buf))
    body = "## Nội dung chuyển đổi\n\n" + "\n\n".join(paras)
    if include_timestamps and segments:
        ts_lines = [f"- **[{format_timestamp(s)}]** {' '.join(t.split())}" for s, t in segments if t.strip()]
        body += "\n\n## Chi tiết theo mốc thời gian\n\n" + "\n".join(ts_lines)
    return body


_FASTER_WHISPER_CACHE: dict[str, object] = {}


def _fmt_eta(sec: float) -> str:
    sec = max(0, int(sec))
    if sec < 60:
        return f"{max(sec, 5)} giây"
    m, s_ = divmod(sec, 60)
    if m < 60:
        return f"{m} phút" + (f" {s_} giây" if m < 5 and s_ else "")
    h, m = divmod(m, 60)
    return f"{h} giờ {m} phút"


def _transcribe_media(
    path: Path,
    options: ConvertOptions,
    on_status: Callable[[str], None] | None = None,
) -> tuple[str, dict[str, str]]:
    with tempfile.TemporaryDirectory(prefix="media2md_") as tmp:
        wav_path = Path(tmp) / "audio.wav"
        if on_status:
            on_status("Đang lấy phần âm thanh...")
        duration = _extract_audio_wav(path, wav_path)
        raw_segments: list[tuple[float, str]] = []
        fallback_text = ""
        used_engine = options.whisper_model
        detected_lang = None
        seg_ends: list[float] = []
        try:
            import mlx_whisper

            mlx_repo = _map_mlx_whisper_model(options.whisper_model)
            used_engine = mlx_repo
            if on_status:
                on_status(f"Đang chuyển giọng nói thành chữ ({mlx_repo})...")
            kwargs = {"path_or_hf_repo": mlx_repo, "condition_on_previous_text": False, "no_speech_threshold": 0.6, "verbose": False}
            if options.language and options.language != "auto":
                kwargs["language"] = options.language
            if options.initial_prompt:
                kwargs["initial_prompt"] = options.initial_prompt
            result = mlx_whisper.transcribe(str(wav_path), **kwargs)
            raw_segments = [(float(seg.get("start", 0.0)), (seg.get("text") or "").strip()) for seg in (result.get("segments") or [])]
            seg_ends = [float(seg.get("end", seg.get("start", 0.0))) for seg in (result.get("segments") or [])]
            fallback_text = (result.get("text") or "").strip()
        except ImportError:
            from faster_whisper import WhisperModel

            fw_name = _map_faster_whisper_model(options.whisper_model)
            used_engine = f"faster-whisper ({fw_name})"
            model = _FASTER_WHISPER_CACHE.get(fw_name)
            if model is None:
                if on_status:
                    on_status("Đang khởi động bộ nhận giọng nói (lượt đầu sau khi máy chủ khởi động sẽ lâu hơn)...")
                model = WhisperModel(fw_name, device="auto", compute_type="int8")
                _FASTER_WHISPER_CACHE[fw_name] = model
            if on_status:
                on_status(f"Đang chuyển giọng nói thành chữ (dài {format_timestamp(duration)})...")
            fw_kwargs = {"condition_on_previous_text": False, "vad_filter": True, "beam_size": max(1, int(options.beam_size))}
            if options.language and options.language != "auto":
                fw_kwargs["language"] = options.language
            if options.initial_prompt:
                fw_kwargs["initial_prompt"] = options.initial_prompt
            segs, fw_info = model.transcribe(str(wav_path), **fw_kwargs)
            detected_lang = getattr(fw_info, "language", None)
            raw_segments = []
            t_start = time.time()
            last_report = 0.0
            for s in segs:
                if options.cancel_check and options.cancel_check():
                    raise JobCancelled("Đã huỷ theo yêu cầu.")
                raw_segments.append((float(s.start), (s.text or "").strip()))
                seg_ends.append(float(s.end))
                now = time.time()
                if on_status and duration > 0 and now - last_report >= 3:
                    last_report = now
                    done = min(float(s.end), duration)
                    pct = int(done / duration * 100)
                    elapsed = now - t_start
                    eta = ""
                    if done > 0 and elapsed > 5 and pct < 99:
                        remain = elapsed / done * (duration - done)
                        eta = f" · còn khoảng {_fmt_eta(remain)}"
                    on_status(f"Đang chép lời: {pct}% ({format_timestamp(done)}/{format_timestamp(duration)}){eta}")

    clean_segments = [(s, t) for s, t in raw_segments if t and not any(p.match(t) for p in HALLUCINATION_PATTERNS)]
    body = _format_segments_markdown(clean_segments, options.include_timestamps) if clean_segments else f"## Nội dung chuyển đổi\n\n{fallback_text}"
    meta = {"duration": format_timestamp(duration) if duration > 0 else "N/A", "model": used_engine, "language": detected_lang if options.language == "auto" and detected_lang else options.language}
    if options.keep_media:
        timed = []
        for i, (st, txt) in enumerate(raw_segments):
            if txt and not any(p.match(txt) for p in HALLUCINATION_PATTERNS):
                en = seg_ends[i] if i < len(seg_ends) else st
                timed.append({"s": round(st, 2), "e": round(max(en, st), 2), "t": " ".join(txt.split())})
        meta["_segments"] = timed  # không ghi vào frontmatter, dùng cho chế độ nghe giọng gốc
        meta["_duration_sec"] = duration
    return body, meta


def _save_media_sidecar(media_src: Path, output_dir: Path, stem: str, segments: list[dict], duration: float) -> None:
    """Lưu âm thanh gốc (AAC 64kbps, 1 kênh) + mốc thời gian vào thư mục ẩn .media cạnh kết quả."""
    if not segments:
        return
    media_dir = output_dir / ".media"
    media_dir.mkdir(parents=True, exist_ok=True)
    audio_out = media_dir / f"{stem}.m4a"
    try:
        subprocess.run(
            [_resolve_ffmpeg_bin(), "-y", "-i", str(media_src), "-vn", "-ac", "1", "-c:a", "aac", "-b:a", "64k",
             "-movflags", "+faststart", "-loglevel", "error", str(audio_out)],
            check=True, capture_output=True, timeout=3600,
        )
    except Exception:
        audio_out.unlink(missing_ok=True)
        return
    (media_dir / f"{stem}.json").write_text(
        json.dumps({"audio": audio_out.name, "duration": duration, "segments": segments}, ensure_ascii=False), encoding="utf-8")


def _fetch_youtube_captions(video_id: str, language: str) -> tuple[list[tuple[float, str]], str] | None:
    try:
        from youtube_transcript_api import YouTubeTranscriptApi
    except ImportError:
        return None
    lang_order = ["vi", "en"] if language == "vi" else ([language, "en", "vi"] if language != "auto" else ["vi", "en"])
    try:
        fetched = YouTubeTranscriptApi().fetch(video_id, languages=lang_order)
        segs = [(float(getattr(i, "start", 0.0)), str(getattr(i, "text", "")).strip()) for i in fetched]
        segs = [(s, t) for s, t in segs if t]
        if segs:
            return segs, getattr(fetched, "language_code", lang_order[0])
    except Exception:
        pass
    return None


def _extract_url_metadata(url: str) -> dict[str, str]:
    import yt_dlp

    with yt_dlp.YoutubeDL({"quiet": True, "no_warnings": True, "skip_download": True, "noplaylist": True}) as ydl:
        info = ydl.extract_info(url, download=False)
    duration = float(info.get("duration") or 0.0)
    return {
        "title": str(info.get("title") or info.get("id") or "video_online"),
        "uploader": str(info.get("uploader") or info.get("channel") or info.get("creator") or "Unknown"),
        "platform": str(info.get("extractor_key") or info.get("extractor") or "Online"),
        "duration": format_timestamp(duration) if duration > 0 else "N/A",
        "webpage_url": str(info.get("webpage_url") or url),
    }


def _download_url_audio(url: str, tmp_dir: Path) -> Path:
    import yt_dlp

    ydl_opts = {"quiet": True, "no_warnings": True, "noplaylist": True, "format": "bestaudio/best", "outtmpl": str(tmp_dir / "media.%(ext)s")}
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        ydl.download([url])
    files = sorted([p for p in tmp_dir.iterdir() if p.is_file()])
    if not files:
        raise RuntimeError("yt-dlp không tải được luồng âm thanh từ đường dẫn này.")
    return files[0]


def is_channel_or_playlist_url(url: str) -> bool:
    u = url.strip().lower()
    if "list=" in u or "/playlist" in u:
        return True
    if "youtube.com/" in u and (any(k in u for k in ("/@", "/channel/", "/c/", "/user/", "/videos", "/streams")) or u.rstrip("/").endswith("/shorts")):
        return True
    if "tiktok.com/@" in u and "/video/" not in u and "/photo/" not in u:
        return True
    if any(d in u for d in ("facebook.com/", "fb.watch/", "instagram.com/")) and any(u.rstrip("/").endswith(s) for s in ("/reels", "/videos", "/reel")):
        return True
    return False


def _collect_flat_entries(obj: object, out: list[str], seen: set[str], max_items: int) -> None:
    if not isinstance(obj, dict):
        return
    for entry in obj.get("entries") or []:
        if max_items > 0 and len(out) >= max_items:
            return
        if not entry or not isinstance(entry, dict):
            continue
        if entry.get("entries"):
            _collect_flat_entries(entry, out, seen, max_items)
            continue
        u = entry.get("webpage_url") or entry.get("url")
        if u:
            u_str = str(u)
            if not u_str.startswith("http") and entry.get("id"):
                u_str = f"https://www.youtube.com/watch?v={entry['id']}"
            if u_str.startswith("http") and u_str not in seen:
                seen.add(u_str)
                out.append(u_str)


def fetch_channel_links(url: str, max_items: int = 0) -> list[str]:
    import yt_dlp

    ydl_opts: dict[str, object] = {"extract_flat": "in_playlist", "quiet": True, "no_warnings": True, "ignoreerrors": True}
    if max_items > 0:
        ydl_opts["playlistend"] = max_items
    with yt_dlp.YoutubeDL(ydl_opts) as ydl:
        info = ydl.extract_info(url.strip(), download=False)
    urls: list[str] = []
    _collect_flat_entries(info, urls, set(), max_items)
    return urls or [str(info.get("webpage_url") or url.strip()) if isinstance(info, dict) else url.strip()]


def expand_url_items(url: str, max_items: int = 0) -> list[str]:
    if not is_channel_or_playlist_url(url):
        return [url]
    try:
        return fetch_channel_links(url, max_items=max_items)
    except Exception:
        return [url]


def convert_file(
    source_path: Path,
    output_dir: Path,
    options: ConvertOptions | None = None,
    on_status: Callable[[str], None] | None = None,
) -> ConvertResult:
    opts = options or ConvertOptions()
    t0 = time.time()
    cat = classify_file(source_path)
    if cat == "unsupported":
        return ConvertResult(source=source_path, category=cat, error=f"Định dạng chưa hỗ trợ: {source_path.suffix}")
    output_dir.mkdir(parents=True, exist_ok=True)
    stem = source_path.stem.strip()
    want_md, want_txt = opts.output_format in ("md", "both"), opts.output_format in ("txt", "both")
    md_path, txt_path = output_dir / f"{stem}.md", output_dir / f"{stem}.txt"
    expected = ([md_path] if want_md else []) + ([txt_path] if want_txt else [])
    if not opts.overwrite and all(p.exists() and p.stat().st_size > 0 for p in expected):
        return ConvertResult(source=source_path, category=cat, outputs=expected, skipped=True, elapsed_sec=time.time() - t0)
    try:
        if cat in ("video", "audio"):
            body, extra_meta = _transcribe_media(source_path, opts, on_status=on_status)
            segs, dur = extra_meta.pop("_segments", None), extra_meta.pop("_duration_sec", 0)
            if segs:
                if on_status:
                    on_status("Đang lưu âm thanh gốc để nghe lại...")
                _save_media_sidecar(source_path, output_dir, stem, segs, dur)
        else:
            if on_status:
                on_status(f"Đang trích xuất tài liệu {source_path.name}...")
            body, extra_meta = _extract_document_body(source_path, lang=opts.language, on_status=on_status), {}
        md_doc = (_wrap_frontmatter(stem, source_path.name, cat, extra_meta) if opts.include_frontmatter else "") + f"# {stem}\n\n{body}\n"
        written: list[Path] = []
        if want_md:
            md_path.write_text(md_doc, encoding="utf-8")
            written.append(md_path)
        if want_txt:
            txt_path.write_text(markdown_to_plain_text(md_doc), encoding="utf-8")
            written.append(txt_path)
        return ConvertResult(source=source_path, category=cat, outputs=written, elapsed_sec=time.time() - t0, preview=md_doc[:1200])
    except Exception as exc:
        return ConvertResult(source=source_path, category=cat, elapsed_sec=time.time() - t0, error=str(exc))


def friendly_error_message(exc: Exception) -> str:
    msg = str(exc)
    low = msg.lower()
    if "sign in to confirm" in low or "not a bot" in low:
        return "YouTube đang chặn IP máy chủ cloud ở video này (yêu cầu xác minh không phải bot). Anh hãy thử lại bằng app trên máy tính cá nhân."
    if "private video" in low or "login required" in low or "cookies" in low:
        return "Video đang ở chế độ riêng tư hoặc yêu cầu đăng nhập nên máy chủ không tải được."
    if "video unavailable" in low or "does not exist" in low or "404" in low:
        return "Link video không tồn tại hoặc đã bị tác giả xoá/ẩn."
    if "http error 403" in low or "forbidden" in low:
        return "Nền tảng nguồn từ chối truy cập (403). Anh thử lại sau hoặc dùng bản app trên máy tính."
    if "unsupported url" in low:
        return "Đường dẫn này chưa được hỗ trợ tải tự động. Hãy kiểm tra lại link gốc của video."
    if "no space left" in low:
        return "Bộ nhớ tạm của máy chủ đang đầy, anh vui lòng thử lại với file nhỏ hơn."
    return msg


def convert_url(
    url: str,
    output_dir: Path,
    options: ConvertOptions | None = None,
    on_status: Callable[[str], None] | None = None,
) -> ConvertResult:
    opts = options or ConvertOptions()
    t0 = time.time()
    clean_url = url.strip()
    output_dir.mkdir(parents=True, exist_ok=True)
    try:
        if on_status:
            on_status("Đang lấy thông tin video từ link...")
        meta = _extract_url_metadata(clean_url)
        stem = sanitize_filename(f"[{meta['platform']}] {meta['title']}")
        want_md, want_txt = opts.output_format in ("md", "both"), opts.output_format in ("txt", "both")
        md_path, txt_path = output_dir / f"{stem}.md", output_dir / f"{stem}.txt"
        expected = ([md_path] if want_md else []) + ([txt_path] if want_txt else [])
        if not opts.overwrite and all(p.exists() and p.stat().st_size > 0 for p in expected):
            return ConvertResult(source=clean_url, category="url", outputs=expected, skipped=True, elapsed_sec=time.time() - t0)

        body, method = "", "faster-whisper"
        yt_id = extract_youtube_id(clean_url)
        if yt_id and opts.prefer_captions:
            if on_status:
                on_status("Đang kiểm tra phụ đề có sẵn trên YouTube...")
            cap_res = _fetch_youtube_captions(yt_id, opts.language)
            if cap_res:
                segs, cap_lang = cap_res
                body = _format_segments_markdown(segs, opts.include_timestamps)
                method = f"youtube-captions ({cap_lang})"
        if not body:
            with tempfile.TemporaryDirectory(prefix="media2md_url_") as tmp:
                if on_status:
                    on_status(f"Đang tải âm thanh từ {meta['platform']}...")
                audio_file = _download_url_audio(clean_url, Path(tmp))
                body, wmeta = _transcribe_media(audio_file, opts, on_status=on_status)
                segs, dur = wmeta.pop("_segments", None), wmeta.pop("_duration_sec", 0)
                if segs:
                    if on_status:
                        on_status("Đang lưu âm thanh gốc để nghe lại...")
                    _save_media_sidecar(audio_file, output_dir, stem, segs, dur)
                if meta["duration"] == "N/A" and wmeta.get("duration"):
                    meta["duration"] = wmeta["duration"]
                method = f"yt-dlp + {wmeta.get('model', opts.whisper_model)}"

        extra = {"source_url": meta["webpage_url"], "platform": meta["platform"], "uploader": meta["uploader"], "duration": meta["duration"], "method": method}
        md_doc = (_wrap_frontmatter(meta["title"], meta["webpage_url"], "url", extra) if opts.include_frontmatter else "")
        md_doc += f"# {meta['title']}\n\n> Nguồn: {meta['webpage_url']} ({meta['platform']} | Kênh: {meta['uploader']} | Thời lượng: {meta['duration']})\n\n{body}\n"

        written: list[Path] = []
        if want_md:
            md_path.write_text(md_doc, encoding="utf-8")
            written.append(md_path)
        if want_txt:
            txt_path.write_text(markdown_to_plain_text(md_doc), encoding="utf-8")
            written.append(txt_path)
        return ConvertResult(source=clean_url, category="url", outputs=written, elapsed_sec=time.time() - t0, preview=md_doc[:1200])
    except Exception as exc:
        return ConvertResult(source=clean_url, category="url", elapsed_sec=time.time() - t0, error=friendly_error_message(exc))


def convert_batch(
    paths: Iterable[Path | str],
    output_root: Path,
    options: ConvertOptions | None = None,
    on_progress: Callable[[int, int, ConvertResult], None] | None = None,
    max_items: int = 0,
    on_status: Callable[[str], None] | None = None,
) -> list[ConvertResult]:
    opts = options or ConvertOptions()
    jobs: list[tuple[str, Path | str, Path]] = []
    for item in paths:
        raw = str(item).strip()
        if not raw:
            continue
        if is_url(raw):
            for sub_url in expand_url_items(raw, max_items=max_items):
                jobs.append(("url", sub_url, output_root / "Online_Videos"))
            continue
        p = Path(raw).expanduser().resolve()
        if p.is_file() and classify_file(p) != "unsupported":
            jobs.append(("file", p, output_root))
        elif p.is_dir():
            for child in sorted(p.rglob("*")):
                if child.is_file() and not child.name.startswith(".") and child.suffix.lower() in FOLDER_SCAN_EXTS:
                    jobs.append(("file", child, output_root / p.name / child.parent.relative_to(p)))

    results: list[ConvertResult] = []
    total = len(jobs)
    for idx, (kind, src, out_dir) in enumerate(jobs, 1):
        if opts.cancel_check and opts.cancel_check():
            raise JobCancelled("Đã huỷ theo yêu cầu.")
        if on_status:
            on_status(f"[{idx}/{total}] Bắt đầu xử lý: {src if kind == 'url' else Path(src).name}")
        res = (
            convert_url(str(src), out_dir, opts, on_status=on_status)
            if kind == "url"
            else convert_file(Path(src), out_dir, opts, on_status=on_status)
        )
        results.append(res)
        if on_progress:
            on_progress(idx, total, res)
        if opts.cancel_check and opts.cancel_check():
            raise JobCancelled("Đã huỷ theo yêu cầu.")
    return results


if __name__ == "__main__":
    import argparse

    if hasattr(sys.stdout, "reconfigure"):
        try:
            sys.stdout.reconfigure(encoding="utf-8", errors="replace")
            sys.stderr.reconfigure(encoding="utf-8", errors="replace")
        except Exception:
            pass

    parser = argparse.ArgumentParser(description="Media2MD Studio CLI - Chuyển Video, Audio, Tài liệu (kể cả PDF Scan OCR) & Link/Kênh Online sang MD/TXT")
    parser.add_argument("inputs", nargs="+", help="Đường dẫn file, thư mục hoặc link video/kênh YouTube, TikTok, Reels")
    parser.add_argument("-o", "--output", default="./_converted_output", help="Thư mục lưu kết quả")
    parser.add_argument("-f", "--format", choices=["md", "txt", "both"], default="md", help="Định dạng đầu ra")
    parser.add_argument("-l", "--lang", default="vi", help="Ngôn ngữ nhận diện giọng nói / OCR (vi, en, auto)")
    parser.add_argument("--model", default=DEFAULT_WHISPER_MODEL, help="Model Whisper cho Video/Audio")
    parser.add_argument("--no-timestamps", action="store_true", help="Không kèm mốc thời gian với Video/Audio")
    parser.add_argument("--no-frontmatter", action="store_true", help="Không chèn YAML frontmatter ở đầu file .md")
    parser.add_argument("--no-captions", action="store_true", help="Bỏ qua phụ đề có sẵn của YouTube, luôn dùng Whisper")
    parser.add_argument("--list-links", action="store_true", help="Chỉ quét và liệt kê toàn bộ link video từ kênh/playlist")
    parser.add_argument("--max-items", type=int, default=0, help="Giới hạn số video tối đa khi quét kênh (0 = tất cả)")
    parser.add_argument("--force", action="store_true", help="Ghi đè file kết quả đã có")
    args = parser.parse_args()

    if args.list_links:
        total_found = 0
        for raw_url in args.inputs:
            try:
                links = fetch_channel_links(raw_url, max_items=args.max_items)
                for link in links:
                    print(f"LINK\t{link}", flush=True)
                    total_found += 1
            except Exception as exc:
                print(f"ERR\t{exc}", flush=True)
        print(f"DONE\t{total_found}", flush=True)
        raise SystemExit(0)

    opts = ConvertOptions(
        output_format=args.format,
        language=args.lang,
        whisper_model=args.model,
        include_timestamps=not args.no_timestamps,
        include_frontmatter=not args.no_frontmatter,
        prefer_captions=not args.no_captions,
        overwrite=args.force,
    )

    def _status_cli(msg: str) -> None:
        print(f"  -> {msg}", flush=True)

    def _log_cli(i: int, total: int, r: ConvertResult) -> None:
        status = "BỎ QUA" if r.skipped else ("LỖI: " + r.error if r.error else f"XONG ({r.elapsed_sec:.1f}s)")
        print(f"[{i}/{total}] [{r.category.upper()}] {r.display_name} -> {status}", flush=True)

    convert_batch(
        args.inputs,
        Path(args.output).expanduser().resolve(),
        opts,
        on_progress=_log_cli,
        max_items=args.max_items,
        on_status=_status_cli,
    )
