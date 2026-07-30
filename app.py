"""
Backend OCR — Unlimited-OCR (local).
Reproduction fidèle du space akhaliq/Unlimited-OCR.
Endpoints : /run_ocr (streaming), /explode_pdf, GET / (index.html)
Utilise FastAPI pour l'exposition des endpoints en local.
"""

import subprocess, sys, os, tempfile, json, glob, re
from typing import Iterator


# ──────────────────────────────────────────────────────────────────────────────
# Dependency installer — uses the SAME python interpreter as this script.
# Tries uv first, falls back to ensurepip + pip.
# ──────────────────────────────────────────────────────────────────────────────
_REQUIRED_PKGS = [
    "transformers==4.57.1",
    "gradio>=6.0.0",
    "accelerate",
    "Pillow",
    "numpy",
    "PyMuPDF",
    "fastapi",
    "addict",
    "matplotlib",
    "einops",
    "easydict",
]


def _install_pkgs(pkgs: list[str]) -> bool:
    """Install packages using uv or pip, always via sys.executable."""
    r = subprocess.run(
        ["uv", "pip", "install", "--quiet", "--python", sys.executable] + pkgs,
        capture_output=True, text=True
    )
    if r.returncode == 0:
        return True
    subprocess.run(
        [sys.executable, "-m", "ensurepip", "--default-pip"],
        capture_output=True
    )
    r = subprocess.run(
        [sys.executable, "-m", "pip", "install", "--quiet", "--no-cache-dir"] + pkgs,
        capture_output=True, text=True
    )
    return r.returncode == 0


print("Installing runtime dependencies...")
_install_pkgs(_REQUIRED_PKGS)
print("Runtime deps installed.")

# ── Install PyTorch with CUDA support for RTX 5090 (cu128) ───────────────────
print("Installing PyTorch with CUDA 12.8 support...")
r = subprocess.run(
    ["uv", "pip", "install", "--quiet", "--python", sys.executable,
     "torch==2.10.0+cu128", "torchvision==0.25.0+cu128",
     "--index-url", "https://download.pytorch.org/whl/cu128"],
    capture_output=True, text=True
)
if r.returncode != 0:
    print("[WARNING] cu128 install failed, trying CPU torch...")
    _install_pkgs(["torch==2.10.0", "torchvision==0.25.0"])

print("PyTorch installed.")

# ── Now safe to import ────────────────────────────────────────────────────────
import torch
from transformers import AutoModel, AutoTokenizer
from fastapi import FastAPI
from fastapi.responses import StreamingResponse, HTMLResponse
from starlette.requests import Request

MODEL_NAME = "baidu/Unlimited-OCR"


def _get_device():
    """Return 'cuda:0' if available, else 'cpu'."""
    if torch.cuda.is_available():
        return "cuda:0"
    print("[WARNING] CUDA not available — falling back to CPU")
    return "cpu"


DEVICE = _get_device()

print("Loading tokenizer...")
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)
print("Loading model...")
model = (
    AutoModel.from_pretrained(
        MODEL_NAME,
        trust_remote_code=True,
        use_safetensors=True,
        torch_dtype=torch.bfloat16 if DEVICE.startswith("cuda") else torch.float32,
    )
    .eval()
    .to(DEVICE)
)
print(f"Model ready on {DEVICE}.")

app = FastAPI()


# ── PDF helper — CPU only ─────────────────────────────────────────────────────
def pdf_to_images(pdf_path: str, dpi: int = 200) -> list[str]:
    """Convert every page of a PDF to a PNG. Returns list of file paths."""
    import fitz

    doc = fitz.open(pdf_path)
    tmp_dir = tempfile.mkdtemp(prefix="pdf_ocr_")
    mat = fitz.Matrix(dpi / 72, dpi / 72)
    paths = []
    for i, page in enumerate(doc):
        out = os.path.join(tmp_dir, f"page_{i + 1:04d}.png")
        page.get_pixmap(matrix=mat).save(out)
        paths.append(out)
    doc.close()
    return paths


def _collect_output(out_dir: str) -> str:
    """Read ALL text content written by model.infer()."""
    texts = []

    # 1. Read every file in out_dir (txt, md, or any text file)
    for pattern in ["*.txt", "*.md", "*"]:
        for fpath in glob.glob(os.path.join(out_dir, pattern)):
            if os.path.isfile(fpath):
                try:
                    with open(fpath, "r", encoding="utf-8") as f:
                        content = f.read().strip()
                        if content:
                            texts.append(content)
                except UnicodeDecodeError:
                    try:
                        with open(fpath, "r", encoding="latin-1") as f:
                            content = f.read().strip()
                            if content:
                                texts.append(content)
                    except Exception:
                        pass

    # 2. Also check for subdirectories (model may write to a subfolder)
    for subdir in os.listdir(out_dir) if os.path.isdir(out_dir) else []:
        subdir_path = os.path.join(out_dir, subdir)
        if os.path.isdir(subdir_path):
            for fpath in glob.glob(os.path.join(subdir_path, "*")):
                if os.path.isfile(fpath):
                    try:
                        with open(fpath, "r", encoding="utf-8") as f:
                            content = f.read().strip()
                            if content:
                                texts.append(content)
                    except UnicodeDecodeError:
                        try:
                            with open(fpath, "r", encoding="latin-1") as f:
                                content = f.read().strip()
                                if content:
                                    texts.append(content)
                        except Exception:
                            pass

    return "\n\n".join(texts).strip()


def _clean_ocr_text(text: str) -> str:
    """Clean common OCR artifacts from Unlimited-OCR output."""
    # Strip binary blobs (JPEG/PNG/EXIF headers and non-printable sequences)
    # NOTE: the regex must NOT contain an empty alternative () — that would match everywhere
    text = re.sub(r'(\xef\xbf|\xff\xd8\xff|ÿØÿà).*', '', text, flags=re.DOTALL)
    # Fix trademark/registered symbols: \( ^{®} \) → ®
    text = re.sub(r'\\\(\s*\^\{\s*®\s*\}\\?\s*\)', '®', text)
    text = re.sub(r'\\\(.*?®.*?\\\)', '®', text)
    # Remove [Non-Text] markers and image references
    text = re.sub(r'\[Non-Text\]\n?', '', text)
    text = re.sub(r'!\[.*?\]\(images/[^)]+\)\n?', '', text)
    # Remove page separators (backend-generated, not needed in output)
    text = re.sub(r'^── PAGE \d+ / \d+ ──\s*$', '', text, flags=re.MULTILINE)
    # Remove duplicate lines globally (preserve first occurrence order)
    lines = text.split('\n')
    seen = set()
    deduped = []
    for line in lines:
        stripped = line.strip()
        if not stripped:
            deduped.append(line)
            continue
        if stripped in seen:
            continue
        seen.add(stripped)
        deduped.append(line)
    text = '\n'.join(deduped)
    # Normalize whitespace
    text = re.sub(r'[ \t]+', ' ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()


# ── Helper to read bytes from either an UploadFile or a file path string ───────
async def _read_file_bytes(field_value):
    """Read bytes from either an UploadFile (async) or a str path."""
    if isinstance(field_value, str):
        # Starlette sometimes returns the filename as a string when the multipart
        # form is parsed without file content. Read it directly from disk.
        with open(field_value, "rb") as f:
            return f.read()
    else:
        return await field_value.read()


# ── OCR generator (reusable logic) ───────────────────────────────────────────
def _ocr_generator(image_path: str, mode: str, prompt: str, ngram_enabled: bool = True) -> Iterator[str]:
    """Run inference and yield the final result."""
    out_dir = tempfile.mkdtemp(prefix="ocr_out_")

    if mode == "gundam":
        base_size, image_size, crop_mode, ngram_window = 1024, 640, True, 128
    else:
        base_size, image_size, crop_mode, ngram_window = 1024, 1024, False, 128

    _no_repeat_ngram_size = 0 if not ngram_enabled else 35

    _infer_kwargs = dict(
        prompt=f"<image>{prompt}",
        image_file=image_path,
        output_path=out_dir,
        base_size=base_size,
        image_size=image_size,
        crop_mode=crop_mode,
        max_length=32768,
        no_repeat_ngram_size=_no_repeat_ngram_size,
        ngram_window=ngram_window,
        save_results=True,
    )

    # Run inference and capture stdout (the model prints OCR results there)
    import io, contextlib, sys as _sys
    try:
        captured = io.StringIO()
        with contextlib.redirect_stdout(captured):
            model.infer(tokenizer, **_infer_kwargs)
        stdout_output = captured.getvalue()
    except Exception as e:
        yield json.dumps({"text": f"ERROR: {e}", "done": True}) + "\n"
        return

    # Collect from output directory first (primary source — files written by the model)
    full_text = _collect_output(out_dir)

    # Fallback to stdout only if file collection returned nothing
    if not full_text and stdout_output:
        raw_lines = []
        for line in stdout_output.split('\n'):
            line = line.strip()
            if not line or line.startswith('<|det|>') or line.startswith('==============='):
                continue
            m = re.search(r'</det\|>(.*?)(?:<|$)', line, re.DOTALL)
            if m:
                t = m.group(1).strip()
                if t:
                    raw_lines.append(t)
        full_text = '\n'.join(raw_lines).strip()

    files_in_dir = []
    try:
        files_in_dir = os.listdir(out_dir) if os.path.isdir(out_dir) else []
    except Exception:
        pass

    if not full_text:
        yield json.dumps({"text": f"(no text detected)\nout_dir contents: {files_in_dir}", "done": True}) + "\n"
    else:
        full_text = _clean_ocr_text(full_text)
        yield json.dumps({"text": full_text, "done": True}) + "\n"


# ── Endpoints — use raw Request to avoid FastAPI validation 422s ───────────────
@app.post("/run_ocr")
async def run_ocr(request: Request):
    """Stream OCR output for a single image. Accepts multipart form data."""
    form = await request.form()
    image_field = form["image_path"]
    mode = form.get("mode", "gundam")
    prompt = form.get("prompt", "document parsing.")
    ngram_enabled = form.get("ngram_enabled", "true").lower() not in ("false", "0", "off")

    # Save uploaded file to temp, then stream OCR
    tmp_path = tempfile.mktemp(suffix=".png")
    content = await _read_file_bytes(image_field)
    with open(tmp_path, "wb") as f:
        f.write(content)

    return StreamingResponse(
        _ocr_generator(tmp_path, mode, prompt, ngram_enabled=ngram_enabled),
        media_type="application/x-ndjson",
    )


@app.post("/explode_pdf")
async def explode_pdf(request: Request):
    """Convert a PDF into per-page image paths (CPU only)."""
    form = await request.form()
    pdf_field = form["pdf_file"]

    tmp_path = tempfile.mktemp(suffix=".pdf")
    content = await _read_file_bytes(pdf_field)
    with open(tmp_path, "wb") as f:
        f.write(content)

    pages = pdf_to_images(tmp_path, dpi=200)
    return {"pages": [{"path": p, "orig_name": os.path.basename(p)} for p in pages]}


@app.get("/")
async def homepage():
    html_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "index.html")
    with open(html_path, "r", encoding="utf-8") as f:
        return HTMLResponse(content=f.read())


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=7860)
