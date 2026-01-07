import json
import os
import shutil
import logging
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter
from typing import Any, Dict, List, Optional, Tuple

import cv2
import numpy as np
import pytesseract
import typer
from PIL import Image
from pytesseract import Output
from concurrent.futures import ProcessPoolExecutor, as_completed

app = typer.Typer(add_completion=False)

logging.basicConfig(
    level=os.environ.get("OCR_POC_LOG_LEVEL", "INFO"),
    format="%(asctime)s %(levelname)s %(message)s",
)
logger = logging.getLogger("ocr_poc")

IMG_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".bmp", ".tif", ".tiff"}


def safe_imread(path: Path) -> np.ndarray:
    """
    Cross-platform robust image read.

    - On Windows, cv2.imread may fail for non-ASCII paths; fallback uses
      reading bytes + cv2.imdecode.
    - On macOS/Linux, cv2.imread usually works; fallback still works.

    Returns BGR image.
    """
    try:
        img = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if img is not None:
            return img
    except Exception:
        pass

    # Fallback: read raw bytes (works well on Windows with non-ASCII paths)
    data = np.fromfile(str(path), dtype=np.uint8)
    img = cv2.imdecode(data, cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError(f"Failed to read image: {path}")
    return img


def safe_imwrite(path: Path, img: np.ndarray) -> None:
    """
    Cross-platform robust image write.

    Try cv2.imwrite first; fallback to cv2.imencode + writing bytes.
    """
    try:
        ok = cv2.imwrite(str(path), img)
        if ok:
            return
    except Exception:
        pass

    ext = path.suffix.lower() or ".png"
    ok, buf = cv2.imencode(ext, img)
    if not ok:
        raise ValueError(f"Failed to encode image for saving: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(buf.tobytes())


@app.command()
def doctor():
    """
    Print runtime diagnostics (tesseract availability, versions).
    """
    import platform
    cmd = shutil.which("tesseract")
    info = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "tesseract_in_path": bool(cmd),
        "tesseract_path": cmd,
    }
    # Try to read tesseract version (best-effort)
    if cmd:
        try:
            import subprocess as _sp
            r = _sp.run([cmd, "--version"], capture_output=True, text=True)
            info["tesseract_version"] = (r.stdout.splitlines()[0] if r.stdout else "").strip()
        except Exception:
            info["tesseract_version"] = None
    typer.echo(json.dumps(info, ensure_ascii=False, indent=2))




def to_blocks(data: Dict[str, Any], min_conf: float) -> List[Dict[str, Any]]:
    """
    Convert pytesseract.image_to_data(..., output_type=Output.DICT) to blocks.

    - min_conf is 0~100, consistent with tesseract conf output.
    """
    blocks: List[Dict[str, Any]] = []
    texts = data.get("text", []) or []
    n = len(texts)
    for i in range(n):
        txt = (texts[i] or "").strip()
        if not txt:
            continue

        conf_list = data.get("conf", ["-1"]) or ["-1"]
        conf = _safe_float(conf_list[i] if i < len(conf_list) else "-1", -1.0)
        if conf >= 0 and conf < float(min_conf):
            continue

        def _get_int(key: str) -> int:
            arr = data.get(key, [0]) or [0]
            try:
                return int(arr[i] if i < len(arr) else 0)
            except Exception:
                return 0

        x = _get_int("left")
        y = _get_int("top")
        w = _get_int("width")
        h = _get_int("height")

        blocks.append(
            {
                "text": txt,
                "bbox": [x, y, x + w, y + h],
                "conf": round(conf / 100.0, 4) if conf >= 0 else None,
            }
        )

    blocks.sort(key=lambda b: (b["bbox"][1], b["bbox"][0]))
    return blocks
def preprocess(
    bgr: np.ndarray,
    max_side: int = 1600,
    denoise: bool = True,
    binarize: str = "otsu",  # "none" | "otsu" | "adaptive"
) -> np.ndarray:
    """
    Practical CPU preprocessing for OCR.

    Returns a single-channel image (grayscale or binary).
    """
    h, w = bgr.shape[:2]
    if max_side and max(h, w) > max_side:
        scale = max_side / float(max(h, w))
        bgr = cv2.resize(bgr, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)

    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)

    if denoise:
        gray = cv2.fastNlMeansDenoising(gray, None, h=12, templateWindowSize=7, searchWindowSize=21)

    if binarize == "otsu":
        gray = cv2.GaussianBlur(gray, (3, 3), 0)
        _, bw = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        return bw
    if binarize == "adaptive":
        bw = cv2.adaptiveThreshold(
            gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C, cv2.THRESH_BINARY, 31, 10
        )
        return bw

    return gray


def to_pil(img: np.ndarray) -> Image.Image:
    if img.ndim == 2:
        return Image.fromarray(img)
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb)


def _safe_float(x: Any, default: float = -1.0) -> float:
    try:
        return float(x)
    except Exception:
        return default


@dataclass
class OcrOptions:
    lang: str = "eng+chi_sim"
    psm: int = 3
    oem: int = 3
    min_conf: float = 40.0


def _make_diag(code: str, message: str, *, detail: Optional[str] = None, hint: Optional[str] = None) -> Dict[str, Any]:
    d: Dict[str, Any] = {"code": code, "message": message}
    if detail:
        d["detail"] = detail
    if hint:
        d["hint"] = hint
    return d


def _resolve_tesseract_cmd(tesseract_cmd: Optional[str]) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
    """
    Resolve tesseract.exe path and return (cmd_path, diag_if_missing).
    """
    if tesseract_cmd:
        p = Path(tesseract_cmd)
        if p.exists():
            return str(p), None
        return None, _make_diag(
            "TESSERACT_CMD_NOT_FOUND",
            "Provided --tesseract-cmd does not exist.",
            detail=str(p),
            hint="Ensure the path points to tesseract.exe, or omit this option after adding it to PATH.",
        )

    cmd = shutil.which("tesseract")
    if cmd:
        return cmd, None

    return None, _make_diag(
        "TESSERACT_NOT_FOUND",
        "tesseract executable not found in PATH.",
        hint="Install Tesseract-OCR (Windows) and add it to PATH, or pass --tesseract-cmd.",
    )



def _resolve_tessdata_dir(
    tessdata_mode: str,
    tessdata_dir: Optional[str],
) -> Tuple[Optional[str], Optional[Dict[str, Any]]]:
    """
    Resolve tessdata directory for selecting traineddata variants.

    - tessdata_mode: "default" | "fast" | "best"
    - tessdata_dir: directory containing *.traineddata (e.g. a tessdata_fast folder)

    If mode is "fast"/"best" and tessdata_dir is not provided, we will try an env var:
      OCR_POC_TESSDATA_FAST_DIR / OCR_POC_TESSDATA_BEST_DIR
    If still missing, return a diagnostic and fall back to system/default tessdata.
    """
    mode = (tessdata_mode or "default").strip().lower()
    if mode not in ("default", "fast", "best"):
        return None, _make_diag(
            "TESSDATA_MODE_INVALID",
            "Invalid tessdata mode.",
            detail=str(tessdata_mode),
            hint='Use --tessdata-mode "default" | "fast" | "best".',
        )

    if mode == "default":
        return tessdata_dir, None

    # fast/best
    if tessdata_dir:
        return tessdata_dir, None

    env_key = "OCR_POC_TESSDATA_FAST_DIR" if mode == "fast" else "OCR_POC_TESSDATA_BEST_DIR"
    env_val = os.environ.get(env_key)
    if env_val:
        return env_val, None

    return None, _make_diag(
        "TESSDATA_DIR_REQUIRED",
        f'tessdata_mode="{mode}" requires a tessdata directory.',
        hint=f'Pass --tessdata-dir /path/to/tessdata_{mode} (folder containing .traineddata), or set {env_key}.',
    )



# ----------------------------
# Tesseract in-process (optional)
# ----------------------------

_TESSEROCR_CACHE: Dict[str, Any] = {}

def _tesserocr_cache_key(lang: str, psm: int, oem: int, tessdata_dir: Optional[str]) -> str:
    return "|".join([
        (lang or "").strip(),
        f"psm={psm}",
        f"oem={oem}",
        f"tessdata_dir={(tessdata_dir or '').strip()}",
    ])

def _get_tesserocr_api(lang: str, psm: int, oem: int, tessdata_dir: Optional[str]):
    """
    Create or reuse a tesserocr PyTessBaseAPI instance.

    This avoids spawning `tesseract` subprocess and can keep traineddata loaded in memory
    within the same process, which is important for fair benchmarking (warmup then measure).
    """
    key = _tesserocr_cache_key(lang, psm, oem, tessdata_dir)
    if key in _TESSEROCR_CACHE:
        return _TESSEROCR_CACHE[key]

    try:
        import tesserocr  # type: ignore
        from tesserocr import PyTessBaseAPI  # type: ignore
    except Exception as e:
        raise ImportError("tesserocr is not installed") from e

    kwargs: Dict[str, Any] = {}
    # `path` expects the tessdata directory containing *.traineddata.
    if tessdata_dir:
        kwargs["path"] = tessdata_dir

    # Some versions accept oem/psm in ctor; keep compatibility
    try:
        api = PyTessBaseAPI(lang=lang, oem=oem, psm=psm, **kwargs)
    except TypeError:
        api = PyTessBaseAPI(lang=lang, **kwargs)
        # set psm/oem if setters exist
        try:
            api.SetPageSegMode(psm)
        except Exception:
            pass

    _TESSEROCR_CACHE[key] = api
    return api

def _tsv_to_blocks(tsv_text: str, min_conf: float) -> List[Dict[str, Any]]:
    """
    Parse TSV produced by Tesseract (GetTSVText / tesseract --psm ... tsv)
    into blocks similar to pytesseract.image_to_data.
    """
    blocks: List[Dict[str, Any]] = []
    if not tsv_text:
        return blocks
    lines = [ln for ln in tsv_text.splitlines() if ln.strip()]
    if not lines:
        return blocks
    # first line is header
    for ln in lines[1:]:
        parts = ln.split("\t")
        if len(parts) < 12:
            continue
        try:
            level = int(parts[0])
            left = int(float(parts[6]))
            top = int(float(parts[7]))
            width = int(float(parts[8]))
            height = int(float(parts[9]))
            conf = float(parts[10])  # 0~100 or -1
            text = parts[11].strip()
        except Exception:
            continue
        # level 5 is word in typical TSV; still accept any with text
        if not text:
            continue
        if conf >= 0 and conf < float(min_conf):
            continue
        blocks.append({
            "text": text,
            "bbox": [left, top, left + width, top + height],
            "conf": round(conf / 100.0, 4) if conf >= 0 else None,
        })
    blocks.sort(key=lambda b: (b["bbox"][1], b["bbox"][0]))
    return blocks


def _classify_tesseract_error(err: str) -> str:
    low = err.lower()
    if "error opening data file" in low or "failed to load language" in low or "could not initialize tesseract" in low:
        return "LANG_DATA_MISSING"
    if "image too large" in low:
        return "IMAGE_TOO_LARGE"
    return "TESSERACT_ERROR"


def ocr_one(
    image_path: str,
    out_json_path: str,
    engine: str,
    tesseract_impl: str,
    tesseract_cmd: Optional[str],
    tessdata_prefix: Optional[str],
    tessdata_mode: str,
    tessdata_dir: Optional[str],
    opt: OcrOptions,
    max_side: int,
    denoise: bool,
    binarize: str,
    debug_save_preprocessed: bool,
    paddle_lang: str,
    paddle_model_preset: str,
    paddle_use_doc_orientation_classify: bool,
    paddle_use_doc_unwarping: bool,
    paddle_use_textline_orientation: bool,
) -> Dict[str, Any]:
    t0 = perf_counter()
    p = Path(image_path)

    # Prepare base result early so we can always write JSON even on failure
    result: Dict[str, Any] = {
        "file": str(p),
        "meta": {},
        "timing_ms": {},
        "engine": {
            "name": (engine or "tesseract"),
            "min_conf": opt.min_conf,
            "max_side": max_side,
            # The following fields are engine-specific and filled per-engine.
        },
        "blocks": [],
        "text": "",
        "errors": [],
        "diagnostics": [],
    }

    try:
        if not p.exists():
            raise FileNotFoundError(str(p))

        engine_norm = (engine or "tesseract").strip().lower()
        if engine_norm not in ("tesseract", "paddleocr"):
            result["errors"].append(_make_diag("ENGINE_INVALID", "Invalid engine.", detail=str(engine)))
            return result

        # Read image once for meta (PaddleOCR may still decode internally when using predict(path))
        t_read0 = perf_counter()
        bgr = safe_imread(p)
        t_read1 = perf_counter()
        read_ms = int((t_read1 - t_read0) * 1000)
        logger.info("stage_timing stage=read file=%s ms=%d", str(p), read_ms)

        result["meta"] = {
            "path": str(p),
            "width": int(bgr.shape[1]),
            "height": int(bgr.shape[0]),
        }

        preprocess_ms = 0
        debug_save_ms = 0
        ocr_ms = 0
        post_ms = 0

        if engine_norm == "tesseract":
            # engine metadata
            result["engine"].update({
                "name": "tesseract",
                "lang": opt.lang,
                "psm": opt.psm,
                "oem": opt.oem,
                "tesseract_impl": (tesseract_impl or "cli"),
                "binarize": binarize,
                "denoise": denoise,
                "tessdata_mode": tessdata_mode,
                "tessdata_dir": tessdata_dir,
            })

            resolved_cmd, diag = _resolve_tesseract_cmd(tesseract_cmd)
            if diag:
                result["diagnostics"].append(diag)
            if resolved_cmd:
                pytesseract.pytesseract.tesseract_cmd = resolved_cmd

            if tessdata_prefix:
                os.environ["TESSDATA_PREFIX"] = tessdata_prefix

            resolved_tessdata_dir, tess_diag = _resolve_tessdata_dir(tessdata_mode, tessdata_dir)
            if tess_diag:
                result["diagnostics"].append(tess_diag)

            # Preprocess for Tesseract
            t_pre0 = perf_counter()
            proc = preprocess(bgr, max_side=max_side, denoise=denoise, binarize=binarize)
            t_pre1 = perf_counter()
            preprocess_ms = int((t_pre1 - t_pre0) * 1000)
            logger.info("stage_timing stage=preprocess file=%s ms=%d", str(p), preprocess_ms)

            if debug_save_preprocessed:
                t_dbg0 = perf_counter()
                dbg_path = Path(out_json_path).with_suffix(".pre.png")
                safe_imwrite(dbg_path, proc)
                t_dbg1 = perf_counter()
                debug_save_ms = int((t_dbg1 - t_dbg0) * 1000)
                logger.info("stage_timing stage=debug_save file=%s ms=%d", str(p), debug_save_ms)

            # If tesseract missing, skip OCR
            if not resolved_cmd:
                t1 = perf_counter()
                total_ms = int((t1 - t0) * 1000)
                result["timing_ms"] = {
                    "total": total_ms,
                    "read": read_ms,
                    "preprocess": preprocess_ms,
                    "debug_save": debug_save_ms,
                    "ocr": 0,
                    "postprocess": 0,
                }
                logger.warning("ocr_skipped file=%s reason=tesseract_unavailable", str(p))
                result["errors"].append(_make_diag("OCR_SKIPPED", "OCR skipped because tesseract is unavailable."))
                return result

            # OCR (Tesseract)
            t_impl = (tesseract_impl or "cli").strip().lower()
            if t_impl not in ("cli", "api"):
                result["diagnostics"].append(_make_diag(
                    "TESSERACT_IMPL_INVALID",
                    "Invalid tesseract implementation.",
                    detail=str(tesseract_impl),
                    hint='Use --tesseract-impl "cli" or "api".',
                ))
                t_impl = "cli"

            # Convert preprocessed image to PIL once
            pil = to_pil(proc)

            to0 = perf_counter()

            data_blocks: List[Dict[str, Any]] = []

            if t_impl == "api":
                # In-process OCR via tesserocr (keeps traineddata loaded in memory within this process)
                try:
                    api = _get_tesserocr_api(opt.lang, opt.psm, opt.oem, resolved_tessdata_dir)
                    api.SetImage(pil)
                    api.Recognize()
                    tsv = api.GetTSVText(0)
                    data_blocks = _tsv_to_blocks(tsv, min_conf=opt.min_conf)
                except ImportError as e:
                    result["diagnostics"].append(_make_diag(
                        "TESSEROCR_NOT_INSTALLED",
                        "tesserocr is not installed; falling back to CLI tesseract.",
                        detail=repr(e),
                        hint="Install: pip install tesserocr (requires Tesseract installed).",
                    ))
                    t_impl = "cli"
                except Exception as e:
                    result["diagnostics"].append(_make_diag(
                        "TESSEROCR_FAILED",
                        "tesserocr OCR failed; falling back to CLI tesseract.",
                        detail=repr(e),
                    ))
                    t_impl = "cli"

            if t_impl == "cli":
                config = f"--oem {opt.oem} --psm {opt.psm}"
                if resolved_tessdata_dir:
                    config += f" --tessdata-dir \"{resolved_tessdata_dir}\""
                data = pytesseract.image_to_data(pil, lang=opt.lang, config=config, output_type=Output.DICT)
                data_blocks = to_blocks(data, min_conf=opt.min_conf)

            to1 = perf_counter()
            ocr_ms = int((to1 - to0) * 1000)
            logger.info("stage_timing stage=ocr file=%s ms=%d", str(p), ocr_ms)

            # Post-process tokens (already filtered/sorted)
            tp0 = perf_counter()
            blocks = data_blocks
            tp1 = perf_counter()
            post_ms = int((tp1 - tp0) * 1000)
            logger.info("stage_timing stage=postprocess file=%s ms=%d", str(p), post_ms)

            # Record final impl actually used
            result["engine"]["tesseract_impl"] = t_impl

            result["blocks"] = blocks
            result["text"] = "\n".join([b["text"] for b in blocks])

        else:
            # PaddleOCR
            result["engine"].update({
                "name": "paddleocr",
                "lang": paddle_lang,
                "model_preset": paddle_model_preset,
                "use_doc_orientation_classify": bool(paddle_use_doc_orientation_classify),
                "use_doc_unwarping": bool(paddle_use_doc_unwarping),
                "use_textline_orientation": bool(paddle_use_textline_orientation),
            })

            # No external preprocess by default (PaddleOCR has its own). Still allow debug_save_preprocessed to dump original.
            if debug_save_preprocessed:
                t_dbg0 = perf_counter()
                dbg_path = Path(out_json_path).with_suffix(".pre.png")
                safe_imwrite(dbg_path, bgr)
                t_dbg1 = perf_counter()
                debug_save_ms = int((t_dbg1 - t_dbg0) * 1000)
                logger.info("stage_timing stage=debug_save file=%s ms=%d", str(p), debug_save_ms)

            # OCR (PaddleOCR)
            to0 = perf_counter()
            try:
                pipeline = _get_paddleocr_pipeline(
                    paddle_lang,
                    paddle_model_preset,
                    paddle_use_doc_orientation_classify,
                    paddle_use_doc_unwarping,
                    paddle_use_textline_orientation,
                )
            except ImportError as e:
                result["errors"].append(_make_diag(
                    "PADDLEOCR_NOT_INSTALLED",
                    "PaddleOCR is not installed.",
                    detail=repr(e),
                    hint='Install: pip install paddlepaddle && pip install "paddleocr[all]"',
                ))
                t1 = perf_counter()
                total_ms = int((t1 - t0) * 1000)
                result["timing_ms"] = {
                    "total": total_ms,
                    "read": read_ms,
                    "preprocess": preprocess_ms,
                    "debug_save": debug_save_ms,
                    "ocr": 0,
                    "postprocess": 0,
                }
                return result

            blocks_raw, diags = _paddle_ocr_call(pipeline, str(p), bgr)
            to1 = perf_counter()
            ocr_ms = int((to1 - to0) * 1000)
            logger.info("stage_timing stage=ocr file=%s ms=%d", str(p), ocr_ms)
            result["diagnostics"].extend(diags)

            # Post-process: filter by min_conf (0~100 semantics), and sort by bbox y/x
            tp0 = perf_counter()
            blocks: List[Dict[str, Any]] = []
            for b in blocks_raw:
                conf = float(b.get("conf", 0.0))
                if conf * 100.0 < float(opt.min_conf):
                    continue
                bbox = b.get("bbox")
                blocks.append({
                    "text": str(b.get("text", "")),
                    "conf": conf,
                    "bbox": bbox,
                })
            def _sort_key(bb):
                bbox = bb.get("bbox")
                if not bbox:
                    return (10**9, 10**9)
                return (int(bbox[1]), int(bbox[0]))
            blocks.sort(key=_sort_key)
            tp1 = perf_counter()
            post_ms = int((tp1 - tp0) * 1000)
            logger.info("stage_timing stage=postprocess file=%s ms=%d", str(p), post_ms)

            result["blocks"] = blocks
            result["text"] = "\n".join([b["text"] for b in blocks if b.get("text")])

        # Total timing (write timed in finally)
        t1 = perf_counter()
        total_ms = int((t1 - t0) * 1000)
        result["timing_ms"] = {
            "total": total_ms,
            "read": read_ms,
            "preprocess": preprocess_ms,
            "debug_save": debug_save_ms,
            "ocr": ocr_ms,
            "postprocess": post_ms,
        }


    except Exception as e:
        result["errors"].append(_make_diag("UNEXPECTED_ERROR", "Unexpected error.", detail=repr(e)))
    finally:
        t1 = perf_counter()
        # ensure timings exist even on failure
        if not result.get("timing_ms"):
            result["timing_ms"] = {"total": int((t1 - t0) * 1000)}

        tw0 = perf_counter()
        _write_json(out_json_path, result)
        tw1 = perf_counter()
        write_ms = int((tw1 - tw0) * 1000)
        logger.info("stage_timing stage=write file=%s ms=%d", str(p), write_ms)

    return result



# ---------------------------
# PaddleOCR (optional engine)
# ---------------------------

_PADDLE_PIPELINE_CACHE: Dict[str, Any] = {}

def _paddle_cache_key(
    lang: str,
    model_preset: str,
    use_doc_orientation_classify: bool,
    use_doc_unwarping: bool,
    use_textline_orientation: bool,
) -> str:
    return "|".join([
        (lang or "").strip(),
        (model_preset or "").strip().lower(),
        "doc_ori=" + str(bool(use_doc_orientation_classify)),
        "unwarp=" + str(bool(use_doc_unwarping)),
        "textline_ori=" + str(bool(use_textline_orientation)),
    ])

def _get_paddleocr_pipeline(
    lang: str,
    model_preset: str,
    use_doc_orientation_classify: bool,
    use_doc_unwarping: bool,
    use_textline_orientation: bool,
):
    """
    Lazily create & cache PaddleOCR pipeline.

    PaddleOCR 3.x quick start suggests:
      ocr = PaddleOCR(use_doc_orientation_classify=False, use_doc_unwarping=False, use_textline_orientation=False)
      result = ocr.predict("./img.png")

    We try to pass `lang=` when supported; otherwise we fallback without it for compatibility.
    """
    key = _paddle_cache_key(lang, model_preset, use_doc_orientation_classify, use_doc_unwarping, use_textline_orientation)
    if key in _PADDLE_PIPELINE_CACHE:
        return _PADDLE_PIPELINE_CACHE[key]

    try:
        from paddleocr import PaddleOCR  # type: ignore
    except Exception as e:
        raise ImportError("paddleocr is not installed") from e

    kwargs: Dict[str, Any] = {
        "use_doc_orientation_classify": bool(use_doc_orientation_classify),
        "use_doc_unwarping": bool(use_doc_unwarping),
        "use_textline_orientation": bool(use_textline_orientation),
    }

    preset = (model_preset or "server").strip().lower()
    if preset == "mobile":
        # From PaddleOCR docs quick start examples.
        kwargs["text_detection_model_name"] = "PP-OCRv5_mobile_det"
        kwargs["text_recognition_model_name"] = "PP-OCRv5_mobile_rec"
    elif preset not in ("server", "default"):
        # allow custom strings but keep it in metadata only
        preset = "server"

    # Some PaddleOCR versions accept `lang=`, some may not.
    try:
        pipeline = PaddleOCR(lang=lang, **kwargs)
    except TypeError:
        pipeline = PaddleOCR(**kwargs)

    _PADDLE_PIPELINE_CACHE[key] = pipeline
    return pipeline


def _paddle_to_blocks(res_dict: Dict[str, Any], min_conf_0_100: float) -> List[Dict[str, Any]]:
    """
    Convert PaddleOCR 3.x 'res' dict to blocks:
      - rec_texts: list[str]
      - rec_scores: numpy array/list[float] in 0~1
      - rec_boxes: numpy array of boxes (often N x 4) OR
      - rec_polys: numpy array of polys (N x 4 x 2)
    """
    blocks: List[Dict[str, Any]] = []
    rec_texts = res_dict.get("rec_texts") or []
    rec_scores = res_dict.get("rec_scores") or []
    rec_boxes = res_dict.get("rec_boxes")
    rec_polys = res_dict.get("rec_polys") or res_dict.get("dt_polys")

    # normalize scores to list
    try:
        if hasattr(rec_scores, "tolist"):
            rec_scores_list = rec_scores.tolist()
        else:
            rec_scores_list = list(rec_scores)
    except Exception:
        rec_scores_list = [0.0 for _ in range(len(rec_texts))]

    def _bbox_from_poly(poly) -> Optional[Tuple[int, int, int, int]]:
        try:
            xs = [float(pt[0]) for pt in poly]
            ys = [float(pt[1]) for pt in poly]
            return (int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys)))
        except Exception:
            return None

    def _bbox_from_box(row) -> Optional[Tuple[int, int, int, int]]:
        try:
            if hasattr(row, "tolist"):
                row = row.tolist()
            row = list(row)
            if len(row) == 4:
                x0, y0, x1, y1 = row
                return (int(x0), int(y0), int(x1), int(y1))
            if len(row) == 8:
                pts = [(row[0], row[1]), (row[2], row[3]), (row[4], row[5]), (row[6], row[7])]
                return _bbox_from_poly(pts)
        except Exception:
            return None
        return None

    # prefer rec_boxes if shape matches
    if rec_boxes is not None:
        try:
            rows = rec_boxes.tolist() if hasattr(rec_boxes, "tolist") else list(rec_boxes)
            for i, text in enumerate(rec_texts):
                if not text:
                    continue
                score = float(rec_scores_list[i]) if i < len(rec_scores_list) else 0.0
                if score * 100.0 < float(min_conf_0_100):
                    continue
                bbox = _bbox_from_box(rows[i]) if i < len(rows) else None
                blocks.append({"text": str(text), "conf": score, "bbox": bbox})
            return blocks
        except Exception:
            # fallback to polys below
            pass

    # fallback to polys
    if rec_polys is not None:
        try:
            polys = rec_polys.tolist() if hasattr(rec_polys, "tolist") else list(rec_polys)
            for i, text in enumerate(rec_texts):
                if not text:
                    continue
                score = float(rec_scores_list[i]) if i < len(rec_scores_list) else 0.0
                if score * 100.0 < float(min_conf_0_100):
                    continue
                poly = polys[i] if i < len(polys) else None
                bbox = _bbox_from_poly(poly) if poly is not None else None
                blocks.append({"text": str(text), "conf": score, "bbox": bbox})
        except Exception:
            pass

    return blocks


def _paddle_ocr_call(pipeline, image_path: str, bgr_img) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """
    Execute PaddleOCR and return (blocks, diagnostics).
    Supports PaddleOCR 3.x (predict) and older APIs (ocr).
    """
    diags: List[Dict[str, Any]] = []
    blocks: List[Dict[str, Any]] = []

    # PaddleOCR 3.x: pipeline.predict(path) -> list[Result]
    if hasattr(pipeline, "predict"):
        try:
            outputs = pipeline.predict(image_path)
            for out in outputs:
                # PaddleOCR 3.x returns a list of result objects. Different versions expose
                # the payload differently (e.g. .json, .res, dict, or to_dict()).
                res: Any = None
                payload: Any = None
            
                # 1) dict-like
                if isinstance(out, dict):
                    payload = out
                else:
                    # 2) `.json` attribute is documented as the dict form of prediction results
                    #    (same as save_to_json()).
                    if hasattr(out, 'json'):
                        try:
                            payload = getattr(out, 'json')
                            if callable(payload):
                                payload = payload()
                        except Exception:
                            payload = None
            
                    # 3) `.res` is used by some builds
                    if payload is None and hasattr(out, 'res'):
                        try:
                            payload = getattr(out, 'res')
                        except Exception:
                            payload = None
            
                    # 4) `.to_dict()` (best effort)
                    if payload is None and hasattr(out, 'to_dict'):
                        try:
                            payload = out.to_dict()
                        except Exception:
                            payload = None
            
                # Some versions return JSON string
                if isinstance(payload, str):
                    try:
                        payload = json.loads(payload)
                    except Exception:
                        payload = None
            
                # Normalize: some payloads are {'res': {...}}
                if isinstance(payload, dict) and isinstance(payload.get('res'), dict):
                    res = payload.get('res')
                elif isinstance(payload, dict):
                    res = payload
                else:
                    res = None
            
                if not isinstance(res, dict):
                    continue
            
                blocks.extend(_paddle_to_blocks(res, min_conf_0_100=0.0))  # filter later
        except Exception as e:
            diags.append(_make_diag("PADDLEOCR_PREDICT_FAILED", "PaddleOCR predict failed.", detail=repr(e)))
        return blocks, diags

    # Older PaddleOCR: ocr.ocr(img, cls=...) -> list
    if hasattr(pipeline, "ocr"):
        try:
            # many examples pass cv2.imread (BGR)
            outputs = pipeline.ocr(bgr_img, cls=False)  # cls False for speed; orientation handled elsewhere
            # outputs is usually: [ [ [points], (text, conf) ], ... ] OR [page][line]
            # Normalize to lines
            if outputs and isinstance(outputs, list) and len(outputs) == 1 and isinstance(outputs[0], list):
                lines = outputs[0]
            else:
                lines = outputs
            for line in (lines or []):
                try:
                    pts = line[0]
                    txt_conf = line[1]
                    text = txt_conf[0]
                    conf = float(txt_conf[1])
                    # pts is 4 points
                    xs = [float(p[0]) for p in pts]
                    ys = [float(p[1]) for p in pts]
                    bbox = (int(min(xs)), int(min(ys)), int(max(xs)), int(max(ys)))
                    blocks.append({"text": str(text), "conf": conf, "bbox": bbox})
                except Exception:
                    continue
        except Exception as e:
            diags.append(_make_diag("PADDLEOCR_OCR_FAILED", "PaddleOCR ocr() failed.", detail=repr(e)))
        return blocks, diags

    diags.append(_make_diag("PADDLEOCR_API_MISSING", "PaddleOCR pipeline has no predict() or ocr()."))
    return blocks, diags


def _write_json(out_json_path: str, payload: Dict[str, Any]) -> None:
    outp = Path(out_json_path)
    outp.parent.mkdir(parents=True, exist_ok=True)
    outp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")


def collect_inputs(inp: Path, recursive: bool) -> List[Path]:
    if inp.is_file():
        return [inp]
    if not inp.is_dir():
        raise FileNotFoundError(str(inp))

    if recursive:
        files = [p for p in inp.rglob("*") if p.suffix.lower() in IMG_EXTS]
    else:
        files = [p for p in inp.glob("*") if p.suffix.lower() in IMG_EXTS]
    files.sort()
    return files


@app.command()
def run(
    inp: Path = typer.Option(..., "--in", exists=True, help="Input image file or directory."),
    out: Path = typer.Option(..., "--out", help="Output JSON file or directory."),
    recursive: bool = typer.Option(True, help="Recursively scan input directory."),
    workers: int = typer.Option(1, help="Process workers (Windows: 1~CPU cores)."),
    engine: str = typer.Option("tesseract", help="OCR engine: tesseract|paddleocr"),
    lang: str = typer.Option("eng+chi_sim", help="Tesseract language, e.g. eng+chi_sim / eng+chi_tra."),
    psm: int = typer.Option(3, help="Page segmentation mode."),
    oem: int = typer.Option(3, help="OCR Engine mode."),
    min_conf: float = typer.Option(40.0, help="Filter out low-confidence tokens (0~100)."),
    max_side: int = typer.Option(1600, help="Resize longer side to this (0 disables)."),
    denoise: bool = typer.Option(True, help="Enable denoise."),
    binarize: str = typer.Option("otsu", help="none|otsu|adaptive"),
    tesseract_impl: str = typer.Option("cli", help="Tesseract implementation: cli|api (api uses tesserocr, keeps model in-memory)."),
    tesseract_cmd: Optional[str] = typer.Option(None, help="Full path to tesseract.exe if not in PATH."),
    tessdata_prefix: Optional[str] = typer.Option(None, help="Parent directory of tessdata (TESSDATA_PREFIX)."),
    tessdata_mode: str = typer.Option("default", help="Tessdata variant: default|fast|best"),
    tessdata_dir: Optional[str] = typer.Option(None, help="Directory containing *.traineddata (e.g. tessdata_fast)"),
    debug_save_preprocessed: bool = typer.Option(False, help="Save preprocessed image beside json."),
    paddle_lang: str = typer.Option("ch", help="PaddleOCR lang code (e.g. ch, en, chinese_cht)."),
    paddle_model_preset: str = typer.Option("server", help="PaddleOCR model preset: server|mobile."),
    paddle_use_doc_orientation_classify: bool = typer.Option(False, help="PaddleOCR: enable doc orientation classifier."),
    paddle_use_doc_unwarping: bool = typer.Option(False, help="PaddleOCR: enable doc unwarping."),
    paddle_use_textline_orientation: bool = typer.Option(False, help="PaddleOCR: enable textline orientation classifier."),
):
    inputs = collect_inputs(inp, recursive=recursive)

    out_is_dir = out.suffix.lower() != ".json"
    if out_is_dir:
        out.mkdir(parents=True, exist_ok=True)

    opt = OcrOptions(lang=lang, psm=psm, oem=oem, min_conf=min_conf)

    if engine.strip().lower() == "tesseract" and tesseract_impl.strip().lower() == "api" and workers > 1:
        logger.warning("tesseract_api_forces_workers_1 requested_workers=%d", workers)
        workers = 1

    if engine.strip().lower() == "paddleocr" and workers > 1:
        logger.warning("paddleocr_engine_forces_workers_1 requested_workers=%d", workers)
        workers = 1

    t0 = perf_counter()
    results: List[Dict[str, Any]] = []
    errors: List[Tuple[str, str]] = []

    def out_path_for(p: Path) -> Path:
        if out_is_dir:
            return out / (p.stem + ".json")
        return out

    if workers <= 1 or len(inputs) == 1:
        for p in inputs:
            r = ocr_one(
                str(p),
                str(out_path_for(p)),
                engine,
                tesseract_impl,
                tesseract_cmd,
                tessdata_prefix,
                tessdata_mode,
                tessdata_dir,
                opt,
                max_side,
                denoise,
                binarize,
                debug_save_preprocessed,
                paddle_lang,
                paddle_model_preset,
                paddle_use_doc_orientation_classify,
                paddle_use_doc_unwarping,
                paddle_use_textline_orientation,
            )
            results.append(r)
            if r.get("errors"):
                errors.append((str(p), r["errors"][0].get("code", "ERR")))
            typer.echo(f"[OK] {p}  ({r.get('timing_ms', {}).get('total', 0)} ms, blocks={len(r.get('blocks', []))}, errors={len(r.get('errors', []))})")
    else:
        with ProcessPoolExecutor(max_workers=workers) as ex:
            futs = {}
            for p in inputs:
                fut = ex.submit(
                    ocr_one,
                    str(p),
                    str(out_path_for(p)),
                    engine,
                    tesseract_impl,
                    tesseract_cmd,
                    tessdata_prefix,
                    tessdata_mode,
                    tessdata_dir,
                    opt,
                    max_side,
                    denoise,
                    binarize,
                    debug_save_preprocessed,
                    paddle_lang,
                    paddle_model_preset,
                    paddle_use_doc_orientation_classify,
                    paddle_use_doc_unwarping,
                    paddle_use_textline_orientation,
                )
                futs[fut] = p

            for fut in as_completed(futs):
                p = futs[fut]
                r = fut.result()
                results.append(r)
                if r.get("errors"):
                    errors.append((str(p), r["errors"][0].get("code", "ERR")))
                typer.echo(f"[OK] {p}  ({r.get('timing_ms', {}).get('total', 0)} ms, blocks={len(r.get('blocks', []))}, errors={len(r.get('errors', []))})")

    t1 = perf_counter()
    total_ms = int((t1 - t0) * 1000)
    typer.echo("")
    typer.echo(f"Done. files={len(inputs)} ok={len(results)} err={len(errors)} total={total_ms} ms")

    if out_is_dir:
        summary = {
            "input": str(inp),
            "files": len(inputs),
            "ok": len(results),
            "err": len(errors),
            "total_ms": total_ms,
            "avg_ms_per_file": (total_ms / max(1, len(inputs))),
            "errors": [{"file": f, "code": e} for f, e in errors],
        }
        (out / "_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")




@app.command()
def bench(
    inp: Path = typer.Option(..., "--in", exists=True, help="Input image file (or directory)."),
    engine: str = typer.Option("paddleocr", help="OCR engine: tesseract|paddleocr"),
    # Benchmark controls
    warmup: int = typer.Option(2, help="Warmup runs (excluded from stats)."),
    runs: int = typer.Option(10, help="Measured runs (included in stats)."),
    show_each: bool = typer.Option(True, help="Print per-run timings."),
    # Output: save last measured OCR result JSON (optional)
    out: Optional[Path] = typer.Option(None, "--out", help="Write last measured OCR result JSON to this path."),
    # Common options (same meaning as run)
    recursive: bool = typer.Option(True, help="Recursively scan input directory."),
    lang: str = typer.Option("eng+chi_sim", help="Tesseract language, e.g. eng+chi_sim / eng+chi_tra."),
    psm: int = typer.Option(3, help="Page segmentation mode."),
    oem: int = typer.Option(3, help="OCR Engine mode."),
    min_conf: float = typer.Option(40.0, help="Filter out low-confidence tokens (0~100)."),
    max_side: int = typer.Option(1600, help="Resize longer side to this (0 disables)."),
    denoise: bool = typer.Option(True, help="Enable denoise."),
    binarize: str = typer.Option("otsu", help="none|otsu|adaptive"),
    tesseract_impl: str = typer.Option("cli", help="Tesseract implementation: cli|api (api uses tesserocr, keeps model in-memory)."),
    tesseract_cmd: Optional[str] = typer.Option(None, help="Full path to tesseract.exe if not in PATH."),
    tessdata_prefix: Optional[str] = typer.Option(None, help="Parent directory of tessdata (TESSDATA_PREFIX)."),
    tessdata_mode: str = typer.Option("default", help="Tessdata variant: default|fast|best"),
    tessdata_dir: Optional[str] = typer.Option(None, help="Directory containing *.traineddata (e.g. tessdata_fast)"),
    debug_save_preprocessed: bool = typer.Option(False, help="Save preprocessed image beside json."),
    # PaddleOCR options
    paddle_lang: str = typer.Option("ch", help="PaddleOCR lang code (e.g. ch, en, chinese_cht)."),
    paddle_model_preset: str = typer.Option("server", help="PaddleOCR model preset: server|mobile."),
    paddle_use_doc_orientation_classify: bool = typer.Option(False, help="PaddleOCR: enable doc orientation classifier."),
    paddle_use_doc_unwarping: bool = typer.Option(False, help="PaddleOCR: enable doc unwarping."),
    paddle_use_textline_orientation: bool = typer.Option(False, help="PaddleOCR: enable textline orientation classifier."),
):
    """
    Benchmark OCR latency. By default: warm up 2 times, then measure 10 times and report averages.

    NOTE: This is single-process to preserve engine cache (PaddleOCR model warmup).
    """
    if warmup < 0 or runs <= 0:
        raise typer.BadParameter("warmup must be >= 0 and runs must be > 0")

    engine_norm = (engine or "tesseract").strip().lower()
    if engine_norm not in ("tesseract", "paddleocr"):
        raise typer.BadParameter("engine must be tesseract or paddleocr")

    inputs = collect_inputs(inp, recursive=recursive)
    if not inputs:
        raise typer.BadParameter("No input images found.")

    # For benchmark, we strongly recommend a single image for stable numbers.
    if len(inputs) > 1:
        logger.warning("bench_multiple_inputs count=%d (will benchmark each independently)", len(inputs))

    opt = OcrOptions(lang=lang, psm=psm, oem=oem, min_conf=min_conf)

    def _avg(nums: List[int]) -> float:
        return float(sum(nums)) / float(len(nums)) if nums else 0.0

    for img_path in inputs:
        # Use a temp output file for non-final iterations to avoid creating many files.
        tmp_out = Path(".bench_tmp.json")
        if out is None:
            # default last-output location near input
            final_out = Path("results") / (img_path.stem + ".bench.last.json")
            final_out.parent.mkdir(parents=True, exist_ok=True)
        else:
            final_out = out

        # store per-run timings (measured only)
        measured: List[Dict[str, Any]] = []

        total_iters = warmup + runs
        typer.echo(f"[BENCH] file={img_path} engine={engine_norm} warmup={warmup} runs={runs}")

        for i in range(total_iters):
            is_measured = i >= warmup
            out_path = str(final_out if i == total_iters - 1 else tmp_out)

            t_wall0 = perf_counter()
            res = ocr_one(
                str(img_path),
                out_path,
                engine_norm,
                tesseract_impl,
                tesseract_cmd,
                tessdata_prefix,
                tessdata_mode,
                tessdata_dir,
                opt,
                max_side,
                denoise,
                binarize,
                debug_save_preprocessed,
                paddle_lang,
                paddle_model_preset,
                paddle_use_doc_orientation_classify,
                paddle_use_doc_unwarping,
                paddle_use_textline_orientation,
            )
            t_wall1 = perf_counter()
            wall_ms = int((t_wall1 - t_wall0) * 1000)

            timing = dict(res.get("timing_ms") or {})
            timing["wall"] = wall_ms
            timing["blocks"] = len(res.get("blocks") or [])
            timing["errors"] = len(res.get("errors") or [])

            if show_each:
                tag = "MEAS" if is_measured else "WARM"
                typer.echo(
                    f"  [{tag}] iter={i+1}/{total_iters} wall_ms={wall_ms} "
                    f"total_ms={int(timing.get('total', 0))} ocr_ms={int(timing.get('ocr', 0))} blocks={timing['blocks']} errors={timing['errors']}"
                )

            if is_measured:
                measured.append(timing)

        # Aggregate measured results
        keys = ["total", "read", "preprocess", "debug_save", "ocr", "postprocess", "wall"]
        summary: Dict[str, Any] = {
            "file": str(img_path),
            "engine": engine_norm,
            "warmup": warmup,
            "runs": runs,
            "avg_ms": {},
            "min_ms": {},
            "max_ms": {},
        }

        for k in keys:
            vals = [int(m.get(k, 0)) for m in measured]
            if not vals:
                summary["avg_ms"][k] = 0.0
                summary["min_ms"][k] = 0
                summary["max_ms"][k] = 0
            else:
                summary["avg_ms"][k] = round(_avg(vals), 2)
                summary["min_ms"][k] = min(vals)
                summary["max_ms"][k] = max(vals)

        # Typical blocks/errors stability info
        summary["avg_blocks"] = round(float(sum(int(m.get("blocks", 0)) for m in measured)) / len(measured), 2)
        summary["avg_errors"] = round(float(sum(int(m.get("errors", 0)) for m in measured)) / len(measured), 2)

        typer.echo(
            f"[BENCH-AVG] total_ms={summary['avg_ms']['total']} ocr_ms={summary['avg_ms']['ocr']} "
            f"read_ms={summary['avg_ms']['read']} preprocess_ms={summary['avg_ms']['preprocess']} "
            f"postprocess_ms={summary['avg_ms']['postprocess']} wall_ms={summary['avg_ms']['wall']} "
            f"avg_blocks={summary['avg_blocks']} avg_errors={summary['avg_errors']}"
        )

        # Write bench summary JSON next to final output
        try:
            bench_json = Path(final_out).with_suffix(".bench_summary.json")
            _write_json(str(bench_json), summary)
            typer.echo(f"[BENCH] summary_json={bench_json}")
        except Exception as e:
            logger.warning("bench_write_summary_failed err=%r", e)


if __name__ == "__main__":
    app()
