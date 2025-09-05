
import glob, os, pickle, argparse
from typing import List, Tuple, Dict

import faiss
from sentence_transformers import SentenceTransformer

# --- Try pypdf (fast) ---
def _read_pdf_pypdf(path: str) -> str:
    try:
        from pypdf import PdfReader
        reader = PdfReader(path)
        parts = []
        for p in reader.pages:
            txt = p.extract_text() or ""
            parts.append(txt.replace("\u00A0", " ").strip())
        return "\n".join([p for p in parts if p])
    except Exception:
        return ""

# --- Try pdfminer.six (more robust) ---
def _read_pdf_pdfminer(path: str) -> str:
    try:
        from pdfminer.high_level import extract_text
        txt = extract_text(path) or ""
        return txt.replace("\u00A0", " ").strip()
    except Exception:
        return ""

# --- OCR fallback (slower) ---
def _read_pdf_ocr(path: str, dpi: int = 300, poppler_path: str | None = None, tesseract_cmd: str | None = None) -> str:
    try:
        if tesseract_cmd:
            import pytesseract
            pytesseract.pytesseract.tesseract_cmd = tesseract_cmd
        from pdf2image import convert_from_path
        import pytesseract
        pages = convert_from_path(path, dpi=dpi, poppler_path=poppler_path)
        out = []
        for img in pages:
            txt = pytesseract.image_to_string(img, lang="eng") or ""
            out.append(txt.strip())
        return "\n".join([t for t in out if t])
    except Exception:
        return ""

def _read_pdf_any(path: str, use_ocr: bool, poppler_path: str | None, tesseract_cmd: str | None) -> str:
    txt = _read_pdf_pypdf(path)
    if not txt:
        txt = _read_pdf_pdfminer(path)
    if not txt and use_ocr:
        txt = _read_pdf_ocr(path, poppler_path=poppler_path, tesseract_cmd=tesseract_cmd)
    return txt

# ---------------- Ingest pipeline ----------------
from app.config import settings
from app.utils.text import chunk_text

def load_texts(folder: str, use_ocr: bool, poppler_path: str | None, tesseract_cmd: str | None) -> List[Tuple[str, str]]:
    paths = glob.glob(os.path.join(folder, "**", "*.*"), recursive=True)
    out: List[Tuple[str, str]] = []
    for p in paths:
        lp = p.lower()
        try:
            if lp.endswith((".txt", ".md")):
                with open(p, "r", encoding="utf-8", errors="ignore") as f:
                    t = f.read().strip()
                if t:
                    out.append((os.path.relpath(p), t))
            elif lp.endswith(".pdf"):
                t = _read_pdf_any(p, use_ocr=use_ocr, poppler_path=poppler_path, tesseract_cmd=tesseract_cmd).strip()
                if t:
                    out.append((os.path.relpath(p), t))
                else:
                    print(f"[WARN] No extractable text in PDF: {p}")
        except Exception as e:
            print(f"[WARN] Failed to read {p}: {e}")
    return out

def build_index(kb_dir: str, out_dir: str, emb_model: str, use_ocr: bool, poppler_path: str | None, tesseract_cmd: str | None) -> None:
    os.makedirs(out_dir, exist_ok=True)
    raw = load_texts(kb_dir, use_ocr=use_ocr, poppler_path=poppler_path, tesseract_cmd=tesseract_cmd)
    if not raw:
        raise SystemExit(f"No text-bearing files found in {kb_dir}. Supported: .txt, .md, .pdf (text-based or OCR if enabled).")

    docs: List[Dict] = []
    for path, content in raw:
        for ch in chunk_text(content, size=800, overlap=120):
            docs.append({"path": path, "text": ch})

    model = SentenceTransformer(emb_model)
    vecs = model.encode([d["text"] for d in docs], convert_to_numpy=True, show_progress_bar=True)

    faiss.normalize_L2(vecs)
    index = faiss.IndexFlatIP(vecs.shape[1])
    index.add(vecs)

    faiss.write_index(index, os.path.join(out_dir, "faiss.index"))
    with open(os.path.join(out_dir, "faiss_meta.pkl"), "wb") as f: pickle.dump(docs, f)
    with open(os.path.join(out_dir, "embedder_name.txt"), "w", encoding="utf-8") as f: f.write(emb_model)

    print(f"✅ Indexed {len(docs)} chunks from {len(raw)} files into {out_dir}")

if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--kb", default=settings.KB_DIR)
    ap.add_argument("--out", default=settings.INDICES_DIR)
    ap.add_argument("--emb", default=settings.EMB_MODEL)
    ap.add_argument("--ocr", type=int, default=0, help="Set 1 to enable OCR fallback for PDFs")
    ap.add_argument("--poppler", default=os.getenv("POPPLER_PATH") or None, help="Path to Poppler bin (if needed)")
    ap.add_argument("--tesseract", default=os.getenv("TESSERACT_CMD") or None, help="Path to tesseract executable (if needed)")
    args = ap.parse_args()
    build_index(args.kb, args.out, args.emb, use_ocr=bool(args.ocr), poppler_path=args.poppler, tesseract_cmd=args.tesseract)
