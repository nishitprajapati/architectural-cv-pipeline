"""
modules/render.py
-----------------
Step 1 of the pipeline: PDF → high-resolution PNG.

Why this step exists:
- OpenCV works on raster images, not PDFs.
- Low DPI loses thin grid lines and dimension ticks.
- PNG (lossless) is mandatory; JPEG introduces colour artefacts that ruin
  downstream HSV segmentation.

Public API:
    render_pdf_to_png(pdf_path, out_path, dpi) -> dict
        Returns {"page_png": out_path, "width_px": int, "height_px": int,
                 "dpi": int, "scale_hint": float}
"""

from pathlib import Path
import pymupdf                    # modern import; avoids the deprecated `fitz` warning
from loguru import logger


def render_pdf_to_png(pdf_path: str, out_path: str, dpi: int = 300) -> dict:
    """
    Render the first page of a PDF to a PNG at the given DPI.

    Parameters
    ----------
    pdf_path : str
        Path to the source PDF.
    out_path : str
        Destination PNG path.
    dpi : int
        Render resolution. 300 is the recommended default.

    Returns
    -------
    dict with keys: page_png, width_px, height_px, dpi, scale_hint
    """
    pdf_path = Path(pdf_path)
    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    doc = pymupdf.open(str(pdf_path))
    if doc.page_count == 0:
        raise ValueError(f"PDF has no pages: {pdf_path}")

    page = doc.load_page(0)

    # PDF points are 1/72 inch; DPI scaling factor:
    zoom = dpi / 72.0
    mat = pymupdf.Matrix(zoom, zoom)

    pix = page.get_pixmap(matrix=mat, alpha=False)
    pix.save(str(out_path))
    doc.close()

    # scale_hint = mm per PDF-point, useful later for sanity checks
    # (1 point = 25.4/72 mm)
    scale_hint = 25.4 / 72.0 / zoom   # mm per pixel at this DPI

    info = {
        "page_png": str(out_path),
        "width_px": pix.width,
        "height_px": pix.height,
        "dpi": dpi,
        "scale_hint": scale_hint,
    }
    logger.info(
        f"Rendered {pdf_path.name} → {out_path.name} "
        f"({pix.width}×{pix.height} px @ {dpi} DPI)"
    )
    return info


if __name__ == "__main__":
    # Standalone smoke test — run this file directly to verify rendering works
    # before wiring up the full pipeline.
    from loguru import logger as _l
    _l.remove()
    _l.add(lambda m: print(m, end=""), level="INFO")

    test_pdf = "input/FloorPlan1.pdf"
    test_out = "outputs/test_FloorPlan1.png"
    info = render_pdf_to_png(test_pdf, test_out, dpi=300)
    print("\nRender result:")
    for k, v in info.items():
        print(f"  {k}: {v}")