"""Trim outer whitespace and keep each Example 3 PDF at a 160 mm publication width."""
import numpy as np
import pymupdf as pdf


pt_per_mm = 72 / 25.4


def ink_box(page):
    scale = 3
    raster = page.get_pixmap(matrix=pdf.Matrix(scale, scale), alpha=False)
    rgb = np.frombuffer(raster.samples, dtype=np.uint8).reshape(raster.height, raster.width, 3)
    mask = np.min(rgb, axis=2) < 249
    x = np.flatnonzero(np.any(mask, axis=0))
    y = np.flatnonzero(np.any(mask, axis=1))
    return pdf.Rect(x[0] / scale, y[0] / scale, (x[-1] + 1) / scale, (y[-1] + 1) / scale)


def save_cropped(files, out, shared=False):
    """Crop raw figure PDFs, optionally using the same bounds for a comparison pair."""
    out.mkdir(exist_ok=True)
    boxes = {}
    for path in files:
        with pdf.open(path) as source:
            boxes[path] = ink_box(source[0])

    if shared:
        common = boxes[files[0]] | boxes[files[1]]
        boxes[files[0]] = boxes[files[1]] = common
    for path in files:
        with pdf.open(path) as source, pdf.open() as result:
            visible = boxes[path]
            clip = visible + (-1, -1, 1, 1)
            clip &= source[0].rect
            left = right = 1.2 * pt_per_mm
            top = 0.9 * pt_per_mm
            bottom = 1.2 * pt_per_mm
            width = 160 * pt_per_mm
            scale = (width - left - right) / visible.width
            height = visible.height * scale + top + bottom
            page = result.new_page(width=width, height=height)
            target = pdf.Rect(left + (clip.x0 - visible.x0) * scale, top + (clip.y0 - visible.y0) * scale,
                              left + (clip.x1 - visible.x0) * scale, top + (clip.y1 - visible.y0) * scale)
            page.show_pdf_page(target, source, 0, clip=clip)
            result.set_metadata(source.metadata)
            result.save(out / path.name, garbage=4, deflate=True)
        with pdf.open(out / path.name) as final:
            page = final[0]
            ink = ink_box(page)
            margins = np.array([ink.x0, ink.y0, page.rect.width - ink.x1, page.rect.height - ink.y1]) / pt_per_mm
            assert np.all((margins > 0.55) & (margins < 1.65)), (path, margins)
            print(path.name, 'outer margins (mm)', np.round(margins, 2).tolist())
