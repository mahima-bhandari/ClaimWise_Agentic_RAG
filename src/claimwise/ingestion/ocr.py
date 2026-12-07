
from dataclasses import dataclass

from PIL import Image
import pytesseract
import pymupdf


@dataclass
class OCRTextBlock:
    """One OCR-extracted line and its location on the PDF page."""

    text: str
    bounding_box: dict[str, float]
    confidence: float


@dataclass
class OCRExtractionResult:
    """Detailed OCR output for a PDF page."""

    text: str
    blocks: list[OCRTextBlock]


def _render_page(
    page: pymupdf.Page,
    dpi: int,
) -> tuple[Image.Image, float, float]:
    """Render a PDF page and return its pixel-to-page scale."""

    pixmap = page.get_pixmap(
        dpi=dpi,
        colorspace=pymupdf.csRGB,
        alpha=False,
    )

    image = Image.frombytes(
        "RGB",
        (pixmap.width, pixmap.height),
        pixmap.samples,
    )

    scale_x = page.rect.width / pixmap.width
    scale_y = page.rect.height / pixmap.height

    return image, scale_x, scale_y


def _run_ocr(image: Image.Image, language: str, detailed: bool):
    """Run Tesseract and normalize its installation/runtime errors."""

    try:
        if detailed:
            return pytesseract.image_to_data(
                image,
                lang=language,
                config="--psm 3",
                output_type=pytesseract.Output.DICT,
            )

        return pytesseract.image_to_string(
            image,
            lang=language,
            config="--psm 3",
        )

    except pytesseract.TesseractNotFoundError as error:
        raise RuntimeError(
            "Tesseract OCR executable was not found. "
            "Please check its installation and PATH."
        ) from error

    except pytesseract.TesseractError as error:
        raise RuntimeError(
            f"Tesseract OCR failed: {error}"
        ) from error


def extract_page_text_with_ocr(
    page: pymupdf.Page,
    language: str = "eng",
    dpi: int = 200,
) -> str:
    """
    Render one PDF page as an image and extract
    its text using Tesseract OCR.
    """

    image, _, _ = _render_page(page, dpi)

    extracted_text = _run_ocr(
        image=image,
        language=language,
        detailed=False,
    )

    return extracted_text.strip()


def extract_page_ocr_details(
    page: pymupdf.Page,
    language: str = "eng",
    dpi: int = 200,
) -> OCRExtractionResult:
    """
    Extract OCR text with line-level bounding boxes
    and confidence scores.

    Bounding boxes are converted from rendered-image
    pixels into PDF page coordinates.
    """

    image, scale_x, scale_y = _render_page(page, dpi)

    data = _run_ocr(
        image=image,
        language=language,
        detailed=True,
    )

    grouped_lines = {}

    for index, raw_text in enumerate(data["text"]):
        word = raw_text.strip()

        if not word:
            continue

        try:
            confidence = float(data["conf"][index])
        except (ValueError, TypeError):
            continue

        if confidence < 0:
            continue

        line_key = (
            data["block_num"][index],
            data["par_num"][index],
            data["line_num"][index],
        )

        left = int(data["left"][index])
        top = int(data["top"][index])
        width = int(data["width"][index])
        height = int(data["height"][index])

        line = grouped_lines.setdefault(
            line_key,
            {
                "words": [],
                "left": left,
                "top": top,
                "right": left + width,
                "bottom": top + height,
                "confidences": [],
            },
        )

        line["words"].append(word)
        line["left"] = min(line["left"], left)
        line["top"] = min(line["top"], top)
        line["right"] = max(line["right"], left + width)
        line["bottom"] = max(line["bottom"], top + height)
        line["confidences"].append(confidence)

    blocks = []

    for line in grouped_lines.values():
        line_text = " ".join(line["words"])

        blocks.append(
            OCRTextBlock(
                text=line_text,
                bounding_box={
                    "x0": line["left"] * scale_x,
                    "y0": line["top"] * scale_y,
                    "x1": line["right"] * scale_x,
                    "y1": line["bottom"] * scale_y,
                },
                confidence=(
                    sum(line["confidences"])
                    / len(line["confidences"])
                ),
            )
        )

    extracted_text = "\n".join(
        block.text for block in blocks
    )

    return OCRExtractionResult(
        text=extracted_text,
        blocks=blocks,
    )
