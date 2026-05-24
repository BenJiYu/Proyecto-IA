from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any

import yaml
from docx import Document
from docx.enum.section import WD_SECTION_START
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.shared import Cm, Mm, Pt


PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONFIG_PATH = PROJECT_ROOT / "config" / "configEDA_processed.yaml"


def load_config(config_path: Path) -> dict[str, Any]:
    if not config_path.exists():
        raise FileNotFoundError(
            f"No existe la configuracion EDA processed requerida: {config_path}"
        )
    with config_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def resolve_paths(config: dict[str, Any]) -> dict[str, Path]:
    paths_cfg = config["paths"]
    files_cfg = config["files"]
    reports_dir = PROJECT_ROOT / paths_cfg["reports"]
    logs_dir = PROJECT_ROOT / paths_cfg["logs"]
    figures_dir = PROJECT_ROOT / paths_cfg["figures"]

    return {
        "reports_dir": reports_dir,
        "logs_dir": logs_dir,
        "figures_dir": figures_dir,
        "txt_report": reports_dir / files_cfg["eda_report"],
        "docx_report": reports_dir / files_cfg["eda_report_docx"],
        "log_file": logs_dir / files_cfg["generate_docx_log"],
        "results_dir": PROJECT_ROOT / paths_cfg["results"],
    }


def setup_logging(log_path: Path) -> logging.Logger:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    logger = logging.getLogger("eda_processed_docx")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    return logger


def configure_document_styles(document: Document, config: dict[str, Any]) -> None:
    docx_cfg = config["docx"]
    font_name = docx_cfg["font_name"]
    font_size = Pt(docx_cfg["font_size_pt"])

    style = document.styles["Normal"]
    style.font.name = font_name
    style.font.size = font_size
    style.paragraph_format.left_indent = Pt(0)
    style.paragraph_format.first_line_indent = Pt(0)
    style.paragraph_format.space_before = Pt(0)
    style.paragraph_format.space_after = Pt(0)
    style.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE

    section = document.sections[0]
    section.start_type = WD_SECTION_START.NEW_PAGE
    section.page_width = Mm(210)
    section.page_height = Mm(297)
    margin = Cm(docx_cfg["margin_cm"])
    section.top_margin = margin
    section.bottom_margin = margin
    section.left_margin = margin
    section.right_margin = margin


def apply_paragraph_format(paragraph) -> None:
    paragraph.alignment = WD_ALIGN_PARAGRAPH.LEFT
    paragraph.paragraph_format.left_indent = Pt(0)
    paragraph.paragraph_format.first_line_indent = Pt(0)
    paragraph.paragraph_format.space_before = Pt(0)
    paragraph.paragraph_format.space_after = Pt(0)
    paragraph.paragraph_format.line_spacing = 1


def apply_run_format(run, font_name: str, font_size_pt: int, bold: bool = False) -> None:
    run.font.name = font_name
    run.font.size = Pt(font_size_pt)
    run.bold = bold


def is_title_line(line: str) -> bool:
    text = line.strip()
    if not text:
        return False
    if text.startswith("#"):
        return True
    if re.match(r"^\d+\.\s+[A-ZÁÉÍÓÚÜÑ][A-ZÁÉÍÓÚÜÑ0-9\s/_-]{0,140}$", text):
        return True
    if (
        len(text) <= 100
        and text == text.upper()
        and any(character.isalpha() for character in text)
    ):
        return True
    return False


def add_blank_paragraph(document: Document, config: dict[str, Any]) -> None:
    paragraph = document.add_paragraph()
    apply_paragraph_format(paragraph)
    run = paragraph.add_run("")
    apply_run_format(
        run,
        font_name=config["docx"]["font_name"],
        font_size_pt=config["docx"]["font_size_pt"],
        bold=False,
    )


def add_title(document: Document, text: str, config: dict[str, Any]) -> None:
    cleaned = text.strip().lstrip("#").strip()
    paragraph = document.add_paragraph()
    apply_paragraph_format(paragraph)
    run = paragraph.add_run(cleaned)
    apply_run_format(
        run,
        font_name=config["docx"]["font_name"],
        font_size_pt=config["docx"]["font_size_pt"],
        bold=True,
    )
    add_blank_paragraph(document, config)


def add_paragraph(document: Document, text: str, config: dict[str, Any]) -> None:
    paragraph = document.add_paragraph()
    apply_paragraph_format(paragraph)
    run = paragraph.add_run(text.strip())
    apply_run_format(
        run,
        font_name=config["docx"]["font_name"],
        font_size_pt=config["docx"]["font_size_pt"],
        bold=False,
    )


def add_txt_content(document: Document, txt_path: Path, config: dict[str, Any]) -> None:
    lines = txt_path.read_text(encoding="utf-8").splitlines()
    previous_was_blank = False
    skip_leading_blank = False

    for raw_line in lines:
        line = raw_line.strip()
        if not line:
            if skip_leading_blank:
                skip_leading_blank = False
                previous_was_blank = True
                continue
            if not previous_was_blank:
                add_blank_paragraph(document, config)
            previous_was_blank = True
            continue

        if is_title_line(line):
            add_title(document, line, config)
            previous_was_blank = True
            skip_leading_blank = True
            continue

        add_paragraph(document, line, config)
        previous_was_blank = False
        skip_leading_blank = False


def add_figures_section(
    document: Document,
    figures_dir: Path,
    config: dict[str, Any],
    logger: logging.Logger,
) -> tuple[list[str], list[str]]:
    inserted: list[str] = []
    omitted: list[str] = []
    figure_order = config["docx"]["figure_order"]
    existing_figures = [name for name in figure_order if (figures_dir / name).exists()]

    if not existing_figures:
        logger.info("No se insertan figuras porque no existen figuras disponibles.")
        return inserted, omitted

    add_title(document, "FIGURAS GENERADAS", config)

    for figure_name in figure_order:
        figure_path = figures_dir / figure_name
        if not figure_path.exists():
            omitted.append(figure_name)
            logger.info("Figura omitida por no existir: %s", figure_name)
            continue

        title_paragraph = document.add_paragraph()
        apply_paragraph_format(title_paragraph)
        title_run = title_paragraph.add_run(figure_name)
        apply_run_format(
            title_run,
            font_name=config["docx"]["font_name"],
            font_size_pt=config["docx"]["font_size_pt"],
            bold=True,
        )

        image_paragraph = document.add_paragraph()
        apply_paragraph_format(image_paragraph)
        image_run = image_paragraph.add_run()
        image_run.add_picture(
            str(figure_path),
            width=Cm(config["docx"]["max_figure_width_cm"]),
        )
        add_blank_paragraph(document, config)

        inserted.append(figure_name)
        logger.info("Figura insertada: %s", figure_name)

    return inserted, omitted


def save_document(document: Document, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    document.save(output_path)
    if not output_path.exists() or output_path.stat().st_size <= 0:
        raise IOError(
            f"El DOCX final no se ha creado correctamente o esta vacio: {output_path}"
        )


def main() -> None:
    config = load_config(CONFIG_PATH)
    paths = resolve_paths(config)
    paths["reports_dir"].mkdir(parents=True, exist_ok=True)
    paths["logs_dir"].mkdir(parents=True, exist_ok=True)

    logger = setup_logging(paths["log_file"])
    logger.info("Inicio de ejecucion de generacion DOCX EDA processed.")
    logger.info("Ruta TXT de entrada: %s", paths["txt_report"])
    logger.info("Ruta DOCX de salida: %s", paths["docx_report"])

    if not paths["txt_report"].exists():
        raise FileNotFoundError(
            f"Falta el informe TXT requerido para generar el DOCX: {paths['txt_report']}"
        )

    document = Document()
    configure_document_styles(document, config)
    add_txt_content(document, paths["txt_report"], config)

    inserted_figures: list[str] = []
    omitted_figures: list[str] = []
    if config["docx"].get("include_figures", True):
        inserted_figures, omitted_figures = add_figures_section(
            document=document,
            figures_dir=paths["figures_dir"],
            config=config,
            logger=logger,
        )

    add_paragraph(
        document,
        "Los resultados tabulares completos del analisis se encuentran en analysis/eda_processed/results/.",
        config,
    )

    save_document(document, paths["docx_report"])

    logger.info("DOCX generado correctamente: %s", paths["docx_report"])
    logger.info("Figuras insertadas: %s", inserted_figures if inserted_figures else "ninguna")
    logger.info("Figuras omitidas: %s", omitted_figures if omitted_figures else "ninguna")
    logger.info("Fin de ejecucion de generacion DOCX EDA processed.")

    print("DOCX EDA report generated successfully:")
    print("analysis/eda_processed/reports/eda_processed_report.docx")


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:  # noqa: BLE001
        print(f"Error generating processed EDA DOCX report: {exc}")
        raise
