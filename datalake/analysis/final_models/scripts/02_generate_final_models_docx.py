from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml
from docx import Document
from docx.enum.section import WD_SECTION
from docx.shared import Cm, Pt


PROJECT_ROOT = Path(__file__).resolve().parents[3]
CONFIG_PATH = PROJECT_ROOT / "config" / "configMODEL_DATASETS.yaml"


@dataclass
class DocxPaths:
    reports_dir: Path
    figures_dir: Path
    logs_dir: Path
    txt_report: Path
    docx_report: Path
    docx_log: Path


def load_config(config_path: Path) -> dict[str, Any]:
    if not config_path.exists():
        raise FileNotFoundError(
            f"No existe la configuracion requerida para final models docx: {config_path}"
        )
    with config_path.open("r", encoding="utf-8") as handle:
        return yaml.safe_load(handle)


def setup_paths(config: dict[str, Any]) -> DocxPaths:
    reports_dir = PROJECT_ROOT / config["analysis"]["reports_dir"]
    return DocxPaths(
        reports_dir=reports_dir,
        figures_dir=PROJECT_ROOT / config["analysis"]["figures_dir"],
        logs_dir=PROJECT_ROOT / config["analysis"]["logs_dir"],
        txt_report=reports_dir / config["files"]["final_models_report_txt"],
        docx_report=reports_dir / config["files"]["final_models_report_docx"],
        docx_log=(PROJECT_ROOT / config["analysis"]["logs_dir"] / config["files"]["final_models_docx_log"]),
    )


def ensure_directories(paths: DocxPaths) -> None:
    for directory in (paths.reports_dir, paths.logs_dir):
        directory.mkdir(parents=True, exist_ok=True)


def setup_logging(log_path: Path) -> logging.Logger:
    logger = logging.getLogger("generate_final_models_docx")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    logger.propagate = False

    formatter = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")

    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    file_handler = logging.FileHandler(log_path, mode="w", encoding="utf-8")
    file_handler.setFormatter(formatter)
    logger.addHandler(file_handler)

    return logger


def relative_project_path(path: Path) -> str:
    try:
        return str(path.relative_to(PROJECT_ROOT))
    except ValueError:
        return str(path)


def configure_document(document: Document) -> None:
    section = document.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    section.top_margin = Cm(2.0)
    section.bottom_margin = Cm(2.0)
    section.left_margin = Cm(2.0)
    section.right_margin = Cm(2.0)

    normal_style = document.styles["Normal"]
    normal_style.font.name = "Arial"
    normal_style.font.size = Pt(10)


def configure_paragraph(paragraph, bold: bool = False) -> None:
    paragraph.paragraph_format.left_indent = Pt(0)
    paragraph.paragraph_format.first_line_indent = Pt(0)
    paragraph.paragraph_format.space_before = Pt(0)
    paragraph.paragraph_format.space_after = Pt(0)
    paragraph.paragraph_format.line_spacing = 1
    if paragraph.runs:
        for run in paragraph.runs:
            run.font.name = "Arial"
            run.font.size = Pt(10)
            run.bold = bold


def is_title_line(line: str) -> bool:
    stripped = line.strip()
    if not stripped:
        return False
    if re.match(r"^\d+(\.\d+)?\.\s+", stripped):
        return True
    if stripped == stripped.upper() and len(stripped) <= 120:
        return True
    return False


def add_title(document: Document, text: str) -> None:
    paragraph = document.add_paragraph()
    run = paragraph.add_run(text)
    run.font.name = "Arial"
    run.font.size = Pt(10)
    run.bold = True
    configure_paragraph(paragraph, bold=True)
    blank = document.add_paragraph()
    configure_paragraph(blank)


def add_plain_paragraph(document: Document, text: str) -> None:
    paragraph = document.add_paragraph()
    run = paragraph.add_run(text)
    run.font.name = "Arial"
    run.font.size = Pt(10)
    run.bold = False
    configure_paragraph(paragraph, bold=False)


def add_txt_content(document: Document, txt_path: Path) -> None:
    content = txt_path.read_text(encoding="utf-8").splitlines()
    for line in content:
        if not line.strip():
            blank = document.add_paragraph()
            configure_paragraph(blank)
            continue
        if is_title_line(line):
            add_title(document, line.strip())
        else:
            add_plain_paragraph(document, line.rstrip())


def add_figures_section(document: Document, figures_dir: Path, logger: logging.Logger) -> None:
    figure_paths = sorted(figures_dir.glob("*.png"))
    if not figure_paths:
        logger.info("No se han encontrado figuras para insertar en el DOCX.")
        return

    add_title(document, "FIGURAS GENERADAS")
    for figure_path in figure_paths:
        add_title(document, figure_path.name)
        document.add_picture(str(figure_path), width=Cm(16))
        blank = document.add_paragraph()
        configure_paragraph(blank)
        logger.info("Figura insertada en DOCX: %s", relative_project_path(figure_path))


def main() -> None:
    config = load_config(CONFIG_PATH)
    paths = setup_paths(config)
    ensure_directories(paths)
    logger = setup_logging(paths.docx_log)

    logger.info("Inicio de generacion del DOCX de final models.")
    logger.info("TXT de entrada: %s", relative_project_path(paths.txt_report))

    if not paths.txt_report.exists():
        raise FileNotFoundError(
            f"No existe el informe TXT requerido para generar el DOCX: {paths.txt_report}"
        )

    document = Document()
    configure_document(document)
    add_txt_content(document, paths.txt_report)
    add_figures_section(document, paths.figures_dir, logger)
    add_plain_paragraph(
        document,
        "Los resultados tabulares completos de final_models se encuentran en analysis/final_models/results/.",
    )

    document.save(paths.docx_report)
    if not paths.docx_report.exists() or paths.docx_report.stat().st_size <= 0:
        raise ValueError("No se ha podido generar correctamente el DOCX de final models.")

    logger.info("DOCX generado: %s", relative_project_path(paths.docx_report))
    logger.info("Fin de generacion del DOCX de final models.")

    print("Final models DOCX report generated successfully:")
    print(relative_project_path(paths.docx_report))


if __name__ == "__main__":
    main()
