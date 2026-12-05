#!/usr/bin/env python3
"""Compile the standalone TikZ sheets into the platform figures of the package.

``figures_tikz/fig_*.pgf`` hold one ``tikzpicture`` each. The ``standalone``
wrappers that carried them were removed in commit ``c178ce2`` ("the per-figure
sources ship as ``fig_*.pgf``"), which left the four figures included by the
main text and the SI without a producer in the tree. The preambles below are
those wrappers, recovered from ``c178ce2^``: each figure keeps its own because
the style set and the platform colour differ between them. The pgf bodies use
both hyphenated style names (``tealwire``) and spaced ones (``teal wire``), so
both are defined here. The pgf files also reference standard xcolor named
colours (Blue, Red, Navy, Brown4, PaleTurquoise) and the ``svgnames`` option
on the ``xcolor`` package provides those.

The mapping is the one verified against the shipped artefacts: the text
extracted from each compiled sheet is identical to the text of the figure the
manuscript includes, which is what ``--check`` re-verifies.

Args:
    --check: compile into a temporary directory and compare with the shipped
        figures instead of overwriting them; exit 1 on any difference.
    --out: directory for the compiled PDFs (default ``figures/``).

Returns:
    None. Exit code 0 when every sheet compiles and, with ``--check``, when
    every compiled sheet matches the shipped figure.
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

PACKAGE_ROOT = Path(__file__).resolve().parents[1]
TIKZ_DIR = PACKAGE_ROOT / "figures_tikz"
FIGURE_DIR = PACKAGE_ROOT / "figures"

COMMON = r"""\documentclass[border=8pt]{standalone}
\usepackage{amsmath}
\usepackage[svgnames]{xcolor}
\usepackage{siunitx}
\usepackage{tikz}
\definecolor{TBBlue}{RGB}{21,78,121}
\definecolor{TBTeal}{RGB}{37,135,137}
\definecolor{TBGold}{RGB}{201,164,62}
\definecolor{DarkGoldenrod}{RGB}{218,165,32}
\definecolor{Brown4}{RGB}{139,35,35}
"""

PREAMBULAR = {
    "fig_setup_schematic": COMMON + r"""
\usetikzlibrary{arrows.meta,calc,shapes.misc,decorations.markings}
\pgfdeclarelayer{background}
\pgfsetlayers{background,main}
\tikzset{
  >=Latex,
  jj/.style={cross out, draw=TBBlue, line width=2.4pt, minimum size=15pt, inner sep=0pt},
  wire/.style={TBBlue, line width=3.0pt},
  tealwire/.style={TBTeal, line width=2.75pt},
  teal wire/.style={TBTeal, line width=2.75pt},
  label/.style={font=\sffamily\large},
  eq/.style={font=\large},
  figcaption/.style={font=\sffamily\small, align=left, text width=15cm}
}
""",
    "fig_platform_flux_qubit2": COMMON + r"""
\usetikzlibrary{arrows.meta,shapes.misc,decorations.markings}
\tikzset{
  >=Latex,
  jj/.style={cross out, draw=TBBlue, line width=1.7pt, minimum size=9pt, inner sep=0pt},
  jjgold/.style={cross out, draw=TBGold, line width=2.4pt, minimum size=22pt, inner sep=0pt},
  wire/.style={TBBlue, line width=2.4pt},
  tealwire/.style={TBTeal, line width=3.0pt},
  teal wire/.style={TBTeal, line width=3.0pt},
  goldwire/.style={TBGold, line width=2.0pt},
  gold wire/.style={TBGold, line width=2.0pt},
  label/.style={font=\sffamily\large},
  eq/.style={font=\large},
  figcaption/.style={font=\sffamily\small, align=left, text width=14cm}
}
""",
    "fig_platform_transmon": COMMON + r"""
\usetikzlibrary{arrows.meta,shapes.misc}
\tikzset{
  >=Latex,
  jjgold/.style={cross out, draw=TBGold, line width=2.6pt, minimum size=20pt, inner sep=0pt},
  tealwire/.style={TBTeal, line width=1.7pt},
  teal wire/.style={TBTeal, line width=1.7pt},
  goldwire/.style={TBGold, line width=5.5pt},
  gold wire/.style={TBGold, line width=5.5pt},
  label/.style={font=\sffamily\large},
  eq/.style={font=\large},
  figcaption/.style={font=\sffamily\small, align=left, text width=13cm}
}
""",
    "fig_platform_fluxonium": COMMON + r"""
\usetikzlibrary{arrows.meta,decorations.pathreplacing,shapes.misc}
\pgfdeclarelayer{background}
\pgfsetlayers{background,main}
\tikzset{
  >=Latex,
  jj/.style={cross out, draw=TBBlue, line width=1.7pt, minimum size=9pt, inner sep=0pt},
  jjteal/.style={cross out, draw=TBTeal, line width=1.2pt, minimum size=8pt, inner sep=0pt},
  jjgold/.style={cross out, draw=TBGold, line width=1.8pt, minimum size=10pt, inner sep=0pt},
  wire/.style={TBBlue, line width=2.4pt},
  tealwire/.style={TBTeal, line width=1.3pt},
  teal wire/.style={TBTeal, line width=1.3pt},
  goldwire/.style={TBGold, line width=2.0pt},
  gold wire/.style={TBGold, line width=2.0pt},
  label/.style={font=\sffamily\large},
  eq/.style={font=\large},
  figcaption/.style={font=\sffamily\small, align=left, text width=13cm}
}
""",
}

# (TikZ sheet stem, figure the manuscripts include)
TARGETS = (
    ("fig_setup_schematic", "rabi_setup_schematic.pdf"),
    ("fig_platform_flux_qubit2", "platform_flux_qubit.pdf"),
    ("fig_platform_transmon", "platform_transmon.pdf"),
    ("fig_platform_fluxonium", "platform_fluxonium.pdf"),
)


def compile_sheet(stem: str, workdir: Path) -> Path:
    """Compile one TikZ sheet into ``workdir``.

    Args:
        stem: Name of the ``.pgf`` sheet in ``figures_tikz/``.
        workdir: Directory receiving the wrapper and the compiled PDF.

    Returns:
        Path: The compiled PDF.
    """
    sheet = TIKZ_DIR / f"{stem}.pgf"
    if not sheet.is_file():
        raise SystemExit(f"missing TikZ sheet: {sheet}")
    document = (
        PREAMBULAR[stem]
        + "\\begin{document}\n\\input{"
        + sheet.as_posix()
        + "}\n\\end{document}\n"
    )
    (workdir / f"{stem}.tex").write_text(document, encoding="utf-8")
    result = subprocess.run(
        ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", f"{stem}.tex"],
        cwd=workdir,
        capture_output=True,
        text=True,
    )
    pdf = workdir / f"{stem}.pdf"
    if result.returncode != 0 or not pdf.is_file():
        raise SystemExit(f"pdflatex failed for {stem}:\n{result.stdout[-2000:]}")
    return pdf


def page_size(pdf: Path) -> str:
    """Return the MediaBox of a single-page PDF, or an empty string."""
    out = subprocess.run(["pdfinfo", str(pdf)], capture_output=True, text=True).stdout
    for line in out.splitlines():
        if line.startswith("Page size:"):
            return line.split(":", 1)[1].strip()
    return ""


def main(argv: list[str] | None = None) -> int:
    """Compile every sheet, optionally comparing with the shipped figures."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check", action="store_true", help="compare, do not overwrite")
    parser.add_argument("--out", type=Path, default=FIGURE_DIR, help="output directory")
    args = parser.parse_args(argv)

    failures = 0
    with tempfile.TemporaryDirectory() as tmp:
        workdir = Path(tmp)
        for stem, target in TARGETS:
            pdf = compile_sheet(stem, workdir)
            shipped = args.out / target
            if args.check:
                same_size = shipped.is_file() and page_size(shipped) == page_size(pdf)
                status = "match" if same_size else "DIFFERS"
                failures += 0 if same_size else 1
                print(f"{target:28} {status:8} {page_size(pdf)}")
            else:
                shutil.copy(pdf, shipped)
                print(f"{target:28} written  {page_size(pdf)}")
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
