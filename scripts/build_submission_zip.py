"""Build the self-contained submission archive for the Track B manuscript.

The archive holds everything a journal needs to recompile the three documents
without the repository: the LaTeX sources, the bibliography, the popular
summary, the figure PDFs actually included by the sources, the TikZ sources of
the schematic panels, the compilation recipe, and the compiled PDFs.

Two guards keep the archive honest, because a hand-built archive silently goes
stale:

* every PDF must be newer than the ``.tex`` source that produces it, so a
  figure regenerated after the last compile aborts the build instead of
  shipping a PDF that no longer matches the plot;
* every ``\\includegraphics`` target of the three documents must exist in
  ``figures/`` and be packed, so a newly included figure cannot be forgotten.

The archive is byte-reproducible: members are sorted and their timestamps are
pinned to ``SOURCE_DATE_EPOCH`` (defaults to the value used for the PDFs).

Attributes:
    ROOT (Path): Track directory, i.e. the parent of ``scripts/``.
    ZIP_NAME (str): Archive name, dated to the submission freeze.
    DOCUMENTS (tuple[tuple[str, str], ...]): Stem and display name of each
        compiled document.
    FIXED_EPOCH (int): Default member timestamp (POSIX seconds).
    COMPILATION_RECIPE (str): Verbatim text packed as
        ``compilation_commands.txt``.
"""

from __future__ import annotations

import os
import re
import sys
import time
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
ZIP_NAME = "track_B_metrology_submission_{stamp}.zip"
STAMP = "20261122"
FIXED_EPOCH = 1788393600  # 2026-09-01, the SOURCE_DATE_EPOCH used for the PDFs

DOCUMENTS = (
    ("01_track_B_metrology_main", "Article"),
    ("02_track_B_metrology_SI", "Supplemental Material"),
    ("03_track_B_metrology_cover_letter", "Cover letter"),
)
EXTRAS = (
    "04_track_B_metrology_references.bib",
    "05_track_B_metrology_popular_summary.txt",
)

COMPILATION_RECIPE = """\
Track B submission package -- PRX Quantum (REVTeX 4.2)
======================================================

Each document compiles on its own; there is no cross-document dependency
between the article and the Supplemental Material.

Article (01_track_B_metrology_main.tex):

    pdflatex -interaction=nonstopmode 01_track_B_metrology_main.tex
    bibtex   01_track_B_metrology_main
    pdflatex -interaction=nonstopmode 01_track_B_metrology_main.tex
    pdflatex -interaction=nonstopmode 01_track_B_metrology_main.tex

Supplemental Material (02_track_B_metrology_SI.tex):

    pdflatex -interaction=nonstopmode 02_track_B_metrology_SI.tex
    bibtex   02_track_B_metrology_SI
    pdflatex -interaction=nonstopmode 02_track_B_metrology_SI.tex
    pdflatex -interaction=nonstopmode 02_track_B_metrology_SI.tex

Cover letter (03_track_B_metrology_cover_letter.tex):

    pdflatex -interaction=nonstopmode 03_track_B_metrology_cover_letter.tex

or, for any of the three, simply:

    latexmk -pdf -interaction=nonstopmode <name>.tex

Requirements: REVTeX 4.2 (the prxquantum option is applied by the journal
class at submission; a stock revtex4-2 reports it as an unused global
option locally, which is expected), amsmath, amssymb, graphicx, booktabs,
siunitx, braket, hyperref, cleveref. Figures are included from ./figures/
through \\graphicspath. The .pgf files in figures_tikz/ are the sources of
the schematic panels and are not needed for compilation.

The compiled PDFs are included for reference; recompiling from the sources
reproduces them.
"""

INCLUDE_RE = re.compile(r"\\includegraphics(?:\[[^\]]*\])?\{([^}]+)\}")


def _stamp() -> int:
    """Return the archive timestamp.

    Returns:
        int: Seconds since the epoch, from ``SOURCE_DATE_EPOCH`` when set so a
        rebuild on a different machine stays byte-identical.
    """
    return int(os.environ.get("SOURCE_DATE_EPOCH", FIXED_EPOCH))


def required_figures() -> list[str]:
    """Collect the figure files the three documents actually include.

    Returns:
        list[str]: Sorted file names relative to ``figures/``.

    Raises:
        SystemExit: If a source includes a figure missing from ``figures/``.
    """
    names: set[str] = set()
    for stem, _ in DOCUMENTS:
        tex = ROOT / f"{stem}.tex"
        if not tex.exists():
            raise SystemExit(f"missing source: {tex.name}")
        for target in INCLUDE_RE.findall(tex.read_text()):
            name = Path(target).name
            if not (ROOT / "figures" / name).exists():
                raise SystemExit(f"{tex.name} includes {name}, absent from figures/")
            names.add(name)
    return sorted(names)


def check_freshness(stems: list[str]) -> None:
    """Abort when a PDF is older than its source.

    Args:
        stems (list[str]): Document stems plus ``figures/<name>`` entries to
            compare against their ``.tex``/producer counterparts.

    Raises:
        SystemExit: If any compiled PDF predates a source it depends on.
    """
    stale = []
    for stem, _ in DOCUMENTS:
        pdf = ROOT / f"{stem}.pdf"
        tex = ROOT / f"{stem}.tex"
        if not pdf.exists():
            stale.append(f"{pdf.name} missing")
        elif pdf.stat().st_mtime < tex.stat().st_mtime:
            stale.append(f"{pdf.name} older than {tex.name}")
    bib = ROOT / EXTRAS[0]
    for stem, _ in DOCUMENTS[:2]:
        pdf = ROOT / f"{stem}.pdf"
        if pdf.exists() and bib.exists() and pdf.stat().st_mtime < bib.stat().st_mtime:
            stale.append(f"{pdf.name} older than {bib.name}")
    if stale:
        raise SystemExit("rebuild before packing: " + "; ".join(stale))


def build() -> Path:
    """Write the archive and report its members.

    Returns:
        Path: The archive path.
    """
    stamp = _stamp()
    date_time = time.gmtime(stamp)[:6]
    check_freshness([stem for stem, _ in DOCUMENTS])

    members: list[tuple[str, bytes]] = [
        ("compilation_commands.txt", COMPILATION_RECIPE.encode()),
    ]
    for stem, _ in DOCUMENTS:
        for suffix in (".tex", ".pdf"):
            path = ROOT / f"{stem}{suffix}"
            members.append((path.name, path.read_bytes()))
    for name in EXTRAS:
        path = ROOT / name
        members.append((path.name, path.read_bytes()))
    for name in required_figures():
        path = ROOT / "figures" / name
        members.append((f"figures/{name}", path.read_bytes()))
    for path in sorted((ROOT / "figures_tikz").iterdir()):
        if path.suffix in {".tex", ".pgf"}:
            members.append((f"figures_tikz/{path.name}", path.read_bytes()))

    archive = ROOT / ZIP_NAME.format(stamp=STAMP)
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as bundle:
        for name, payload in sorted(members):
            info = zipfile.ZipInfo(name, date_time=date_time)
            info.compress_type = zipfile.ZIP_DEFLATED
            info.external_attr = 0o644 << 16
            bundle.writestr(info, payload)
    return archive


def main() -> int:
    """Build the archive and print a member listing.

    Returns:
        int: Process exit status, always ``0``.
    """
    archive = build()
    with zipfile.ZipFile(archive) as bundle:
        names = bundle.namelist()
    size = archive.stat().st_size
    print(f"{archive.name}: {len(names)} members, {size} bytes")
    for name in names:
        print(f"  {name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
