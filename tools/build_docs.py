"""Build readable versions of the notebooks.

    python tools/build_docs.py              # all notebooks: Markdown (GitHub) + PDF (LaTeX)
    python tools/build_docs.py 03 10        # only notebooks whose name starts with 03 or 10
    python tools/build_docs.py --md-only    # skip the PDFs
    python tools/build_docs.py --report     # only the capstone report (reports/capstone_report.md -> .tex + .pdf)

Outputs:
    docs/markdown/<notebook>.md (+ <notebook>_files/ with the figures), rendered by GitHub
    docs/pdf/<notebook>.pdf, typeset with lualatex (TinyTeX) through nbconvert's LaTeX exporter

Needs lualatex (TinyTeX: run setup with -Docs / --docs) and pandoc (pypandoc_binary, in requirements.txt).\nFonts: Cambria/Consolas on Windows, DejaVu (installed with TinyTeX packages) elsewhere.
Notebooks are read, never modified: a temporary copy gets a proper title for the PDF.
"""
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import nbformat

ROOT = Path(__file__).resolve().parents[1]
DOCS = ROOT / "docs"
TEMPLATE = ROOT / "tools" / "latex" / "qnotes.tex.j2"


def find_lualatex():
    """lualatex on PATH, else the default TinyTeX location for this OS. Returns the path or None."""
    found = shutil.which("lualatex")
    if found:
        return found
    home = Path.home()
    candidates = [Path(os.environ.get("APPDATA", home)) / "TinyTeX" / "bin" / "windows" / "lualatex.exe",
                  home / "Library" / "TinyTeX" / "bin" / "universal-darwin" / "lualatex",
                  home / ".TinyTeX" / "bin" / "x86_64-linux" / "lualatex",
                  home / ".TinyTeX" / "bin" / "aarch64-linux" / "lualatex"]
    return next((str(c) for c in candidates if c.exists()), None)


def tool_env():
    env = os.environ.copy()
    extra = []
    lua = find_lualatex()
    if lua:
        extra.append(str(Path(lua).parent))
    try:
        import pypandoc
        extra.append(str(Path(pypandoc.get_pandoc_path()).parent))
    except Exception:
        pass
    env["PATH"] = os.pathsep.join(extra + [env.get("PATH", "")])
    return env


def nbconvert(args, env):
    cmd = [sys.executable, "-m", "jupyter", "nbconvert", *args]
    r = subprocess.run(cmd, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    if r.returncode != 0:
        raise RuntimeError(r.stderr[-3000:])


LIST_ITEM = re.compile(r"^\s*([-*+]|\d+\.)\s")


def pandoc_friendly(md):
    """Pandoc needs a blank line before a list that follows a paragraph (Jupyter and GitHub don't)."""
    out, fence = [], False
    for line in md.split("\n"):
        if line.lstrip().startswith("```"):
            fence = not fence
        prev = out[-1] if out else ""
        if (not fence and LIST_ITEM.match(line) and prev.strip()
                and not LIST_ITEM.match(prev) and not prev.startswith((" ", "\t", "|"))):
            out.append("")
        out.append(line)
    return "\n".join(out)


def titled_copy(nb_path, tmpdir):
    """Copy of the notebook whose first '# Title' line becomes the PDF title (and is removed from the body)."""
    nb = nbformat.read(nb_path, as_version=4)
    for cell in nb.cells:
        if cell.cell_type == "markdown":
            cell.source = pandoc_friendly(cell.source)
    first = nb.cells[0]
    m = re.match(r"#\s+(.+)", first.source) if first.cell_type == "markdown" else None
    if m:
        nb.metadata["title"] = m.group(1).strip()
        first.source = first.source[m.end():].lstrip("\n")
    out = Path(tmpdir) / nb_path.name
    nbformat.write(nb, out)
    return out


def build(nb_path, env, pdf=True):
    nbconvert(["--to", "markdown", "--output-dir", str(DOCS / "markdown"), str(nb_path)], env)
    if pdf:
        with tempfile.TemporaryDirectory() as tmp:
            copy = titled_copy(nb_path, tmp)
            nbconvert(["--to", "pdf", "--template", "latex", "--template-file", str(TEMPLATE),
                       "--PDFExporter.latex_command=['lualatex', '-interaction=nonstopmode', '{filename}']",
                       "--output-dir", str(DOCS / "pdf"), str(copy)], env)


def build_report(env, name="capstone_report"):
    """Markdown report (GitHub) -> standalone .tex and lualatex PDF, via pandoc."""
    import pypandoc
    src = ROOT / "reports" / f"{name}.md"
    common = ["--standalone", "--resource-path", str(src.parent), "-V", "geometry:margin=1in",
              "-V", "colorlinks=true", "-V", "linkcolor=blue", "-V", "urlcolor=blue",
              "-H", str(ROOT / "tools" / "latex" / "report_header.tex"), "--pdf-engine=lualatex"]
    os.environ["PATH"] = env["PATH"]
    text = pandoc_friendly(src.read_text(encoding="utf-8"))
    pypandoc.convert_text(text, "latex", format="markdown", outputfile=str(src.with_suffix(".tex")), extra_args=common)
    pypandoc.convert_text(text, "pdf", format="markdown", outputfile=str(src.with_suffix(".pdf")), extra_args=common)


def main():
    if "--report" in sys.argv:
        build_report(tool_env())
        print("report ok")
        return
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    pdf = "--md-only" not in sys.argv
    notebooks = sorted(p for p in ROOT.glob("[0-9]*.ipynb") if not args or p.name.startswith(tuple(args)))
    env = tool_env()
    if pdf and not find_lualatex():
        sys.exit("lualatex not found: run setup with -Docs (Windows) or --docs (macOS/Linux), or use --md-only.")
    (DOCS / "pdf").mkdir(parents=True, exist_ok=True)
    for nb in notebooks:
        print(f"{nb.name} ...", end=" ", flush=True)
        try:
            build(nb, env, pdf)
            print("ok")
        except RuntimeError as e:
            print("FAILED\n" + str(e))


if __name__ == "__main__":
    main()
