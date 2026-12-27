"""Locations in results/ (see results/README.md).

   figures/  .png      tables/  .txt      numerical/  .npz
   sims/D0.1/ (gauss_*, s3_*, sc_*, sc2_check_*)   sims/validation/ (val1d_*, check_*)
   sims/D1_partial/ (aD_*)   sims/early_scans_tri_fcc/ (scan*)   archive/ (superseded figures)
rp(name): path of an existing file anywhere under results/.   out(name): where a new file of that name goes.
"""

from pathlib import Path

RES = Path(__file__).resolve().parent / "results"


def out(name: str) -> Path:
    """Path in results/ for a new file: the folder follows from the extension and the prefix. Creates the folder."""
    ext = Path(name).suffix
    if ext == ".png":
        sub = "figures"
    elif ext == ".txt":
        sub = "tables"
    elif ext == ".npz":
        sub = "numerical"
    elif ext == ".csv":
        if name.startswith(("val1d_", "check_")):
            sub = "sims/validation"
        elif name.startswith("aD_"):
            sub = "sims/D1_partial"
        elif name.startswith("scan"):
            sub = "sims/early_scans_tri_fcc"
        else:
            sub = "sims/D0.1"
    else:
        sub = "."
    p = RES / sub / name
    p.parent.mkdir(parents=True, exist_ok=True)
    return p


def unused(path: Path) -> Path:
    """Returns `path`, or stops the program if it exists: results are not in git, so an overwritten file is lost."""
    if path.exists():
        raise SystemExit(f"{path} exists: choose another name, or move it away first")
    return path


def rp(name: str) -> Path:
    """Path of the file `name` in results/, wherever it is.

    A file that does not exist gets the path that out() gives it. Copies in archive/ do not count.

    Raises:
        RuntimeError: Several files have this name.
    """
    hits = [p for p in RES.rglob(name) if "archive" not in p.parts]
    if len(hits) > 1:
        raise RuntimeError(f"{name}: several copies under results/: {hits}")
    return hits[0] if hits else out(name)
