"""Record which code and library versions produced each script's outputs in results/.

Usage:  python scripts/write_provenance.py run_studies [run_uncertainty ...]
`make results` calls this after each script. It updates one line per script in
results/PROVENANCE.txt and keeps the other lines, so rerunning one script does not
make the rest look newer than they are.
"""

import subprocess
import sys
from datetime import date
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FILE = ROOT / "results" / "PROVENANCE.txt"
PACKAGES = ("numpy", "scipy", "matplotlib", "CoolProp")
HEADER = """\
# Which code produced the outputs of each script in results/ (written by scripts/write_provenance.py).
# commit: git commit the script ran at; "+dirty" means there were uncommitted changes to tracked files,
# so the outputs may not match that commit exactly. A script with no line here last ran before this file
# existed, so the code behind its outputs is unknown. Regenerate everything with `make results`.
"""


def git(*args: str) -> str:
    return subprocess.run(["git", *args], cwd=ROOT, capture_output=True, text=True, check=True).stdout.strip()


def pkg_version(name: str) -> str:
    try:
        return version(name)
    except PackageNotFoundError:
        return "missing"


def line_for(script: str) -> str:
    # results/ itself is excluded: the scripts have just rewritten it, which is the point, not a code change
    dirty = git("status", "--porcelain", "--untracked-files=no", "--", ".", ":(exclude)results")
    commit = git("rev-parse", "--short", "HEAD") + ("+dirty" if dirty else "")
    libs = " ".join(f"{p}={pkg_version(p)}" for p in PACKAGES)
    py = ".".join(map(str, sys.version_info[:3]))
    return f"{script:18s} commit={commit:14s} date={date.today().isoformat()}  python={py} {libs}"


def main(scripts: list[str]) -> None:
    allow_dirty = "--allow-dirty" in scripts
    scripts = [a for a in scripts if a != "--allow-dirty"]
    if not scripts:
        sys.exit(__doc__)
    if not allow_dirty and git("status", "--porcelain", "--untracked-files=no", "--", ".", ":(exclude)results"):
        # A "+dirty" hash cannot identify the code that made a result (issue #36): commit first.
        sys.exit("write_provenance: uncommitted changes outside results/. Commit them and rerun the script, "
                 "or pass --allow-dirty for a throwaway run (the line is then marked +dirty).")
    lines = {}
    if FILE.exists():
        for ln in FILE.read_text().splitlines():
            if ln and not ln.startswith("#"):
                lines[ln.split()[0]] = ln
    for s in scripts:
        lines[Path(s).stem] = line_for(Path(s).stem)
    FILE.write_text(HEADER + "\n".join(lines[k] for k in sorted(lines)) + "\n")


if __name__ == "__main__":
    main(sys.argv[1:])
