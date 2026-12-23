#!/usr/bin/env python3
"""Build the Offroad-Workbench application from this release source snapshot."""
import argparse
import hashlib
from pathlib import Path
import shutil
import subprocess
import tempfile

ROOT = Path(__file__).resolve().parent
PACKAGING = ROOT / "packaging"
OUTPUT_NAME = "offroad-workbench_1.1.0-3_all.deb"
REPO = ROOT.parent


def copy_file(source, target, executable=False):
    target.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(source, target)
    target.chmod(0o755 if executable else 0o644)


def build(output):
    output.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="offroad-deb-build-") as temporary:
        package = Path(temporary) / "package"
        share = package / "usr/share/offroad-workbench"
        app = share / "app"
        app.mkdir(parents=True)
        commit = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
        archive = subprocess.check_output(["git", "-C", str(REPO), "archive", commit])
        subprocess.run(["tar", "--exclude=__pycache__", "--exclude=*.pyc", "--exclude=linux_package",
                        "--exclude=tests", "-x", "-C", str(app)], input=archive, check=True)
        for path in package.rglob("*"):
            if path.is_dir():
                path.chmod(0o755)
            elif path.is_file():
                path.chmod(0o755 if path.suffix == ".sh" else 0o644)

        for name in ("desktop.py", "desktop_ui.py"):
            copy_file(PACKAGING / name, share / name)
        (share / "SOURCE_COMMIT").write_text(commit + "\n")
        copy_file(PACKAGING / "offroad-workbench", package / "usr/bin/offroad-workbench", True)
        copy_file(PACKAGING / "offroad-workbench.desktop",
                  package / "usr/share/applications/io.github.Trveen.OffroadWorkbench.desktop")
        copy_file(PACKAGING / "offroad-workbench.svg",
                  package / "usr/share/icons/hicolor/scalable/apps/offroad-workbench.svg")
        doc = package / "usr/share/doc/offroad-workbench"
        copy_file(PACKAGING / "README.Debian.md", doc / "README.Debian.md")
        copy_file(PACKAGING / "copyright", doc / "copyright")

        debian = package / "DEBIAN"
        debian.mkdir()
        files = sorted(file for file in (package / "usr").rglob("*") if file.is_file())
        installed_size = (sum(file.stat().st_size for file in files) + 1023) // 1024
        (debian / "control").write_text(
            (PACKAGING / "control").read_text() + f"Installed-Size: {installed_size}\n"
        )
        (debian / "md5sums").write_text(
            "".join(f"{hashlib.md5(file.read_bytes()).hexdigest()}  {file.relative_to(package)}\n" for file in files)
        )
        destination = output / OUTPUT_NAME
        subprocess.run(["dpkg-deb", "--root-owner-group", "--build", str(package), str(destination)], check=True)
        return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=ROOT / "dist")
    args = parser.parse_args()
    print(build(args.output.resolve()))
