"""Stage a small, root-owned Python and Bash runtime for NsJail.

The launcher needs chroot and setuid privileges. Model commands run as a
separate unprivileged user. No host directories are mounted into the jail.
"""

from __future__ import annotations

import pathlib
import re
import shutil
import subprocess
import sys
import sysconfig

TOOLS = (
    "bash",
    "ls",
    "cat",
    "sed",
    "grep",
    "head",
    "tail",
    "mkdir",
    "rm",
    "cp",
    "mv",
    "touch",
    "sort",
    "wc",
    "tee",
    "sleep",
    "timeout",
    "true",
    "printf",
    "env",
    "ln",
    "nl",
)


def build_runtime(root: pathlib.Path) -> None:
    """Copy Python, NumPy, SciPy and their libraries into a new root.

    Args:
        root: New directory owned by the privileged controller. It must not
            contain credentials, model files or other controller data.
    """
    import numpy  # Only the sandbox runtime needs this optional dependency.
    import scipy

    root.mkdir(mode=0o755, parents=True, exist_ok=False)

    def copy(source: pathlib.Path) -> None:
        target = root / source.relative_to("/")
        if not target.exists():
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(source, target)

    stdlib = pathlib.Path(sysconfig.get_path("stdlib"))
    ignored = shutil.ignore_patterns(
        "site-packages",
        "__pycache__",
        "test",
        "tests",
        "idlelib",
        "tkinter",
        "turtledemo",
        "sitecustomize.py",
        "usercustomize.py",
    )
    shutil.copytree(stdlib, root / stdlib.relative_to("/"), ignore=ignored)
    # The copied interpreter discovers its base site-packages, not the host
    # controller's venv or an offline pip --target directory.
    base_packages = subprocess.check_output(
        [
            sys._base_executable,
            "-I",
            "-c",
            "import sysconfig; print(sysconfig.get_path('purelib'))",
        ],
        text=True,
    ).strip()
    destination = root / pathlib.Path(base_packages).relative_to("/")
    destination.mkdir(parents=True, exist_ok=True)
    for module in (numpy, scipy):
        package = pathlib.Path(module.__file__).parent
        for directory in (package, package.with_name(package.name + ".libs")):
            if directory.exists():
                shutil.copytree(
                    directory, destination / directory.name, ignore=ignored
                )
    executables = [pathlib.Path(sys.executable)]
    executables += [
        pathlib.Path(shutil.which(name)).resolve() for name in TOOLS
    ]
    for executable in executables:
        copy(executable)
    for binary in [*executables, *root.rglob("*.so")]:
        for attempt in range(2):
            try:
                result = subprocess.run(
                    ["ldd", str(binary)],
                    capture_output=True,
                    text=True,
                    timeout=30,
                    check=False,
                )
                break
            except subprocess.TimeoutExpired:
                if attempt:
                    raise
        for library in re.findall(r"(/[^\s()]+)", result.stdout):
            path = pathlib.Path(library)
            if not path.is_relative_to(root):
                copy(path)
    (root / "bin").symlink_to("usr/bin")
    for name in ("python", "python3"):
        alias = root / "usr/bin" / name
        if not alias.exists():
            alias.symlink_to(sys.executable)
    # A copied package must never become writable by a sandbox UID.
    for path in root.rglob("*"):
        if not path.is_symlink():
            path.chmod(path.stat().st_mode & ~0o022)
