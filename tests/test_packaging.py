import subprocess
import sys
import zipfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def test_the_built_wheel_contains_every_subpackage(tmp_path):
    subprocess.run(
        [sys.executable, "-m", "pip", "wheel", "--no-deps", "--no-build-isolation", "-q", "-w", str(tmp_path), str(REPO)],
        check=True,
    )
    wheel = next(tmp_path.glob("somop-*.whl"))
    built = set(zipfile.ZipFile(wheel).namelist())

    expected = {path.relative_to(REPO).as_posix() for path in (REPO / "somop").rglob("*.py")}

    assert expected - built == set()
