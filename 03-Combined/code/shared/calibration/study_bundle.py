"""Build and validate a complete stand-alone bundle with audited, frozen weights."""

from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from shutil import copytree
from tempfile import TemporaryDirectory
from zipfile import ZIP_DEFLATED, ZipFile

from region_layout import read

from .data import digest
from .package import checksums, verify_bundle
from .resident_build import OUT


@dataclass(frozen=True)
class StudyBundle:
    root: Path
    name: str
    labels: Callable
    scripts: Callable
    verify: Callable

    @property
    def runtime(self):
        return self.root / "runtime"

    def check(self, path, lock):
        files = self.scripts(lock)
        if any((path / name).read_text() != code for name, code in files.items()) or {
            p.name for p in (path / "weights").iterdir()
        } != set(self.labels()):
            raise ValueError("Changed two-bit runtime")
        for name, k in self.labels().items():
            model = path / "weights" / name
            current = {f.name: digest(f) for f in model.iterdir()}
            if (
                current
                != {f.name: digest(f) for f in (self.root / "packed" / k).iterdir()}
                or current["weights.bin"] != lock["records"][k]["payload_sha256"]
            ):
                raise ValueError("Changed two-bit model")
        files = "".join(
            f"{digest(f)}  {f.relative_to(path)}\n"
            for f in sorted(path.rglob("*"))
            if f.is_file() and f.name != "SHA256SUMS"
        )
        if files != (path / "SHA256SUMS").read_text():
            raise ValueError("Checksum mismatch")

    def stage(self):
        lock = self.verify()
        verify_bundle("m04-3338", OUT)
        if not self.runtime.exists():
            with TemporaryDirectory(dir=self.root) as work:
                path = Path(work) / "package"
                path.mkdir()
                for name, code in self.scripts(lock).items():
                    (path / name).write_text(code)
                for name, k in self.labels().items():
                    copytree(self.root / "packed" / k, path / "weights" / name)
                listing = "".join(
                    f"{digest(f)}  {f.relative_to(path)}\n"
                    for f in sorted(path.rglob("*"))
                    if f.is_file()
                )
                (path / "SHA256SUMS").write_text(listing)
                self.check(path, lock)
                path.rename(self.runtime)
        self.check(self.runtime, lock)
        return self.runtime

    def publish(self):
        src = self.stage()
        verified = read(self.root / "verified.json")
        if verified["package"] != digest(src / "SHA256SUMS") or set(
            verified["cases"]
        ) != set(self.labels()):
            raise ValueError("Incomplete GPU test")
        archive = self.name + "-adaptive.zip"
        if not (OUT / self.name).exists() and not (OUT / archive).exists():
            with TemporaryDirectory(dir=OUT) as tmp:
                base = Path(tmp)
                copytree(src, base / self.name)
                with ZipFile(
                    base / archive, "x", compression=ZIP_DEFLATED, compresslevel=6
                ) as z:
                    for f in sorted((base / self.name).rglob("*")):
                        if f.is_file():
                            z.write(f, f.relative_to(base))
                verify_bundle(self.name, base)
                (base / self.name).rename(OUT / self.name)
                (base / archive).rename(OUT / archive)
        self.check(OUT / self.name, self.verify())
        print(archive, verify_bundle(self.name, OUT))
        checksums(OUT)
