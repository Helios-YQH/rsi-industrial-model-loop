"""Verify and unpack the contest archives into the local inputs directory."""
import os
from pathlib import Path
import tarfile
from tempfile import TemporaryDirectory
import zipfile

from app.baseline_runtime import INPUTS, ROOT, sha256


ARCHIVES = {
    "A": ("cpu-a-guide-20261110-v1.zip", "7a992b92d92c807869c3eccf25b3bf82dcdeba9174e161d6e8b61d82c3ec8851"),
    "B": ("cpu-b-rul-20261110-v1.zip", "68db6a72c29bac11a4f86e97d9c1f524d35695464fd5f3f6d131f1431bc69d68"),
    "C": ("cpu-c-guide-20261110-v1.zip", "6cb8784e2cab7ee93453e756abf54c168721c667ca0c2c1327f5faae96e4211f"),
    "contest-harness-sdk-1.0.4": (
        "contest-harness-sdk-1.0.4.tar.gz", "7afd282d6b5fd889d64d0515a67d169806970e36200689b18d2040026167a4af",
    ),
}

#: Archives are not stored in git; locally they live in ``_archive/vendor`` (or
#: ``$CONTEST_ARCHIVE_DIR``, which the Docker build sets to ``/src/vendor``).
ARCHIVE_DIR = Path(os.environ.get("CONTEST_ARCHIVE_DIR", ROOT / "_archive/vendor"))


def prepare(inputs=INPUTS):
    for filename, expected in ARCHIVES.values():
        if sha256(ARCHIVE_DIR / filename) != f"sha256:{expected}":
            raise ValueError(f"Archive digest mismatch: {filename}")

    inputs.mkdir(parents=True, exist_ok=True)
    for name, (filename, _) in ARCHIVES.items():
        target = inputs / name
        if target.is_dir():
            print(f"Already prepared: {name}")
            continue

        with TemporaryDirectory(prefix=".prepare-", dir=inputs) as temporary:
            staging = Path(temporary)
            if filename.endswith(".zip"):
                with zipfile.ZipFile(ARCHIVE_DIR / filename) as archive:
                    archive.extractall(staging / name)
            else:
                with tarfile.open(ARCHIVE_DIR / filename, "r:gz") as archive:
                    archive.extractall(staging, filter="data")
            (staging / name).rename(target)
        print(f"Prepared: {name}")


if __name__ == "__main__":
    prepare()
