"""Prepare flat author folders from the official PAN18 attribution bundle."""
import argparse
import csv
import hashlib
import json
import os
import sys
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory
from zipfile import BadZipFile, ZipFile

ROOT = Path(__file__).resolve().parents[1]
if __name__ == "__main__":
    sys.path.insert(0, str(ROOT))

from attribution.download import ensure_file
from attribution.pan18 import ROOTS, read_manifest

TARGET = ROOT / "data" / "pan18"
URL = ("https://zenodo.org/records/3737849/files/"
       "pan18-cross-domain-authorship-attribution-dataset.zip?download=1")
ARCHIVE_SHA256 = "65bad94b8c6d12aa34863334c2d4eebc4ca5d83e8183f68d0c7c589448808101"


def read_problem(archive, folder):
    info = json.loads(archive.read(folder + "problem-info.json"))
    truth = json.loads(archive.read(folder + "ground-truth.json"))["ground_truth"]
    candidates = sorted(a["author-name"] for a in info["candidate-authors"])
    if not candidates or len(candidates) != len(set(candidates)):
        raise ValueError(f"{folder}: missing or duplicate candidates")
    paths = sorted(p[len(folder):] for p in archive.namelist()
                   if p.startswith(folder) and p.endswith(".txt"))
    prefix = info["unknown-folder"] + "/"
    labels = {prefix + t["unknown-text"]: t["true-author"] for t in truth}
    if (len(labels) != len(truth) or sorted(labels) != [p for p in paths if p.startswith(prefix)]
            or set(labels.values()) != set(candidates)):
        raise ValueError(f"{folder}: inconsistent test labels")

    def read(path):
        text = archive.read(folder + path).decode("utf-8-sig").strip()
        if not text or "\x00" in text:
            raise ValueError(f"Invalid text in {folder}{path}")
        return text, hashlib.sha256(" ".join(text.split()).encode()).hexdigest()

    for candidate in candidates:
        known = [p for p in paths if p.startswith(candidate + "/known")]
        if not known:
            raise ValueError(f"No references for {folder}{candidate}")
        for path in known:
            yield candidate, "reference", path, *read(path)
    for path in sorted(labels):
        yield labels[path], "test", path, *read(path)


def convert(bundle):
    """Deduplicate files while preserving every original candidate and test assignment."""
    identities, stored, files = {}, {}, {}
    rows = []
    for split, root in ROOTS.items():
        with ZipFile(BytesIO(bundle.read(root + ".zip"))) as archive:
            collection = json.loads(archive.read(root + "/collection-info.json"))
            for entry in sorted(collection, key=lambda x: x["problem-name"]):
                name, lang = entry["problem-name"], entry["language"]
                records = list(read_problem(archive, f"{root}/{name}/"))
                # Candidate numbers change across problems. Use the complete
                # reference set to resolve identity within one language and split.
                aliases = {}
                for candidate in sorted({r[0] for r in records}):
                    signature = frozenset(k for c, role, _, _, k in records
                                          if c == candidate and role == "reference")
                    identity = (split, lang, signature)
                    if identity not in identities:
                        author = f"pan18:{split}:{lang}:{candidate}"
                        if author in identities.values():
                            author = f"pan18:{split}:{lang}:{name}:{candidate}"
                        identities[identity] = author
                    aliases[candidate] = identities[identity]

                for candidate, role, original, text, key in records:
                    author = aliases[candidate]
                    if key not in stored:
                        filename = original.split("/")[-1]
                        if role == "test":
                            filename = f"{name}-{filename}"
                        path = f"{author.replace(':', '-')}/{filename}"
                        if path in files:
                            raise ValueError(f"Conflicting PAN18 filenames for {path}")
                        files[path] = text.encode("utf-8")
                        stored[key] = (author, role, path)
                    owner, kind, path = stored[key]
                    if (owner, kind) != (author, role):
                        raise ValueError(f"{name}: conflicting or overlapping content in {original}")
                    data = files[path]
                    rows.append(dict(author=author, language=lang, split=split, problem=name,
                                     candidate=candidate, role=role, original_filename=original,
                                     path=path, words=len(text.split()), bytes=len(data),
                                     sha256=hashlib.sha256(data).hexdigest()))
    stream = StringIO(newline="")
    writer = csv.DictWriter(stream, fieldnames=rows[0].keys(), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return stream.getvalue().encode("utf-8"), files


def verify_existing(folder, manifest):
    missing = set()
    seen = set()
    for row in read_manifest(manifest):
        path = folder / row["path"]
        if path in seen:
            continue
        seen.add(path)
        if not path.exists():
            missing.add(path)
        elif hashlib.sha256(path.read_bytes()).hexdigest() != row["sha256"]:
            raise ValueError(f"Local file differs. Move it aside before retrying: {path}")
    return missing


def install(folder=TARGET, archive=None):
    """Validate before publishing. Preserve user-supplied archives and local edits."""
    manifest = folder / "manifest.csv"
    if manifest.exists() and not verify_existing(folder, manifest.read_bytes()):
        return
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder.parent) as temp:
        stage = Path(temp)
        if archive is None:
            archive = stage / "pan18.zip"
            ensure_file(archive, URL, ARCHIVE_SHA256)
        elif hashlib.sha256(archive.read_bytes()).hexdigest() != ARCHIVE_SHA256:
            raise ValueError("Expected the official PAN18 ZIP from Zenodo record 3737849")
        with ZipFile(archive) as bundle:
            content, files = convert(bundle)
        missing = verify_existing(folder, content)
        for path in sorted(missing):
            relative = path.relative_to(folder).as_posix()
            path.parent.mkdir(parents=True, exist_ok=True)
            source = stage / relative
            source.parent.mkdir(parents=True, exist_ok=True)
            source.write_bytes(files[relative])
            os.link(source, path)
        if not manifest.exists():
            temporary = stage / "manifest.csv"
            temporary.write_bytes(content)
            os.link(temporary, manifest)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", nargs="?", type=Path,
                        help="Use a local official outer ZIP instead of downloading it.")
    args = parser.parse_args()
    try:
        install(TARGET, args.archive)
    except (OSError, ValueError, BadZipFile, KeyError) as error:
        parser.exit(1, f"PAN18 setup failed. {error}\nSource: {URL}\n")
    print("PAN18 is ready in", TARGET)
