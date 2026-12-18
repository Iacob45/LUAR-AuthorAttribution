"""Read the prepared PAN18 texts and reconstruct the official attribution problems."""
import csv
from collections import defaultdict
from dataclasses import dataclass, field
from hashlib import sha256
from io import StringIO
from pathlib import Path
from random import Random

ROOTS = {
    "test": "pan18-cross-domain-authorship-attribution-test-dataset2-2018-04-20",
    "train": "pan18-cross-domain-authorship-attribution-training-dataset-2017-12-02",
}
LANGUAGES = ("en", "fr", "it", "pl", "sp")
# The reviewed manifest pins the original problem memberships, roles and text hashes.
MANIFEST_SHA256 = "634554fb12cad2983d2b2c060388daa95a1dea167c7f4f2b2014230f7be50faf"


@dataclass
class Catalog:
    references: dict[str, list[str]]
    unknowns: dict[str, list[str]]
    aliases: dict[str, str]
    filenames: dict[str, str] = field(default_factory=dict)


@dataclass
class Problem:
    name: str
    references: dict[str, list[str]]
    tests: list[tuple[str, str]]
    newcomers: list[str]
    manifest: dict


def read_manifest(data):
    if sha256(data).hexdigest() != MANIFEST_SHA256:
        raise ValueError("Unexpected PAN18 manifest. Check the prepared dataset and setup version.")
    return csv.DictReader(StringIO(data.decode("utf-8")))


def _records(folder, language, split):
    """Read each unique file once, retaining one record per official appearance."""
    if language != "all" and language not in LANGUAGES:
        raise ValueError("Unsupported PAN18 language")
    if split != "all" and split not in ROOTS:
        raise ValueError("Unsupported PAN18 split")
    folder = Path(folder)
    texts = {}
    for row in read_manifest((folder / "manifest.csv").read_bytes()):
        if split not in ("all", row["split"]) or language not in ("all", row["language"]):
            continue
        path = row["path"]
        if path not in texts:
            data = (folder / path).read_bytes()
            if sha256(data).hexdigest() != row["sha256"]:
                raise ValueError(f"PAN18 checksum mismatch for {path}")
            texts[path] = data.decode("utf-8")
        yield row, texts[path]


def load_catalog(folder, language="en", split="all") -> Catalog:
    """Import each distinct work once and retain the original local candidate aliases."""
    catalog = Catalog({}, {}, {})
    seen = set()
    for row, text in _records(folder, language, split):
        author = row["author"]
        alias = "/".join(row[k] for k in ("split", "language", "problem", "candidate"))
        catalog.aliases[alias] = author
        path = row["path"]
        if path in seen:
            continue
        seen.add(path)
        catalog.references.setdefault(author, [])
        catalog.unknowns.setdefault(author, [])
        groups = catalog.references if row["role"] == "reference" else catalog.unknowns
        groups[author].append(text)
        key = sha256(" ".join(text.split()).encode()).hexdigest()
        catalog.filenames[key] = path.split("/")[-1]
    if not catalog.references:
        raise ValueError("No matching PAN18 authors")
    return catalog


def _sample(name, records, seed):
    known = defaultdict(dict)
    labels, tests, duplicates, seen = {}, [], {}, {}
    for row, text in records:
        candidate, path = row["candidate"], row["original_filename"]
        first = seen.setdefault(row["path"], path)
        if path != first:
            duplicates[path] = first
        if row["role"] == "reference":
            if path == first:
                known[candidate][path] = text
        else:
            # Even repeated texts count once per original test case.
            labels[path] = candidate
            tests.append((candidate, text))

    authors = sorted(known)
    rng = Random() if seed is None else Random(f"{seed}/{name}")
    newcomers = sorted(rng.sample(authors, max(1, round(len(authors) / 5))))
    selected, references = {}, {}
    for author in authors:
        if len(known[author]) < 5:
            raise ValueError(f"{name}/{author}: need five distinct known works")
        selected[author] = rng.sample(sorted(known[author]), 5)
        references[author] = [known[author][path] for path in selected[author]]
    manifest = dict(archive=ROOTS["test"] + ".zip", name=name, seed=seed, newcomers=newcomers,
                    references=selected, tests=labels, duplicates=duplicates)
    if seed is None:
        manifest["rotation_offset"] = rng.randrange(5)
    return Problem(name, references, tests, newcomers, manifest)


def load_problems(folder, seed=None) -> list[Problem]:
    groups = defaultdict(list)
    for row, text in _records(folder, "en", "test"):
        groups[row["problem"]].append((row, text))
    if len(groups) != 4:
        raise ValueError("Expected four English PAN18 test problems")
    return [_sample(name, groups[name], seed) for name in sorted(groups)]
