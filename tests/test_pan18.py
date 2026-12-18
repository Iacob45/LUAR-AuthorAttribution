import json
import tempfile
import unittest
from hashlib import sha256
from io import BytesIO
from pathlib import Path
from unittest.mock import call, patch
from zipfile import ZipFile

from scripts import setup_pan18 as setup
from attribution.pan18 import ROOTS, load_catalog, load_problems


def bundle(overlap=False, missing_test=False):
    root = "pan18-cross-domain-authorship-attribution-test-dataset2-2018-04-20"
    authors = ["candidate1", "candidate2"]
    info = {"unknown-folder": "unknown",
            "candidate-authors": [{"author-name": a} for a in authors]}
    collection = [{"problem-name": f"problem{i}", "language": "en"} for i in range(4)]
    inner = BytesIO()
    with ZipFile(inner, "w") as archive:
        archive.writestr(root + "/collection-info.json", json.dumps(collection))
        for problem in collection:
            folder = root + "/" + problem["problem-name"] + "/"
            archive.writestr(folder + "problem-info.json", json.dumps(info))
            for author in authors:
                for i in range(6):
                    archive.writestr(f"{folder}{author}/known{i}.txt",
                                     f"Reference {author} {i % 5}")
            truth = []
            for i, author in enumerate(authors + authors[:1]):
                path = f"unknown{i}.txt"
                truth.append({"true-author": author, "unknown-text": path})
                text = f"Reference  {author} 0" if overlap else f"Test {author}"
                if not missing_test or i > 0:
                    archive.writestr(folder + "unknown/" + path, text)
            archive.writestr(folder + "ground-truth.json", json.dumps({"ground_truth": truth}))
    outer = BytesIO()
    with ZipFile(outer, "w") as archive:
        archive.writestr(root + ".zip", inner.getvalue())
    return outer


def catalog_bundle(conflict=None):
    """The same author changes candidate number in the second problem."""
    outer = BytesIO()
    with ZipFile(outer, "w") as bundle_file:
        for split, root in ROOTS.items():
            inner = BytesIO()
            collection = []
            with ZipFile(inner, "w") as archive:
                for i, (lang, author, owner) in enumerate([
                    ("en", "candidate1", "Ada"), ("en", "candidate2", "Ada"),
                    ("en", "candidate1", "Bob"), ("fr", "candidate1", "Lou"),
                ]):
                    name = f"problem{i}"
                    collection.append({"problem-name": name, "language": lang})
                    folder = f"{root}/{name}/"
                    info = {"unknown-folder": "unknown", "candidate-authors": [{"author-name": author}]}
                    archive.writestr(folder + "problem-info.json", json.dumps(info))
                    truth = [{"unknown-text": "query.txt", "true-author": author}]
                    archive.writestr(folder + "ground-truth.json", json.dumps({"ground_truth": truth}))
                    for j in range(7):
                        work = f"{split} {owner} {j % 6}"
                        if i == 2 and j == 1 and conflict == "partial":
                            work = f"{split} Ada 1"
                        archive.writestr(f"{folder}{author}/known{j}.txt", work)
                    test = f"{split} {owner} query"
                    if i == 2 and conflict == "owner":
                        test = f"{split} Ada query"
                    if i == 2 and conflict == "role":
                        test = f"{split} Ada 1"
                    archive.writestr(folder + "unknown/query.txt", test)
                archive.writestr(root + "/collection-info.json", json.dumps(collection[::-1]))
            bundle_file.writestr(root + ".zip", inner.getvalue())
    return outer


class PreparedTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.archive = self.root / "fixture.zip"
        self.output = self.root / "pan18"

    def prepare(self, source, *, download=False):
        data = source.getvalue()
        with ZipFile(source) as bundle_file:
            manifest, _ = setup.convert(bundle_file)
        for key, value in [("attribution.pan18.MANIFEST_SHA256", sha256(manifest).hexdigest()),
                           ("scripts.setup_pan18.ARCHIVE_SHA256", sha256(data).hexdigest())]:
            patcher = patch(key, value)
            patcher.start()
            self.addCleanup(patcher.stop)
        if download:
            with patch("attribution.download.urlopen", return_value=BytesIO(data)):
                setup.install(self.output)
        else:
            self.archive.write_bytes(data)
            setup.install(self.output, self.archive)
        return self.output


class CatalogTests(PreparedTests):
    def test_all_known_works_and_labels_are_deduplicated_across_problems(self):
        catalog = load_catalog(self.prepare(catalog_bundle()))
        self.assertEqual(len(catalog.references), 4)
        self.assertEqual(len(catalog.aliases), 6)
        ada = catalog.aliases["test/en/problem0/candidate1"]
        self.assertEqual(ada, "pan18:test:en:candidate1")
        self.assertEqual(ada, catalog.aliases["test/en/problem1/candidate2"])
        self.assertNotEqual(ada, catalog.aliases["test/en/problem2/candidate1"])
        self.assertNotEqual(ada, catalog.aliases["train/en/problem0/candidate1"])
        self.assertEqual(catalog.references[ada], [f"test Ada {i}" for i in range(6)])
        self.assertEqual(catalog.unknowns[ada], ["test Ada query"])

    def test_language_and_split_selection(self):
        dataset = self.prepare(catalog_bundle())
        catalog = load_catalog(dataset, language="fr", split="train")
        self.assertEqual(catalog.unknowns, {"pan18:train:fr:candidate1": ["train Lou query"]})
        self.assertEqual(len(load_catalog(dataset, language="all").references), 6)
        self.assertEqual(len(load_catalog(dataset, split="test").references), 2)
        for options in ({"language": "de"}, {"split": "invalid"}, {"language": "pl"}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                load_catalog(dataset, **options)

    def test_rejects_conflicting_content_across_problems(self):
        for conflict in ("partial", "role", "owner"):
            with self.subTest(conflict=conflict), self.assertRaisesRegex(ValueError, "conflicting"):
                self.prepare(catalog_bundle(conflict))


class SetupTests(PreparedTests):
    def test_flat_files_local_zip_and_safe_reruns(self):
        source = catalog_bundle()
        folder = self.prepare(source)
        self.assertEqual(self.archive.read_bytes(), source.getvalue())
        self.assertEqual(len(list(folder.glob("*/*.txt"))), 42)
        author = folder / "pan18-test-en-candidate1"
        self.assertEqual((author / "known0.txt").read_text(), "test Ada 0")
        query = author / "problem0-query.txt"
        self.assertEqual(query.read_text(), "test Ada query")
        with patch("attribution.download.urlopen") as fetch:
            setup.install(folder)
            fetch.assert_not_called()
        query.unlink()
        setup.install(folder, self.archive)
        self.assertEqual(query.read_text(), "test Ada query")
        query.write_text("manual edit")
        with self.assertRaisesRegex(ValueError, "Local file differs"):
            setup.install(folder, self.archive)
        with self.assertRaisesRegex(ValueError, "checksum"):
            load_catalog(folder)
        self.assertEqual(query.read_text(), "manual edit")

    def test_download_is_temporary_and_tampered_manifest_is_rejected(self):
        folder = self.prepare(catalog_bundle(), download=True)
        self.assertEqual(list(self.root.iterdir()), [folder])
        manifest = folder / "manifest.csv"
        manifest.write_bytes(manifest.read_bytes().replace(b"query.txt", b"unsafe.txt"))
        with self.assertRaisesRegex(ValueError, "manifest"):
            setup.install(folder)
        with self.assertRaisesRegex(ValueError, "manifest"):
            load_catalog(folder)

    def test_invalid_archive_creates_no_files(self):
        self.archive.write_bytes(b"invalid")
        with self.assertRaisesRegex(ValueError, "official PAN18"):
            setup.install(self.output, self.archive)
        self.assertFalse(self.output.exists())


class Pan18Test(PreparedTests):
    def setUp(self):
        super().setUp()
        subset = patch.dict(ROOTS, {"test": ROOTS["test"]}, clear=True)
        subset.start()
        self.addCleanup(subset.stop)

    def test_unseeded_draw_uses_fresh_randomness_and_records_one_rotation_per_problem(self):
        self.prepare(bundle())
        with patch("attribution.pan18.Random") as random:
            rng = random.return_value
            rng.sample.side_effect = lambda items, count: items[:count]
            rng.randrange.side_effect = [3, 0, 4, 1]
            problems = load_problems(self.output)
        self.assertEqual(random.call_args_list, [call()] * 4)
        self.assertEqual(rng.randrange.call_args_list, [call(5)] * 4)
        self.assertTrue(all(p.manifest["seed"] is None for p in problems))
        self.assertEqual([p.manifest["rotation_offset"] for p in problems], [3, 0, 4, 1])

    def test_seeded_references_and_fixed_official_tests(self):
        self.prepare(bundle())
        problems = load_problems(self.output, seed=42)
        self.assertEqual(len(problems), 4)
        for seed in (0, 42):
            first = load_problems(self.output, seed=seed)
            self.assertEqual(first, load_problems(self.output, seed=seed))
            for problem in first:
                self.assertEqual(problem.manifest["seed"], seed)
                self.assertNotIn("rotation_offset", problem.manifest)
        other_seed = load_problems(self.output, seed=7)
        self.assertNotEqual(problems[0].references, other_seed[0].references)
        for problem, other in zip(problems, other_seed):
            self.assertEqual(len(problem.newcomers), 1)
            self.assertIn(problem.newcomers[0], problem.references)
            self.assertEqual(len(problem.tests), 3)
            self.assertEqual(problem.tests, other.tests)
            self.assertEqual(problem.tests[0], problem.tests[2])
            self.assertEqual(len(problem.manifest["duplicates"]), 3)
            self.assertNotIn("Reference ", json.dumps(problem.manifest))
            for author, texts in problem.references.items():
                self.assertEqual(len(set(texts)), 5)
                paths = problem.manifest["references"][author]
                expected = {f"{author}/known{i}.txt": f"Reference {author} {i}"
                            for i in range(5)}
                self.assertEqual(texts, [expected[path] for path in paths])

    def test_rejects_normalized_reference_test_overlap(self):
        with self.assertRaisesRegex(ValueError, "overlapping"):
            self.prepare(bundle(overlap=True))

    def test_rejects_missing_official_test(self):
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            self.prepare(bundle(missing_test=True))
