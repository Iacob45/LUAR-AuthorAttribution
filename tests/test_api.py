import tempfile
import time
import unittest
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from attribution.api import MAX_BYTES, create_app
from attribution.core import Library


class EncoderStub:
    version = "test"

    def encode(self, text):
        self.last_text = text
        return [text.count("a"), text.count("b"), text.count("c"), 1]


class ApiTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = folder.name
        self.encoder = EncoderStub()
        self.client = TestClient(create_app(Library(self.encoder, self.folder)))

    def upload(self, name, *texts):
        return self.client.post("/authors", data={"name": name},
                                files=[("files", ("work.txt", text)) for text in texts])

    def train(self):
        response = self.client.post("/train")
        self.assertEqual(response.status_code, 202)
        url = "/jobs/" + response.json()["id"]
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            job = self.client.get(url).json()
            if job["status"] != "running":
                break
            time.sleep(.05)
        self.assertEqual(job["status"], "completed", job)
        return job

    def test_round_trip(self):
        self.assertEqual(self.client.post("/train").status_code, 409)
        self.assertEqual(self.upload("A", "aaa", "aaaa").json()["added"], 2)
        self.upload("B", "bbb")
        self.upload("C", "ccc")
        self.assertEqual(self.upload("D", "aaa").status_code, 409)
        query = {"text": "aaaaaaaa"}
        top = self.client.post("/predict", json=query).json()["candidates"]
        self.assertEqual(len(top), 3)
        self.assertEqual(top[0]["author"], "A")
        methods = ("logistic", "logistic_balanced")
        for method in methods:
            query["method"] = method
            self.assertEqual(self.client.post("/predict", json=query).status_code, 409)
        job = self.train()
        self.assertEqual(job["extraction_s"], 0)
        self.assertGreater(job["fit_s"], 0)
        self.assertEqual(set(job["fit_by_method_s"]), set(methods))
        self.assertAlmostEqual(job["fit_s"], sum(job["fit_by_method_s"].values()))
        self.client = TestClient(create_app(Library(EncoderStub(), self.folder)))
        state = self.client.get("/authors").json()
        self.assertTrue(state["classifier_ready"])
        self.assertTrue(state["balanced_ready"])
        for method in methods:
            query["method"] = method
            result = self.client.post("/predict", json=query).json()
            self.assertEqual(result["method"], method)
            self.assertEqual(result["candidates"][0]["author"], "A")
        self.upload("D", "abc")
        state = self.client.get("/authors").json()
        self.assertFalse(state["classifier_ready"])
        self.assertFalse(state["balanced_ready"])
        for method in methods:
            query["method"] = method
            self.assertEqual(self.client.post("/predict", json=query).status_code, 409)

    def test_file_predictions_match_text_without_modifying_collection(self):
        self.upload("A", "aaa", "aaaa")
        self.upload("B", "bbb")
        self.upload("C", "ccc")
        self.train()
        state = self.client.get("/authors").json()
        directory = Path(self.folder)
        saved = {p.name: p.read_bytes() for p in directory.iterdir()}
        text = "A café by the sea.\nA cab at dawn."
        files = {"file": ("sample.TXT", text.encode("utf-8-sig"), "text/plain")}
        for method in ("cosine", "logistic", "logistic_balanced"):
            with self.subTest(method=method):
                result = self.client.post("/predict/file", data={"method": method}, files=files)
                self.assertEqual(result.status_code, 200, result.text)
                self.assertEqual(self.encoder.last_text, text)
                expected = self.client.post("/predict", json={"text": text, "method": method})
                self.assertEqual(result.json(), expected.json())
        self.assertEqual(self.client.get("/authors").json(), state)
        self.assertEqual({p.name: p.read_bytes() for p in directory.iterdir()}, saved)
        self.upload("A", "abc")
        for method in ("logistic", "logistic_balanced"):
            result = self.client.post("/predict/file", data={"method": method}, files=files)
            self.assertEqual(result.status_code, 409)

    def test_file_prediction_defaults_to_cosine_and_requires_current_classifiers(self):
        files = {"file": ("query.txt", b"aaa")}
        self.assertEqual(self.client.post("/predict/file", files=files).status_code, 409)
        self.upload("A", "aaaa")
        result = self.client.post("/predict/file", files=files)
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json()["method"], "cosine")
        for method in ("logistic", "logistic_balanced"):
            result = self.client.post("/predict/file", files=files, data={"method": method})
            self.assertEqual(result.status_code, 409)

    def test_file_prediction_validation(self):
        self.upload("A", "aaa")
        url = "/predict/file"
        upload = ("file", ("sample.txt", b"aaa"))
        self.assertEqual(self.client.post(url).status_code, 422)
        self.assertEqual(self.client.post(url, files=[upload, upload]).status_code, 422)
        extra = ("other", ("second.txt", b"bbb"))
        self.assertEqual(self.client.post(url, files=[upload, extra]).status_code, 422)
        self.assertEqual(self.client.post(url, files=[upload], data={"method": "bad"}).status_code, 422)
        for name, data, status in (("x.pdf", b"abc", 415), ("x.txt", b"\xff", 422),
                                   ("x.txt", b"", 422), ("x.txt", b" \n", 422),
                                   ("x.txt", b"a\x00b", 422)):
            with self.subTest(name=name, data=data):
                self.assertEqual(self.client.post(url, files={"file": (name, data)}).status_code, status)
        limit = "é".encode("utf-8") * (MAX_BYTES // 2)
        for content, status in ((limit, 200), (limit + b"a", 413)):
            result = self.client.post(url, files={"file": ("query.txt", content)})
            self.assertEqual(result.status_code, status, result.text)

    def test_legacy_archive_keeps_standard_predictions_available(self):
        self.upload("A", "aaa")
        self.upload("B", "bbb")
        library = Library(EncoderStub(), self.folder)
        # Reproduce the original file format, which held a single classifier.
        np.savez(library.model_path, revision=library.revision, names=["A", "B"],
                 weights=[[1., 0., 0., 0.], [0., 1., 0., 0.]], bias=[0., 0.])
        with TestClient(create_app(Library(EncoderStub(), self.folder))) as client:
            state = client.get("/authors").json()
            self.assertTrue(state["classifier_ready"])
            self.assertFalse(state["balanced_ready"])
            query = {"text": "aaa", "method": "logistic"}
            self.assertEqual(client.post("/predict", json=query).json()["candidates"][0]["author"], "A")
            query["method"] = "logistic_balanced"
            self.assertEqual(client.post("/predict", json=query).status_code, 409)

    def test_validation(self):
        self.assertEqual(self.client.get("/jobs/no-such-job").status_code, 404)
        self.assertEqual(self.upload("A", "aaa", "   ").status_code, 422)
        self.assertEqual(self.upload("A", b"\xff").status_code, 422)
        self.assertEqual(self.upload("A", "b" * (MAX_BYTES + 1)).status_code, 413)
        response = self.client.post("/authors", data={"name": "B"}, files={"files": ("x.pdf", "c")})
        self.assertEqual(response.status_code, 415)
        self.assertFalse(self.client.get("/authors").json()["authors"])
        self.assertEqual(self.client.post("/predict", json={"text": "a", "method": "x"}).status_code, 422)
