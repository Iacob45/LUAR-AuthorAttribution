"""Run with python -m uvicorn attribution.api:create_app --factory."""
from collections import Counter
from functools import partial
from pathlib import Path
from typing import List, Literal, Optional, Union

from fastapi import Body, Depends, FastAPI, File, Form, HTTPException, Request, UploadFile
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field, StrictBool, StrictInt, StrictStr, conint, validator

from .benchmark import PROTOCOLS
from .benchmark_jobs import benchmark_pan18, benchmark_pan20
from .core import Conflict, Library, clean
from .gutenberg import DATA as GUTENBERG_DATA, OUTPUT as GUTENBERG_OUTPUT
from .gutenberg_jobs import benchmark_gutenberg, import_gutenberg
from .jobs import Jobs
from .pan18_jobs import import_pan18
from .scalability import PAN20_PROTOCOLS

MAX_BYTES = 2 * 1024 * 1024
PredictionMethod = Literal["cosine", "logistic", "logistic_balanced"]


class Query(BaseModel):
    text: StrictStr
    method: PredictionMethod = "cosine"


class BenchmarkRequest(BaseModel):
    protocol: Literal["uniform", "unequal", "both"]
    seeds: Optional[List[StrictInt]] = Field(
        None, min_items=1, max_items=10, unique_items=True,
        description="Omit for one random sample, or provide distinct integer seeds.")

    @validator("seeds")
    def check_seeds(cls, value):
        if value is None:
            raise ValueError("Omit seeds for a random sample")
        return value

    class Config:
        extra = "forbid"


class Pan18Benchmark(BenchmarkRequest):
    dataset: Literal["pan18"]


class GutenbergBenchmark(BenchmarkRequest):
    dataset: Literal["gutenberg"]


class Pan18Import(BaseModel):
    language: Literal["en", "fr", "it", "pl", "sp", "all"] = "en"
    split: Literal["test", "train", "all"] = "all"
    include_unknown: StrictBool = Field(False, description="Also enroll the labeled test texts.")

    class Config:
        extra = "forbid"


class GutenbergImport(BaseModel):
    seed: StrictInt = Field(42, description="Choose the same five references as this benchmark seed.")
    include_test: StrictBool = Field(False, description="Also enroll the two test works per author.")

    class Config:
        extra = "forbid"


class Pan20Benchmark(BenchmarkRequest):
    dataset: Literal["pan20"]
    sizes: List[conint(strict=True, gt=0, multiple_of=5)] = Field(
        ..., min_items=1, unique_items=True)


def read_work(upload: UploadFile) -> str:
    """Apply the same upload limits and UTF-8 decoding to enrollment and prediction."""
    if not (upload.filename or "").lower().endswith(".txt"):
        raise HTTPException(415, "Expected .txt files")
    data = upload.file.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES:
        raise HTTPException(413, "Maximum size per work is 2 MiB")
    try:
        return clean(data.decode("utf-8-sig"))
    except UnicodeDecodeError:
        raise HTTPException(422, "Expected UTF-8 text") from None


async def require_one_file(request: Request):
    # FastAPI otherwise binds only the last upload when a field is repeated.
    form = await request.form()
    if len(form.getlist("file")) != 1 or any(
            key != "file" and not isinstance(value, str) for key, value in form.multi_items()):
        raise HTTPException(422, "Provide exactly one file in the file field")


def require_manifest(folder, dataset):
    if not (folder / "manifest.csv").is_file():
        raise HTTPException(404, f"Run python scripts/setup_{dataset}.py first")


def create_app(library=None, *, pan18_dir=Path("data/pan18"),
               pan20_dir=Path("data/pan20"), pan20_cache=Path("output/pan20/embeddings.npz"),
               gutenberg_dir=GUTENBERG_DATA, gutenberg_cache=GUTENBERG_OUTPUT / "embeddings.npz",
               report_dir=Path("output/benchmarks")):
    if library is None:
        from .encoder import Encoder
        library = Library(Encoder())
    jobs = Jobs(library)
    app = FastAPI(title="LUAR Author Attribution", version="2.0")

    @app.exception_handler(Conflict)
    async def conflict(request, exc):
        return JSONResponse(status_code=409, content={"detail": str(exc)})

    @app.exception_handler(ValueError)
    async def invalid_input(request, exc):
        return JSONResponse(status_code=422, content={"detail": str(exc)})

    @app.get("/authors")
    def authors():
        """List authors, distinct works per author and classifier availability."""
        with library.lock:
            counts = Counter(name for name, _ in library.works.values())
            return {"authors": dict(counts), "classifier_ready": library.classifier is not None,
                    "balanced_ready": library.balanced_classifier is not None}

    @app.post("/authors")
    def add_author(name: str = Form(...), files: List[UploadFile] = File(...)):
        """Create or extend a profile with one UTF-8 .txt file per work."""
        return library.add(name, [read_work(upload) for upload in files])

    @app.post("/train", status_code=202)
    def train():
        """Fit standard and class-balanced logistic regression on the same saved vectors."""
        return jobs.start()

    @app.post("/benchmark", status_code=202)
    def benchmark(request: Union[Pan18Benchmark, Pan20Benchmark, GutenbergBenchmark] = Body(
            ..., discriminator="dataset")):
        """Run PAN18, PAN20 or Gutenberg in temporary collections. Omit seeds for one random sample."""
        seeds = request.seeds if request.seeds is not None else [None]
        if isinstance(request, Pan18Benchmark):
            require_manifest(pan18_dir, "pan18")
            operation = partial(benchmark_pan18, jobs, pan18_dir, request.protocol, seeds, report_dir)
            count = 4 * len(PROTOCOLS[request.protocol])
        elif isinstance(request, GutenbergBenchmark):
            require_manifest(gutenberg_dir, "gutenberg")
            operation = partial(benchmark_gutenberg, jobs, gutenberg_dir, gutenberg_cache,
                                request.protocol, seeds, report_dir)
            count = len(PROTOCOLS[request.protocol])
        else:
            if not all((pan20_dir / name).is_file() for name in ("data.jsonl", "truth.jsonl")):
                raise HTTPException(404, "Run python scripts/setup_pan20.py first")
            operation = partial(benchmark_pan20, jobs, pan20_dir, pan20_cache, request.protocol,
                                request.sizes, seeds, report_dir)
            count = len(request.sizes) * len(PAN20_PROTOCOLS[request.protocol])
        return jobs.submit("benchmark", operation, **request.dict(), completed_scenarios=0,
                           total_scenarios=count * len(seeds))

    @app.post("/pan18/import", status_code=202)
    def load_pan18(request: Pan18Import = Body(Pan18Import())):
        """Add local PAN18 references. Enrolling unknown texts makes them unsuitable for testing."""
        require_manifest(pan18_dir, "pan18")
        operation = partial(import_pan18, jobs, pan18_dir, request.language,
                            request.split, request.include_unknown)
        return jobs.submit("pan18_import", operation, **request.dict())

    @app.post("/gutenberg/import", status_code=202)
    def load_gutenberg(request: GutenbergImport = Body(GutenbergImport())):
        """Add five works per author from the prepared local corpus, or all seven with include_test."""
        require_manifest(gutenberg_dir, "gutenberg")
        operation = partial(import_gutenberg, jobs, gutenberg_dir, gutenberg_cache,
                            request.seed, request.include_test)
        return jobs.submit("gutenberg_import", operation, **request.dict())

    @app.get("/jobs/{job_id}")
    def job(job_id: str):
        try:
            return jobs.get(job_id)
        except KeyError:
            raise HTTPException(404, "Unknown job")

    @app.get("/jobs/{job_id}/report", response_class=FileResponse)
    def report(job_id: str):
        """Download the CSV generated by a completed benchmark job."""
        state = job(job_id)
        if state["kind"] != "benchmark":
            raise HTTPException(404, "This job has no report")
        if state["status"] != "completed":
            raise Conflict("The benchmark has no completed report")
        path = Path(state["report_path"])
        if not path.is_file():
            raise HTTPException(404, "Report file no longer available")
        return FileResponse(path, media_type="text/csv", filename=path.name)

    def rank(text, method):
        return {"method": method, "candidates": library.predict(text, method)}

    @app.post("/predict")
    def predict(query: Query):
        """Rank up to three authors by cosine similarity or either classifier's probability."""
        if len(query.text.encode("utf-8")) > MAX_BYTES:
            raise HTTPException(413, "Maximum size is 2 MiB")
        return rank(query.text, query.method)

    @app.post("/predict/file", dependencies=[Depends(require_one_file)])
    def predict_file(file: UploadFile = File(..., description="One UTF-8 .txt file up to 2 MiB."),
                     method: PredictionMethod = Form("cosine")):
        """Rank up to three authors without adding the uploaded work to the collection."""
        return rank(read_work(file), method)

    return app
