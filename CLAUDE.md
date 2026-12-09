# CLAUDE.md

FastAPI services that run image analysis on DICOM series for the image-analysis-pipeline Django
app (`ckswilliams/image-analysis-pipeline`). The pipeline submits a job naming a series and an
analysis; the service reads the series from Orthanc via `medphunc`, runs the analysis and reports
the result as JSON when the pipeline asks for it.

## Commands

```bash
scripts/setup_dev.sh                 # venv in .venv, deps, .env from .env.example
                                     # needs Python >=3.12; uses the active conda env, or PYTHON=...
source .venv/bin/activate
pytest -q                       # tests mock PACS/Orthanc; no network needed
uvicorn app:app --reload        # run from the repo root (logging.conf is loaded relative to cwd)
docker build -t imgtoolbox-modules-core .   # config mounted at /config/aeinfo.json; see README
```

In Claude Code on the web, `.claude/settings.json` runs `scripts/claude_session_start.sh` at
session start to do the setup above.

## Layout

- `module_service/` – the shared framework every module service uses: `contract.py` (the HTTP
  contract and its pydantic models; read its docstring), `registry.py` (`Analysis`: name, function,
  version), `jobs.py` (in-memory job queue on worker threads), `app.py` (`create_app`, endpoints,
  `default_load_series`), `encoding.py` (numpy to JSON, partial-failure warnings).
- `app.py` – the modules-core service: `ANALYSES` registers each analysis with its version.
- `ct_brain_iq/` – CT brain image quality (noise, MTF, NPS, detectability), eye lens sparing
  (`eyeballer.py`), isocentre centrality.
- `wed/` – water-equivalent diameter and SSDE.
- `infant_dx/` – infant chest X-ray image quality.
- `organ_noise/` – `CTOrganNoise`: TotalSegmentator organ masks + medphunc noise maps. Only works in the
  `Dockerfile.totalseg` image (torch, TotalSegmentator, weights); `segmentation.py` imports TotalSegmentator
  lazily so modules-core still starts. `medphunc_candidates.py` is generic code meant to move into medphunc;
  Chris makes medphunc changes himself, so suggest medphunc code there rather than editing medphunc.
- `tests/` – pytest; `conftest.py` sets the dummy PACS config and cwd. `test_module_service.py`
  covers the framework with fake analyses; `test_app.py` covers modules-core.

## Adding an analysis

Write `fn(im: np.ndarray, d: pydicom.Dataset) -> dict` (add a `meta` parameter to also get
medphunc's `(start_point, end_point)` slice positions) in its own package, and register it in `ANALYSES` in `app.py` as
`Analysis(name, fn, version)`. In the pipeline admin, add a `Module` with `module_name` equal to
`name` and `access_location` set to this service's URL. **Bump the version whenever a change could
alter the results**: the pipeline stores it with every result.

## Gotchas

- `medphunc` (GitHub only, pinned in `requirements.txt`) reads its PACS/Orthanc config at import
  time from the hyphenated env var `MEDPHUNC-PACSCONFIG`; set it in `.env` (dotenv handles the
  hyphen). Without it, `import app` fails with FileNotFoundError.
- Analysis functions should raise on failure. Any failure (unknown task, series not in Orthanc,
  analysis error, non-dict or unencodable result) makes the job `failed` with `error` set. Only a
  combined analysis returns `{"part": {"error": ...}}` for a failed part; it becomes a warning.
- Services never C-MOVE: the pipeline moves data into Orthanc before submitting a job.
- Jobs live in memory and run one at a time (`MODULE_WORKERS`); medphunc's PACS/Orthanc globals
  are not known to be thread safe, so keep it at 1 unless that changes.
- `POST /` is the old synchronous contract, kept until the pipeline uses `/jobs`.
- TotalSegmentator uses multiprocessing (spawn): scripts that call it need an `if __name__ == '__main__':` guard.
  Segmentations run one at a time (a lock in `organ_noise/segmentation.py`, plus the single job worker);
  the modules-totalseg container's RAM is sized for one at a time.
- Never commit `.env`, real `configs/*.json`, or any patient data or images.
