# CLAUDE.md

FastAPI service that runs image analysis on DICOM series for the image-analysis-pipeline Django
app (`ckswilliams/image-analysis-pipeline`). The pipeline POSTs a task, this service pulls the
series from Orthanc via `medphunc`, runs the named analysis and returns the result as JSON.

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

- `app.py` – FastAPI app. `POST /` takes `Task` (`study_instance_uid_list`,
  `series_instance_uid_list`, `task_name`), returns `Result` (`status`, `error`, `json_data`).
  The `tests` dict maps `task_name` to an analysis function `fn(im, d) -> dict`.
  The endpoint is `handle_task`; `run_task` fetches the series and runs the analysis.
- `ct_brain_iq/` – CT brain image quality (noise, MTF, NPS, detectability), eye lens sparing
  (`eyeballer.py`), isocentre centrality.
- `wed/` – water-equivalent diameter and SSDE.
- `infant_dx/` – infant chest X-ray image quality.
- `organ_noise/` – `CTOrganNoise`: TotalSegmentator organ masks + medphunc noise maps. Only works in the
  `Dockerfile.totalseg` image (torch, TotalSegmentator, weights); `segmentation.py` imports TotalSegmentator
  lazily so modules-core still starts. `medphunc_candidates.py` is generic code meant to move into medphunc;
  Chris makes medphunc changes himself, so suggest medphunc code there rather than editing medphunc.
- `tests/` – pytest; `conftest.py` sets the dummy PACS config and cwd.

## Adding a module

Write `fn(im: np.ndarray, d: pydicom.Dataset) -> dict` in its own package (add a `meta` parameter
to also get medphunc's `(start_point, end_point)` slice positions), register it in
`tests` in `app.py`, and add a `Module` row in the pipeline admin with `module_name` equal to the
key and `access_location` set to this service's URL.

## Gotchas

- `medphunc` (GitHub only, pinned in `requirements.txt`) reads its PACS/Orthanc config at import
  time from the hyphenated env var `MEDPHUNC-PACSCONFIG`; set it in `.env` (dotenv handles the
  hyphen). Without it, `import app` fails with FileNotFoundError.
- `POST /` always answers 200 with a Result. Any failure (unknown `task_name`, retrieval,
  analysis, JSON encoding) gives `status: failed`, `error` set and `json_data: null`. Analysis
  functions should just raise on failure; don't return `{"error": ...}`.
- `CustomJSONizer` turns numpy scalars/arrays into native JSON numbers, bools and lists.
- TotalSegmentator uses multiprocessing (spawn): scripts that call it need an `if __name__ == '__main__':` guard.
- Never commit `.env`, real `configs/*.json`, or any patient data or images.
