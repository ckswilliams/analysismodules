# analysismodules

Analysis services for [image-analysis-pipeline](https://github.com/ckswilliams/image-analysis-pipeline).
A FastAPI app receives a task naming a DICOM series and an analysis, fetches the series from
Orthanc and returns the results as JSON.

Available analyses: `CTBrainQuality`, `EyeLens`, `Isocenter`, `WED`, `Infant CXR IQ`.

## Setup

```bash
scripts/setup_dev.sh
source .venv/bin/activate
cp configs/aeinfo.json.sample configs/aeinfo.json   # then fill in your PACS / Orthanc details
pytest -q
uvicorn app:app --host 0.0.0.0 --port 8000
```

`.env` (created from `.env.example`) points `MEDPHUNC-PACSCONFIG` at your config file.

## Docker

The image serves the API on port 8000 and reads the medphunc PACS/Orthanc config from
`/config/aeinfo.json`:

```bash
docker build -t imgtoolbox-modules-core .
docker run -d -p 8000:8000 -v $PWD/configs/aeinfo.json:/config/aeinfo.json:ro imgtoolbox-modules-core
```

In the full stack it runs as the `modules-core` service of the image-analysis-pipeline
`docker-compose.yml`, which builds it from a checkout of this repo. The Orthanc url in
`aeinfo.json` must be reachable from inside the container (`localhost` is the container itself).
Behind a proxy, see "Building behind a proxy" in the pipeline's `docker/README.md`; a TLS-inspecting
proxy's CA certificate goes in `docker/certs/<name>.crt` here.

## API (contract version 2)

Every module service is built with the shared framework in `module_service/`, so they all speak the same
contract (`module_service/contract.py`):

| Request | Answer |
|---|---|
| `GET /info` | the service's analyses, each with `version` and `module_version` |
| `POST /jobs` with `{job_id, study_instance_uid_list, series_instance_uid_list, task_name}` | `202` and the job, status `queued`. Submitting a known `job_id` again returns that job. |
| `GET /jobs/{job_id}` | the job: `status` (`queued`, `running`, `complete`, `failed`), `json_data` (an object), `error`, `warnings`, `module_version`, timestamps. `404` if the service doesn't know the job (it keeps jobs in memory, so after a restart the caller submits again). |
| `POST /` with `{study_instance_uid_list, series_instance_uid_list, task_name}` | the synchronous contract version 1: waits for the result and returns `{status, error, json_data (a JSON string), module_version, warnings}` |

Jobs run one at a time by default (`MODULE_WORKERS`). The pipeline moves the data into Orthanc before it
submits a job; a service only reads the series from Orthanc and fails the job if it isn't there.

`module_version` is `<analysis version>+<build>`. The build comes from `MODULE_SERVICE_BUILD`, which the
Dockerfile takes as a build argument (`--build-arg MODULE_SERVICE_BUILD=$(git rev-parse --short HEAD)`).

## Adding an analysis

Write `fn(im, d) -> dict` (or `fn(im, d, meta)` to get medphunc's slice metadata), raise on failure, and register
it in `ANALYSES` in `app.py` with a version, e.g. `Analysis('WED', wed, '1.0.0')`. Bump the version whenever a
change could alter the results. A combined analysis may report a failed part as `{"part": {"error": "..."}}`;
that part becomes a warning and the rest is kept.

A separate service (its own image, e.g. for heavy dependencies) is a small app module calling
`module_service.create_app([...], service_name='...')`.
