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

## API

`POST /` with

```json
{"study_instance_uid_list": ["..."], "series_instance_uid_list": ["..."], "task_name": "WED"}
```

returns `{"study_instance_uid", "series_instance_uid", "task_name", "status", "error", "json_data"}`.
