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

## API

`POST /` with

```json
{"study_instance_uid_list": ["..."], "series_instance_uid_list": ["..."], "task_name": "WED"}
```

returns `{"study_instance_uid", "series_instance_uid", "task_name", "status", "error", "json_data"}`.
