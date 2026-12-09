# analysismodules

Analysis services for [image-analysis-pipeline](https://github.com/ckswilliams/image-analysis-pipeline).
A FastAPI app receives a task naming a DICOM series and an analysis, fetches the series from
Orthanc and returns the results as JSON.

Available analyses: `CTBrainQuality`, `EyeLens`, `Isocenter`, `WED`, `Infant CXR IQ`, and `CTOrganNoise`
(TotalSegmentator image only, see below).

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

## CTOrganNoise (TotalSegmentator)

`CTOrganNoise` segments a CT series with [TotalSegmentator](https://github.com/wasserth/TotalSegmentator)
and reports the noise in each organ, plus a global noise value, for one series:

- Noise map: `window_std` (medphunc) over a square 6 mm kernel, per axial slice.
- Organ noise: histogram mode of the noise map inside each organ mask (medphunc `Segmenter`), after
  eroding each mask in-plane by half the kernel. Organs are liver, spleen, kidneys, pancreas, aorta,
  muscle (gluteal, iliopsoas, autochthon) and brain; add more in `organ_noise/main.py` `ORGANS`.
- Global noise: the same mode over every voxel from 0 to 100 HU in the volume.

Results are flat: `global_noise`, `<organ>_noise`, `<organ>_HU`, `<organ>_voxels` (noise and HU are null
when the organ is not in the scan) and the settings used. The generic code in
`organ_noise/medphunc_candidates.py` is written to move into medphunc as is.

PyTorch and the model weights add a few GB, so this runs in its own image, built from
`Dockerfile.totalseg`. It runs on CPU: the fast (3 mm) model took 35 s and 5 GB of RAM for a 51-slice
abdomen on 4 cores. Allow up to ~12 GB of RAM for large scans. Segmentations run one at a time per container.

```bash
docker build -f Dockerfile.totalseg -t imgtoolbox-modules-totalseg .
# also bake in the full-resolution model so ORGAN_NOISE_FAST=0 works offline:
docker build -f Dockerfile.totalseg --build-arg TOTALSEG_TASKS="total_fast total" -t imgtoolbox-modules-totalseg .
```

Settings (environment): `ORGAN_NOISE_FAST` (1 = 3 mm model, the default; 0 = 1.5 mm),
`ORGAN_NOISE_KERNEL_MM` (default 6), `TOTALSEG_DEVICE` (`cpu`, `gpu`). The weights are downloaded at
build time and TotalSegmentator's usage statistics are switched off, so the container needs no internet.
If `download.pytorch.org` is blocked, build with `--build-arg TORCH_INDEX_URL=https://pypi.org/simple`
(a larger, CUDA-enabled torch).

In the pipeline, register a Module `CTOrganNoise` with `access_location` set to this service
(`http://modules-totalseg:8000/` in the pipeline's compose stack).

## API

`POST /` with

```json
{"study_instance_uid_list": ["..."], "series_instance_uid_list": ["..."], "task_name": "WED"}
```

returns `{"study_instance_uid", "series_instance_uid", "task_name", "status", "error", "json_data"}`.
