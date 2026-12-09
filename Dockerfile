# syntax=docker/dockerfile:1
# Core analysis modules service. Serves the module HTTP contract on port 8000:
#   POST /  {study_instance_uid_list, series_instance_uid_list, task_name} -> {status, error, json_data}
# Needs the medphunc PACS/Orthanc config mounted at /config/aeinfo.json.
FROM python:3.13-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MPLBACKEND=Agg \
    MPLCONFIGDIR=/tmp/matplotlib \
    MEDPHUNC-PACSCONFIG=/config/aeinfo.json

WORKDIR /app

# Behind a TLS-inspecting proxy, pass its CA bundle as a build secret:
#   docker build --secret id=extra_ca,src=/path/to/ca-bundle.pem .
COPY requirements.txt .
RUN --mount=type=secret,id=extra_ca,required=false \
    if [ -s /run/secrets/extra_ca ]; then \
        export PIP_CERT=/run/secrets/extra_ca; \
    fi \
    && pip install -r requirements.txt

COPY . .
RUN useradd --create-home --uid 1000 app
USER app

EXPOSE 8000
# logging.conf is loaded relative to the working directory, so run from /app
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
