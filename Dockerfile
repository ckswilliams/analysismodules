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

# Behind a TLS-inspecting proxy, put its CA certificate(s) in docker/certs/*.crt before building
# (and pass --build-arg HTTPS_PROXY=...). Works with both the legacy builder and BuildKit.
COPY docker/certs/ /usr/local/share/ca-certificates/extra/
COPY requirements.txt requirements.txt
RUN if ls /usr/local/share/ca-certificates/extra/*.crt >/dev/null 2>&1; then \
        update-ca-certificates \
        && export PIP_CERT=/etc/ssl/certs/ca-certificates.crt; \
    fi \
    && pip install -r requirements.txt

COPY . .
RUN useradd --create-home --uid 1000 app
USER app

EXPOSE 8000
# logging.conf is loaded relative to the working directory, so run from /app
CMD ["uvicorn", "app:app", "--host", "0.0.0.0", "--port", "8000"]
