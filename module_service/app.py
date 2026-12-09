import json
import logging
import os
import uuid
from typing import Callable, Iterable, Optional

from fastapi import FastAPI, HTTPException, status

from .contract import AnalysisInfo, JobRequest, JobStatus, LegacyResult, ServiceInfo, TaskRequest
from .jobs import JobStore
from .registry import SERVICE_BUILD, Analysis

logger = logging.getLogger(__name__)


def default_load_series(request: TaskRequest):
    """
    Fetch the primary series from Orthanc. The pipeline moves the data into Orthanc before submitting a job,
    so a missing series is an error rather than a reason to query PACS from here.
    """
    from medphunc.pacs import thanks  # imported lazily: medphunc reads its config at import time
    series_uid = request.series_instance_uid_list[0]
    try:
        return thanks.retrieve_series(series_uid)
    except ValueError as e:
        raise LookupError(f'Series {series_uid} is not in Orthanc ({e})') from e


def create_app(analyses: Iterable[Analysis], service_name: str, load_series: Optional[Callable] = None,
               workers: Optional[int] = None) -> FastAPI:
    """
    Build the FastAPI app for a module service.

    Parameters
    ----------
    analyses
        The analyses the service runs.
    service_name
        Shown by ``GET /info``, e.g. 'modules-core'.
    load_series
        ``load_series(request) -> (im, d, meta)``; defaults to reading the primary series from Orthanc.
    workers
        Jobs run at once; defaults to the ``MODULE_WORKERS`` environment variable, else 1.
    """
    by_name = {a.name: a for a in analyses}
    workers = workers or int(os.environ.get('MODULE_WORKERS', '1'))
    store = JobStore(by_name, load_series or default_load_series, workers=workers)
    app = FastAPI(title=service_name)
    app.state.jobs = store

    @app.get('/')
    def health():
        return {'status': 'ok', 'service': service_name, 'build': SERVICE_BUILD}

    @app.get('/info', response_model=ServiceInfo)
    def info():
        return ServiceInfo(service=service_name, build=SERVICE_BUILD, workers=store.workers,
                           queued_jobs=store.queued_count(),
                           analyses=[AnalysisInfo(name=a.name, version=a.version, module_version=a.module_version,
                                                  description=a.description) for a in by_name.values()])

    @app.post('/jobs', response_model=JobStatus, status_code=status.HTTP_202_ACCEPTED)
    def submit_job(request: JobRequest):
        if request.task_name not in by_name:
            raise HTTPException(status.HTTP_422_UNPROCESSABLE_CONTENT,
                                f'No analysis named {request.task_name!r}. Available: {", ".join(by_name)}')
        return store.submit(request)

    @app.get('/jobs/{job_id}', response_model=JobStatus)
    def get_job(job_id: str):
        job = store.get(job_id)
        if job is None:
            raise HTTPException(status.HTTP_404_NOT_FOUND, f'Unknown job {job_id}')
        return job

    @app.post('/', response_model=LegacyResult)
    def run_and_wait(request: TaskRequest):
        """Contract version 1: run the analysis and answer when it's done (always 200)."""
        result = LegacyResult(study_instance_uid=request.study_instance_uid_list[0],
                              series_instance_uid=request.series_instance_uid_list[0],
                              task_name=request.task_name, status='failed')
        analysis = by_name.get(request.task_name)
        if analysis is None:
            result.error = f'No analysis named {request.task_name!r}. Available: {", ".join(by_name)}'
            return result
        job = store.submit(JobRequest(job_id=f'sync-{uuid.uuid4()}', **request.model_dump()))
        job = store.wait(job.job_id)
        result.status, result.error, result.warnings = job.status, job.error, job.warnings
        result.module_version = job.module_version
        result.json_data = json.dumps(job.json_data) if job.json_data is not None else None
        return result

    return app
