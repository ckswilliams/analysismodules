"""
The HTTP contract between the image-analysis-pipeline and a module service (contract version 2).

    GET  /info            -> ServiceInfo: the analyses this service runs and their versions
    POST /jobs            -> 202 JobStatus (status 'queued'); body JobRequest. Idempotent per job_id.
    GET  /jobs/{job_id}   -> JobStatus; 404 if the service doesn't know the job (e.g. it restarted)
    POST /                -> LegacyResult; runs the job and waits (contract version 1, kept for the transition)

A job's status goes queued -> running -> complete | failed. On 'complete', ``json_data`` holds the results as
a JSON object; on 'failed', ``error`` says why. ``module_version`` is ``<analysis version>+<service build>``.
``warnings`` lists parts of an analysis that failed while the rest succeeded.
"""
import datetime
from typing import Any, Dict, List, Literal, Optional

from pydantic import BaseModel, Field

CONTRACT_VERSION = '2'

JobState = Literal['queued', 'running', 'complete', 'failed']


class TaskRequest(BaseModel):
    """What to analyse. The first series is the primary one; any others are supporting series."""
    study_instance_uid_list: List[str] = Field(min_length=1)
    series_instance_uid_list: List[str] = Field(min_length=1)
    task_name: str
    accession_number: Optional[str] = None
    series_name: Optional[str] = None


class JobRequest(TaskRequest):
    # chosen by the caller, so a retried submission doesn't start a second job
    job_id: str = Field(min_length=1, max_length=100)


class JobStatus(BaseModel):
    job_id: str
    task_name: str
    status: JobState
    module_version: Optional[str] = None
    error: Optional[str] = None
    warnings: List[str] = []
    json_data: Optional[Dict[str, Any]] = None
    submitted_at: datetime.datetime
    started_at: Optional[datetime.datetime] = None
    finished_at: Optional[datetime.datetime] = None


class LegacyResult(BaseModel):
    """Response of the synchronous ``POST /`` (contract version 1). ``json_data`` is a JSON string."""
    study_instance_uid: str
    series_instance_uid: str
    task_name: str
    status: str
    error: Optional[str] = None
    json_data: Optional[str] = None
    module_version: Optional[str] = None
    warnings: List[str] = []


class AnalysisInfo(BaseModel):
    name: str
    version: str
    module_version: str
    description: str = ''


class ServiceInfo(BaseModel):
    service: str
    build: str
    contract_version: str = CONTRACT_VERSION
    analyses: List[AnalysisInfo]
    queued_jobs: int
    workers: int
