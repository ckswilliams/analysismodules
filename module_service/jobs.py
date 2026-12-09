"""In-memory job queue. Jobs run on a fixed pool of worker threads (one by default)."""
import datetime
import logging
import queue
import threading
from typing import Callable, Dict, Optional

from .contract import JobRequest, JobStatus
from .encoding import split_partial_errors, to_json_object
from .registry import Analysis

logger = logging.getLogger(__name__)


def now() -> datetime.datetime:
    return datetime.datetime.now(datetime.timezone.utc)


class JobStore:
    """
    Holds jobs and runs them in submission order.

    Jobs live in memory: if the service restarts, ``get`` no longer knows them and the pipeline submits them
    again. Finished jobs are forgotten after ``retention``.

    Parameters
    ----------
    analyses
        The analyses this service runs, by name.
    load_series
        ``load_series(request) -> (im, d, meta)``: fetch the primary series of a request.
    workers
        Number of jobs run at once. Keep 1 unless the analyses and medphunc are known to be thread safe.
    """

    def __init__(self, analyses: Dict[str, Analysis], load_series: Callable, workers: int = 1,
                 retention: datetime.timedelta = datetime.timedelta(hours=72)):
        self.analyses = analyses
        self.load_series = load_series
        self.workers = workers
        self.retention = retention
        self._jobs: Dict[str, JobStatus] = {}
        self._requests: Dict[str, JobRequest] = {}
        self._done: Dict[str, threading.Event] = {}
        self._queue: 'queue.Queue[str]' = queue.Queue()
        self._lock = threading.Lock()
        self._threads = []

    # ##### public API ##################################

    def submit(self, request: JobRequest) -> JobStatus:
        """Queue a job. Submitting a job id that is already known returns that job unchanged."""
        self._start_workers()
        with self._lock:
            self._forget_old_jobs()
            existing = self._jobs.get(request.job_id)
            if existing is not None:
                return existing.model_copy()
            analysis = self.analyses.get(request.task_name)
            job = JobStatus(job_id=request.job_id, task_name=request.task_name, status='queued',
                            module_version=analysis.module_version if analysis else None, submitted_at=now())
            self._jobs[job.job_id] = job
            self._requests[job.job_id] = request
            self._done[job.job_id] = threading.Event()
        self._queue.put(job.job_id)
        logger.info('Queued job %s (%s)', job.job_id, job.task_name)
        return job.model_copy()

    def get(self, job_id: str) -> Optional[JobStatus]:
        with self._lock:
            job = self._jobs.get(job_id)
            return job.model_copy() if job else None

    def wait(self, job_id: str, timeout: Optional[float] = None) -> Optional[JobStatus]:
        """Block until the job has finished (or ``timeout`` seconds pass), then return it."""
        event = self._done.get(job_id)
        if event is not None:
            event.wait(timeout)
        return self.get(job_id)

    def queued_count(self) -> int:
        with self._lock:
            return sum(job.status in ('queued', 'running') for job in self._jobs.values())

    # ##### running jobs ################################

    def _start_workers(self):
        with self._lock:
            if self._threads:
                return
            for i in range(self.workers):
                thread = threading.Thread(target=self._work, name=f'job-worker-{i}', daemon=True)
                thread.start()
                self._threads.append(thread)

    def _work(self):
        while True:
            job_id = self._queue.get()
            try:
                self.run_job(job_id)
            except Exception:  # never let a worker thread die
                logger.exception('Unexpected error running job %s', job_id)
            finally:
                self._queue.task_done()

    def run_job(self, job_id: str) -> None:
        """Run one queued job to completion, recording the outcome on it."""
        with self._lock:
            job, request = self._jobs[job_id], self._requests[job_id]
            job.status, job.started_at = 'running', now()
        logger.info('Running job %s (%s) on series %s', job_id, request.task_name,
                    request.series_instance_uid_list[0])
        data, warnings, error = None, [], None
        try:
            analysis = self.analyses.get(request.task_name)
            if analysis is None:
                raise LookupError(f'No analysis named {request.task_name!r}. '
                                  f'Available: {", ".join(self.analyses)}')
            im, d, meta = self.load_series(request)
            data, warnings = split_partial_errors(to_json_object(analysis.run(im, d, meta)))
            if not data:
                raise RuntimeError('Every part of the analysis failed: ' + '; '.join(warnings))
        except Exception as e:
            logger.exception('Job %s (%s) failed', job_id, request.task_name)
            error, data = f'{type(e).__name__}: {e}', None
        with self._lock:
            job.json_data, job.warnings, job.error = data, warnings, error
            job.status = 'failed' if error else 'complete'
            job.finished_at = now()
            del self._requests[job_id]
        self._done[job_id].set()
        logger.info('Job %s finished: %s', job_id, job.status)

    def _forget_old_jobs(self):
        cutoff = now() - self.retention
        for job_id in [j.job_id for j in self._jobs.values() if j.finished_at and j.finished_at < cutoff]:
            del self._jobs[job_id]
            self._done.pop(job_id, None)
