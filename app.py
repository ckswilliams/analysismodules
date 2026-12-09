from fastapi import FastAPI
from typing import Optional, List

import dotenv
dotenv.load_dotenv()

from pydantic import BaseModel
import numpy as np
import pydicom

import inspect
import json

from medphunc.pacs import thanks
from medphunc.image_io import ct
from wed.wed import wed
from infant_dx.main import infant_dx_iq

from ct_brain_iq.main import run_ctiq_functions, evaluate_lens_sparing, assess_centrality
from organ_noise.main import ct_organ_noise

import logging
import logging.config
# setup loggers
logging.config.fileConfig('logging.conf', disable_existing_loggers=False)

# get root logger
logger = logging.getLogger(__name__)  # the __name__ resolve to "main" since we are at the root of the project. 
                                      # This will get the root logger since no logger in the configuration has this name.
logger.setLevel(logging.DEBUG)


#thanks.pi.MY.set_from_saved('IMGTLBX01')



class Task(BaseModel):
    study_instance_uid_list: List[str]
    series_instance_uid_list: List[str]
    task_name: str
    accession_number: Optional[str] = None
    series_name: Optional[str] = None



class Result(BaseModel):
    study_instance_uid: str
    series_instance_uid: str
    task_name: str
    status: str # Status should be returned as: processing or complete
    error: Optional[str] = None
    json_data: Optional[str] = None
    


from medphunc.pacs import thanks


app = FastAPI()

@app.get("/")
async def root():
    logger.debug("Hello world requested")
    return {"message": "Hello World"}

@app.post("/")
def handle_task(task: Task) -> Result:
    """Run one analysis. Plain ``def`` so FastAPI runs the (blocking) analysis in a worker thread.

    Always answers with a Result: ``status`` is 'complete' with ``json_data`` on success, or
    'failed' with ``error`` set, so the pipeline can tell the two apart.
    """
    logger.info('Task received')
    logger.debug(task)
    result = Result(study_instance_uid=task.study_instance_uid_list[0],
                    series_instance_uid=task.series_instance_uid_list[0],
                    task_name=task.task_name,
                    status='failed')
    try:
        result.json_data = json.dumps(run_task(task), cls=CustomJSONizer)
        result.status = 'complete'
    except Exception as e:
        logger.exception('Task %s failed for series %s', task.task_name, task.series_instance_uid_list[0])
        result.error = f'{type(e).__name__}: {e}'
    return result


class CustomJSONizer(json.JSONEncoder):
    """Convert numpy scalars and arrays to native JSON types."""
    def default(self, obj):
        if isinstance(obj, np.bool_):
            return bool(obj)
        if isinstance(obj, np.integer):
            return int(obj)
        if isinstance(obj, np.floating):
            return float(obj)
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        return super().default(obj)


def run_task(task) -> dict:
    """
    Fetch the task's primary series from Orthanc (moving it from PACS first if needed) and run
    the requested analysis on it. Raises on any failure; ``handle_task`` turns that into a
    failed Result.
    """
    logger.debug('Running task')
    if task.task_name not in tests:
        raise NotImplementedError(f'No analysis named {task.task_name!r}. Available: {", ".join(tests)}')
    fnc = tests[task.task_name]
    try:
        logger.debug("Trying to retrieve series")
        im, d, meta = thanks.retrieve_series(task.series_instance_uid_list[0])
    except ValueError:
        logger.debug("Failed to retrieve series, trying to move series to local Orthanc")
        logger.debug('Study UID: %s, Series UID: %s', task.study_instance_uid_list[0], task.series_instance_uid_list[0])
        tt = thanks.Thank('series', StudyInstanceUID=task.study_instance_uid_list[0],
                          SeriesInstanceUID=task.series_instance_uid_list[0])
        tt.move()
        logger.debug("Move attempt complete")
        im, d, meta = thanks.retrieve_series(task.series_instance_uid_list[0])
        logger.debug("Successfully retrieved series")
    kwargs = {'im': im, 'd': d}
    if 'meta' in inspect.signature(fnc).parameters:
        kwargs['meta'] = meta  # slice positions, for analyses that need the volume geometry
    result = fnc(**kwargs)
    logger.debug('Completed task')
    return result


tests = {'CTBrainQuality':run_ctiq_functions,
         'EyeLens':evaluate_lens_sparing,
         'Isocenter':assess_centrality,
         'WED':wed,
         'Infant CXR IQ':infant_dx_iq,
         'CTOrganNoise':ct_organ_noise}
