"""The shared module framework: async jobs, versions, partial failures."""
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from module_service import Analysis, create_app
from module_service.encoding import split_partial_errors


def series_loader(request):
    return np.ones((2, 2)), None, {'slice_positions': [0, 1]}


def make_client(*analyses, loader=series_loader):
    return TestClient(create_app(analyses, 'test-service', load_series=loader), raise_server_exceptions=False)


def job(job_id='j1', name='Mean'):
    return {'job_id': job_id, 'study_instance_uid_list': ['1.2'], 'series_instance_uid_list': ['1.2.3'],
            'task_name': name}


def wait_for(client, job_id, timeout=5):
    deadline = time.time() + timeout
    while time.time() < deadline:
        body = client.get(f'/jobs/{job_id}').json()
        if body['status'] in ('complete', 'failed'):
            return body
        time.sleep(0.01)
    raise AssertionError(f'job {job_id} did not finish')


MEAN = Analysis('Mean', lambda im, d: {'mean': np.float64(im.mean())}, '2.1.0')


def test_submit_returns_202_and_job_completes():
    client = make_client(MEAN)
    r = client.post('/jobs', json=job())
    assert r.status_code == 202
    assert r.json()['status'] in ('queued', 'running', 'complete')
    body = wait_for(client, 'j1')
    assert body['status'] == 'complete'
    assert body['json_data'] == {'mean': 1.0}
    assert body['module_version'].startswith('2.1.0+')
    assert body['started_at'] and body['finished_at']


def test_resubmitting_the_same_job_id_does_not_run_it_twice():
    calls = []

    def counted(im, d):
        calls.append(1)
        return {'n': len(calls)}
    client = make_client(Analysis('Mean', counted, '1'))
    client.post('/jobs', json=job())
    wait_for(client, 'j1')
    again = client.post('/jobs', json=job())
    assert again.json()['status'] == 'complete'
    assert len(calls) == 1


def test_unknown_job_is_404():
    assert make_client(MEAN).get('/jobs/nope').status_code == 404


def test_unknown_analysis_is_rejected_at_submission():
    r = make_client(MEAN).post('/jobs', json=job(name='Nope'))
    assert r.status_code == 422
    assert 'Nope' in r.json()['detail']


def test_failure_is_reported_on_the_job():
    def broken(im, d):
        raise ValueError('segmentation failed')
    client = make_client(Analysis('Mean', broken, '1'))
    client.post('/jobs', json=job())
    body = wait_for(client, 'j1')
    assert body['status'] == 'failed'
    assert body['error'] == 'ValueError: segmentation failed'
    assert body['json_data'] is None


def test_missing_series_fails_without_moving_data():
    def not_there(request):
        raise LookupError('Series 1.2.3 is not in Orthanc')
    client = make_client(MEAN, loader=not_there)
    client.post('/jobs', json=job())
    assert 'not in Orthanc' in wait_for(client, 'j1')['error']


def test_meta_is_passed_to_analyses_that_ask_for_it():
    client = make_client(Analysis('Mean', lambda im, d, meta: {'n': len(meta['slice_positions'])}, '1'))
    client.post('/jobs', json=job())
    assert wait_for(client, 'j1')['json_data'] == {'n': 2}


def test_partial_failures_become_warnings():
    client = make_client(Analysis('Mean', lambda im, d: {'noise': {'value': 3}, 'mtf': {'error': 'no edge'}}, '1'))
    client.post('/jobs', json=job())
    body = wait_for(client, 'j1')
    assert body['status'] == 'complete'
    assert body['json_data'] == {'noise': {'value': 3}}
    assert body['warnings'] == ['mtf: no edge']


def test_all_parts_failing_is_a_failure():
    client = make_client(Analysis('Mean', lambda im, d: {'mtf': {'error': 'no edge'}}, '1'))
    client.post('/jobs', json=job())
    body = wait_for(client, 'j1')
    assert body['status'] == 'failed'
    assert 'no edge' in body['error']


def test_non_dict_result_is_a_failure():
    client = make_client(Analysis('Mean', lambda im, d: 3.0, '1'))
    client.post('/jobs', json=job())
    assert 'expected a dict' in wait_for(client, 'j1')['error']


def test_info_lists_analyses_and_queue():
    info = make_client(MEAN).get('/info').json()
    assert info['service'] == 'test-service'
    assert info['analyses'][0]['name'] == 'Mean'
    assert info['queued_jobs'] == 0


@pytest.mark.parametrize('data,clean,warnings', [
    ({'a': 1}, {'a': 1}, []),
    ({'a': {'error': 'x'}, 'b': 2}, {'b': 2}, ['a: x']),
    ({'a': {'error': 'x', 'other': 1}}, {'a': {'error': 'x', 'other': 1}}, []),
])
def test_split_partial_errors(data, clean, warnings):
    assert split_partial_errors(data) == (clean, warnings)


def test_default_loader_reads_orthanc_and_never_moves(monkeypatch):
    from unittest.mock import Mock
    from medphunc.pacs import thanks
    from module_service.app import default_load_series
    from module_service.contract import TaskRequest
    monkeypatch.setattr(thanks, 'retrieve_series', Mock(side_effect=ValueError('Requested series has no instances')))
    monkeypatch.setattr(thanks, 'Thank', Mock())
    request = TaskRequest(study_instance_uid_list=['1'], series_instance_uid_list=['1.2'], task_name='x')
    with pytest.raises(LookupError, match='not in Orthanc'):
        default_load_series(request)
    thanks.Thank.assert_not_called()
