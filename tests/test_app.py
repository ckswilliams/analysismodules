import json
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

import app

client = TestClient(app.app, raise_server_exceptions=False)


def task(name='WED'):
    return {'study_instance_uid_list': ['1.2.3'], 'series_instance_uid_list': ['1.2.3.4'], 'task_name': name}


def test_root():
    assert client.get('/').json() == {'message': 'Hello World'}


def test_registered_tasks():
    assert set(app.tests) == {'CTBrainQuality', 'EyeLens', 'Isocenter', 'WED', 'Infant CXR IQ', 'CTOrganNoise'}


def test_unknown_task_is_reported_as_failed():
    r = client.post('/', json=task('Nope'))
    assert r.status_code == 200
    body = r.json()
    assert body['status'] == 'failed'
    assert 'Nope' in body['error']
    assert body['json_data'] is None


def test_retrieval_failure_is_reported_as_failed():
    with patch('app.thanks.retrieve_series', side_effect=RuntimeError('orthanc down')):
        body = client.post('/', json=task()).json()
    assert body['status'] == 'failed'
    assert 'orthanc down' in body['error']
    assert body['json_data'] is None


def test_analysis_failure_is_reported_as_failed():
    def broken(im, d):
        raise ValueError('no lens found')
    with patch('app.thanks.retrieve_series', return_value=(np.zeros((2, 2)), None, None)), \
            patch.dict(app.tests, {'WED': broken}):
        body = client.post('/', json=task()).json()
    assert body['status'] == 'failed'
    assert body['error'] == 'ValueError: no lens found'


def test_numpy_values_are_encoded_as_native_json():
    fake = {'flag': np.bool_(True), 'count': np.int64(3), 'arr': np.array([1, 2])}
    with patch('app.thanks.retrieve_series', return_value=(np.zeros((2, 2)), None, None)), \
            patch.dict(app.tests, {'WED': lambda im, d: fake}):
        body = client.post('/', json=task()).json()
    assert json.loads(body['json_data']) == {'flag': True, 'count': 3, 'arr': [1, 2]}


def test_successful_task_returns_json_data():
    fake = {'value': np.float64(1.5), 'flag': np.bool_(True)}
    with patch('app.thanks.retrieve_series', return_value=(np.zeros((2, 2)), None, None)), \
            patch.dict(app.tests, {'WED': lambda im, d: fake}):
        body = client.post('/', json=task()).json()
    assert body['status'] == 'complete'
    assert body['error'] is None
    assert '1.5' in body['json_data']


def test_meta_is_passed_to_analyses_that_accept_it():
    seen = {}

    def needs_meta(im, d, meta):
        seen['meta'] = meta
        return {}
    with patch('app.thanks.retrieve_series', return_value=(np.zeros((2, 2)), None, ('start', 'end'))), \
            patch.dict(app.tests, {'WED': needs_meta}):
        body = client.post('/', json=task()).json()
    assert body['status'] == 'complete'
    assert seen['meta'] == ('start', 'end')
