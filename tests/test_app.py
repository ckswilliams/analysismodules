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
    assert set(app.tests) == {'CTBrainQuality', 'EyeLens', 'Isocenter', 'WED', 'Infant CXR IQ'}


def test_unknown_task_is_server_error():
    assert client.post('/', json=task('Nope')).status_code == 500


def test_successful_task_returns_json_data():
    fake = {'value': np.float64(1.5), 'flag': np.bool_(True)}
    with patch('app.thanks.retrieve_series', return_value=(np.zeros((2, 2)), None, None)), \
            patch.dict(app.tests, {'WED': lambda im, d: fake}):
        body = client.post('/', json=task()).json()
    assert body['status'] == 'complete'
    assert body['error'] is None
    assert '1.5' in body['json_data']
