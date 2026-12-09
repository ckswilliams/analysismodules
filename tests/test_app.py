"""The modules-core app: registered analyses and the synchronous (contract v1) endpoint."""
import json
from unittest.mock import patch

import numpy as np
from fastapi.testclient import TestClient

import app

client = TestClient(app.app, raise_server_exceptions=False)
STORE = app.app.state.jobs


def task(name='WED'):
    return {'study_instance_uid_list': ['1.2.3'], 'series_instance_uid_list': ['1.2.3.4'], 'task_name': name}


def fake_analysis(fn, name='WED'):
    """Swap the function behind a registered analysis for the duration of a test."""
    store = app.app.state.jobs
    original = store.analyses[name]
    return patch.dict(store.analyses, {name: type(original)(name, fn, original.version)})


def loaded(im=None, d=None, meta=None):
    return patch.object(STORE, 'load_series', return_value=(np.zeros((2, 2)) if im is None else im, d, meta or {}))


def test_health():
    assert client.get('/').json()['status'] == 'ok'


def test_registered_analyses_have_versions():
    info = client.get('/info').json()
    assert {a['name'] for a in info['analyses']} == {'CTBrainQuality', 'EyeLens', 'Isocenter', 'WED',
                                                     'Infant CXR IQ', 'CTOrganNoise'}
    assert all(a['version'] and a['module_version'].startswith(a['version'] + '+') for a in info['analyses'])
    assert info['contract_version'] == '2'


def test_unknown_task_is_reported_as_failed():
    r = client.post('/', json=task('Nope'))
    assert r.status_code == 200
    body = r.json()
    assert body['status'] == 'failed'
    assert 'Nope' in body['error']
    assert body['json_data'] is None


def test_retrieval_failure_is_reported_as_failed():
    with patch.object(STORE, 'load_series', side_effect=LookupError('Series 1.2.3.4 is not in Orthanc')):
        body = client.post('/', json=task()).json()
    assert body['status'] == 'failed'
    assert 'not in Orthanc' in body['error']
    assert body['json_data'] is None


def test_analysis_failure_is_reported_as_failed():
    def broken(im, d):
        raise ValueError('no lens found')
    with loaded(), fake_analysis(broken):
        body = client.post('/', json=task()).json()
    assert body['status'] == 'failed'
    assert body['error'] == 'ValueError: no lens found'


def test_numpy_values_are_encoded_as_native_json():
    fake = {'flag': np.bool_(True), 'count': np.int64(3), 'arr': np.array([1, 2])}
    with loaded(), fake_analysis(lambda im, d: fake):
        body = client.post('/', json=task()).json()
    assert json.loads(body['json_data']) == {'flag': True, 'count': 3, 'arr': [1, 2]}


def test_successful_task_returns_json_data_and_version():
    fake = {'value': np.float64(1.5), 'flag': np.bool_(True)}
    with loaded(), fake_analysis(lambda im, d: fake):
        body = client.post('/', json=task()).json()
    assert body['status'] == 'complete'
    assert body['error'] is None
    assert json.loads(body['json_data']) == {'value': 1.5, 'flag': True}
    assert body['module_version'].startswith('1.0.0+')


def test_meta_is_passed_to_analyses_that_accept_it():
    seen = {}

    def needs_meta(im, d, meta):
        seen['meta'] = meta
        return {'ok': 1}
    with loaded(meta=('start', 'end')), fake_analysis(needs_meta):
        body = client.post('/', json=task()).json()
    assert body['status'] == 'complete'
    assert seen['meta'] == ('start', 'end')


def test_organ_noise_is_registered_with_meta():
    assert app.app.state.jobs.analyses['CTOrganNoise'].wants_meta
