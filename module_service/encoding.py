import json
from typing import Any, List, Tuple

import numpy as np


class NumpyJSONEncoder(json.JSONEncoder):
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


def to_json_object(data: Any) -> dict:
    """Results as plain JSON types. Raises if they can't be encoded or aren't a dict."""
    if not isinstance(data, dict):
        raise TypeError(f'Analysis returned {type(data).__name__}, expected a dict')
    return json.loads(json.dumps(data, cls=NumpyJSONEncoder))


def split_partial_errors(data: dict) -> Tuple[dict, List[str]]:
    """
    Pull out parts of a combined analysis that failed, reported as ``{"part": {"error": "..."}}``.
    They become warnings, so the data that remains is only real results.
    """
    clean, warnings = {}, []
    for key, value in data.items():
        if isinstance(value, dict) and set(value) == {'error'}:
            warnings.append(f'{key}: {value["error"]}')
        else:
            clean[key] = value
    return clean, warnings
