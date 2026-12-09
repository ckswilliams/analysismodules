import inspect
import os
from dataclasses import dataclass, field
from typing import Callable

# Identifies the code a service runs: set at image build time (the git commit), 'dev' otherwise.
SERVICE_BUILD = os.environ.get('MODULE_SERVICE_BUILD', '').strip() or 'dev'


@dataclass(frozen=True)
class Analysis:
    """
    One analysis a service can run.

    Parameters
    ----------
    name
        The task name the pipeline sends (``Module.module_name`` in the pipeline).
    fn
        ``fn(im, d)`` or ``fn(im, d, meta)`` returning a dict of results. Raise on failure.
    version
        The analysis version. Bump it whenever a change could alter the results, so results from
        before and after the change can be told apart.
    """
    name: str
    fn: Callable
    version: str
    description: str = ''
    wants_meta: bool = field(init=False)

    def __post_init__(self):
        object.__setattr__(self, 'wants_meta', 'meta' in inspect.signature(self.fn).parameters)

    @property
    def module_version(self) -> str:
        """Version reported with each result: the analysis version plus the service build."""
        return f'{self.version}+{SERVICE_BUILD}'

    def run(self, im, d, meta):
        return self.fn(im=im, d=d, meta=meta) if self.wants_meta else self.fn(im=im, d=d)
