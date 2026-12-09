"""
Shared framework for analysis module services.

An analysis is a plain function ``fn(im, d)`` (or ``fn(im, d, meta)``) returning a dict. Register it with a
version in an ``Analysis`` and pass the list to ``create_app``; the framework provides the HTTP contract the
pipeline talks to (see ``contract.py`` and the README), a job queue, versioning and JSON encoding.
"""
from .registry import Analysis
from .app import create_app
from .contract import CONTRACT_VERSION

__all__ = ['Analysis', 'create_app', 'CONTRACT_VERSION']
