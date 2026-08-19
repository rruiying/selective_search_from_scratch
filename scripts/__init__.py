"""Pipeline entry points.

Each script runs either as a module (``python -m scripts.generate_proposals``)
or directly (``python scripts/generate_proposals.py``); the latter works because
every script that imports repository code inserts the repository root on
``sys.path`` first.
"""
