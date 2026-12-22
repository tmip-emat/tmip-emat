import os

import pytest


@pytest.fixture(autouse=True)
def _run_in_tests_directory(monkeypatch):
    """Run every test from the tests directory, and restore the cwd afterwards.

    Many tests compare results against reference files that are named with
    relative paths, and (re)create the file if it is missing.  Without a fixed
    working directory, those comparisons are vacuous when pytest is launched
    from anywhere else.
    """
    monkeypatch.chdir(os.path.dirname(os.path.abspath(__file__)))
