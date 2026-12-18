import pytest

from fal import project


@pytest.fixture(autouse=True)
def _fresh_project_root():
    # find_project_root caches on its argument, not on cwd, so a root found by
    # an earlier test in another directory leaks into these chdir-based tests.
    project.find_project_root.cache_clear()
    yield
    project.find_project_root.cache_clear()


@pytest.fixture(autouse=True)
def _supported_local_python(monkeypatch):
    # Deploy refuses a Python the default image lacks; CI also runs on newer ones.
    monkeypatch.setattr("fal.dev.box.local_python", lambda: (3, 12))
