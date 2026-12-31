import pytest

from mizaaj.data import load_config, load_splits


@pytest.fixture(scope="session")
def config():
    return load_config("configs/data.yaml")


@pytest.fixture(scope="session")
def splits(config):
    """The real dataset (a 1.5 MB download, cached after the first run)."""
    return load_splits(config)
