import numpy as np
import pytest

from vhe.core.dbc import Database
from vhe.core.drain import Drain
from vhe.paths import CONFIG, MODELS


@pytest.fixture(scope="session")
def db():
    return Database.load(CONFIG / "vehicle.dbc")


@pytest.fixture(scope="session")
def templates():
    return Drain.from_json((MODELS / "templates.json").read_text())


@pytest.fixture(scope="session")
def dev_fleet():
    from vhe.world.fleet import Fleet

    f = Fleet("dev", 1)
    return [f.vehicle(i) for i in range(40)]


@pytest.fixture
def rng():
    return np.random.default_rng(0)
