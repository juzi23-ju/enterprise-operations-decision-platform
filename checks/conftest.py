import pytest

from operations.security import issue_session, resolve_session
from operations.storage import Store


@pytest.fixture(autouse=True)
def isolated_local_unit_mode(monkeypatch):
    # These unit tests deliberately exercise the in-process executor. Production defaults to Aegis.
    monkeypatch.setenv("OPS_EXECUTOR", "local")


@pytest.fixture
def store(tmp_path):
    value = Store(tmp_path / "platform.db")
    value.initialize()
    with value.connect(write=True) as db:
        for name, tenant, role in (
            ("buyer", "A", "buyer"),
            ("approver", "A", "approver"),
            ("admin", "A", "admin"),
            ("other", "B", "admin"),
        ):
            db.execute("INSERT INTO users(id,tenant,role) VALUES(?,?,?)", (name, tenant, role))
    return value


@pytest.fixture
def buyer(store):
    return resolve_session(store, issue_session(store, "buyer"))


@pytest.fixture
def approver(store):
    return resolve_session(store, issue_session(store, "approver"))


@pytest.fixture
def admin(store):
    return resolve_session(store, issue_session(store, "admin"))


@pytest.fixture
def other(store):
    return resolve_session(store, issue_session(store, "other"))
