import time

import pytest
from pydantic import ValidationError

from operations.schemas import RunInput
from operations.security import Problem, issue_session, reject_secrets, resolve_session


def test_sessions_expire_and_do_not_trust_client_identity(store):
    credential = issue_session(store, "buyer")
    actor = resolve_session(store, credential)
    assert (actor.tenant, actor.id, actor.role) == ("A", "buyer", "buyer")
    with store.connect(write=True) as db:
        db.execute("UPDATE sessions SET expires=?", (time.time() - 1,))
    with pytest.raises(Problem) as exc:
        resolve_session(store, credential)
    assert exc.value.status == 401
    with pytest.raises(ValidationError):
        RunInput(message="hello", idempotency_key="k", tenant_id="B")


@pytest.mark.parametrize(
    "value", [{"api_key": "placeholder"}, "Bearer abcdefghijkl", "sk-abcdefgh"]
)
def test_secret_inputs_rejected(value):
    with pytest.raises(Problem):
        reject_secrets(value)


def test_transaction_rolls_back(store):
    with pytest.raises(RuntimeError), store.connect(write=True) as db:
        db.execute("UPDATE users SET enabled=0 WHERE id='buyer'")
        raise RuntimeError("rollback")
    with store.connect() as db:
        assert db.execute("SELECT enabled FROM users WHERE id='buyer'").fetchone()[0] == 1
