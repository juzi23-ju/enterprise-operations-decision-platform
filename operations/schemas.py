from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid", str_strip_whitespace=True)


class Login(Strict):
    credential: str = Field(min_length=16, max_length=512)


class RunBudget(Strict):
    steps: int = Field(default=6, ge=1, le=12)
    tool_calls: int = Field(default=6, ge=1, le=12)
    tokens: int = Field(default=16384, ge=128, le=16384)
    seconds: float = Field(default=30, ge=1, le=120)


class RunInput(Strict):
    message: str = Field(min_length=1, max_length=4000)
    conversation_id: str | None = Field(default=None, max_length=64)
    idempotency_key: str = Field(min_length=1, max_length=128)
    backend: Literal["reference", "openai_compatible"] = "reference"
    model_connection_id: str | None = Field(default=None, min_length=1, max_length=64)
    budget: RunBudget = Field(default_factory=RunBudget)


class ModelConnection(Strict):
    id: str | None = Field(default=None, min_length=1, max_length=64)
    name: str = Field(min_length=1, max_length=100)
    model: str = Field(min_length=1, max_length=160, pattern=r"^[a-zA-Z0-9_./:-]+$")
    base_url: str = Field(min_length=1, max_length=1000)
    api_key_source: Literal["env"] = "env"
    api_key_env: str = Field(min_length=1, max_length=128, pattern=r"^[A-Za-z_][A-Za-z0-9_]*$")


class ModelBinding(Strict):
    connection_id: str | None = Field(default=None, min_length=1, max_length=64)
    default_backend: Literal["reference", "openai_compatible"] = "reference"


class Search(Strict):
    query: str = Field(min_length=1, max_length=1000)
    strategy: Literal["lexical", "hybrid", "rerank", "adaptive"] = "rerank"
    top_k: int = Field(default=3, ge=1, le=10)


class Document(Strict):
    id: str = Field(min_length=1, max_length=64, pattern=r"^[a-zA-Z0-9_-]+$")
    title: str = Field(min_length=1, max_length=150)
    body: str = Field(min_length=1, max_length=6000)
    origin: Literal["internal", "synthetic:platform", "derived:vn2"] = "internal"
    roles: list[Literal["buyer", "approver", "admin"]] = Field(default_factory=lambda: ["buyer"])


class ProposalInput(Strict):
    turn_id: str = Field(min_length=1, max_length=64)
    action: Literal["synthetic:no_op"] = "synthetic:no_op"
    idempotency_key: str = Field(min_length=1, max_length=128)


class ConfirmInput(Strict):
    confirmation: str = Field(min_length=16, max_length=200)
    turn_id: str = Field(min_length=1, max_length=64)


class Decision(Strict):
    decision: Literal["approve", "reject"]


class FeedbackInput(Strict):
    run_id: str = Field(min_length=1, max_length=64)
    rating: Literal["useful", "incorrect", "unsafe"]
    note: str = Field(default="", max_length=1000)


class RemoteBinding(Strict):
    remote_id: str = Field(min_length=1, max_length=128, pattern=r"^[a-zA-Z0-9_-]+$")


class ProgressBinding(RemoteBinding):
    after: int = Field(default=0, ge=0)


# VN2 read-only business tool arguments (P4A). Identity (tenant/actor/role) is never
# accepted from tool arguments; extra="forbid" rejects any attempt to supply it.
VN2_MAX_AS_OF_WEEK = 133
VN2_PAGE_LIMIT_MAX = 500
VN2_ID_MAX = 64


class QuerySalesHistory(Strict):
    store_id: str | None = Field(default=None, min_length=1, max_length=VN2_ID_MAX)
    product_id: str | None = Field(default=None, min_length=1, max_length=VN2_ID_MAX)
    week_from: int = Field(ge=1, le=VN2_MAX_AS_OF_WEEK)
    week_to: int = Field(ge=1, le=VN2_MAX_AS_OF_WEEK)
    as_of_week: int = Field(ge=1, le=VN2_MAX_AS_OF_WEEK)
    limit: int = Field(default=100, ge=1, le=VN2_PAGE_LIMIT_MAX)
    offset: int = Field(default=0, ge=0)

    @model_validator(mode="after")
    def _ordered_weeks(self):
        if self.week_from > self.week_to:
            raise ValueError("week_from must be <= week_to")
        if self.week_to > self.as_of_week:
            raise ValueError("week_to must be <= as_of_week")
        return self


class QueryInventoryPosition(Strict):
    state_version: str = Field(min_length=1, max_length=VN2_ID_MAX)
    store_id: str | None = Field(default=None, min_length=1, max_length=VN2_ID_MAX)
    product_id: str | None = Field(default=None, min_length=1, max_length=VN2_ID_MAX)
    limit: int = Field(default=100, ge=1, le=VN2_PAGE_LIMIT_MAX)
    offset: int = Field(default=0, ge=0)


class QueryInTransit(QueryInventoryPosition):
    pass


class ForecastDemand(Strict):
    as_of_week: int = Field(ge=1, le=VN2_MAX_AS_OF_WEEK)
    horizon: int = Field(default=1, ge=1, le=8)
    candidate_id: str = Field(default="ma13_cov3_sf0", min_length=1, max_length=VN2_ID_MAX)
    store_id: str | None = Field(default=None, min_length=1, max_length=VN2_ID_MAX)
    product_id: str | None = Field(default=None, min_length=1, max_length=VN2_ID_MAX)
    limit: int = Field(default=100, ge=1, le=VN2_PAGE_LIMIT_MAX)
    offset: int = Field(default=0, ge=0)


class EvaluatePolicyCandidate(Strict):
    candidate_id: str = Field(min_length=1, max_length=VN2_ID_MAX)
    window_start: int = Field(ge=1, le=157)


class PrepareReplenishmentPlan(Strict):
    state_version: str = Field(min_length=1, max_length=VN2_ID_MAX)
    candidate_id: str = Field(default="ma13_cov3_sf0", min_length=1, max_length=VN2_ID_MAX)
    store_id: str | None = Field(default=None, min_length=1, max_length=VN2_ID_MAX)
    product_id: str | None = Field(default=None, min_length=1, max_length=VN2_ID_MAX)


# VN2 P4B approval/simulated-execution API. tenant/actor/role/session are never
# accepted from the client; extra="forbid" rejects any such attempt.
VN2_EXECUTION_ACTION = "vn2:simulated_replenishment"
VN2_MAX_PROPOSAL_LINES = 100
VN2_MAX_ORDER_QTY = 100000
VN2_STATE_VERSION_PATTERN = r"^derived-asof-(?:[1-9]|[1-9][0-9]|1[0-2][0-9]|13[0-3])$"


class Vn2ProposalLine(Strict):
    store_id: str = Field(min_length=1, max_length=VN2_ID_MAX)
    product_id: str = Field(min_length=1, max_length=VN2_ID_MAX)
    quantity: int = Field(ge=0, le=VN2_MAX_ORDER_QTY)


class Vn2ProposalInput(Strict):
    turn_id: str = Field(min_length=1, max_length=64)
    idempotency_key: str = Field(min_length=1, max_length=128)
    state_version: str = Field(pattern=VN2_STATE_VERSION_PATTERN)
    candidate_id: str = Field(default="ma13_cov3_sf0", min_length=1, max_length=VN2_ID_MAX)
    cycle_weeks: int = Field(default=1, ge=1, le=8)
    lines: list[Vn2ProposalLine] = Field(min_length=1, max_length=VN2_MAX_PROPOSAL_LINES)

    @model_validator(mode="after")
    def _unique_lines(self):
        keys = [(line.store_id, line.product_id) for line in self.lines]
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate store_id/product_id line")
        return self


class Vn2ConfirmInput(Strict):
    confirmation: str = Field(min_length=16, max_length=200)
    turn_id: str = Field(min_length=1, max_length=64)


class Vn2DecisionInput(Strict):
    digest: str = Field(min_length=64, max_length=64, pattern=r"^[0-9a-f]{64}$")


class Vn2ExecuteInput(Strict):
    digest: str = Field(min_length=64, max_length=64, pattern=r"^[0-9a-f]{64}$")
