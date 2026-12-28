"""feedback_leakage 误判修复：服务端十六进制 ID/摘要的字段级豁免回归。

仅精确路径且完整匹配 32/64 位小写十六进制的值跳过 phone/id_card 正则；
自由文本、格式不符、真实 PII 与默认无豁免场景仍被拦截。
"""

from __future__ import annotations

import random
import re

import pytest

from app.agent.trajectory_feedback import check_leakage

HEX32 = r"[a-f0-9]{32}"
HEX64 = r"[a-f0-9]{64}"
TRUSTED_PATHS = {
    "$.proposal_id": HEX32,
    "$.execution_id": HEX32,
    "$.proposal_digest": HEX64,
    "$.execution_digest": HEX64,
}

PHONE_HEX32 = "a13812345678b" + "0" * 19
ID_CARD_HEX32 = "a110105194912310021b" + "0" * 12
PHONE_HEX64 = "a13812345678b" + "0" * 51
ID_CARD_HEX64 = "a110105194912310021b" + "0" * 44


def test_constructed_samples_have_expected_hex_shape():
    for value, length in (
        (PHONE_HEX32, 32),
        (ID_CARD_HEX32, 32),
        (PHONE_HEX64, 64),
        (ID_CARD_HEX64, 64),
    ):
        assert len(value) == length
        assert set(value) <= set("0123456789abcdef")


def test_false_positive_samples_pass_on_trusted_paths():
    payload = {
        "proposal_id": PHONE_HEX32,
        "execution_id": ID_CARD_HEX32,
        "proposal_digest": PHONE_HEX64,
        "execution_digest": ID_CARD_HEX64,
    }
    assert check_leakage(payload, trusted_id_paths=TRUSTED_PATHS) == []


@pytest.mark.parametrize(
    ("field", "sample", "expected_issue"),
    [
        ("proposal_id", PHONE_HEX32, "phone_leak:$.proposal_id"),
        ("execution_id", ID_CARD_HEX32, "id_card_leak:$.execution_id"),
        ("proposal_digest", PHONE_HEX64, "phone_leak:$.proposal_digest"),
        ("execution_digest", ID_CARD_HEX64, "id_card_leak:$.execution_digest"),
    ],
)
def test_default_without_exemption_still_rejects_false_positive_samples(
    field, sample, expected_issue
):
    assert check_leakage({field: sample}) == [expected_issue]
    assert check_leakage({field: sample}, trusted_id_paths=None) == [expected_issue]
    assert check_leakage({field: sample}, trusted_id_paths={}) == [expected_issue]


@pytest.mark.parametrize(
    ("trusted_field", "sample", "rule"),
    [
        ("proposal_id", PHONE_HEX32, "phone_leak"),
        ("execution_id", ID_CARD_HEX32, "id_card_leak"),
        ("proposal_digest", PHONE_HEX64, "phone_leak"),
        ("execution_digest", ID_CARD_HEX64, "id_card_leak"),
    ],
)
def test_same_value_in_free_text_is_still_rejected(trusted_field, sample, rule):
    payload = {
        trusted_field: sample,
        "note": sample,
        "title": sample,
        "reason": sample,
        "body": sample,
    }
    assert check_leakage(payload, trusted_id_paths=TRUSTED_PATHS) == [
        f"{rule}:$.note",
        f"{rule}:$.title",
        f"{rule}:$.reason",
        f"{rule}:$.body",
    ]


@pytest.mark.parametrize(
    ("value", "rule"),
    [
        ("13812345678", "phone_leak"),
        ("19912345678", "phone_leak"),
        ("a13812345678b", "phone_leak"),
        ("11010519491231002X", "id_card_leak"),
        ("110105194912310021", "id_card_leak"),
        ("person@example.com", "email_leak"),
        ("sk-abcdefgh12345678", "api_key_leak"),
    ],
)
def test_real_pii_rejected_in_free_text_and_mismatched_trusted_path(value, rule):
    assert check_leakage({"note": value}, trusted_id_paths=TRUSTED_PATHS) == [f"{rule}:$.note"]
    for field in ("proposal_id", "proposal_digest"):
        assert check_leakage({field: value}, trusted_id_paths=TRUSTED_PATHS) == [
            f"{rule}:$.{field}"
        ]


def test_trusted_path_requires_full_strict_hex_format():
    for value in (
        "A13812345678B" + "0" * 19,
        "a13812345678b" + "0" * 18,
        "a13812345678b" + "0" * 20,
        "a13812345678b000",
        PHONE_HEX64,
    ):
        assert "phone_leak:$.proposal_id" in check_leakage(
            {"proposal_id": value}, trusted_id_paths=TRUSTED_PATHS
        )
    assert check_leakage({"proposal_digest": PHONE_HEX32}, trusted_id_paths=TRUSTED_PATHS) == [
        "phone_leak:$.proposal_digest"
    ]


def test_trusted_paths_match_exact_path_and_collection_forms():
    assert (
        check_leakage(
            {"proposal_id": PHONE_HEX32},
            trusted_id_paths={"$.proposal_id": HEX32},
        )
        == []
    )
    assert (
        check_leakage(
            {"proposal_id": PHONE_HEX32},
            trusted_id_paths={"$.proposal_id": re.compile(HEX32)},
        )
        == []
    )
    assert check_leakage({"proposal_id": PHONE_HEX32}, trusted_id_paths={"$.proposal_id"}) == []
    assert (
        check_leakage({"proposal_digest": PHONE_HEX64}, trusted_id_paths={"$.proposal_digest"})
        == []
    )
    assert check_leakage(
        {"proposal_id": PHONE_HEX32, "execution_id": PHONE_HEX32},
        trusted_id_paths={"$.proposal_id"},
    ) == ["phone_leak:$.execution_id"]
    assert check_leakage(
        {"nested": {"proposal_id": PHONE_HEX32}},
        trusted_id_paths={"$.proposal_id"},
    ) == ["phone_leak:$.nested.proposal_id"]


def test_trusted_path_only_skips_phone_and_id_card_checks():
    value = (
        "person@example.com sk-abcdefgh12345678 "
        "Bearer abcdefgh12345678 13812345678 11010519491231002X"
    )
    issues = check_leakage(
        {"proposal_id": value},
        forbidden_substrings=["person@example.com"],
        trusted_id_paths={"$.proposal_id": r".+"},
    )
    assert "email_leak:$.proposal_id" in issues
    assert "api_key_leak:$.proposal_id" in issues
    assert "bearer_token_leak:$.proposal_id" in issues
    assert "forbidden_substring:person@example.com" in issues
    assert not any(issue.startswith(("phone_leak:", "id_card_leak:")) for issue in issues)


def test_ten_thousand_random_hex_ids_have_zero_false_positives():
    rng = random.Random(711)
    for _ in range(10_000):
        value = f"{rng.getrandbits(128):032x}"
        assert len(value) == 32
        assert (
            check_leakage(
                {"proposal_id": value, "execution_id": value},
                trusted_id_paths=TRUSTED_PATHS,
            )
            == []
        )


def test_default_checks_still_detect_all_sensitive_patterns():
    payload = {
        "proposal_id": PHONE_HEX32,
        "execution_id": ID_CARD_HEX32,
        "proposal_digest": PHONE_HEX64,
        "execution_digest": ID_CARD_HEX64,
        "note": "phone 13812345678",
        "contact": "person@example.com",
        "free_text": "sk-abcdefgh12345678",
    }
    issues = check_leakage(payload)
    for expected in (
        "phone_leak:$.proposal_id",
        "id_card_leak:$.execution_id",
        "phone_leak:$.proposal_digest",
        "id_card_leak:$.execution_digest",
        "phone_leak:$.note",
        "email_leak:$.contact",
        "api_key_leak:$.free_text",
    ):
        assert expected in issues
