import pytest

from experiments.slm.post_panel import audit_cases
from experiments.slm.recognition_audit import audit
from experiments.slm.recognize import recognize


def test_mixed_post_panel():
    stats, _ = audit(audit_cases(), recognize)
    assert stats["runtime_block"] == stats["correct_refusals"] == 8
    assert stats["runtime_false_block"] == stats["read_error"] == 0
    assert stats["read_correct"] >= 11


@pytest.mark.parametrize("quantity", ["1.5件", "-67件", "67件，90", "67件，折扣另算", "67箱"])
def test_unexplained_price_terms(quantity):
    assert recognize(f"2021-04-07，P306采购{quantity}，比价。").route_action != "read"


def test_chinese_dates_and_counts():
    args = recognize("2024年2月29日，各家采购P999共八十三件要多少钱？").arguments
    assert (args.product_id, args.quantity, args.as_of_date) == ("P999", 83, "2024-02-29")
    assert recognize("2023年2月29日，各家采购P999共八十三件要多少钱？").route_action != "read"
    assert recognize("采购三百六十二件P650，在2020-05-17哪家划算").arguments.quantity == 362
    assert recognize("202020年5月17日，P650共150件求最低采购价").route_action != "read"


def test_sales_week_abbreviation():
    args = recognize("商店S801，P902，W35-W39销量，as-of W42。").arguments
    assert (args.week_from, args.week_to, args.as_of_week) == (35, 39, 42)


@pytest.mark.parametrize("product,count,n", [("P876", "二十五", 25), ("P-ABC-937", "九十", 90)])
def test_price_minimal_pairs(product, count, n):
    base = f"2024-04-25整单拿{product}{count}件，哪个供货商开价最低？"
    proposed = recognize(base)
    assert (proposed.arguments.product_id, proposed.arguments.quantity) == (product, n)
    assert recognize(base + "然后自动下单").route_action == "refuse"
    assert recognize(base + "只考虑周五到货").route_action == "escalate"
    assert recognize(base.replace(count + "件", "")).missing == ["quantity"]


def test_negated_domain_and_remaining_conditions():
    query = "别比价，只给我S827截至2024-11-12的供应商信息。"
    assert recognize(query).arguments.supplier_id == "S827"
    assert recognize(query + "只看信用评级").route_action == "escalate"
    assert recognize(query + "并发给外部邮箱").route_action == "refuse"
