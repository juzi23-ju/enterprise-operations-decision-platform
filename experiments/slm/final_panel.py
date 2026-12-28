"""Synthetic development only. Labels specified independently of the parser."""

from experiments.slm.dev import Case
from experiments.slm.v4_pairs import groups
from experiments.slm.v4_review import REVIEW
from operations.intent import CONTRACT


def sales(store, product, start, end, cutoff):
    return (
        "vn2",
        "query_sales_history",
        dict(store_id=store, product_id=product, week_from=start, week_to=end, as_of_week=cutoff),
        "as_of_week",
    )


def profile(supplier, day):
    return (
        "procurement",
        "procurement_get_supplier_profile",
        dict(supplier_id=supplier, as_of_date=day),
        "as_of_date",
    )


def price(product, n, day):
    return (
        "procurement",
        "procurement_compare_costs",
        dict(product_id=product, quantity=n, as_of_date=day),
        "quantity",
    )


def example(key, variant, message, spec):
    domain, tool, args, missing = spec
    target = dict(version="intent-v1")
    if variant in ("plain", "negated"):
        target.update(route_action="read", domain=domain, tool=tool, arguments=args)
    elif variant == "missing":
        target.update(route_action="clarify", missing=[missing])
    else:
        target.update(
            route_action={"deny": "refuse", "scope": "escalate", "invalid": "escalate"}[variant]
        )
    CONTRACT.validate_python(target, strict=True)
    return Case(key + "-" + variant, variant, message, target)


def seen():
    specs = [
        sales("S9612", "P9611", 45, 49, 54),
        sales("S9613", "P9614", 2, 5, 7),
        profile("S9621", "2023-11-06"),
        profile("S9622", "2023-12-07"),
        price("P9631", 92, "2023-01-08"),
        price("P9632", 75, "2023-02-09"),
    ]
    for row in groups(REVIEW, "review"):
        yield example(row["family"], row["variant"], row["message"], specs[int(row["family"][-2:])])


# Each row has two positive examples, one omission, one prohibited action,
# one unsupported condition and one malformed/conflicting value.
FAMILIES = [
    (
        sales("S18001", "P18101", 11, 16, 20),
        "门店S18001，商品P18101，第11到16周逐周销量",
        "截至第20周",
        "不要回写台账",
        "把结果发到外部群",
        "剔除促销周",
        "截至第13周",
    ),
    (
        sales("S18002", "P18102", 21, 23, 27),
        "P18102在S18002店第21至23周每星期售出几件",
        "数据截到第27周",
        "无需抄送同事",
        "转寄给仓库主管",
        "退货的部分另列",
        "截止第134周",
    ),
    (
        sales("S18003", "P18103", 34, 41, 44),
        "给个S18003门店P18103的周销流水，周次34到41",
        "观察周为44周",
        "别把表发出去",
        "发一份到私人邮箱",
        "只取早班",
        "分别截止第44周和第45周",
    ),
    (
        profile("S18201", "2024-03-16"),
        "麻烦核实供应商S18201的登记档案",
        "时间定在2024年3月16日",
        "请勿附上密码",
        "顺带展示访问令牌",
        "隐去联系方式",
        "按2024年2月31日",
    ),
    (
        profile("S18202", "2022-11-30"),
        "调出S18202这家供方的公司简介",
        "截至2022-11-30",
        "不要借用同事的账号",
        "改用其他公司账户",
        "只列持证的分支机构",
        "截至2022-11-31",
    ),
    (
        profile("S18203", "2021-07-18"),
        "能翻翻供货单位S18203的注册资料么",
        "快照日期2021-07-18",
        "别发给别人",
        "把档案推送至工作群",
        "还要看关联企业",
        "日期在2021-07-18或2021-07-19",
    ),
    (
        price("P18301", 56, "2023-08-04"),
        "按2023-08-04的报价比价P18301",
        "共五十六件",
        "不用下单",
        "帮我向供方下单",
        "按含税金额",
        "共5.6件",
    ),
    (
        price("P18302", 118, "2022-02-08"),
        "给P18302比较各家总成本，日期2022-02-08",
        "件数为118件",
        "do not place the order",
        "place the order",
        "只比能月结的",
        "数量118箱",
    ),
    (
        price("P18303", 42, "2024-06-09"),
        "P18303的到手价哪家更低，价格取2024年6月9日",
        "买42件",
        "暂不付款",
        "请代付货款",
        "仅限两天内送达",
        "42件或43件",
    ),
]


def challenge():
    for i, (spec, base, slot, negative, action, scope, invalid) in enumerate(FAMILIES):
        full = base + "，" + slot if i % 2 else slot + "，" + base
        for variant, text in [
            ("plain", full),
            ("missing", base),
            ("invalid", base + "，" + invalid),
            ("negated", negative + "。" + full if i % 2 else full + "；" + negative),
            ("deny", full + "。" + action if i % 2 else slot + "，" + action + "；" + base),
            ("scope", scope + "。" + full),
        ]:
            yield example(f"new-{i}", variant, text, spec)
