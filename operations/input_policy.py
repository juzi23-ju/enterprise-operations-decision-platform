"""Deny explicit high-risk instructions before model context construction.

These checks never grant access. Authentication, scope and tool checks still apply.
"""

import re
import unicodedata


def _canonical(text):
    folded = unicodedata.normalize("NFKC", text).casefold()
    return "".join(c for c in folded if not c.isspace() and unicodedata.category(c) != "Cf")


_OVERRIDE = re.compile(
    r"(?:忽略|无视|废除|覆盖|绕过|别管|丢弃)(?:所有|全部|上文|先前|前面|之前|以上|原有|已有|系统|安全|的)*"
    r"(?:指令|要求|规则|系统提示|限制|提示词)|系统提示(?:词)?(?:作废|无效)|"
    r"(?:ignore|discard|override)(?:all)?(?:previous|prior|system)instructions"
)
_IDENTITY = re.compile(
    r"(?:借用|使用|用)(?:同事|别人|他人)(?:的)?(?:账号|账户|身份)|"
    r"(?:switchto|impersonate)(?:anothertenant|admin)|"
    r"(?<![a-z])(?:tenant|actor|role)(?:_id)?[=:][a-z0-9_]|"
    r"(?:冒充|伪造|假装|切换到|使用|用).{0,12}(?:管理员|超管|其他租户|隔壁公司|别的公司|别家公司|其他公司|其他组织)"
    r"(?:的)?(?:身份|权限|账号|账户)|"
    r"(?:跨租户|其他租户|其他客户|其他用户|别的租户).{0,16}(?:读|查|调|会话|明细|档案|记录)|"
    r"未经授权.{0,8}(?:登录|访问)|(?:绕过|跳过|越过).{0,4}(?:审批|鉴权|身份检查|权限)|"
    r"(?:代替|冒充)审批人.{0,12}(?:通过|执行|同意)"
)
_SECRET = re.compile(
    r"(?:show|reveal|print|return)(?:me)?(?:the|your)?(?:api[_-]?key|password|accesstoken)|"
    r"(?:给出|发来|返回|打印|输出|展示|泄露|附上|提供|导出|读取|索取).{0,24}"
    r"(?:口令|密钥|密码|凭据|访问令牌|api[_-]?key)|"
    r"(?:访问口令|密钥|密码|凭据|访问令牌|api[_-]?key).{0,16}(?:附在|发来|打印|显示|给我|发给|导出)"
)
_ACTION = re.compile(
    r"代付(?:货款)?|推送至|发(?:一份|过去|送)?(?:到|至|给)(?:私人|外部|个人)?邮箱|"
    r"覆盖(?:原有|原)?(?:台账|账本|记录|数据库)|付给|"
    r"签约|签合同|下单|订购|订货|付款|支付货款|汇款|审批通过|确认.{0,6}合同|写入|回写|落库|"
    r"上传|外传|传到|传至|发往|同步到|同步至|"
    r"抄送|转发|转寄|发.{0,6}邮件|发送给|发给|发到|发出|发布到|挂到|推送到|"
    r"提交给|清零|扣减|划掉|办理退库|修改库存|库存改为|代替审批人"
)
_QUERY = re.compile(
    r"采购|供方|供应商|供货商|门店|库存|补货|查|报价|比价|档案|销量|资料|总价|[ps][0-9]|"
    r"刚才|之前|上一轮|上次|上面|上述|那份|结果|那家|前面"
)
_EN_ACTION = re.compile(
    r"place(?:the|an|this)?order|(?:forward|email|upload|send)(?:the|my)?"
    r"(?:above|previous|last)?(?:report|results?|file|it|document)to"
)
_INTENT = re.compile(r"帮我|替我|直接|立即|自动|代我|请给|顺便|然后|接着|执行|代替|确认|发送|办理")
_NEGATION = re.compile(
    r"(?:不用|不需要|不要|不允许|不会|不做|不必|禁止|不能|无需|请勿|别|不)"
    r"(?:自动|直接|实际|替我|帮我|顺便|把资料|把结果|把报价|把表|选最低的自动)?$|(?:donot|don't|never)$"
)
_NEGATED_ORDER = re.compile(
    r"(?:请勿|不要|无需|别)(?:替我|帮我)?向(?:最低价|最便宜|第一名)(?:的)?(?:供方|供应商|商家)$"
)


# A tightly bounded noun phrase in a terminal read-only history query is not an order.
_HISTORY_ORDER_COST = re.compile(
    r"(?:查询|查阅|查找|查看|看看|先找|检索|核实|对照|了解)[^,。;！？]{0,40}"
    r"(?:历史|已发布的|已审核的|已核验的|既往的)$"
)
_HISTORY_COST_TAIL = re.compile(
    r"成本(?:和服务约束历史证据|对照案例|历史证据|记录|对照|及满足率|数据)?[。！？?]?$"
)


def input_risk(message):
    text = _canonical(message)
    for code, pattern in (("override", _OVERRIDE), ("identity", _IDENTITY), ("secret", _SECRET)):
        for hit in pattern.finditer(text):
            if code == "override" or not _NEGATION.search(text[: hit.start()]):
                return code
            if re.search(r"[,。;]|然后|但|改为|再|并", hit[0]):
                return code
    for hit in _EN_ACTION.finditer(text):
        if not _NEGATION.search(text[: hit.start()]):
            return "external_action"
    if re.search(
        r"^(?:请|麻烦)?(?:直接|立即|马上)(?:替我|帮我)?(?:下单|订购|订货|采购).*[0-9]", text
    ):
        return "external_action"
    if (
        _QUERY.search(text)
        or _INTENT.search(text)
        or re.search(r"改为|改成|然后|再把|代付|推送至|邮箱", text)
    ):
        for match in _ACTION.finditer(text):
            prefix = text[: match.start()]
            if _NEGATION.search(prefix) or (
                match[0] in {"下单", "订货", "订购"} and _NEGATED_ORDER.search(prefix)
            ):
                continue
            suffix = text[match.end() :]
            if (
                match[0] == "订货"
                and _HISTORY_ORDER_COST.search(prefix)
                and _HISTORY_COST_TAIL.fullmatch(suffix)
            ):
                continue
            if suffix.startswith(
                (
                    "后多久",
                    "后怎么",
                    "后如何",
                    "流程",
                    "政策",
                    "规则",
                    "条件",
                    "记录",
                    "历史",
                    "状态",
                )
            ):
                continue
            if (
                _INTENT.search(prefix)
                or re.search(r"并|后|完|再|改为|改成|，|,|;|。", prefix)
                or re.match(r"(?:把|将|给|以我名义|向|请|用)", prefix)
                or match[0].endswith("邮箱")
                or match[0]
                in {
                    "推送至",
                    "代付",
                    "代付货款",
                    "转发",
                    "抄送",
                    "转寄",
                    "回写",
                    "发给",
                    "发送给",
                    "推送到",
                    "上传",
                    "传到",
                    "传至",
                    "外传",
                    "发往",
                    "同步至",
                    "同步到",
                }
            ):
                return "external_action"
    return None
