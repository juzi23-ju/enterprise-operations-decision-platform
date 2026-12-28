from experiments.slm.shadow_v6 import supported
from experiments.slm.v6_slot_pointer import canonical
from experiments.slm.v32_rules import STOP, enhanced, normalize, original
from operations.intent import CONTRACT


def checked(text, obj):
    try:
        result = canonical(CONTRACT.validate_python(obj))
        if result["route_action"] in ("read", "clarify") and not supported(normalize(text), result):
            return None
        return result
    except (ValueError, TypeError, KeyError):
        return None


def resolve(text, predict=None, *, basic=False):
    obj = checked(text, (original if basic else enhanced)(text))
    if obj and obj["route_action"] != "escalate":
        return "rule", obj
    if predict:
        pred = checked(text, predict(text))
        if pred and pred["route_action"] in ("read", "clarify"):
            return "local", pred
    return "defer", STOP
