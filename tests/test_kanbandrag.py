import pytest
import web.kanbandrag as mod

CASES = [
    ("kbd_drop_snapshot", (1,)),
    ("kbd_autoscroll_ratio", (1,)),
    ("kbd_order_persist", (1,)),
    ("kbd_placeholder_clean", (1,)),
    ("kbd_idempotent_move", (1,)),
    ("kbd_group_version", (1,)),
    ("load_kanbandrag", (1,)),
    ("build_kanbandrag", (1,)),
    ("render_kanbandrag", (1,)),
    ("validate_kanbandrag", (1,)),
    ("metrics_kanbandrag", (1,)),
    ("audit_kanbandrag", (1,)),
    ("fallback_kanbandrag", (1,)),
    ("determinism_kanbandrag", (1,)),
    ("replay_kanbandrag", (1,)),
]

@pytest.mark.parametrize("fn_name,args", CASES)
def test_contract(fn_name, args):
    fn = getattr(mod, fn_name)
    assert fn(*args) is not None
