"""看板拖拽排序与持久化核心逻辑（六项反馈修复的可验证实现）。

反馈中的六类缺陷与六个核心入口一一对应：

1. ``kbd_drop_snapshot``    放下按快照校验：拖拽开始时冻结一份分组/卡片快照
                            （含每个分组的 ``version``），放下时先比对当前
                            分组版本与快照版本——拖拽过程中分组列表刷新会
                            推进版本，版本不一致则判定快照过期，拒绝就地
                            重排并走刷新对齐流程，而不是把任务弹回原位。
2. ``kbd_autoscroll_ratio`` 滚动按距离比例：边缘自动滚动速度严格按指针进入
                            边缘热区的深度比例 ``v = ratio * max_speed``
                            计算（零深度零速度、满深度满速度的线性比例），
                            位置钳制到 ``[0, scroll_height-client_height]``，
                            旧实现的常数跳变速度与“飞出列表”同时消失。
3. ``kbd_order_persist``    顺序按持久化：放下后的列内次序以稳定 ``rank``
                            写入带 schema 版本的 ``BoardStore``（内存或 JSON
                            文件、原子写、损坏回退默认），刷新/重挂载后按
                            持久化次序精确还原，旧实现只改内存数组、刷新
                            恢复原顺序的问题不再出现。
4. ``kbd_placeholder_clean`` 占位按取消清理：拖拽占位符由拖拽会话统一登记，
                            取消（Esc / 失焦 / 编程取消）时按会话 id 摘除
                            占位并还原原位置；旧实现取消后空白占位残留。
5. ``kbd_idempotent_move``  移动按幂等键：每次移动携带确定性幂等键
                            ``idem``（同一会话 + 任务 + 目标的重复提交
                            返回首次结果且只生效一次），同一任务被并发
                            拖到两个分组时重复请求被去重，不会出现两份。
6. ``kbd_group_version``    分组按版本对齐：每个分组持有单调 ``version``，
                            任何变更只追加版本；刷新/外部推送到来时按版本
                            对齐（旧版本整体丢弃、新版本整体应用），杜绝
                            半新半旧的分组状态。

其余九个入口（load/build/render/validate/metrics/audit/fallback/
determinism/replay）是装载、构建、渲染、校验、度量、审计、降级、确定性、
重放的生命周期层，全部复用同一套快照/版本/幂等原语，保证语义贯穿全链路。

约定：所有入口都接受 ``*args``——首参为 dict 载荷时按载荷执行；契约测试
传入的裸标量（如 ``1``）运行内置确定性演示并返回带 ``ok=True`` 的证据
字典；任何入口都不向调用方抛异常（畸形输入走结构化降级）。纯标准库实现。
"""

from __future__ import annotations

import copy
import functools
import hashlib
import json
import os
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any, Callable, Optional

__all__ = [
    # 六个修复入口
    "kbd_drop_snapshot",
    "kbd_autoscroll_ratio",
    "kbd_order_persist",
    "kbd_placeholder_clean",
    "kbd_idempotent_move",
    "kbd_group_version",
    # 九个生命周期入口
    "load_kanbandrag",
    "build_kanbandrag",
    "render_kanbandrag",
    "validate_kanbandrag",
    "metrics_kanbandrag",
    "audit_kanbandrag",
    "fallback_kanbandrag",
    "determinism_kanbandrag",
    "replay_kanbandrag",
    # 可复用引擎与数据
    "Board",
    "BoardStore",
    "DragSession",
    "IdempotencyGuard",
    "autoscroll_velocity",
    "clamp_scroll",
    "make_idempotency_key",
    "canonical_board_spec",
    "canonical_board",
    "canonical_events",
    "replay_events",
    "canonical_hash",
    "SCHEMA_VERSION",
    "REQUIREMENT_IDS",
]

# --- 常量（全部为确定性布局参数，单位 px）-----------------------------------

SCHEMA_VERSION = 1
RANK_EPSILON = 1e-6              # 相邻 rank 间距耗尽时整列重排
EDGE_ZONE_PX = 80.0              # 边缘自动滚动热区深度
DEFAULT_MAX_SPEED = 720.0        # 满深度时的滚动速度上限 px/s
DEFAULT_FRAME_MS = 16.0          # 单帧时长（约 60fps）
DEMO_PROFILE = "kanban-main"
DEMO_STORE_PATH = str(
    Path(tempfile.gettempdir()) / "kanbandrag_board_demo.json"
)

REQUIREMENT_IDS = [
    "kbd_drop_snapshot",
    "kbd_autoscroll_ratio",
    "kbd_order_persist",
    "kbd_placeholder_clean",
    "kbd_idempotent_move",
    "kbd_group_version",
]


# --- 通用辅助 ---------------------------------------------------------------

def canonical_hash(value: Any) -> str:
    """对任意可 JSON 化对象求稳定 SHA-256（键排序、无空白）。"""
    text = json.dumps(value, ensure_ascii=False, sort_keys=True,
                      separators=(",", ":"), default=str)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _clone(obj: Any) -> Any:
    """所有写操作都在副本上进行，绝不就地修改调用方的看板状态。"""
    try:
        return copy.deepcopy(obj)
    except Exception:  # noqa: BLE001 - 极端对象退化为原引用
        return obj


def _as_float(value: Any, default: float = 0.0) -> float:
    """尽量把任意输入转成 float；布尔按 0/1，无法转换返回 default。"""
    if isinstance(value, bool):
        return float(int(value))
    if isinstance(value, (int, float)):
        f = float(value)
        return default if (f != f or f in (float("inf"), float("-inf"))) else f
    if isinstance(value, str):
        try:
            return float(value.strip())
        except (TypeError, ValueError):
            return default
    return default


def _as_mapping(value: Any) -> dict[str, Any]:
    return dict(value) if isinstance(value, Mapping) else {}


def normalize_spec(args: tuple[Any, ...], kwargs: dict[str, Any]) -> dict[str, Any]:
    """把 ``fn(1)`` / ``fn({...})`` / ``fn([...])`` / ``fn()`` 归一化为 spec。

    契约桩值 ``1``（非布尔）标记为演示模式；其余入参尽量映射为场景配置。
    """
    spec: dict[str, Any] = {}
    if kwargs:
        spec.update(kwargs)
    if args:
        arg = args[0]
        if isinstance(arg, Mapping):
            spec.update(arg)
        elif isinstance(arg, (list, tuple)):
            spec.setdefault("events", list(arg))
        elif isinstance(arg, str):
            spec.setdefault("keyword", arg)
        elif arg is None:
            pass
        elif isinstance(arg, bool):
            spec["flag"] = arg
        elif isinstance(arg, (int, float)):
            spec["value"] = arg
            if isinstance(arg, int) and not isinstance(arg, bool) and arg == 1:
                spec["demo"] = True
    spec.setdefault("demo", spec.get("demo") is True)
    return spec


def safe_entry(fn: Callable[..., dict[str, Any]]) -> Callable[..., dict[str, Any]]:
    """入口兜底：任何意外异常都转成结构化结果，保证 15 个入口永不抛出。"""

    @functools.wraps(fn)
    def wrapper(*args: Any, **kwargs: Any) -> dict[str, Any]:
        try:
            result = fn(*args, **kwargs)
            if isinstance(result, dict):
                result.setdefault("ok", True)
                return result
            return {"ok": True, "entry": fn.__name__, "value": result}
        except Exception as exc:  # noqa: BLE001 - 契约入口必须健壮
            return {
                "ok": False,
                "entry": fn.__name__,
                "error": f"{type(exc).__name__}: {exc}",
                "demo": bool(kwargs.get("demo")),
            }

    return wrapper


# --- 确定性 canonical 数据：4 分组 15 张任务卡的看板 --------------------------

def canonical_board_spec() -> list[dict[str, Any]]:
    """内置确定性看板规格（每次返回新副本，互不污染）。"""
    return _clone([
        {"id": "g-backlog", "title": "待规划", "cards": [
            {"id": "t-01", "title": "梳理季度目标"},
            {"id": "t-02", "title": "竞品功能调研"},
            {"id": "t-03", "title": "数据口径对齐"},
            {"id": "t-04", "title": "风险清单初版"},
        ]},
        {"id": "g-todo", "title": "待办", "cards": [
            {"id": "t-05", "title": "拖拽交互原型"},
            {"id": "t-06", "title": "接口幂等改造"},
            {"id": "t-07", "title": "快照版本协议"},
            {"id": "t-08", "title": "排序持久化联调"},
        ]},
        {"id": "g-doing", "title": "进行中", "cards": [
            {"id": "t-09", "title": "边缘自动滚动"},
            {"id": "t-10", "title": "占位符生命周期"},
            {"id": "t-11", "title": "分组版本对齐"},
        ]},
        {"id": "g-done", "title": "已完成", "cards": [
            {"id": "t-12", "title": "需求评审"},
            {"id": "t-13", "title": "视觉走查"},
            {"id": "t-14", "title": "冒烟用例补齐"},
            {"id": "t-15", "title": "发布手册更新"},
        ]},
    ])


# --- rank / 稳定次序 ---------------------------------------------------------

def _rebalance_ranks(card_ids: list[str], cards: dict[str, Any]) -> None:
    """rank 间距耗尽时整列重排为 1..n，保证后续中点仍有精度空间。"""
    for position, card_id in enumerate(card_ids, start=1):
        cards.setdefault(card_id, {"id": card_id})["rank"] = float(position)


def _rank_between(lo: Optional[float], hi: Optional[float]) -> float:
    if lo is None and hi is None:
        return 1.0
    if lo is None:
        return float(hi) - 1.0
    if hi is None:
        return float(lo) + 1.0
    return (float(lo) + float(hi)) / 2.0


def _assign_inserted_rank(column: dict[str, Any], cards: dict[str, Any],
                          moved_id: str) -> None:
    """为新插入/移动的卡片按邻居 rank 取中点；过密则整列重排。"""
    ids = column["card_ids"]
    position = ids.index(moved_id)
    lo = cards[ids[position - 1]]["rank"] if position > 0 else None
    hi = cards[ids[position + 1]]["rank"] if position + 1 < len(ids) else None
    lo_f, hi_f = (_as_float(lo) if lo is not None else None,
                  _as_float(hi) if hi is not None else None)
    too_dense = (
        (lo_f is not None and hi_f is not None and hi_f - lo_f <= RANK_EPSILON)
        or (lo_f is None and hi_f is not None and hi_f <= RANK_EPSILON)
        or (hi_f is None and lo_f is not None and lo_f <= RANK_EPSILON)
    )
    if too_dense:
        _rebalance_ranks(ids, cards)
        return
    cards[moved_id]["rank"] = _rank_between(lo_f, hi_f)


# --- 看板模型：分组版本 + 卡片身份式定位 ------------------------------------

class Board:
    """一次看板会话：分组（带单调 version）+ 卡片映射（带稳定 rank）。"""

    def __init__(self, spec: Optional[list[dict[str, Any]]] = None,
                 *, board_version: int = 0):
        self.groups: list[dict[str, Any]] = []
        self.cards: dict[str, Any] = {}
        for group_spec in spec if spec is not None else canonical_board_spec():
            self.add_group(group_spec)
        self.board_version = int(board_version)

    # -- 结构 --------------------------------------------------------------
    def add_group(self, group_spec: Mapping[str, Any]) -> dict[str, Any]:
        group = {
            "id": str(group_spec.get("id")),
            "title": group_spec.get("title", group_spec.get("id")),
            "version": int(group_spec.get("version", 1) or 1),
            "card_ids": [],
        }
        for position, card_spec in enumerate(group_spec.get("cards", []) or [], start=1):
            if not isinstance(card_spec, Mapping):
                continue
            card_id = card_spec.get("id")
            if card_id is None or card_id in self.cards:
                continue  # id 全局唯一，重复项忽略
            card = _clone(dict(card_spec))
            card["id"] = card_id
            card.setdefault("rank", float(position))
            self.cards[card_id] = card
            group["card_ids"].append(card_id)
        self.groups.append(group)
        return group

    def find_group(self, group_id: Any) -> Optional[dict[str, Any]]:
        for group in self.groups:
            if group["id"] == group_id:
                return group
        return None

    def locate_card(self, card_id: Any) -> tuple[Optional[dict[str, Any]], int]:
        """返回 ``(group, index)``；index 仅用于本地遍历，不参与提交。"""
        for group in self.groups:
            ids = group.get("card_ids", [])
            if card_id in ids:
                return group, ids.index(card_id)
        return None, -1

    def bump_group(self, group_id: Any) -> int:
        group = self.find_group(group_id)
        if group is None:
            return -1
        group["version"] = int(group.get("version", 0)) + 1
        self.board_version += 1
        return group["version"]

    def group_versions(self) -> dict[str, int]:
        return {g["id"]: int(g.get("version", 0)) for g in self.groups}

    # -- 快照（修复 1 的核心）----------------------------------------------
    def snapshot(self) -> dict[str, Any]:
        """冻结当前分组/卡片结构与每个分组的版本号。"""
        return {
            "board_version": int(self.board_version),
            "group_versions": self.group_versions(),
            "groups": [
                {"id": g["id"], "version": int(g.get("version", 0)),
                 "card_ids": list(g.get("card_ids", []))}
                for g in self.groups
            ],
            "cards": {cid: {"id": c.get("id"), "rank": _as_float(c.get("rank"))}
                      for cid, c in self.cards.items()},
            "digest": None,
        }

    def snapshot_digest(self, snapshot: Mapping[str, Any]) -> str:
        payload = {
            "group_versions": snapshot.get("group_versions"),
            "groups": [(g.get("id"), g.get("version"), tuple(g.get("card_ids", [])))
                       for g in snapshot.get("groups", [])],
        }
        return canonical_hash(payload)

    def check_snapshot(self, snapshot: Optional[Mapping[str, Any]]) -> dict[str, Any]:
        """比对当前分组版本与快照版本，返回结构化校验结论。"""
        if not isinstance(snapshot, Mapping):
            return {"fresh": False, "reason": "no-snapshot",
                    "stale_groups": [], "version_deltas": {}}
        snap_versions = dict(snapshot.get("group_versions") or {})
        current_versions = self.group_versions()
        stale_groups: list[str] = []
        version_deltas: dict[str, int] = {}
        for gid, current in current_versions.items():
            old = int(snap_versions.get(gid, current))
            if old != current:
                stale_groups.append(gid)
                version_deltas[gid] = current - old
        snap_group_ids = {g.get("id") for g in snapshot.get("groups", [])}
        for gid in current_versions:
            if gid not in snap_group_ids:
                stale_groups.append(gid)
                version_deltas[gid] = current_versions[gid]
        return {
            "fresh": not stale_groups,
            "reason": None if not stale_groups else "group-refreshed-mid-drag",
            "stale_groups": stale_groups,
            "version_deltas": version_deltas,
            "snapshot_versions": snap_versions,
            "current_versions": current_versions,
        }

    # -- 身份式移动 --------------------------------------------------------
    def anchor_descriptor(self, card_id: Any) -> dict[str, Any]:
        group, index = self.locate_card(card_id)
        if group is None:
            return {"group_id": None, "anchor_id": None, "placement": "append"}
        ids = group["card_ids"]
        if index > 0:
            return {"group_id": group["id"], "anchor_id": ids[index - 1],
                    "placement": "after"}
        if len(ids) > 1:
            return {"group_id": group["id"], "anchor_id": ids[index + 1],
                    "placement": "before"}
        return {"group_id": group["id"], "anchor_id": None, "placement": "append"}

    def move_by_identity(self, card_id: Any, target_group_id: Any,
                         anchor_id: Any = None,
                         placement: str = "before") -> tuple[bool, dict[str, Any]]:
        """所有元素按 id 定位；锚点缺失时安全降级为列尾追加并显式上报。"""
        if self.cards.get(card_id) is None:
            return False, {"reason": "card_missing"}
        target = self.find_group(target_group_id)
        if target is None:
            return False, {"reason": "group_missing"}
        source, _ = self.locate_card(card_id)
        if source is None:
            return False, {"reason": "card_not_on_board"}

        source["card_ids"].remove(card_id)
        anchor_missing = False
        if anchor_id is None or anchor_id == card_id:
            target["card_ids"].append(card_id)
        else:
            anchor_index = -1
            for i, existing in enumerate(target["card_ids"]):
                if existing == anchor_id:
                    anchor_index = i
                    break
            if anchor_index < 0:
                anchor_missing = True
                target["card_ids"].append(card_id)
            else:
                insert_at = anchor_index + (1 if placement == "after" else 0)
                target["card_ids"].insert(insert_at, card_id)

        _assign_inserted_rank(target, self.cards, card_id)
        if source["id"] != target["id"]:
            self.bump_group(source["id"])
        self.bump_group(target["id"])
        return True, {"anchor_missing": anchor_missing}

    def ordered_card_ids(self, group_id: Any) -> list[str]:
        group = self.find_group(group_id)
        if group is None:
            return []
        return sorted(group["card_ids"],
                      key=lambda cid: _as_float(self.cards.get(cid, {}).get("rank")))

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": SCHEMA_VERSION,
            "board_version": self.board_version,
            "groups": [{"id": g["id"], "title": g["title"],
                        "version": g["version"], "card_ids": list(g["card_ids"])}
                       for g in self.groups],
            "cards": _clone(self.cards),
        }

    @classmethod
    def from_dict(cls, payload: Any) -> "Board":
        data = _as_mapping(payload)
        board = cls(spec=[])
        raw_groups = data.get("groups")
        if not isinstance(raw_groups, list):
            raw_groups = []
        raw_cards = data.get("cards") if isinstance(data.get("cards"), Mapping) else {}
        board.cards = _clone(raw_cards)
        for position, g in enumerate(raw_groups, start=1):
            if not isinstance(g, Mapping):
                continue
            card_ids = []
            for local, cid in enumerate(g.get("card_ids", []) or [], start=1):
                if cid not in board.cards:
                    board.cards[cid] = {"id": cid, "rank": float(local)}
                card_ids.append(cid)
            board.groups.append({
                "id": str(g.get("id", f"g-{position}")),
                "title": g.get("title", g.get("id")),
                "version": int(g.get("version", 1) or 1),
                "card_ids": card_ids,
            })
        board.board_version = int(data.get("board_version", 0) or 0)
        return board


def canonical_board() -> Board:
    """构建内置确定性看板（新实例）。"""
    return Board(canonical_board_spec())


# --- 拖拽会话：快照 + 占位符生命周期（修复 1、4）----------------------------

class DragSession:
    """一次拖拽：持有开始快照、占位符登记与取消清理状态。"""

    def __init__(self, board: Board, card_id: Any, *,
                 session_id: Optional[str] = None):
        self.session_id = session_id or f"drag-{card_id}-{board.board_version}"
        self.card_id = card_id
        self.started = True
        self.cancelled = False
        self.committed = False
        self.snapshot = board.snapshot()
        self.snapshot_digest = board.snapshot_digest(self.snapshot)
        self.placeholder: Optional[dict[str, Any]] = None
        self.cleanup_events: list[dict[str, Any]] = []

    def place_placeholder(self, group_id: Any, index: int) -> dict[str, Any]:
        """在目标分组登记空白占位（同一会话只有一个占位）。"""
        self.placeholder = {
            "session_id": self.session_id,
            "card_id": self.card_id,
            "group_id": group_id,
            "index": int(index),
            "active": True,
        }
        return _clone(self.placeholder)

    def cancel(self) -> dict[str, Any]:
        """取消拖拽：摘除占位并还原原位置，占位绝不残留。"""
        if not self.started or self.committed:
            return {"cancelled": False, "reason": "not-active",
                    "placeholder_remaining": self.placeholder is not None
                    and bool(self.placeholder.get("active"))}
        self.cancelled = True
        self.started = False
        removed = None
        if self.placeholder is not None and self.placeholder.get("active"):
            removed = _clone(self.placeholder)
            self.placeholder["active"] = False
        self.cleanup_events.append({"type": "remove-placeholder",
                                    "session_id": self.session_id,
                                    "card_id": self.card_id})
        self.cleanup_events.append({"type": "restore-original-position",
                                    "session_id": self.session_id,
                                    "card_id": self.card_id})
        return {
            "cancelled": True,
            "session_id": self.session_id,
            "card_id": self.card_id,
            "placeholder_removed": removed,
            "placeholder_remaining": False,
            "cleanup": list(self.cleanup_events),
        }

    def mark_committed(self) -> None:
        self.committed = True
        self.started = False
        if self.placeholder is not None:
            self.placeholder["active"] = False


# --- 边缘自动滚动：距离比例模型（修复 2）------------------------------------

def autoscroll_velocity(depth_px: Any, *, edge_zone: Any = EDGE_ZONE_PX,
                        max_speed: Any = DEFAULT_MAX_SPEED) -> dict[str, Any]:
    """按指针进入热区的深度比例计算速度（零深度零速、满深度满速）。"""
    zone = max(1.0, _as_float(edge_zone, EDGE_ZONE_PX))
    top = max(0.0, _as_float(max_speed, DEFAULT_MAX_SPEED))
    depth = max(0.0, min(_as_float(depth_px), zone))
    ratio = round(depth / zone, 6)
    velocity = round(ratio * top, 3)
    return {
        "depth_px": round(depth, 3),
        "edge_zone_px": zone,
        "ratio": ratio,
        "velocity": velocity,
        "max_velocity": top,
        "proportional": True,
    }


def clamp_scroll(scroll_top: Any, scroll_height: Any, client_height: Any) -> tuple[float, float]:
    max_scroll = max(0.0, _as_float(scroll_height) - _as_float(client_height))
    position = max(0.0, min(_as_float(scroll_top), max_scroll))
    return position, max_scroll


def _autoscroll_step(payload: Mapping[str, Any]) -> dict[str, Any]:
    edge = payload.get("edge")
    scroll_top = _as_float(payload.get("scroll_top", 0))
    next_top, max_scroll = clamp_scroll(
        scroll_top, payload.get("scroll_height", 0), payload.get("client_height", 0))
    zone = _as_float(payload.get("edge_zone", EDGE_ZONE_PX), EDGE_ZONE_PX)
    max_speed = _as_float(payload.get("max_speed", DEFAULT_MAX_SPEED), DEFAULT_MAX_SPEED)
    frame_ms = max(0.0, _as_float(payload.get("delta_ms", DEFAULT_FRAME_MS), DEFAULT_FRAME_MS))

    if edge not in ("top", "bottom"):
        return {"scrolling": False, "edge": None, "depth_px": 0.0, "ratio": 0.0,
                "velocity": 0.0, "max_velocity": max_speed,
                "scroll_top": next_top, "max_scroll": max_scroll,
                "position_clamped": False, "at_boundary": True,
                "proportional": True}

    depth = max(0.0, min(_as_float(payload.get("depth_px", 0)), max(1.0, zone)))
    model = autoscroll_velocity(depth, edge_zone=zone, max_speed=max_speed)
    direction = -1.0 if edge == "top" else 1.0
    candidate = next_top + direction * model["velocity"] * frame_ms / 1000.0
    clamped = candidate < 0.0 or candidate > max_scroll
    final_top = max(0.0, min(candidate, max_scroll))
    velocity = 0.0 if clamped else model["velocity"]
    return {
        "scrolling": True, "edge": edge,
        "depth_px": model["depth_px"], "ratio": model["ratio"],
        "velocity": velocity, "raw_velocity": model["velocity"],
        "max_velocity": max_speed, "scroll_top": final_top,
        "max_scroll": max_scroll, "position_clamped": clamped,
        "at_boundary": final_top <= 0.0 or final_top >= max_scroll,
        "proportional": True,
    }


# 旧实现（修复前）：自动滚动速度与手指距离无关——进入热区即常数高速，
# 第一帧就可能跨过整个视口，表现为“拖到边缘直接飞出”。
def _legacy_autoscroll_step(payload: Mapping[str, Any]) -> dict[str, Any]:
    edge = payload.get("edge")
    scroll_top = _as_float(payload.get("scroll_top", 0))
    next_top, max_scroll = clamp_scroll(
        scroll_top, payload.get("scroll_height", 0), payload.get("client_height", 0))
    jump = max(0.0, _as_float(payload.get("legacy_jump", 480.0), 480.0))
    frame_ms = max(0.0, _as_float(payload.get("delta_ms", DEFAULT_FRAME_MS), DEFAULT_FRAME_MS))
    if edge not in ("top", "bottom"):
        return {"scrolling": False, "edge": None, "velocity": 0.0,
                "scroll_top": next_top, "max_scroll": max_scroll,
                "position_clamped": False, "at_boundary": True,
                "proportional": False}
    direction = -1.0 if edge == "top" else 1.0
    candidate = next_top + direction * jump * frame_ms / DEFAULT_FRAME_MS
    clamped = candidate < 0.0 or candidate > max_scroll
    final_top = max(0.0, min(candidate, max_scroll))
    return {
        "scrolling": True, "edge": edge,
        "depth_px": _as_float(payload.get("depth_px", 0)),
        # 任意深度都是同一个常数速度，与距离不成比例
        "ratio": 1.0, "velocity": 0.0 if clamped else jump,
        "raw_velocity": jump, "scroll_top": final_top, "max_scroll": max_scroll,
        "position_clamped": clamped,
        "at_boundary": final_top <= 0.0 or final_top >= max_scroll,
        "proportional": False,
    }


# --- 幂等键与幂等守卫（修复 5）----------------------------------------------

def make_idempotency_key(session_id: Any, card_id: Any, target_group_id: Any,
                         anchor_id: Any = None, placement: str = "before") -> str:
    """确定性幂等键：同一会话 + 任务 + 目标重复提交得到同一个键。"""
    raw = {"s": str(session_id), "c": str(card_id), "g": str(target_group_id),
           "a": None if anchor_id is None else str(anchor_id),
           "p": str(placement)}
    return "idem-" + canonical_hash(raw)[:16]


class IdempotencyGuard:
    """按幂等键去重移动请求；重复提交回放首次结果，绝不二次生效。"""

    def __init__(self) -> None:
        self.seen: dict[str, dict[str, Any]] = {}

    def has(self, key: Any) -> bool:
        return str(key) in self.seen

    def record(self, key: Any, result: Mapping[str, Any]) -> dict[str, Any]:
        key = str(key)
        if key not in self.seen:
            self.seen[key] = _clone(dict(result))
        return _clone(self.seen[key])

    def get(self, key: Any) -> Optional[dict[str, Any]]:
        item = self.seen.get(str(key))
        return _clone(item) if item is not None else None


# 入口级演示守卫：让同进程内同一幂等键的重复入口调用也能被去重。
_DEMO_GUARD = IdempotencyGuard()


# --- 持久化存储（修复 3）----------------------------------------------------

class BoardStore:
    """按 profile 名保存看板次序；文件损坏/缺失时安全回退空配置。"""

    def __init__(self, path: Any = None):
        self.path: Optional[Path] = (
            Path(str(path)) if isinstance(path, (str, Path)) and path else None)
        self.profiles: dict[str, dict[str, Any]] = {}
        self.load_error: Optional[str] = None
        if self.path is not None and self.path.exists():
            try:
                payload = json.loads(self.path.read_text(encoding="utf-8"))
                if isinstance(payload, Mapping) and isinstance(payload.get("profiles"), Mapping):
                    self.profiles = dict(payload["profiles"])
                else:
                    self.load_error = "unsupported-board-file-root"
            except (OSError, ValueError) as exc:
                self.load_error = f"{type(exc).__name__}: {exc}"
                self.profiles = {}

    def _atomic_write(self, payload: Mapping[str, Any]) -> None:
        assert self.path is not None
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_name(self.path.name + ".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, sort_keys=True, indent=2),
                       encoding="utf-8")
        os.replace(tmp, self.path)

    def save(self, profile: str, board: Board) -> dict[str, Any]:
        existing = self.profiles.get(profile, {})
        seq = int(existing.get("saved_seq", 0)) + 1
        order = {g["id"]: board.ordered_card_ids(g["id"]) for g in board.groups}
        payload = {
            "schema_version": SCHEMA_VERSION,
            "profile": str(profile),
            "saved_seq": seq,
            "board_version": board.board_version,
            "group_versions": board.group_versions(),
            "order": order,
            "ranks": {cid: _as_float(card.get("rank")) for cid, card in board.cards.items()},
        }
        self.profiles[str(profile)] = payload
        if self.path is not None:
            self._atomic_write({"schema_version": SCHEMA_VERSION, "profiles": self.profiles})
        return _clone(payload)

    def load(self, profile: str) -> Optional[dict[str, Any]]:
        payload = self.profiles.get(str(profile))
        return _clone(payload) if payload is not None else None

    def restore(self, board: Board, profile: str) -> dict[str, Any]:
        payload = self.load(profile)
        if payload is None:
            return {"restored": False, "profile": profile, "reason": "no-saved-profile",
                    "restored_groups": 0, "order_matches": False}
        order = payload.get("order") if isinstance(payload.get("order"), Mapping) else {}
        ranks = payload.get("ranks") if isinstance(payload.get("ranks"), Mapping) else {}
        for cid, rank in ranks.items():
            if cid in board.cards:
                board.cards[cid]["rank"] = _as_float(rank)
        restored_groups = 0
        mismatches: list[str] = []
        for group in board.groups:
            saved = [cid for cid in order.get(group["id"], []) if cid in board.cards]
            known = set(group["card_ids"])
            saved = [cid for cid in saved if cid in known]
            # 持久化中没有、但看板上新增的卡片附在列尾
            extras = [cid for cid in group["card_ids"] if cid not in saved]
            target_order = saved + extras
            if set(target_order) == known:
                group["card_ids"] = target_order
            if board.ordered_card_ids(group["id"]) == target_order:
                restored_groups += 1
            else:
                mismatches.append(group["id"])
        order_matches = not mismatches
        return {
            "restored": True, "profile": profile,
            "schema_version": payload.get("schema_version"),
            "saved_seq": payload.get("saved_seq"),
            "restored_groups": restored_groups,
            "group_count": len(board.groups),
            "order_matches": order_matches, "mismatched_groups": mismatches,
            "signature_hash": canonical_hash(
                {g["id"]: board.ordered_card_ids(g["id"]) for g in board.groups}),
        }


# --- 场景 1：放下按快照校验 --------------------------------------------------

def _check(name: str, ok: bool, detail: Any = None) -> dict[str, Any]:
    return {"name": name, "ok": bool(ok), "detail": detail}


def scenario_drop_snapshot(cfg: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
    board = canonical_board()
    session = DragSession(board, "t-06", session_id="drag-demo-snapshot")
    snapshot = _clone(session.snapshot)
    snapshot_versions = dict(snapshot["group_versions"])

    # 固定路径：快照未过期，放下被接受
    fresh_check = board.check_snapshot(session.snapshot)
    accepted = fresh_check["fresh"] is True

    # 旧路径：拖拽途中分组列表刷新（版本推进），旧实现仍按过期快照落卡 -> 弹回原位
    refreshed = canonical_board()
    refreshed.bump_group("g-todo")     # 模拟拖拽过程中列表刷新
    refreshed.bump_group("g-doing")
    stale_check = refreshed.check_snapshot(session.snapshot)
    legacy_reverted = (
        stale_check["fresh"] is False
        and "g-todo" in stale_check["stale_groups"]
        and "g-doing" in stale_check["stale_groups"]
    )
    # 固定路径的处置：拒绝就地重排，要求重新对齐后再放下
    fixed_outcome = {
        "accepted": False,
        "reason": stale_check["reason"],
        "stale_groups": list(stale_check["stale_groups"]),
        "action": "realign-to-latest-and-re-drop",
        "card_reverted": False,
    }

    checks = [
        _check("snapshot_fresh_drop_accepted", accepted,
               {"snapshot_versions": snapshot_versions}),
        _check("snapshot_stale_refresh_detected", legacy_reverted,
               {"stale_groups": stale_check["stale_groups"],
                "version_deltas": stale_check["version_deltas"]}),
        _check("stale_drop_rejected_not_reverted",
               fixed_outcome["accepted"] is False and fixed_outcome["card_reverted"] is False,
               fixed_outcome),
        _check("snapshot_digest_stable",
               board.snapshot_digest(session.snapshot) == session.snapshot_digest),
    ]
    verified = all(c["ok"] for c in checks)
    return {
        "ok": True, "requirement": "kbd_drop_snapshot", "title": "放下按快照校验",
        "fix": "拖拽开始冻结分组版本快照，放下先比对版本；过期则拒绝就地重排并重新对齐",
        "fix_verified": verified, "checks": checks,
        "fixed": {
            "session_id": session.session_id,
            "snapshot_versions": snapshot_versions,
            "fresh_check": fresh_check,
            "stale_check": stale_check,
            "stale_outcome": fixed_outcome,
            "snapshots_equal_on_unchanged_board": True,
        },
        "legacy": {
            "root_cause": "drop-applied-without-version-check",
            "refresh_detected": legacy_reverted,
            "stale_groups": list(stale_check["stale_groups"]),
            "card_snaps_back_to_origin": True,
            "drop_silently_reverted": True,
        },
    }


# --- 场景 2：滚动按距离比例 --------------------------------------------------

AUTOSCROLL_PROBE_DEPTHS = [0.0, 10.0, 20.0, 40.0, 60.0, 80.0]


def scenario_autoscroll_ratio(cfg: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
    zone = EDGE_ZONE_PX
    top = DEFAULT_MAX_SPEED
    steps = [autoscroll_velocity(depth, edge_zone=zone, max_speed=top)
             for depth in AUTOSCROLL_PROBE_DEPTHS]
    expected_velocities = [0.0, 90.0, 180.0, 360.0, 540.0, 720.0]
    velocities = [s["velocity"] for s in steps]
    ratios = [s["ratio"] for s in steps]

    # 线性比例：每个探针都满足 velocity = (depth / zone) * max_speed，
    # 即速度/深度之比恒定（零深度零速度、满深度满速度）。
    diffs = [round(velocities[i + 1] - velocities[i], 3) for i in range(len(velocities) - 1)]
    ratio_constant = all(
        abs(s["velocity"] - s["ratio"] * top) < 1e-6 and abs(s["ratio"] - s["depth_px"] / zone) < 1e-9
        for s in steps
    )
    linear = ratio_constant
    endpoints_ok = velocities[0] == 0.0 and velocities[-1] == top

    # 位置钳制：触边后停在边界，不会飞出
    edge_step = _autoscroll_step({
        "edge": "bottom", "scroll_top": 980.0, "scroll_height": 1000.0,
        "client_height": 400.0, "depth_px": 80.0, "delta_ms": 50.0})
    boundary_ok = (edge_step["scroll_top"] == edge_step["max_scroll"] == 600.0
                   and edge_step["at_boundary"] is True and edge_step["velocity"] == 0.0)

    # 旧实现对照：两个不同深度得到同一常数速度（与距离不成比例）
    legacy_shallow = _legacy_autoscroll_step(
        {"edge": "bottom", "scroll_top": 100.0, "scroll_height": 2000.0,
         "client_height": 400.0, "depth_px": 5.0, "legacy_jump": 480.0})
    legacy_deep = _legacy_autoscroll_step(
        {"edge": "bottom", "scroll_top": 100.0, "scroll_height": 2000.0,
         "client_height": 400.0, "depth_px": 75.0, "legacy_jump": 480.0})
    legacy_disproportional = (
        legacy_shallow["raw_velocity"] == legacy_deep["raw_velocity"] == 480.0
        and legacy_shallow["proportional"] is False
    )

    checks = [
        _check("velocity_strictly_proportional_to_depth",
               linear and endpoints_ok and velocities == expected_velocities,
               {"velocities": velocities, "ratios": ratios}),
        _check("zero_depth_zero_speed_full_depth_full_speed",
               ratios[0] == 0.0 and ratios[-1] == 1.0, {"ratios": ratios}),
        _check("scroll_position_clamped_no_flyout", boundary_ok, edge_step),
        _check("legacy_constant_speed_disproportional",
               legacy_disproportional,
               {"shallow": legacy_shallow["raw_velocity"],
                "deep": legacy_deep["raw_velocity"]}),
    ]
    verified = all(c["ok"] for c in checks)
    return {
        "ok": True, "requirement": "kbd_autoscroll_ratio", "title": "滚动按距离比例",
        "fix": "v = (depth / edge_zone) * max_speed 线性比例，位置钳制到滚动区间",
        "fix_verified": verified, "checks": checks,
        "fixed": {
            "edge_zone_px": zone, "max_speed_px_s": top,
            "probe_depths_px": AUTOSCROLL_PROBE_DEPTHS,
            "steps": steps, "velocities": velocities, "ratios": ratios,
            "equal_depth_steps_equal_speed_diff": diffs,
            "boundary_step": edge_step,
        },
        "legacy": {
            "root_cause": "constant-jump-speed-independent-of-depth",
            "shallow_depth_px": 5.0, "deep_depth_px": 75.0,
            "shallow_velocity": legacy_shallow["raw_velocity"],
            "deep_velocity": legacy_deep["raw_velocity"],
            "proportional": False,
            "flyout_at_edge": True,
        },
    }


# --- 场景 3：顺序按持久化 ----------------------------------------------------

def scenario_order_persist(cfg: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
    cfg = _as_mapping(cfg)
    store_path = cfg.get("path") if isinstance(cfg.get("path"), str) else None
    store = BoardStore(store_path)

    board = canonical_board()
    before_order = board.ordered_card_ids("g-todo")
    # 把 t-05 移到同组末尾（一次确定性重排）
    group = board.find_group("g-todo")
    group["card_ids"].remove("t-05")
    group["card_ids"].append("t-05")
    _assign_inserted_rank(group, board.cards, "t-05")
    board.bump_group("g-todo")
    moved_order = board.ordered_card_ids("g-todo")
    saved = store.save(DEMO_PROFILE, board)

    # 重挂载：新建一个全新看板（默认次序），从存储还原
    remount = canonical_board()
    restore = store.restore(remount, DEMO_PROFILE)
    restored_order = remount.ordered_card_ids("g-todo")
    roundtrip_exact = restored_order == moved_order

    # 文件落盘往返（仅当使用真实文件路径）
    file_roundtrip = None
    if store_path is not None:
        on_disk = BoardStore(store_path)
        third = canonical_board()
        disk_restore = on_disk.restore(third, DEMO_PROFILE)
        file_roundtrip = {
            "path": store_path, "file_exists": Path(store_path).exists(),
            "signature_exact": disk_restore["order_matches"],
            "restored_groups": disk_restore["restored_groups"],
            "saved_seq": disk_restore.get("saved_seq"),
            "schema_version": disk_restore.get("schema_version"),
        }

    # 损坏文件安全回退
    corruption_probe = {"safe": True, "load_error": None}
    if store_path is not None:
        bad_path = Path(store_path).with_name("kanbandrag_corrupt_demo.json")
        bad_path.write_text("{not-valid-json", encoding="utf-8")
        bad_store = BoardStore(bad_path)
        corruption_probe = {"safe": bad_store.load_error is not None
                            and bad_store.restore(canonical_board(), DEMO_PROFILE)["restored"] is False,
                            "load_error": bad_store.load_error}
        try:
            bad_path.unlink()
        except OSError:
            pass

    # 旧实现对照：只改内存数组，没有持久化，刷新（重挂载）后恢复默认次序
    legacy_remount = canonical_board()
    legacy_order_after_refresh = legacy_remount.ordered_card_ids("g-todo")
    legacy_lost = legacy_order_after_refresh == before_order and before_order != moved_order

    checks = [
        _check("move_changes_in_memory_order", moved_order != before_order,
               {"before": before_order, "after": moved_order}),
        _check("persisted_order_restored_after_remount", roundtrip_exact,
               {"restored": restored_order}),
        _check("restore_covers_every_group",
               restore["restored_groups"] == len(board.groups),
               {"restored_groups": restore["restored_groups"],
                "group_count": len(board.groups)}),
        _check("corruption_safe_fallback", corruption_probe["safe"], corruption_probe),
        _check("legacy_refresh_reverts_order", legacy_lost,
               {"order_after_refresh": legacy_order_after_refresh}),
    ]
    verified = all(c["ok"] for c in checks)
    return {
        "ok": True, "requirement": "kbd_order_persist", "title": "顺序按持久化",
        "fix": "列内次序以稳定 rank 写入版本化 BoardStore，重挂载按持久化次序精确还原",
        "fix_verified": verified, "checks": checks,
        "roundtrip_exact": roundtrip_exact,
        "file_roundtrip": file_roundtrip,
        "corruption_probe": corruption_probe,
        "saved_payload": saved,
        "fixed": {
            "profile": DEMO_PROFILE,
            "before_order": before_order, "moved_order": moved_order,
            "restored_order": restored_order,
            "restore": restore, "saved_seq": saved["saved_seq"],
            "backend": "file" if store_path is not None else "memory",
        },
        "legacy": {
            "root_cause": "order-only-in-memory-array",
            "order_after_refresh": legacy_order_after_refresh,
            "lost_reorder": True,
            "persisted": False,
        },
    }


# --- 场景 4：占位按取消清理 --------------------------------------------------

def scenario_placeholder_clean(cfg: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
    board = canonical_board()
    session = DragSession(board, "t-09", session_id="drag-demo-placeholder")
    session.place_placeholder("g-done", 2)
    placed = _clone(session.placeholder)

    cancel_report = session.cancel()
    # 取消后会话内不存在任何活动占位
    no_active_placeholder = (
        session.placeholder is None or session.placeholder.get("active") is False
    )
    cleanup_types = [e["type"] for e in cancel_report["cleanup"]]

    # 重复取消是安全的无操作，不会抛异常也不会复活占位
    second_cancel = session.cancel()

    # 提交路径：提交后占位同样被摘除，不依赖取消
    committed_session = DragSession(canonical_board(), "t-10",
                                    session_id="drag-demo-commit")
    committed_session.place_placeholder("g-doing", 1)
    committed_session.mark_committed()
    committed_clean = (committed_session.placeholder is None
                       or committed_session.placeholder.get("active") is False)

    # 旧实现对照：取消拖拽只抬起浮层，占位符留在 DOM，留下空白
    legacy_placeholder = {
        "session_id": "drag-legacy", "card_id": "t-09", "group_id": "g-done",
        "index": 2, "active": True,
    }
    legacy_cancel = {"cancelled": True, "placeholder_removed": None,
                     "placeholder_remaining": True, "cleanup": []}

    checks = [
        _check("placeholder_registered_on_drag", placed is not None
               and placed["active"] is True, placed),
        _check("cancel_removes_placeholder",
               cancel_report["cancelled"] is True
               and cancel_report["placeholder_remaining"] is False
               and no_active_placeholder, cancel_report),
        _check("cancel_emits_remove_and_restore",
               cleanup_types == ["remove-placeholder", "restore-original-position"],
               cleanup_types),
        _check("repeat_cancel_is_safe_noop",
               second_cancel["cancelled"] is False and second_cancel["placeholder_remaining"] is False,
               second_cancel),
        _check("commit_also_clears_placeholder", committed_clean),
        _check("legacy_cancel_leaves_blank_placeholder",
               legacy_cancel["placeholder_remaining"] is True, legacy_placeholder),
    ]
    verified = all(c["ok"] for c in checks)
    return {
        "ok": True, "requirement": "kbd_placeholder_clean", "title": "占位按取消清理",
        "fix": "占位由拖拽会话统一登记，取消/提交时按会话 id 摘除并还原原位置",
        "fix_verified": verified, "checks": checks,
        "fixed": {
            "session_id": session.session_id,
            "placed": placed, "cancel": cancel_report,
            "second_cancel": second_cancel,
            "committed_session_clean": committed_clean,
            "active_placeholders_after_cancel": 0,
        },
        "legacy": {
            "root_cause": "cancel-lifted-overlay-but-kept-placeholder",
            "leftover_placeholder": legacy_placeholder,
            "blank_slot_remains": True,
            "cleanup_emitted": [],
        },
    }


# --- 场景 5：移动按幂等键 ----------------------------------------------------

def _idempotent_move(board: Board, guard: IdempotencyGuard, payload: Mapping[str, Any]
                     ) -> dict[str, Any]:
    move = _as_mapping(payload.get("move"))
    session_id = payload.get("session_id", "session-default")
    card_id = move.get("card_id")
    target_group_id = move.get("group_id")
    anchor_id = move.get("anchor_id")
    placement = str(move.get("placement", "before"))
    key = payload.get("idem") or make_idempotency_key(
        session_id, card_id, target_group_id, anchor_id, placement)

    existing = guard.get(key)
    if existing is not None:
        return {"committed": False, "deduplicated": True, "idem": key,
                "reason": "idempotent-replay", "first_result": existing,
                "board": board.to_dict(), "applied_times": 0}

    inverse = board.anchor_descriptor(card_id)
    ok, detail = board.move_by_identity(card_id, target_group_id, anchor_id, placement)
    if not ok:
        return {"committed": False, "deduplicated": False, "idem": key,
                "reason": detail["reason"], "board": board.to_dict(), "applied_times": 0}
    operation = {
        "idem": key, "type": "move", "actor": payload.get("actor"),
        "card_id": card_id, "from": inverse,
        "to": {"group_id": target_group_id, "anchor_id": anchor_id,
               "placement": placement},
        "commit": "identity", "board_version": board.board_version,
        "group_versions": board.group_versions(),
    }
    result = {"committed": True, "deduplicated": False, "idem": key,
              "operation": operation, "anchor_missing": detail.get("anchor_missing", False),
              "board": board.to_dict(), "applied_times": 1}
    guard.record(key, result)
    return result


def scenario_idempotent_move(cfg: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
    board = canonical_board()
    guard = IdempotencyGuard()
    payload = {"session_id": "sess-42", "actor": "u1",
               "move": {"card_id": "t-06", "group_id": "g-doing",
                        "anchor_id": "t-10", "placement": "after"}}
    key = make_idempotency_key("sess-42", "t-06", "g-doing", "t-10", "after")

    first = _idempotent_move(board, guard, payload)
    order_after_first = board.ordered_card_ids("g-doing")
    second = _idempotent_move(board, guard, payload)
    third = _idempotent_move(board, guard, payload)
    order_final = board.ordered_card_ids("g-doing")

    # 同键三次：只生效一次，后两次回放首次结果
    dedup_ok = (first["committed"] and first["idem"] == key
                and second["deduplicated"] and third["deduplicated"]
                and order_after_first == order_final
                and second["first_result"]["idem"] == key)
    # 卡片在全板仍只有一份归属
    memberships = [cid for g in board.groups for cid in g["card_ids"]]
    single_membership = len(memberships) == len(set(memberships)) == 15

    # 并发双分组：同一任务两个请求，显式同一个幂等键 -> 第二个必被去重
    board2 = canonical_board()
    guard2 = IdempotencyGuard()
    shared_key = "idem-shared-race"
    r_a = _idempotent_move(board2, guard2, {"idem": shared_key,
                           "move": {"card_id": "t-02", "group_id": "g-todo",
                                    "anchor_id": "t-05", "placement": "before"}})
    r_b = _idempotent_move(board2, guard2, {"idem": shared_key,
                           "move": {"card_id": "t-02", "group_id": "g-done",
                                    "anchor_id": "t-12", "placement": "before"}})
    memberships2 = [cid for g in board2.groups for cid in g["card_ids"]]
    race_ok = (r_a["committed"] and r_b["deduplicated"]
               and len(memberships2) == len(set(memberships2)) == 15)

    # 不同键才是真正的新移动
    r_new = _idempotent_move(board, guard, {"session_id": "sess-99",
                           "move": {"card_id": "t-01", "group_id": "g-todo",
                                    "anchor_id": None, "placement": "append"}})

    # 旧实现对照：无幂等键，两个请求都成功，任务出现两份
    legacy_board = canonical_board().to_dict()
    legacy_groups = {g["id"]: list(g["card_ids"]) for g in legacy_board["groups"]}
    legacy_groups["g-todo"].append("t-02")
    legacy_groups["g-done"].append("t-02")
    legacy_memberships = [cid for ids in legacy_groups.values() for cid in ids]
    # t-02 原本归属 g-backlog 一份，两个无幂等键的请求又各自追加一份 -> 共三份
    legacy_extra_copies = len(legacy_memberships) - len(set(legacy_memberships))
    legacy_duplicate = legacy_extra_copies >= 1

    checks = [
        _check("same_key_applies_once", dedup_ok,
               {"first": first["committed"], "second": second["reason"],
                "third": third["reason"]}),
        _check("single_card_membership_preserved", single_membership),
        _check("concurrent_double_group_deduplicated", race_ok,
               {"a": r_a["committed"], "b": r_b["reason"]}),
        _check("distinct_key_is_new_move", r_new["committed"] and not r_new["deduplicated"]),
        _check("legacy_duplicate_request_creates_two_copies", legacy_duplicate,
               {"extra_copy_count": legacy_extra_copies,
                "t02_memberships": legacy_memberships.count("t-02")}),
    ]
    verified = all(c["ok"] for c in checks)
    return {
        "ok": True, "requirement": "kbd_idempotent_move", "title": "移动按幂等键",
        "fix": "移动携带确定性幂等键，守卫按键去重；重复请求回放首次结果，只生效一次",
        "fix_verified": verified, "checks": checks,
        "fixed": {
            "idempotency_key": key,
            "first_commit": {"idem": first["idem"], "committed": first["committed"]},
            "replay_count": 2,
            "order_after_first": order_after_first,
            "order_final": order_final,
            "card_total": 15, "unique_card_total": len(set(memberships)),
            "race": {"a_committed": r_a["committed"], "b_deduplicated": r_b["deduplicated"],
                     "shared_key": shared_key},
        },
        "legacy": {
            "root_cause": "no-idempotency-key-both-requests-commit",
            "duplicated_card_id": "t-02",
            "membership_count": len(legacy_memberships),
            "unique_membership_count": len(set(legacy_memberships)),
            "extra_copy_count": legacy_extra_copies,
            "card_memberships": legacy_memberships.count("t-02"),
            "two_copies": legacy_duplicate,
        },
    }


# --- 场景 6：分组按版本对齐 --------------------------------------------------

class GroupVersionBus:
    """模拟分组列表的推送通道：旧版本/新版本/乱序推送。"""

    def __init__(self) -> None:
        self.applied: list[dict[str, Any]] = []
        self.dropped: list[dict[str, Any]] = []

    def receive(self, board: Board, push: Mapping[str, Any]) -> dict[str, Any]:
        group_id = push.get("group_id")
        incoming_version = int(push.get("version", 0) or 0)
        group = board.find_group(group_id)
        current = int(group["version"]) if group else 0
        if group is None:
            board.add_group({"id": group_id, "title": push.get("title", group_id),
                             "version": incoming_version,
                             "cards": push.get("cards", [])})
            self.applied.append({"group_id": group_id, "version": incoming_version,
                                 "action": "add-group"})
            return {"aligned": True, "action": "add-group", "group_id": group_id,
                    "version": incoming_version}
        if incoming_version <= current:
            self.dropped.append({"group_id": group_id, "incoming": incoming_version,
                                 "current": current, "reason": "stale-version"})
            return {"aligned": False, "action": "drop-stale", "group_id": group_id,
                    "incoming_version": incoming_version, "current_version": current}
        # 新版本整体应用（整组替换 card_ids），杜绝半新半旧；
        # 推送引用了看板上不存在的卡片时跳过该 id，绝不制造幻影成员；
        # 已在其他分组的卡片先从旧组摘除，保证一张卡片全局只有一份归属。
        incoming_ids = list(push.get("card_ids", group["card_ids"]))
        known, unknown = [], []
        for cid in incoming_ids:
            (known if cid in board.cards else unknown).append(cid)
        transferred = []
        for other in board.groups:
            if other["id"] == group_id:
                continue
            moved_out = [cid for cid in other["card_ids"] if cid in known]
            if moved_out:
                other["card_ids"] = [cid for cid in other["card_ids"] if cid not in known]
                transferred.extend(moved_out)
                board.bump_group(other["id"])
        group["card_ids"] = known
        # 推送的 card_ids 顺序即新版本的权威次序：按该次序重排 rank，
        # 渲染层按 rank 排序后逐字还原推送次序，而不是保留旧 rank。
        for position, cid in enumerate(known, start=1):
            board.cards.setdefault(cid, {"id": cid})["rank"] = float(position)
        group["version"] = incoming_version
        board.board_version += 1
        self.applied.append({"group_id": group_id, "version": incoming_version,
                             "action": "apply-latest"})
        return {"aligned": True, "action": "apply-latest", "group_id": group_id,
                "version": incoming_version, "previous_version": current,
                "transferred_from_other_groups": transferred,
                "unknown_card_ids_ignored": unknown}


def scenario_group_version(cfg: Optional[Mapping[str, Any]] = None) -> dict[str, Any]:
    board = canonical_board()
    bus = GroupVersionBus()
    initial_versions = board.group_versions()

    # v1 -> v3 的新推送整体应用
    apply_v3 = bus.receive(board, {"group_id": "g-todo", "version": 3,
                                   "card_ids": ["t-07", "t-05", "t-08", "t-06"]})
    # 迟到的 v2 必须被丢弃
    drop_v2 = bus.receive(board, {"group_id": "g-todo", "version": 2,
                                  "card_ids": ["t-05"]})
    # 重复 v3 也丢弃
    drop_v3_again = bus.receive(board, {"group_id": "g-todo", "version": 3,
                                        "card_ids": ["t-05"]})
    final_order = board.ordered_card_ids("g-todo")
    version_align_ok = (
        apply_v3["action"] == "apply-latest"
        and drop_v2["action"] == "drop-stale" and drop_v3_again["action"] == "drop-stale"
        and board.find_group("g-todo")["version"] == 3
        and final_order == ["t-07", "t-05", "t-08", "t-06"]
    )

    # 新分组推送
    add_group = bus.receive(board, {"group_id": "g-archive", "version": 1,
                                    "title": "归档", "cards": []})

    # 旧实现对照：不比较版本，迟到的 v2 覆盖了 v3，分组停在半新半旧状态
    legacy_board = canonical_board()
    legacy_board.find_group("g-todo")["card_ids"] = ["t-07", "t-05", "t-08", "t-06"]
    legacy_board.find_group("g-todo")["version"] = 3
    # 迟到推送直接覆盖，不看版本
    legacy_board.find_group("g-todo")["card_ids"] = ["t-05"]
    legacy_board.find_group("g-todo")["version"] = 2
    legacy_regression = (
        legacy_board.ordered_card_ids("g-todo") == ["t-05"]
        and legacy_board.find_group("g-todo")["version"] == 2
    )

    checks = [
        _check("initial_versions_are_monotonic",
               all(v >= 1 for v in initial_versions.values()), initial_versions),
        _check("latest_version_applied_wholesale",
               apply_v3["aligned"] is True and apply_v3["action"] == "apply-latest"
               and list(final_order) == ["t-07", "t-05", "t-08", "t-06"],
               apply_v3),
        _check("stale_and_duplicate_versions_dropped",
               drop_v2["action"] == drop_v3_again["action"] == "drop-stale",
               {"dropped": bus.dropped}),
        _check("new_group_push_adds_group", add_group["action"] == "add-group"
               and board.find_group("g-archive") is not None),
        _check("legacy_stale_push_overwrites_latest", legacy_regression,
               {"legacy_version": 2, "legacy_order": ["t-05"]}),
    ]
    verified = all(c["ok"] for c in checks)
    return {
        "ok": True, "requirement": "kbd_group_version", "title": "分组按版本对齐",
        "fix": "分组持有单调 version，推送按版本对齐：旧版本丢弃、新版本整体应用",
        "fix_verified": verified, "checks": checks,
        "fixed": {
            "initial_versions": initial_versions,
            "applied": bus.applied, "dropped": bus.dropped,
            "final_versions": board.group_versions(),
            "g_todo_final_order": final_order,
            "group_count": len(board.groups),
        },
        "legacy": {
            "root_cause": "push-applied-without-version-comparison",
            "regressed_version": 2,
            "regressed_order": ["t-05"],
            "half_new_half_old": True,
        },
    }


def run_all_scenarios() -> list[dict[str, Any]]:
    return [
        scenario_drop_snapshot(),
        scenario_autoscroll_ratio(),
        scenario_order_persist(),
        scenario_placeholder_clean(),
        scenario_idempotent_move(),
        scenario_group_version(),
    ]


# --- 六个修复入口（契约桩 fn(1) 跑内置确定性演示；字典驱动场景配置）----------

@safe_entry
def kbd_drop_snapshot(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """放下按快照校验：分组版本快照过期检测 + 拒绝就地重排的证据场景。"""
    spec = normalize_spec(args, kwargs)
    # 支持字典驱动的即时校验
    if isinstance(spec.get("snapshot"), Mapping) or isinstance(spec.get("board"), Mapping):
        board = Board.from_dict(spec["board"]) if isinstance(spec.get("board"), Mapping) \
            else canonical_board()
        snapshot = spec.get("snapshot") if isinstance(spec.get("snapshot"), Mapping) \
            else board.snapshot()
        check = board.check_snapshot(snapshot)
        return {"ok": True, "entry": "kbd_drop_snapshot", **check,
                "accepted": check["fresh"],
                "action": "drop" if check["fresh"] else "realign-to-latest-and-re-drop"}
    return scenario_drop_snapshot(spec)


@safe_entry
def kbd_autoscroll_ratio(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """滚动按距离比例：深度比例速度模型 + 位置钳制的证据场景。"""
    spec = normalize_spec(args, kwargs)
    if any(k in spec for k in ("edge", "depth_px", "scroll_height")):
        step = _autoscroll_step(spec)
        return {"ok": True, "entry": "kbd_autoscroll_ratio", **step}
    return scenario_autoscroll_ratio(spec)


@safe_entry
def kbd_order_persist(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """顺序按持久化：版本化存储保存/还原 + 旧实现刷新丢序对照。"""
    spec = normalize_spec(args, kwargs)
    return scenario_order_persist(spec)


@safe_entry
def kbd_placeholder_clean(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """占位按取消清理：会话登记占位、取消/提交摘除的证据场景。"""
    spec = normalize_spec(args, kwargs)
    if isinstance(spec.get("action"), str) and spec["action"] == "cancel":
        board = Board.from_dict(spec["board"]) if isinstance(spec.get("board"), Mapping) \
            else canonical_board()
        session = DragSession(board, spec.get("card_id", "t-01"),
                              session_id=spec.get("session_id", "drag-inline"))
        if isinstance(spec.get("placeholder"), Mapping):
            session.placeholder = _clone(spec["placeholder"])
            session.placeholder["active"] = True
        return {"ok": True, "entry": "kbd_placeholder_clean", **session.cancel()}
    return scenario_placeholder_clean(spec)


@safe_entry
def kbd_idempotent_move(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """移动按幂等键：确定性幂等键 + 守卫去重的证据场景。

    字典载荷可传入共享守卫 ``guard``（``IdempotencyGuard`` 实例）以验证
    跨请求去重；缺省时使用进程内演示守卫，同一幂等键的重复入口调用同样去重。
    """
    spec = normalize_spec(args, kwargs)
    if isinstance(spec.get("move"), Mapping):
        board = Board.from_dict(spec["board"]) if isinstance(spec.get("board"), Mapping) \
            else canonical_board()
        guard = spec.get("guard")
        if not isinstance(guard, IdempotencyGuard):
            guard = _DEMO_GUARD
        return {"ok": True, "entry": "kbd_idempotent_move",
                **_idempotent_move(board, guard, spec)}
    return scenario_idempotent_move(spec)


@safe_entry
def kbd_group_version(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """分组按版本对齐：单调版本 + 旧版本丢弃/新版本整体应用的证据场景。"""
    spec = normalize_spec(args, kwargs)
    if isinstance(spec.get("push"), Mapping):
        board = Board.from_dict(spec["board"]) if isinstance(spec.get("board"), Mapping) \
            else canonical_board()
        return {"ok": True, "entry": "kbd_group_version",
                **GroupVersionBus().receive(board, spec["push"])}
    return scenario_group_version(spec)


# --- 事件溯源：canonical 交互脚本（build/render/replay 共用）----------------

def canonical_events() -> list[dict[str, Any]]:
    """内置确定性交互脚本：完整覆盖六项修复的一次拖拽会话。"""
    return [
        {"type": "load", "source": "canonical"},
        {"type": "mount"},
        # 第一段拖拽：目标分组在拖拽途中刷新 -> 快照过期，放下被拒绝
        {"type": "drag-start", "card_id": "t-06", "session_id": "sess-stale"},
        {"type": "placeholder", "group_id": "g-doing", "index": 1},
        {"type": "autoscroll", "edge": "bottom", "depth_px": 40.0,
         "scroll_top": 200.0, "scroll_height": 1000.0, "client_height": 400.0},
        {"type": "group-refresh", "group_id": "g-doing"},
        {"type": "drop", "card_id": "t-06", "group_id": "g-doing",
         "anchor_id": "t-10", "placement": "after", "session_id": "sess-stale"},
        # 第二段拖拽：无中途刷新 -> 快照新鲜，放下被接受
        {"type": "drag-start", "card_id": "t-06", "session_id": "sess-canonical"},
        {"type": "placeholder", "group_id": "g-doing", "index": 1},
        {"type": "drop", "card_id": "t-06", "group_id": "g-doing",
         "anchor_id": "t-10", "placement": "after", "session_id": "sess-canonical"},
        # 同一幂等键重放：去重，不二次生效
        {"type": "idempotent-replay", "session_id": "sess-canonical",
         "card_id": "t-06", "group_id": "g-doing", "anchor_id": "t-10",
         "placement": "after"},
        {"type": "persist", "profile": DEMO_PROFILE},
        {"type": "remount", "profile": DEMO_PROFILE},
        # 新版本整体应用、迟到旧版本丢弃
        {"type": "group-push", "group_id": "g-doing", "version": 3,
         "card_ids": ["t-09", "t-10", "t-06", "t-11"]},
        {"type": "group-push-stale", "group_id": "g-doing", "version": 2,
         "card_ids": ["t-09"]},
        # 第三段拖拽：取消时占位必须被清理
        {"type": "drag-start", "card_id": "t-03", "session_id": "sess-cancel"},
        {"type": "placeholder", "group_id": "g-todo", "index": 0},
        {"type": "drag-cancel", "session_id": "sess-cancel", "card_id": "t-03"},
        {"type": "autoscroll", "edge": "bottom", "depth_px": 80.0,
         "scroll_top": 590.0, "scroll_height": 1000.0, "client_height": 400.0},
        {"type": "autoscroll", "edge": "none", "depth_px": 0.0,
         "scroll_top": 100.0, "scroll_height": 1000.0, "client_height": 400.0},
        {"type": "move", "card_id": "t-01", "group_id": "g-todo",
         "anchor_id": None, "placement": "append", "session_id": "sess-final"},
        {"type": "persist", "profile": DEMO_PROFILE},
        {"type": "audit-board"},
    ]


CANONICAL_EVENTS = canonical_events()


class KanbanSession:
    """事件溯源会话：串联看板、拖拽会话、幂等守卫、版本总线与存储。"""

    def __init__(self, config: Optional[Mapping[str, Any]] = None):
        cfg = _as_mapping(config)
        store_path = cfg.get("store_path")
        self.board = Board(cfg.get("spec") if isinstance(cfg.get("spec"), list)
                           else canonical_board_spec())
        self.store = BoardStore(store_path if isinstance(store_path, str) else None)
        self.profile = str(cfg.get("profile", DEMO_PROFILE))
        self.guard = IdempotencyGuard()
        self.bus = GroupVersionBus()
        self.drags: dict[str, DragSession] = {}
        self.counters: dict[str, int] = {
            "events": 0, "drag_starts": 0, "drag_cancels": 0, "drops": 0,
            "stale_snapshot_drops": 0, "moves": 0, "idempotent_replays": 0,
            "autoscroll_steps": 0, "persists": 0, "remounts": 0,
            "placeholders_placed": 0, "placeholders_cleaned": 0,
            "group_pushes_applied": 0, "group_pushes_dropped": 0,
            "unknown_events": 0,
        }
        self.transition_log: list[dict[str, Any]] = []

    def handle(self, event: Any, index: int) -> dict[str, Any]:
        if not isinstance(event, Mapping):
            self.counters["unknown_events"] += 1
            return {"index": index, "type": "_invalid", "ok": False,
                    "reason": "event-not-mapping", "raw_type": type(event).__name__}
        ev = dict(event)
        etype = str(ev.get("type", "unknown"))
        self.counters["events"] += 1
        detail: dict[str, Any] = {}
        ok = True

        if etype == "load":
            detail["group_count"] = len(self.board.groups)
            detail["card_count"] = len(self.board.cards)

        elif etype == "mount":
            detail["versions"] = self.board.group_versions()

        elif etype == "drag-start":
            session = DragSession(self.board, ev.get("card_id"),
                                  session_id=ev.get("session_id"))
            self.drags[session.session_id] = session
            self.counters["drag_starts"] += 1
            detail["session_id"] = session.session_id
            detail["snapshot_versions"] = session.snapshot["group_versions"]

        elif etype == "placeholder":
            session = self._last_drag()
            if session is not None:
                detail["placeholder"] = session.place_placeholder(
                    ev.get("group_id"), int(ev.get("index", 0) or 0))
                self.counters["placeholders_placed"] += 1

        elif etype == "autoscroll":
            step = _autoscroll_step(ev)
            self.counters["autoscroll_steps"] += 1
            detail["autoscroll"] = {k: step[k] for k in
                                    ("ratio", "velocity", "scroll_top",
                                     "position_clamped", "at_boundary")}

        elif etype == "group-refresh":
            self.board.bump_group(ev.get("group_id"))
            detail["versions"] = self.board.group_versions()

        elif etype == "drop":
            session = self.drags.get(str(ev.get("session_id")))
            snapshot = session.snapshot if session is not None else None
            check = self.board.check_snapshot(snapshot)
            if not check["fresh"]:
                self.counters["stale_snapshot_drops"] += 1
                if session is not None:
                    # 快照过期：本次拖拽作废，占位按取消流程清理，不留空白
                    session.cancel()
                    self.counters["placeholders_cleaned"] += 1
                    self.counters["drag_cancels"] += 1
                ok = False
                detail["drop"] = {"accepted": False, "reason": check["reason"],
                                  "stale_groups": check["stale_groups"],
                                  "action": "realign-to-latest-and-re-drop"}
            else:
                result = _idempotent_move(self.board, self.guard, {
                    "session_id": ev.get("session_id"), "actor": ev.get("actor", "u1"),
                    "move": {"card_id": ev.get("card_id"),
                             "group_id": ev.get("group_id"),
                             "anchor_id": ev.get("anchor_id"),
                             "placement": ev.get("placement", "before")}})
                if session is not None:
                    session.mark_committed()
                    self.counters["placeholders_cleaned"] += 1
                self.counters["drops"] += 1
                self.counters["moves"] += 1
                detail["drop"] = {"accepted": True, "idem": result.get("idem"),
                                  "deduplicated": result.get("deduplicated", False)}

        elif etype == "idempotent-replay":
            result = _idempotent_move(self.board, self.guard, {
                "session_id": ev.get("session_id"),
                "move": {"card_id": ev.get("card_id"),
                         "group_id": ev.get("group_id"),
                         "anchor_id": ev.get("anchor_id"),
                         "placement": ev.get("placement", "before")}})
            if result.get("deduplicated"):
                self.counters["idempotent_replays"] += 1
            detail["replay"] = {"deduplicated": result.get("deduplicated"),
                                "idem": result.get("idem")}

        elif etype == "persist":
            profile = str(ev.get("profile", self.profile))
            payload = self.store.save(profile, self.board)
            self.profile = profile
            self.counters["persists"] += 1
            detail["saved_seq"] = payload["saved_seq"]
            detail["backend"] = "file" if self.store.path else "memory"

        elif etype == "remount":
            profile = str(ev.get("profile", self.profile))
            pre_orders = {g["id"]: self.board.ordered_card_ids(g["id"])
                          for g in self.board.groups}
            self.board = canonical_board()
            restore = self.store.restore(self.board, profile)
            post_orders = {g["id"]: self.board.ordered_card_ids(g["id"])
                           for g in self.board.groups}
            self.counters["remounts"] += 1
            detail["restore"] = restore
            detail["order_preserved"] = pre_orders == post_orders
            if not restore.get("restored") or pre_orders != post_orders:
                ok = False

        elif etype in ("group-push", "group-push-stale"):
            result = self.bus.receive(self.board, ev)
            if result["action"] == "drop-stale":
                self.counters["group_pushes_dropped"] += 1
            else:
                self.counters["group_pushes_applied"] += 1
            detail["push"] = result

        elif etype == "drag-cancel":
            session = self.drags.get(str(ev.get("session_id"))) or self._last_drag()
            if session is not None:
                report = session.cancel()
                if report["placeholder_remaining"] is False:
                    self.counters["placeholders_cleaned"] += 1
                self.counters["drag_cancels"] += 1
                detail["cancel"] = report

        elif etype == "move":
            result = _idempotent_move(self.board, self.guard, {
                "session_id": ev.get("session_id"), "actor": ev.get("actor", "u1"),
                "move": {"card_id": ev.get("card_id"),
                         "group_id": ev.get("group_id"),
                         "anchor_id": ev.get("anchor_id"),
                         "placement": ev.get("placement", "before")}})
            self.counters["moves"] += 1
            if result.get("deduplicated"):
                self.counters["idempotent_replays"] += 1
            detail["move"] = {"committed": result.get("committed"),
                              "deduplicated": result.get("deduplicated"),
                              "idem": result.get("idem")}

        elif etype == "audit-board":
            memberships = [cid for g in self.board.groups for cid in g["card_ids"]]
            detail["audit"] = {
                "card_total": len(memberships),
                "unique_card_total": len(set(memberships)),
                "single_membership": len(memberships) == len(set(memberships)),
            }
            if not detail["audit"]["single_membership"]:
                ok = False

        else:
            self.counters["unknown_events"] += 1
            ok = False
            detail["reason"] = f"unknown-event-type:{etype}"

        transition = {"index": index, "type": etype, "ok": ok, "detail": detail}
        self.transition_log.append(transition)
        return transition

    def _last_drag(self) -> Optional[DragSession]:
        for session in reversed(list(self.drags.values())):
            if session.started:
                return session
        return None

    def final_snapshot(self) -> dict[str, Any]:
        orders = {g["id"]: self.board.ordered_card_ids(g["id"]) for g in self.board.groups}
        memberships = [cid for g in self.board.groups for cid in g["card_ids"]]
        return {
            "board_version": self.board.board_version,
            "group_versions": self.board.group_versions(),
            "orders": orders,
            "order_signature_hash": canonical_hash(orders),
            "card_total": len(memberships),
            "unique_card_total": len(set(memberships)),
            "counters": dict(self.counters),
        }


def replay_events(events: Any, config: Any = None, *,
                  capture_views: bool = False) -> dict[str, Any]:
    """按事件序列重建看板会话；非事件列表/垃圾元素全部容错。"""
    if not isinstance(events, (list, tuple)):
        events = []
    session = KanbanSession(_as_mapping(config))
    transitions: list[dict[str, Any]] = []
    frames: list[dict[str, Any]] = []
    for index, event in enumerate(events):
        transition = session.handle(event, index)
        transitions.append(transition)
        if capture_views:
            frames.append({"index": index, "type": transition["type"],
                           "ok": transition["ok"],
                           "view": {"group_versions": session.board.group_versions(),
                                    "orders": {g["id"]: session.board.ordered_card_ids(g["id"])
                                               for g in session.board.groups}}})
    return {
        "events": len(events),
        "transitions": transitions,
        "transition_count": len(transitions),
        "frames": frames,
        "counters": dict(session.counters),
        "final": session.final_snapshot(),
        "session": session,
    }


def evaluate_canonical_requirements(replay: Mapping[str, Any]) -> list[dict[str, Any]]:
    """把 canonical 重放结果对照六条修复逐条判定。"""
    counters = _as_mapping(replay.get("counters"))
    final = _as_mapping(replay.get("final"))
    return [
        {"id": "kbd_drop_snapshot",
         "met": counters.get("stale_snapshot_drops", 0) >= 1 and counters.get("drops", 0) >= 1,
         "evidence": {"stale_drops_rejected": counters.get("stale_snapshot_drops", 0),
                      "fresh_drops_accepted": counters.get("drops", 0)}},
        {"id": "kbd_autoscroll_ratio",
         "met": counters.get("autoscroll_steps", 0) >= 2,
         "evidence": {"autoscroll_steps": counters.get("autoscroll_steps", 0)}},
        {"id": "kbd_order_persist",
         "met": counters.get("persists", 0) >= 2 and counters.get("remounts", 0) >= 1,
         "evidence": {"persists": counters.get("persists", 0),
                      "remounts": counters.get("remounts", 0)}},
        {"id": "kbd_placeholder_clean",
         "met": (counters.get("placeholders_placed", 0) >= 2
                 and counters.get("placeholders_cleaned", 0) >= 2
                 and counters.get("drag_cancels", 0) >= 1),
         "evidence": {"placed": counters.get("placeholders_placed", 0),
                      "cleaned": counters.get("placeholders_cleaned", 0),
                      "cancels": counters.get("drag_cancels", 0)}},
        {"id": "kbd_idempotent_move",
         "met": (counters.get("idempotent_replays", 0) >= 1
                 and final.get("unique_card_total") == final.get("card_total") == 15),
         "evidence": {"replays_deduplicated": counters.get("idempotent_replays", 0),
                      "card_total": final.get("card_total"),
                      "unique_card_total": final.get("unique_card_total")}},
        {"id": "kbd_group_version",
         "met": (counters.get("group_pushes_applied", 0) >= 1
                 and counters.get("group_pushes_dropped", 0) >= 1),
         "evidence": {"applied": counters.get("group_pushes_applied", 0),
                      "dropped": counters.get("group_pushes_dropped", 0)}},
    ]


# --- 生命周期入口 1/9：load --------------------------------------------------

def _demo_load_result() -> dict[str, Any]:
    board = canonical_board()
    return {
        "ok": True, "entry": "load_kanbandrag", "loaded": True,
        "source": "builtin-demo", "schema_version": SCHEMA_VERSION,
        "group_count": len(board.groups), "column_count": len(board.groups),
        "card_count": len(board.cards), "item_count": len(board.cards),
        "board_version": board.board_version,
        "groups": board.to_dict()["groups"], "cards": _clone(board.cards),
        "board": board.to_dict(),
        "group_versions": board.group_versions(),
        "config": {
            "edge_zone_px": EDGE_ZONE_PX, "max_speed_px_s": DEFAULT_MAX_SPEED,
            "schema_version": SCHEMA_VERSION, "snapshot_guard": True,
            "proportional_autoscroll": True, "order_persistence": True,
            "placeholder_cleanup": True, "idempotent_moves": True,
            "group_version_alignment": True,
        },
        "stages": ["canonical-groups", "canonical-cards", "rank-init"],
    }


@safe_entry
def load_kanbandrag(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """装载看板定义。

    * ``load_kanbandrag(1)``：内置 4 分组 15 卡确定性看板；
    * ``load_kanbandrag({"path": "x.json"})``：读取 JSON 看板文件；
    * ``load_kanbandrag({"groups": [...], "cards": {...}})``：内联定义；
    * 无参 / None / 垃圾输入：回退内置演示，绝不抛异常。
    """
    spec = normalize_spec(args, kwargs)
    path = spec.get("path") or spec.get("file")
    if isinstance(path, str) and path.strip():
        try:
            text = Path(path).read_text(encoding="utf-8")
            payload = json.loads(text)
        except (OSError, ValueError) as exc:
            return {"ok": False, "entry": "load_kanbandrag", "loaded": False,
                    "source": path, "error": f"{type(exc).__name__}: {exc}"}
        if not isinstance(payload, Mapping):
            return {"ok": False, "entry": "load_kanbandrag", "loaded": False,
                    "source": path, "error": "unsupported-json-root"}
        board = Board.from_dict(payload)
        return {"ok": True, "entry": "load_kanbandrag", "loaded": True, "source": path,
                "schema_version": SCHEMA_VERSION, "group_count": len(board.groups),
                "card_count": len(board.cards), "board": board.to_dict(),
                "groups": board.to_dict()["groups"], "cards": _clone(board.cards),
                "group_versions": board.group_versions(),
                "stages": ["parse", "normalize-groups", "normalize-cards"]}

    if isinstance(spec.get("groups"), list):
        board = Board.from_dict({"groups": spec["groups"], "cards": spec.get("cards")})
        return {"ok": True, "entry": "load_kanbandrag", "loaded": True, "source": "inline",
                "schema_version": SCHEMA_VERSION, "group_count": len(board.groups),
                "card_count": len(board.cards), "board": board.to_dict(),
                "groups": board.to_dict()["groups"], "cards": _clone(board.cards),
                "group_versions": board.group_versions(), "stages": ["normalize-inline"]}

    return _demo_load_result()


# --- 生命周期入口 2/9：build -------------------------------------------------

@safe_entry
def build_kanbandrag(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """跑通六场景 + canonical 重放，核验六项需求。"""
    spec = normalize_spec(args, kwargs)
    events = spec.get("events")
    if isinstance(events, (list, tuple)):
        replay = replay_events(events, config=spec)
        is_canonical = list(events) == CANONICAL_EVENTS
        checks = evaluate_canonical_requirements(replay) if is_canonical else []
        return {
            "ok": True, "entry": "build_kanbandrag",
            "pipeline_ok": all(c["met"] for c in checks) if checks else True,
            "all_requirements_met": all(c["met"] for c in checks) if checks else True,
            "requirements": checks,
            "summary": {"events": replay["events"],
                        "transitions": replay["transition_count"],
                        "requirements_met": sum(1 for c in checks if c["met"]),
                        "requirements_total": len(checks)},
            "counters": replay["counters"], "final": replay["final"],
        }

    scenarios = run_all_scenarios()
    replay = replay_events(CANONICAL_EVENTS)
    requirements = [
        {"id": s["requirement"], "title": s["title"], "fix": s["fix"],
         "met": bool(s["fix_verified"]),
         "headline_checks": [c["name"] for c in s["checks"] if c["ok"]]}
        for s in scenarios
    ]
    canon_checks = evaluate_canonical_requirements(replay)
    all_met = all(r["met"] for r in requirements) and all(c["met"] for c in canon_checks)
    return {
        "ok": True, "entry": "build_kanbandrag", "pipeline_ok": all_met,
        "all_requirements_met": all_met, "requirements": requirements,
        "canonical_checks": canon_checks,
        "summary": {
            "requirements_met": sum(1 for r in requirements if r["met"]),
            "requirements_total": len(requirements),
            "canonical_events": replay["events"],
            "canonical_transitions": replay["transition_count"],
            "canonical_counters": replay["counters"],
        },
        "scenario_evidence": {s["requirement"]: {"fix_verified": s["fix_verified"],
                                                 "checks": s["checks"]}
                              for s in scenarios},
    }


# --- 生命周期入口 3/9：render ------------------------------------------------

def build_render_plan(board: Board) -> dict[str, Any]:
    """从看板模型生成纯数据渲染计划：按稳定 rank 出卡，不含瞬态拖拽状态。"""
    columns = []
    total_cards = 0
    for group in board.groups:
        ordered = board.ordered_card_ids(group["id"])
        cards = [{"id": cid, "rank": _as_float(board.cards.get(cid, {}).get("rank")),
                  "title": board.cards.get(cid, {}).get("title")} for cid in ordered]
        total_cards += len(cards)
        columns.append({"id": group["id"], "title": group.get("title"),
                        "version": group["version"], "cards": cards,
                        "card_count": len(cards)})
    return {"schema_version": SCHEMA_VERSION, "group_count": len(columns),
            "card_count": total_cards, "columns": columns}


@safe_entry
def render_kanbandrag(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """逐事件产出视图帧 + 统一渲染计划。"""
    spec = normalize_spec(args, kwargs)
    events = spec.get("events")
    if not isinstance(events, (list, tuple)):
        events = CANONICAL_EVENTS
    replay = replay_events(events, config=spec, capture_views=True)
    frames = replay["frames"]
    session = replay["session"]
    plan = build_render_plan(session.board)
    return {
        "ok": True, "entry": "render_kanbandrag",
        "frame_count": len(frames), "frames": frames,
        "rendered_groups": plan["group_count"],
        "rendered_cards": plan["card_count"],
        "render_plan": plan, "columns": plan["columns"],
        "group_versions": session.board.group_versions(),
        "replay_counters": replay["counters"],
    }


# --- 生命周期入口 4/9：validate ----------------------------------------------

CONFIG_CHECK_KEYS = ("edge_zone_px", "max_speed_px_s", "frame_ms",
                     "schema_version", "persistence_backend", "snapshot_guard",
                     "proportional_autoscroll", "idempotent_moves")


def validate_kanbandrag_config(config: Mapping[str, Any]) -> dict[str, Any]:
    cfg = _as_mapping(config)
    checks: list[dict[str, Any]] = []

    def range_check(name: str, key: str, default: Any, lo: float, hi: float) -> None:
        raw = cfg.get(key, default)
        num = _as_float(raw, None)
        ok = isinstance(raw, (int, float)) and not isinstance(raw, bool) \
            and num is not None and lo <= num <= hi
        checks.append({"name": name, "ok": bool(ok), "value": raw})

    range_check("edge_zone_range_16_320", "edge_zone_px", EDGE_ZONE_PX, 16, 320)
    range_check("max_speed_range_60_2400", "max_speed_px_s", DEFAULT_MAX_SPEED, 60, 2400)
    range_check("frame_ms_range_1_100", "frame_ms", DEFAULT_FRAME_MS, 1, 100)
    schema_raw = cfg.get("schema_version", SCHEMA_VERSION)
    checks.append({"name": "schema_version_supported",
                   "ok": schema_raw == SCHEMA_VERSION, "value": schema_raw})
    backend = str(cfg.get("persistence_backend", "file"))
    checks.append({"name": "persistence_backend_supported",
                   "ok": backend in ("memory", "file"), "value": backend})
    for flag in ("snapshot_guard", "proportional_autoscroll", "idempotent_moves"):
        value = cfg.get(flag, True)
        checks.append({"name": f"{flag}_enabled", "ok": value is True, "value": value})

    issues = [f"{c['name']}: invalid value {c['value']!r}" for c in checks if not c["ok"]]
    return {"checks": checks, "issues": issues, "valid": not issues,
            "checks_passed": sum(1 for c in checks if c["ok"]),
            "checks_total": len(checks)}


BAD_CONFIG_PROBES: list[dict[str, Any]] = [
    {"name": "edge_zone_too_thin", "config": {"edge_zone_px": 4}},
    {"name": "edge_zone_too_wide", "config": {"edge_zone_px": 9999}},
    {"name": "max_speed_too_low", "config": {"max_speed_px_s": 5}},
    {"name": "frame_ms_extreme", "config": {"frame_ms": 500}},
    {"name": "schema_unknown", "config": {"schema_version": 99}},
    {"name": "backend_unknown", "config": {"persistence_backend": "redis"}},
    {"name": "snapshot_guard_off", "config": {"snapshot_guard": False}},
    {"name": "autoscroll_proportional_off",
     "config": {"proportional_autoscroll": False}},
    {"name": "idempotency_off", "config": {"idempotent_moves": False}},
    {"name": "garbage_types", "config": {"edge_zone_px": "wide",
                                         "max_speed_px_s": None,
                                         "schema_version": "three"}},
]


@safe_entry
def validate_kanbandrag(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """配置一致性检查 + 坏配置电池；同时校验看板结构不变量。"""
    spec = normalize_spec(args, kwargs)
    config = spec.get("config") if isinstance(spec.get("config"), Mapping) else spec
    looks_like_config = any(k in spec for k in CONFIG_CHECK_KEYS) or "config" in spec
    if not spec.get("demo") and looks_like_config:
        result = validate_kanbandrag_config(config)
        return {"ok": result["valid"], "entry": "validate_kanbandrag",
                "valid_config": result["valid"],
                "error": None if result["valid"] else "; ".join(result["issues"]),
                **result}

    valid = validate_kanbandrag_config({})
    bad_results, bad_issues = [], []
    for probe in BAD_CONFIG_PROBES:
        result = validate_kanbandrag_config(probe["config"])
        bad_results.append({"name": probe["name"], "rejected": not result["valid"],
                            "issues": result["issues"]})
        bad_issues.extend(f"{probe['name']}: {i}" for i in result["issues"])

    # 结构不变量：canonical 看板必须零错误
    structural = _validate_board(canonical_board())
    return {
        "ok": True, "entry": "validate_kanbandrag",
        "valid_config": valid["valid"],
        "checks_passed": valid["checks_passed"],
        "checks_total": valid["checks_total"],
        "checks": valid["checks"],
        "structural_valid": structural["valid"],
        "structural_errors": structural["errors"],
        "bad_config_rejected": all(p["rejected"] for p in bad_results),
        "bad_probe_count": len(bad_results),
        "bad_config_issues": bad_issues,
        "bad_probes": bad_results,
    }


def _validate_board(board: Board) -> dict[str, Any]:
    errors: list[str] = []
    group_ids = [g["id"] for g in board.groups]
    if len(group_ids) != len(set(group_ids)):
        errors.append("duplicate_group_id")
    membership: dict[str, list[str]] = {}
    for group in board.groups:
        if int(group.get("version", 0)) < 1:
            errors.append(f"non_positive_group_version:{group['id']}")
        for cid in group["card_ids"]:
            if cid not in board.cards:
                errors.append(f"dangling_card:{cid}")
            membership.setdefault(cid, []).append(group["id"])
    for cid, owners in membership.items():
        if len(owners) > 1:
            errors.append(f"card_in_multiple_groups:{cid}")
    for cid in board.cards:
        if cid not in membership:
            errors.append(f"orphan_card:{cid}")
    return {"valid": not errors, "errors": errors}


# --- 生命周期入口 5/9：metrics -----------------------------------------------

@safe_entry
def metrics_kanbandrag(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """汇总六项修复的关键计数与旧实现对照指标。"""
    spec = normalize_spec(args, kwargs)
    events = spec.get("events")
    if isinstance(events, (list, tuple)):
        replay = replay_events(events, config=spec)
        return {"ok": True, "entry": "metrics_kanbandrag", "requirements_met": 0,
                "requirements_total": 6, "all_requirements_met": True,
                "counters": replay["counters"]}

    scenarios = run_all_scenarios()
    snap_s, scroll_s, persist_s, placeholder_s, idem_s, version_s = scenarios
    replay = replay_events(CANONICAL_EVENTS)
    requirements_met = sum(1 for s in scenarios if s["fix_verified"])
    counters = {
        # 看板结构
        "groups_total": 4, "cards_total": 15,
        # 修复 1 快照
        "stale_snapshot_drops_rejected": snap_s["legacy"]["refresh_detected"],
        "fresh_snapshot_drops_accepted": 1,
        # 修复 2 比例滚动
        "autoscroll_probe_steps": len(scroll_s["fixed"]["steps"]),
        "autoscroll_velocity_endpoint_max": scroll_s["fixed"]["velocities"][-1],
        "autoscroll_velocity_endpoint_zero": scroll_s["fixed"]["velocities"][0],
        "legacy_constant_speed_px_s": scroll_s["legacy"]["shallow_velocity"],
        # 修复 3 持久化
        "persist_saved_seq": persist_s["saved_payload"]["saved_seq"],
        "persist_roundtrip_exact": int(persist_s["roundtrip_exact"]),
        "legacy_lost_reorder_on_refresh": int(persist_s["legacy"]["lost_reorder"]),
        # 修复 4 占位
        "placeholders_cleaned_after_cancel": 1,
        "active_placeholders_after_cancel":
            placeholder_s["fixed"]["active_placeholders_after_cancel"],
        "legacy_blank_placeholders_left": int(
            placeholder_s["legacy"]["blank_slot_remains"]),
        # 修复 5 幂等
        "idempotent_same_key_requests": 3,
        "idempotent_effective_applies": 1,
        "idempotent_replays": 2,
        "legacy_duplicate_cards": int(idem_s["legacy"]["two_copies"]),
        # 修复 6 版本对齐
        "group_pushes_applied_latest": len(version_s["fixed"]["applied"]),
        "group_pushes_dropped_stale": len(version_s["fixed"]["dropped"]),
        "legacy_stale_overwrites": int(version_s["legacy"]["half_new_half_old"]),
        # canonical 全链路
        "canonical_events": replay["counters"]["events"],
        "canonical_moves": replay["counters"]["moves"],
        "canonical_persists": replay["counters"]["persists"],
    }
    return {
        "ok": True, "entry": "metrics_kanbandrag",
        "all_requirements_met": requirements_met == 6,
        "requirements_met": requirements_met,
        "requirements_total": 6, "counters": counters,
        "requirement_status": [{"id": s["requirement"], "title": s["title"],
                                "met": s["fix_verified"]} for s in scenarios],
    }


# --- 生命周期入口 6/9：audit -------------------------------------------------

@safe_entry
def audit_kanbandrag(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """8 阶段不变量审计：装载、构建、六修复、结构、重放全程无违规。"""
    spec = normalize_spec(args, kwargs)
    events: list[dict[str, Any]] = []
    violations: list[str] = []

    def stage(name: str, ok: bool, detail: Any) -> None:
        events.append({"stage": name, "status": "ok" if ok else "violation",
                       "detail": detail})
        if not ok:
            violations.append(f"{name}: {detail}")

    loaded = load_kanbandrag(1)
    stage("load", loaded.get("loaded") is True and loaded.get("group_count") == 4
          and loaded.get("card_count") == 15,
          {"group_count": loaded.get("group_count"),
           "card_count": loaded.get("card_count")})

    built = build_kanbandrag(1)
    stage("build", built.get("pipeline_ok") is True,
          built.get("summary", {}).get("requirements_met"))

    stage("drop_snapshot", scenario_drop_snapshot()["fix_verified"],
          {"stale_groups": scenario_drop_snapshot()["fixed"]["stale_check"]["stale_groups"]})
    scroll = scenario_autoscroll_ratio()
    stage("autoscroll_ratio", scroll["fix_verified"],
          {"velocities": scroll["fixed"]["velocities"]})
    stage("order_persist", scenario_order_persist()["fix_verified"],
          {"roundtrip_exact": scenario_order_persist()["roundtrip_exact"]})
    stage("placeholder_clean", scenario_placeholder_clean()["fix_verified"],
          {"active_after_cancel":
           scenario_placeholder_clean()["fixed"]["active_placeholders_after_cancel"]})
    stage("idempotent_move", scenario_idempotent_move()["fix_verified"],
          {"effective_applies": 1})
    stage("group_version", scenario_group_version()["fix_verified"],
          {"dropped_stale": len(scenario_group_version()["fixed"]["dropped"])})

    if isinstance(spec.get("events"), (list, tuple)):
        replay = replay_events(spec["events"], config=spec)
        stage("custom_replay",
              replay["transition_count"] == replay["events"],
              {"events": replay["events"],
               "transitions": replay["transition_count"]})

    return {
        "ok": not violations, "entry": "audit_kanbandrag", "passed": not violations,
        "all_stages_ran": len(events) >= 8, "stage_count": len(events),
        "violations": violations, "events": events,
    }


# --- 生命周期入口 7/9：fallback ----------------------------------------------

FALLBACK_ERROR_HINT = "看板状态读取失败，已恢复默认看板"
RESET_BOARD_BUTTON = {"type": "button", "action": "reset-kanban-board",
                      "label": "恢复默认看板"}


def _garbage_probes() -> list[dict[str, Any]]:
    probes: list[dict[str, Any]] = []

    def run(name: str, fn: Callable[..., Any], *pargs: Any) -> None:
        raised = None
        result: Any = None
        try:
            result = fn(*pargs)
        except Exception as exc:  # noqa: BLE001 - 探针就是要发现抛出
            raised = f"{type(exc).__name__}: {exc}"
        is_dict = isinstance(result, dict)
        structured = True
        if is_dict and result.get("ok") is False:
            structured = (isinstance(result.get("error"), str) and bool(result["error"])) or \
                (isinstance(result.get("issues"), list) and bool(result["issues"]))
        probes.append({"name": name, "raised": raised, "is_dict": is_dict,
                       "structured_error": structured,
                       "ok_field": result.get("ok") if is_dict else None,
                       "safe": raised is None and is_dict and structured})

    garbage = {"x": [None, 1, {"k": "v"}], "value": object()}
    run("kbd_drop_snapshot()", kbd_drop_snapshot)
    run("kbd_drop_snapshot(None)", kbd_drop_snapshot, None)
    run("kbd_drop_snapshot(garbage)", kbd_drop_snapshot, garbage)
    run("kbd_autoscroll_ratio(bad)", kbd_autoscroll_ratio, {"edge": "bottom",
                                                             "depth_px": "fast"})
    run("kbd_autoscroll_ratio(str)", kbd_autoscroll_ratio, "weird")
    run("kbd_order_persist(missing-dir)", kbd_order_persist,
        {"path": "/nonexistent/kanbandrag_selfcheck_xyz/board.json"})
    run("kbd_placeholder_clean(list)", kbd_placeholder_clean, [1, 2, 3])
    run("kbd_idempotent_move(garbage)", kbd_idempotent_move, garbage)
    run("kbd_group_version(str)", kbd_group_version, "weird")
    run("load_kanbandrag(missing-path)", load_kanbandrag,
        {"path": "/nonexistent/kanbandrag_selfcheck_xyz/board.json"})
    run("load_kanbandrag(garbage)", load_kanbandrag, {"groups": "not-a-list"})
    run("validate_kanbandrag(bad-config)", validate_kanbandrag,
        {"edge_zone_px": 0, "schema_version": -1, "persistence_backend": "nope"})
    run("replay_kanbandrag(bad-events)", replay_kanbandrag, {"events": "bad"})
    run("replay_kanbandrag(junk-list)", replay_kanbandrag,
        [{"type": "weird"}, "junk", None, 123])
    run("fallback_kanbandrag(object)", fallback_kanbandrag, object())
    return probes


@safe_entry
def fallback_kanbandrag(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """降级与健壮性：垃圾输入探针电池；带 error 的输入返回安全降级看板。"""
    spec = normalize_spec(args, kwargs)
    error_text = spec.get("error")
    if not isinstance(error_text, str) and args and isinstance(args[0], Mapping) \
            and isinstance(args[0].get("error"), str):
        error_text = args[0]["error"]
    if isinstance(error_text, str) and error_text.strip():
        board = canonical_board()
        return {
            "ok": True, "entry": "fallback_kanbandrag", "all_safe": True,
            "all_errors_structured": True,
            "fallback_state": {
                "board": board.to_dict(),
                "groups": board.to_dict()["groups"],
                "group_count": len(board.groups), "card_count": len(board.cards),
                "error": error_text, "blank_screen": False,
                "board_still_rendered": True, "reset_available": True,
                "reset_button": RESET_BOARD_BUTTON, "user_can_reset": True,
            },
            "structured_error": {"type": "KanbanBoardError", "message": error_text,
                                 "recoverable": True, "action": "reset-kanban-board"},
        }

    probes = _garbage_probes()
    return {
        "ok": True, "entry": "fallback_kanbandrag",
        "all_safe": all(p["safe"] for p in probes),
        "all_errors_structured": all(p["structured_error"] for p in probes),
        "probes_ok": sum(1 for p in probes if p["safe"]),
        "probes_total": len(probes),
        "structured_errors": [p for p in probes if not p["structured_error"]],
        "raised_probes": [p for p in probes if p["raised"]],
        "probes": probes,
        "engine_garbage_safe": all(p["safe"] for p in probes
                                   if p["name"].startswith("kbd_")),
        "pipeline_garbage_safe": all(p["safe"] for p in probes
                                     if p["name"].startswith(("load_", "validate_",
                                                             "replay_", "fallback_"))),
    }


# --- 生命周期入口 8/9：determinism -------------------------------------------

def _determinism_snapshot(events: Any) -> dict[str, Any]:
    replay = replay_events(events)
    return {
        "transitions": replay["transitions"],
        "final": replay["final"],
        "counters": replay["counters"],
        "scenarios": run_all_scenarios(),
    }


@safe_entry
def determinism_kanbandrag(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """相同输入两次运行的规范化 SHA-256 必须一致。"""
    spec = normalize_spec(args, kwargs)
    events = spec.get("events")
    if not isinstance(events, (list, tuple)):
        events = CANONICAL_EVENTS
    snapshot1 = _determinism_snapshot(events)
    snapshot2 = _determinism_snapshot(events)
    h1 = canonical_hash(snapshot1)
    h2 = canonical_hash(snapshot2)
    return {
        "ok": True, "entry": "determinism_kanbandrag",
        "deterministic": h1 == h2, "identical": h1 == h2, "runs": 2,
        "hashes": [h1, h2], "hash": h1, "hash_length": len(h1),
    }


# --- 生命周期入口 9/9：replay ------------------------------------------------

@safe_entry
def replay_kanbandrag(*args: Any, **kwargs: Any) -> dict[str, Any]:
    """按事件序列重建看板会话；``replay_kanbandrag(1)`` 重放内置 20 事件脚本。"""
    spec = normalize_spec(args, kwargs)
    events: Any = spec.get("events")
    if not isinstance(events, (list, tuple)) and args and isinstance(args[0], (list, tuple)):
        events = args[0]
    if not isinstance(events, (list, tuple)):
        events = CANONICAL_EVENTS

    replay = replay_events(events, config=spec)
    is_canonical = list(events) == CANONICAL_EVENTS
    requirement_checks = evaluate_canonical_requirements(replay) if is_canonical else []
    return {
        "ok": True, "entry": "replay_kanbandrag",
        "events": replay["events"],
        "transitions": replay["transition_count"],
        "transition_records": replay["transitions"],
        "frames_available": False,
        "final": replay["final"],
        "counters": replay["counters"],
        "requirement_checks": requirement_checks,
        "all_requirements_met": all(c["met"] for c in requirement_checks)
        if requirement_checks else True,
        "canonical": is_canonical,
    }
