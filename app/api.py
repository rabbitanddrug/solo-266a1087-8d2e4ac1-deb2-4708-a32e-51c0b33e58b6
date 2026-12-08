"""FastAPI 应用：混批推理 + 适配器运行时换版。

启动（本地）::

    uvicorn app.api:app --host 0.0.0.0 --port 8000

Docker Compose 启动见仓库根目录 ``docker-compose.yml``。

并发模型
--------
推理与换版端点都定义为普通 ``def``，FastAPI/Starlette 会把它们放到
线程池执行，因此 NumPy 计算期间事件循环不被阻塞，换版请求可以与在途
批次真正交错。每个请求在受理时解析并钉住适配器快照，核算与评分使用
同一套权重。
"""

from __future__ import annotations

import logging
import math
import time
from typing import Any

import numpy as np
from fastapi import Body, FastAPI, Request
from fastapi.responses import JSONResponse

from . import __version__
from .config import (
    ADAPTER_KEYS,
    BYTE_BUDGET_KEYS,
    FEATURE_KEYS,
    HOST,
    MAC_BUDGET_KEYS,
    ITEMSIZE_FLOAT64,
    ITEM_KEYS,
    PORT,
    STRATEGY_AUTO,
    STRATEGY_FUSED,
    STRATEGY_LOWRANK,
    STRATEGY_KEYS,
    VALID_STRATEGIES,
    WEIGHTS_DIR,
)
from .costs import GroupSpec, plan_batch
from .engine import execute_batch
from .errors import (
    AdapterNotFound,
    AdapterVersionQuarantined,
    FeatureInvalid,
    QcError,
    RequestParseError,
    WeightShapeError,
)
from .weights import QuarantineRecord, WeightRegistry, load_registry

# 进程启动时加载一次本地 float64 样例权重；换版只改内存中的版本表。
registry: WeightRegistry = load_registry(WEIGHTS_DIR)

app = FastAPI(
    title="质检线 LoRA 混批推理服务",
    version=__version__,
    description=(
        "共享线性分类底座 W + 每条质检线独立 LoRA A/B；FastAPI + NumPy 混批推理，"
        "支持 MAC 与额外完整权重字节峰值双预算规划、运行中换版（含换秩）与原序 logits。"
    ),
)


# ---------------------------------------------------------------------------
# 错误处理
# ---------------------------------------------------------------------------
@app.exception_handler(QcError)
async def qc_error_handler(_request: Any, exc: QcError) -> JSONResponse:
    return JSONResponse(
        status_code=exc.http_status,
        content={"ok": False, "error": {"code": exc.code, "message": exc.message, "details": exc.details}},
    )


logger = logging.getLogger("qc-lora")


@app.exception_handler(Exception)
async def unhandled_error_handler(_request: Request, exc: Exception) -> JSONResponse:
    # 兜底：任何未预期错误都返回结构化 JSON，并把堆栈写入服务日志。
    logger.exception("unhandled error: %s", exc)
    return JSONResponse(
        status_code=500,
        content={
            "ok": False,
            "error": {"code": "INTERNAL_ERROR", "message": f"服务内部错误：{exc}"},
        },
    )


# ---------------------------------------------------------------------------
# 解析辅助
# ---------------------------------------------------------------------------
def _pick(obj: dict[str, Any], keys: tuple[str, ...], default: Any = None) -> Any:
    for key in keys:
        if key in obj and obj[key] is not None:
            return obj[key]
    return default


def _parse_budget(value: Any, field_name: str) -> int | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise RequestParseError(f"{field_name} 必须是非负整数，收到布尔值 {value!r}")
    if isinstance(value, int):
        ivalue = value
    elif isinstance(value, float) and math.isfinite(value) and value.is_integer():
        ivalue = int(value)
    elif isinstance(value, str):
        try:
            ivalue = int(value.strip())
        except ValueError as exc:
            raise RequestParseError(f"{field_name} 必须是整数，收到 {value!r}") from exc
    else:
        raise RequestParseError(f"{field_name} 必须是非负整数，收到 {value!r}")
    if ivalue < 0:
        raise RequestParseError(f"{field_name} 不能为负数，收到 {ivalue}")
    return ivalue


def _parse_strategy(value: Any) -> str:
    if value is None:
        return STRATEGY_AUTO
    if not isinstance(value, str):
        raise RequestParseError(f"strategy 必须是字符串，收到 {value!r}")
    s = value.strip().lower().replace("-", "").replace("_", "")
    aliases = {
        "auto": STRATEGY_AUTO,
        "automatic": STRATEGY_AUTO,
        "自动": STRATEGY_AUTO,
        "fused": STRATEGY_FUSED,
        "fusion": STRATEGY_FUSED,
        "merge": STRATEGY_FUSED,
        "merged": STRATEGY_FUSED,
        "融合": STRATEGY_FUSED,
        "合并": STRATEGY_FUSED,
        "w+ab": STRATEGY_FUSED,
        "wxab": STRATEGY_FUSED,
        "x(w+ab)": STRATEGY_FUSED,
        "lowrank": STRATEGY_LOWRANK,
        "lora": STRATEGY_LOWRANK,
        "low": STRATEGY_LOWRANK,
        "低秩": STRATEGY_LOWRANK,
        "低秩路径": STRATEGY_LOWRANK,
        "xw+(xa)b": STRATEGY_LOWRANK,
        "xw+xab": STRATEGY_LOWRANK,
    }
    if s in aliases:
        return aliases[s]
    if value in VALID_STRATEGIES:
        return value
    raise RequestParseError(
        f"strategy 取值 {value!r} 不合法，可选：auto / fused(X(W+AB)) / lowrank(XW+(XA)B)"
    )


def _parse_items(body: dict[str, Any], d: int) -> list[dict[str, Any]]:
    raw_items = _pick(body, ITEM_KEYS)
    if not isinstance(raw_items, list) or not raw_items:
        raise RequestParseError(
            "请求必须包含非空 items 列表，每项为 {'features': [...], 'adapter': '适配器名'}；"
            f"兼容字段名：{list(ITEM_KEYS)}"
        )
    parsed: list[dict[str, Any]] = []
    for i, item in enumerate(raw_items):
        if not isinstance(item, dict):
            raise RequestParseError(f"items[{i}] 必须是对象，收到 {type(item).__name__}")
        adapter = _pick(item, ADAPTER_KEYS)
        if not isinstance(adapter, str) or not adapter.strip():
            raise FeatureInvalid(
                f"items[{i}] 缺少适配器名（字段 adapter，兼容 {list(ADAPTER_KEYS)}）"
            )
        adapter = adapter.strip()
        raw_feat = _pick(item, FEATURE_KEYS)
        if not isinstance(raw_feat, (list, tuple)):
            raise FeatureInvalid(
                f"items[{i}]（adapter={adapter!r}）缺少特征向量列表 features"
            )
        try:
            feat = np.asarray(raw_feat, dtype=np.float64)
        except (TypeError, ValueError) as exc:
            raise FeatureInvalid(f"items[{i}] 特征无法转为 float64：{exc}") from exc
        if feat.ndim != 1 or feat.shape[0] != d:
            raise FeatureInvalid(
                f"items[{i}]（adapter={adapter!r}）特征长度应为 d={d}，"
                f"收到形状 {feat.shape}（长度 {feat.shape[0] if feat.ndim == 1 else '?'}）"
            )
        if not np.all(np.isfinite(feat)):
            raise FeatureInvalid(f"items[{i}]（adapter={adapter!r}）特征含 NaN/Inf")
        parsed.append({"index": i, "adapter": adapter, "features": feat})
    return parsed


def _parse_factor_matrix(value: Any, name: str) -> np.ndarray:
    if not isinstance(value, (list, tuple)):
        raise RequestParseError(f"替换适配器需要二维数组字段 {name}（嵌套 list）")
    try:
        arr = np.asarray(value, dtype=np.float64)
    except (TypeError, ValueError) as exc:
        raise RequestParseError(f"{name} 无法转为 float64 矩阵：{exc}") from exc
    if arr.ndim != 2:
        raise WeightShapeError(f"{name} 必须是二维矩阵，收到形状 {arr.shape}")
    if not np.all(np.isfinite(arr)):
        raise WeightShapeError(f"{name} 含 NaN/Inf")
    return arr


# ---------------------------------------------------------------------------
# 版本隔离（质检管理）
# ---------------------------------------------------------------------------
def _quarantine_error(
    reg: WeightRegistry,
    records: list[QuarantineRecord],
    *,
    stage: str,
    macs_consumed: int,
    macs_planned: int | None = None,
    item_count: int | None = None,
    gemm_count: int | None = None,
    elapsed_ms: float | None = None,
) -> AdapterVersionQuarantined:
    """构造隔离拒绝响应：列出受影响产线/版号与本批实际用掉的乘加数。"""
    qitems: list[dict[str, Any]] = []
    affected: list[dict[str, str]] = []
    for rec in records:
        try:
            current = reg.current_version(rec.adapter)
        except AdapterNotFound:
            current = None
        qitems.append(rec.to_dict(is_current=(current == rec.version)))
        affected.append({"adapter": rec.adapter, "version": rec.version})

    targets_text = "、".join(
        f"{r.adapter}@{r.version}" + (f"（原因：{r.reason}）" if r.reason else "")
        for r in records
    )
    if stage == "admission":
        message = (
            "整批在评分前被版本隔离闸门拒绝：本批受理时钉住的版本中，"
            f"{len(records)} 个（产线, 版号）已被质检员隔离：{targets_text}。"
            "隔离在本进程内立即生效，本批未进入评分、未产生任何 logits；"
            f"本批实际消耗乘加数 MAC={macs_consumed:,}（评分前拒绝，尚无矩阵乘执行）。"
            "请将相关产线换版/激活到未隔离版本后重送；重送被隔离版的换版请求仍会被拒绝。"
        )
        reason_code = "QUARANTINED_VERSION_BEFORE_SCORING"
    elif stage == "replace":
        message = (
            "换版请求被隔离守卫拒绝：目标版本 "
            f"{targets_text} 已处于隔离状态；重送被隔离版的换版/激活请求一律拒绝，"
            "即使权重与已有快照完全相同（幂等重送）也不例外。"
            "请省略 version 自动分配新号，或登记/切换到一个未被隔离的新版本。"
        )
        reason_code = "QUARANTINED_VERSION_REPLACE_BLOCKED"
    else:
        message = (
            "整批结果确认前发现本批所用版本已被隔离："
            f"{targets_text}。隔离先于整批结果确认，按隔离策略本批所有 logits 一律丢弃"
            "（即使部分或全部分数已经算出、产线随后换了版），响应不返回任何 logits。"
            f"本批执行器实际用掉乘加数 MAC={macs_consumed:,}"
            + (f"（规划核算 MAC={macs_planned:,}）" if macs_planned is not None else "")
            + "。请换用未隔离版本后重送。"
        )
        reason_code = "QUARANTINED_VERSION_BEFORE_RESULT_CONFIRM"

    details: dict[str, Any] = {
        "reason": reason_code,
        "stage": stage,
        "quarantined": qitems,
        "affected": affected,
        "affected_lines": [r.adapter for r in records],
        "affected_versions": [{"adapter": r.adapter, "version": r.version} for r in records],
        "macs_consumed": int(macs_consumed),
        "mac_count_consumed": int(macs_consumed),
        "macs_planned": macs_planned,
        "batch_item_count": item_count,
        "gemm_count": gemm_count,
        "elapsed_ms": elapsed_ms,
        "response_contains_logits": False,
    }
    return AdapterVersionQuarantined(message, details)


def _parse_quarantine_targets(payload: dict[str, Any]) -> list[tuple[str, str, str, str | None]]:
    """从隔离/解除请求体解析目标列表。

    支持单目标 ``{adapter|line|..., version|...}`` 与批量
    ``{"targets": [{"adapter":..., "version":...}, ...]}``；
    顶层 ``reason`` / ``operator`` 作为批量默认值。
    """
    reason = payload.get("reason") or payload.get("note") or payload.get("comment") or ""
    operator = payload.get("operator") or payload.get("inspector") or payload.get("by")
    if operator is not None and not isinstance(operator, str):
        operator = str(operator)
    reason = str(reason)

    raw_targets = payload.get("targets")
    if raw_targets is None:
        raw_targets = [payload]
    if not isinstance(raw_targets, list) or not raw_targets:
        raise RequestParseError(
            "隔离请求需要目标 {\"adapter\": 产线名, \"version\": 版号}，"
            "或批量 {\"targets\": [{\"adapter\":..., \"version\":...}, ...]}"
        )

    targets: list[tuple[str, str, str, str | None]] = []
    for i, t in enumerate(raw_targets):
        if not isinstance(t, dict):
            raise RequestParseError(f"targets[{i}] 必须是对象，收到 {type(t).__name__}")
        name = _pick(t, ADAPTER_KEYS)
        version = _pick(t, ("version", "version_id", "ver", "rev"))
        if not isinstance(name, str) or not name.strip():
            raise RequestParseError(f"targets[{i}] 缺少产线/适配器名（字段 adapter/line）")
        if version is None or not isinstance(version, str) or not version.strip():
            raise RequestParseError(f"targets[{i}]（adapter={name!r}）缺少版号 version")
        t_reason = t.get("reason") or t.get("note") or reason
        t_operator = t.get("operator") or t.get("inspector") or operator
        targets.append((name.strip(), version.strip(), str(t_reason or ""), t_operator))
    return targets


# ---------------------------------------------------------------------------
# 核心处理（便于自测直接调用）
# ---------------------------------------------------------------------------
def handle_infer(body: dict[str, Any], reg: WeightRegistry = registry) -> dict[str, Any]:
    """受理一批推理请求：解析 → 钉版 → 预算规划 → NumPy 评分 → 组装响应。"""
    if not isinstance(body, dict):
        raise RequestParseError("请求体必须是 JSON 对象")

    items = _parse_items(body, reg.d)
    mac_budget = _parse_budget(_pick(body, MAC_BUDGET_KEYS), "mac_budget")
    byte_budget = _parse_budget(_pick(body, BYTE_BUDGET_KEYS), "weight_bytes_budget")
    strategy_pref = _parse_strategy(_pick(body, STRATEGY_KEYS))

    adapter_names = [it["adapter"] for it in items]

    # 受理时刻钉住本批全部适配器的当前版本——之后的换版与本批无关。
    pinned = reg.pin(adapter_names)

    # 隔离闸门 1（评分前）：钉住的任一版号已被隔离 → 整批拒绝，不做任何推理计算。
    blocked = reg.blocked_in_pinned(pinned)
    if blocked:
        raise _quarantine_error(
            reg, blocked, stage="admission", macs_consumed=0, item_count=len(items)
        )

    # 按适配器合批，同时保留每个组在原请求中的下标顺序。
    order: list[str] = []
    index_map: dict[str, list[int]] = {}
    feature_map: dict[str, list[np.ndarray]] = {}
    for it in items:
        name = it["adapter"]
        if name not in index_map:
            index_map[name] = []
            feature_map[name] = []
            order.append(name)
        index_map[name].append(it["index"])
        feature_map[name].append(it["features"])

    specs: list[GroupSpec] = []
    features_by_adapter: dict[str, np.ndarray] = {}
    for name in order:
        snap = pinned.adapter(name)  # 若名称不存在会抛 AdapterNotFound
        indices = tuple(index_map[name])
        specs.append(
            GroupSpec(
                adapter=name,
                version=snap.version,
                indices=indices,
                n=len(indices),
                rank=snap.rank,
            )
        )
        features_by_adapter[name] = np.stack(feature_map[name], axis=0)

    # 预算核算与策略搜索：不满足就在推理前抛出 BudgetInfeasible。
    plan = plan_batch(
        specs=specs,
        d=reg.d,
        c=reg.c,
        mac_budget=mac_budget,
        weight_bytes_budget=byte_budget,
        strategy_pref=strategy_pref,
    )

    # 评分使用与核算完全相同的钉住权重和规划方案。
    execution = execute_batch(
        pinned=pinned,
        plan=plan,
        features_by_adapter=features_by_adapter,
        total_items=len(items),
    )

    # 隔离闸门 2（整批结果确认前）：执行期间该 (产线,版号) 可能刚被隔离
    # （甚至产线已换版）。只要隔离先于结果确认，已算出的 logits 全部丢弃，
    # 抛出隔离错误（响应无 logits），并如实带回执行器实际消耗的 MAC。
    blocked = reg.blocked_in_pinned(pinned)
    if blocked:
        raise _quarantine_error(
            reg,
            blocked,
            stage="completion",
            macs_consumed=execution.macs,
            macs_planned=plan.macs,
            item_count=len(items),
            gemm_count=len(execution.gemm_events),
            elapsed_ms=round(execution.elapsed_ms, 4),
        )

    versions = {name: pinned.adapter(name).version for name in order}
    item_versions = [versions[it["adapter"]] for it in items]

    group_actual = {g.adapter: g for g in execution.groups}
    groups_out = []
    for gp in plan.groups:
        actual = group_actual[gp.adapter]
        groups_out.append(
            {
                **gp.to_dict(),
                "macs_actual": actual.macs,
                "elapsed_ms": round(actual.elapsed_ms, 4),
                "weight_bytes_peak_actual": actual.weight_bytes_peak,
            }
        )

    return {
        "ok": True,
        "service": "qc-lora-batch",
        "logits": execution.logits.tolist(),  # 已按原始请求顺序回填
        "item_count": len(items),
        "logit_dim": reg.c,
        "dtype": "float64",
        "base_version": pinned.base_version,
        "versions": versions,
        # 常见别名，方便不同调用方读取版号与实际用量。
        "adapter_versions": versions,
        "item_versions": item_versions,
        "macs": execution.macs,
        "weight_bytes_peak": execution.weight_bytes_peak,
        "usage": {
            "macs": execution.macs,
            "mac_count": execution.macs,
            "mac": execution.macs,
            "mac_budget": mac_budget,
            "mac_within_budget": mac_budget is None or execution.macs <= mac_budget,
            "weight_bytes_peak": execution.weight_bytes_peak,
            "bytes_peak": execution.weight_bytes_peak,
            "weight_bytes": execution.weight_bytes_peak,
            "weight_bytes_budget": byte_budget,
            "weight_bytes_within_budget": byte_budget is None
            or execution.weight_bytes_peak <= byte_budget,
            "gemm_count": len(execution.gemm_events),
            "elapsed_ms": round(execution.elapsed_ms, 4),
            "float64_bytes_per_element": ITEMSIZE_FLOAT64,
        },
        "groups": groups_out,
        "plan": plan.to_dict(),
        "served_at": time.time(),
    }


# ---------------------------------------------------------------------------
# 路由
# ---------------------------------------------------------------------------
@app.get("/health")
def health() -> dict[str, Any]:
    quarantine = registry.list_quarantine()
    return {
        "status": "ok",
        "service": "qc-lora-batch",
        "version": __version__,
        "time": time.time(),
        "base": {
            "version": registry.base_version,
            "shape": [registry.d, registry.c],
            "dtype": "float64",
        },
        "adapters": registry.list_adapters(),
        "quarantine": {"count": len(quarantine), "items": quarantine},
    }


@app.get("/adapters")
def get_adapters() -> dict[str, Any]:
    return {"ok": True, "base": registry.base_version, "adapters": registry.list_adapters()}


@app.get("/adapters/{name}")
def get_adapter(name: str) -> dict[str, Any]:
    return {"ok": True, "adapter": registry.adapter_detail(name)}


def _replace_adapter(name: str, payload: dict[str, Any]) -> dict[str, Any]:
    if not isinstance(payload, dict):
        raise RequestParseError("替换请求体必须是 JSON 对象，包含 A 与 B 两个二维数组")
    # 隔离守卫（最早闸门）：显式重送被隔离版号的换版请求，无论权重是否合法/
    # 是否幂等，都直接返回隔离拒绝，不进入权重解析与注册表写入。
    explicit_version = payload.get("version")
    if explicit_version is not None:
        if not isinstance(explicit_version, str):
            raise RequestParseError("version 必须是字符串")
        qrec = registry.get_quarantine_record(name, explicit_version)
        if qrec is not None:
            raise _quarantine_error(
                registry, [qrec], stage="replace", macs_consumed=0
            )
    A = _parse_factor_matrix(payload.get("A"), "A")
    B = _parse_factor_matrix(payload.get("B"), "B")
    explicit_rank = payload.get("rank")
    if explicit_rank is not None:
        if isinstance(explicit_rank, bool) or not isinstance(explicit_rank, int):
            raise RequestParseError(f"rank 必须是整数，收到 {explicit_rank!r}")
        if explicit_rank != A.shape[1] or explicit_rank != B.shape[0]:
            raise WeightShapeError(
                f"请求 rank={explicit_rank} 与 A.shape={A.shape} / B.shape={B.shape} "
                "推导的秩不一致"
            )
    version = payload.get("version")
    if version is not None and not isinstance(version, str):
        raise RequestParseError("version 必须是字符串")
    snap = registry.replace(name=name, A=A, B=B, version=version)
    return {
        "ok": True,
        "message": f"适配器 {name} 已替换为版本 {snap.version}（秩 r={snap.rank}，float64）；"
        "新请求立即生效，在途批次继续使用受理时的旧版本。",
        "adapter": snap.summary(),
        "current": registry.adapter_detail(name),
    }


@app.post("/admin/adapters/{name}/replace")
@app.post("/adapters/{name}/replace")
def replace_adapter(name: str, payload: dict = Body(...)) -> dict[str, Any]:
    return _replace_adapter(name, payload)


@app.post("/admin/adapters/{name}/activate")
@app.post("/adapters/{name}/activate")
def activate_adapter(name: str, payload: dict = Body(...)) -> dict[str, Any]:
    """把产线当前版切换到已注册的未隔离版本（换版恢复的另一条路径）。"""
    if not isinstance(payload, dict):
        raise RequestParseError("激活请求体必须是 JSON 对象，包含 version 字段")
    version = payload.get("version") or payload.get("version_id") or payload.get("ver")
    if not isinstance(version, str) or not version.strip():
        raise RequestParseError("激活请求需要字符串字段 version（要切换到的已注册版号）")
    snap = registry.activate(name, version.strip())
    return {
        "ok": True,
        "message": f"产线 {name} 已切换到未隔离版本 {snap.version}（秩 r={snap.rank}）；"
        "新批次立即使用该版本评分。",
        "adapter": snap.summary(),
        "current": registry.adapter_detail(name),
    }


# ---------------------------------------------------------------------------
# 版本隔离管理 API
# ---------------------------------------------------------------------------
@app.get("/admin/quarantine")
@app.get("/admin/quarantine/list")
@app.get("/admin/isolate")
def list_quarantine() -> dict[str, Any]:
    items = registry.list_quarantine()
    return {"ok": True, "count": len(items), "quarantine": items}


@app.post("/admin/quarantine")
@app.post("/admin/quarantine/isolate")
@app.post("/admin/isolate")
def quarantine_versions(payload: dict = Body(...)) -> dict[str, Any]:
    """按产线 + 版号隔离 LoRA 版本；进程内立即生效，不等待在途推理。"""
    targets = _parse_quarantine_targets(payload)
    records = [
        registry.quarantine_version(name, version, reason=reason, operator=operator)
        for name, version, reason, operator in targets
    ]
    return {
        "ok": True,
        "message": (
            f"已隔离 {len(records)} 个（产线, 版号）："
            + "、".join(f"{r.adapter}@{r.version}" for r in records)
            + "。命中版本的新批次将在评分前整批拒绝；执行期间命中的批次在结果确认前"
            "丢弃全部 logits。可换用未隔离版本恢复评分。"
        ),
        "quarantined": [r.to_dict() for r in records],
        "quarantine": registry.list_quarantine(),
    }


@app.post("/admin/quarantine/release")
@app.post("/admin/quarantine/unquarantine")
@app.post("/admin/unquarantine")
def release_quarantine(payload: dict = Body(...)) -> dict[str, Any]:
    """解除隔离（复核排除误判或问题权重已下线后使用）。"""
    targets = _parse_quarantine_targets(payload)
    released: list[dict[str, str]] = []
    for name, version, _reason, _operator in targets:
        if registry.release_version(name, version):
            released.append({"adapter": name, "version": version})
    return {
        "ok": True,
        "message": f"已解除 {len(released)} 条隔离记录；剩余隔离 "
        f"{registry.quarantine_count()} 条。",
        "released": released,
        "quarantine": registry.list_quarantine(),
    }


@app.post("/admin/adapters/{name}/versions/{version}/isolate")
@app.post("/admin/adapters/{name}/versions/{version}/quarantine")
def isolate_named_version(name: str, version: str, payload: dict | None = Body(default=None)) -> dict[str, Any]:
    """路径形式的隔离：``POST /admin/adapters/{line}/versions/{v}/isolate``。"""
    payload = payload if isinstance(payload, dict) else {}
    reason = payload.get("reason") or payload.get("note") or ""
    operator = payload.get("operator") or payload.get("inspector")
    rec = registry.quarantine_version(
        name, version, reason=str(reason), operator=(str(operator) if operator else None)
    )
    return {
        "ok": True,
        "message": f"已隔离 {rec.adapter}@{rec.version}，立即生效。",
        "quarantined": [rec.to_dict(is_current=(registry.current_version(name) == version))],
        "quarantine": registry.list_quarantine(),
    }


@app.post("/admin/adapters/{name}/versions/{version}/release")
@app.post("/admin/adapters/{name}/versions/{version}/unquarantine")
def release_named_version(name: str, version: str) -> dict[str, Any]:
    removed = registry.release_version(name, version)
    return {
        "ok": True,
        "message": f"{'已解除' if removed else '未找到'} {name}@{version} 的隔离记录。",
        "released": [{"adapter": name, "version": version}] if removed else [],
        "quarantine": registry.list_quarantine(),
    }


@app.post("/admin/adapters/{name}/quarantine")
@app.post("/admin/adapters/{name}/isolate")
def quarantine_adapter_body(name: str, payload: dict = Body(...)) -> dict[str, Any]:
    """产线作用域的隔离：``POST /admin/adapters/{line}/quarantine``，体带 ``version``。"""
    if not isinstance(payload, dict):
        raise RequestParseError("隔离请求体必须是 JSON 对象，包含 version 字段")
    version = payload.get("version") or payload.get("version_id") or payload.get("ver")
    if not isinstance(version, str) or not version.strip():
        raise RequestParseError("隔离请求需要字符串字段 version（要隔离的版号）")
    reason = payload.get("reason") or payload.get("note") or ""
    operator = payload.get("operator") or payload.get("inspector")
    rec = registry.quarantine_version(
        name, version.strip(), reason=str(reason),
        operator=(str(operator) if operator is not None else None),
    )
    return {
        "ok": True,
        "message": f"已隔离 {rec.adapter}@{rec.version}，立即生效。",
        "quarantined": [rec.to_dict(is_current=(registry.current_version(name) == rec.version))],
        "quarantine": registry.list_quarantine(),
    }


@app.post("/admin/adapters/{name}/unquarantine")
@app.post("/admin/adapters/{name}/release-quarantine")
def release_adapter_body(name: str, payload: dict = Body(...)) -> dict[str, Any]:
    """产线作用域的解除隔离：``POST /admin/adapters/{line}/unquarantine``，体带 ``version``。"""
    if not isinstance(payload, dict):
        raise RequestParseError("解除隔离请求体必须是 JSON 对象，包含 version 字段")
    version = payload.get("version") or payload.get("version_id") or payload.get("ver")
    if not isinstance(version, str) or not version.strip():
        raise RequestParseError("解除隔离请求需要字符串字段 version")
    removed = registry.release_version(name, version.strip())
    return {
        "ok": True,
        "message": f"{'已解除' if removed else '未找到'} {name}@{version.strip()} 的隔离记录。",
        "released": [{"adapter": name, "version": version.strip()}] if removed else [],
        "quarantine": registry.list_quarantine(),
    }


@app.post("/infer")
@app.post("/api/v1/infer")
@app.post("/v1/infer")
@app.post("/score")
@app.post("/predict")
def infer(payload: dict = Body(...)) -> dict[str, Any]:
    return handle_infer(payload, registry)


@app.get("/")
def root() -> dict[str, Any]:
    return {
        "service": "qc-lora-batch",
        "docs": "/docs",
        "health": "/health",
        "infer": "POST /infer",
        "replace": "POST /admin/adapters/{name}/replace",
        "activate": "POST /admin/adapters/{name}/activate",
        "quarantine": "POST /admin/quarantine  {adapter, version, reason}",
        "quarantine_list": "GET /admin/quarantine",
        "quarantine_release": "POST /admin/quarantine/release",
        "host": HOST,
        "port": PORT,
    }


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("app.api:app", host=HOST, port=PORT, reload=False)
