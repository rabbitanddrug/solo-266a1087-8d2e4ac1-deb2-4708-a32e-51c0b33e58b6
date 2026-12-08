"""统一的业务错误类型。

API 层把 :class:`QcError` 转成结构化 JSON 错误响应；预算类错误发生在
任何推理计算之前，响应中会带完整的可行性核算明细。
"""

from __future__ import annotations

from typing import Any


class QcError(Exception):
    """所有可预期的请求/核算错误的基类。"""

    code: str = "QC_ERROR"
    http_status: int = 400

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message)
        self.message = message
        self.details: dict[str, Any] = details or {}


class RequestParseError(QcError):
    """请求体结构或字段不合法。"""

    code = "BAD_REQUEST"
    http_status = 400


class FeatureInvalid(QcError):
    """特征向量长度/数值不合法。"""

    code = "FEATURE_INVALID"
    http_status = 400


class AdapterNotFound(QcError):
    """请求引用了不存在的适配器名。"""

    code = "ADAPTER_NOT_FOUND"
    http_status = 404


class WeightShapeError(QcError):
    """替换进来的 A/B 与共享 W 的维度/秩不匹配。"""

    code = "WEIGHT_SHAPE_MISMATCH"
    http_status = 400


class VersionConflict(QcError):
    """显式指定的版号已存在但权重不同。"""

    code = "VERSION_CONFLICT"
    http_status = 409


class BudgetInfeasible(QcError):
    """两项预算内找不到任何可行的策略组合；推理尚未开始。"""

    code = "BUDGET_INFEASIBLE"
    http_status = 400

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, details)


class AdapterVersionQuarantined(QcError):
    """批次引用的某个 ``(产线, 版号)`` 已被管理接口隔离。

    隔离是进程内立即生效的行政状态：受理时闸门在评分前拒绝整批；
    若隔离发生在批次执行期间、但早于整批结果确认，则执行器已算出的
    部分/全部分数一律丢弃，响应中不含任何 logits，并在 ``details``
    中列出受影响产线、版号与本批实际消耗的 MAC。
    """

    code = "ADAPTER_VERSION_QUARANTINED"
    http_status = 409

    def __init__(self, message: str, details: dict[str, Any] | None = None) -> None:
        super().__init__(message, details)
