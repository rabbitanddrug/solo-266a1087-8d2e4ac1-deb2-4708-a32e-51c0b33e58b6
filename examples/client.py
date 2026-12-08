#!/usr/bin/env python3
"""QC LoRA 混批推理服务的可运行 API 示例（仅用 Python 标准库）。

用法::

    # 先启动服务（任选其一）：
    docker compose up --build          # 在仓库根目录
    # 或： uvicorn app.api:app --host 0.0.0.0 --port 8000
    # （首次需先 python scripts/generate_samples.py）

    python3 examples/client.py                     # 健康检查 + 示例混批评分
    python3 examples/client.py --base-url http://127.0.0.1:8000
    python3 examples/client.py --replace-demo      # 运行中替换适配器（含换秩）后再评分
    python3 examples/client.py --budget-demo       # 演示两项额度超限时的推理前拒绝
    python3 examples/client.py --quarantine-demo   # 隔离误判版 LoRA + 混批拒绝 + 换版恢复
"""

from __future__ import annotations

import argparse
import json
import random
import sys
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
DEFAULT_REQUEST = ROOT / "examples" / "sample_request.json"
D = 32
C = 6


def call(base_url: str, method: str, path: str, body: dict[str, Any] | None = None) -> tuple[int, Any]:
    url = base_url.rstrip("/") + path
    data = json.dumps(body).encode("utf-8") if body is not None else None
    req = urllib.request.Request(
        url,
        data=data,
        headers={"Content-Type": "application/json"},
        method=method,
    )
    try:
        with urllib.request.urlopen(req, timeout=60) as resp:
            raw = resp.read().decode("utf-8")
            return resp.status, json.loads(raw) if raw else {}
    except urllib.error.HTTPError as exc:
        raw = exc.read().decode("utf-8", "replace")
        try:
            return exc.code, json.loads(raw)
        except json.JSONDecodeError:
            return exc.code, {"raw": raw}
    except urllib.error.URLError as exc:
        print(f"[client] 无法连接 {url}：{exc.reason}", file=sys.stderr)
        print("[client] 请先启动服务：docker compose up --build 或 uvicorn app.api:app", file=sys.stderr)
        sys.exit(2)


def load_sample_body() -> tuple[dict[str, Any], str]:
    if DEFAULT_REQUEST.is_file():
        return json.loads(DEFAULT_REQUEST.read_text(encoding="utf-8")), str(DEFAULT_REQUEST)
    rnd = random.Random(7)
    items = []
    for i in range(6):
        items.append(
            {
                "features": [round(rnd.uniform(-1.0, 1.0), 6) for _ in range(D)],
                "adapter": ["line_assembly", "line_packaging", "line_rework"][i % 3],
            }
        )
    return (
        {"mac_budget": 100_000, "weight_bytes_budget": 65_536, "strategy": "auto", "items": items},
        "内置构造（未找到 examples/sample_request.json）",
    )


def show_infer_summary(resp: dict[str, Any]) -> None:
    print(f"  返回 {resp['item_count']} 条原序 logits，维度 {resp['logit_dim']}（dtype={resp['dtype']}）")
    print(f"  版号 versions = {json.dumps(resp['versions'], ensure_ascii=False)}")
    print(f"  实际用量 usage = {json.dumps(resp['usage'], ensure_ascii=False)}")
    print("  分组方案 groups:")
    for g in resp["groups"]:
        print(
            f"    - {g['adapter']}@{g['version']} n={g['count']} r={g['rank']} "
            f"strategy={g['strategy']} macs={g['macs']} bytes_peak={g['weight_bytes_peak']} "
            f"{g['elapsed_ms']}ms"
        )
    first = resp["logits"][0]
    print("  第 1 条 logits（前 6 维）= ", [round(float(x), 4) for x in first[:C]])


def demo_infer(base_url: str) -> int:
    print("== 1) GET /health ==")
    status, health = call(base_url, "GET", "/health")
    if status != 200:
        print(f"健康检查失败 HTTP {status}: {health}")
        return 1
    print(
        f"  status={health['status']}  W shape={health['base']['shape']} "
        f"adapters={[a['name'] + '@' + a['current_version'] for a in health['adapters']]}"
    )

    print("== 2) POST /infer（混批 + 双预算 + auto 规划）==")
    body, src = load_sample_body()
    print(f"  请求来源：{src}；items={len(body['items'])}；"
          f"mac_budget={body.get('mac_budget')}；weight_bytes_budget={body.get('weight_bytes_budget')}")
    status, resp = call(base_url, "POST", "/infer", body)
    if status != 200 or not resp.get("ok"):
        print(f"推理失败 HTTP {status}：{json.dumps(resp, ensure_ascii=False, indent=2)}")
        return 1
    show_infer_summary(resp)
    print("CLIENT_OK infer")
    return 0


def demo_replace(base_url: str) -> int:
    print("== 运行中替换 line_assembly（新秩 r=5，float64 随机权重）==")
    rnd = random.Random(42)
    rank = 5
    A = [[round(rnd.gauss(0.0, 0.25), 6) for _ in range(rank)] for _ in range(D)]
    B = [[round(rnd.gauss(0.0, 0.25), 6) for _ in range(C)] for _ in range(rank)]
    status, resp = call(
        base_url,
        "POST",
        "/admin/adapters/line_assembly/replace",
        {"A": A, "B": B, "rank": rank, "version": "demo-r5"},
    )
    if status != 200 or not resp.get("ok"):
        print(f"替换失败 HTTP {status}: {json.dumps(resp, ensure_ascii=False, indent=2)}")
        return 1
    new_version = resp["adapter"]["version"]
    print(f"  替换成功：version={new_version} rank={resp['adapter']['rank']} "
          f"A={resp['adapter']['A_shape']} B={resp['adapter']['B_shape']}")
    print(f"  服务提示：{resp['message']}")

    print("== 替换后立即发起新批次（4 条 line_assembly）==")
    items = [
        {
            "features": [round(rnd.uniform(-1.0, 1.0), 6) for _ in range(D)],
            "adapter": "line_assembly",
        }
        for _ in range(4)
    ]
    status, resp = call(
        base_url,
        "POST",
        "/infer",
        {"items": items, "mac_budget": 1_000_000, "weight_bytes_budget": 65_536, "strategy": "auto"},
    )
    if status != 200:
        print(f"替换后推理失败 HTTP {status}: {resp}")
        return 1
    show_infer_summary(resp)
    if resp["versions"]["line_assembly"] != new_version:
        print(f"[client] 版号不一致：期望 {new_version}，实际 {resp['versions']}")
        return 1
    print("CLIENT_OK replace")
    return 0


def demo_budget(base_url: str) -> int:
    body, _ = load_sample_body()
    ok = True

    print("== 额度限制 1：mac_budget=1（低于任何路径的主乘下限），应在推理前 400 拒绝 ==")
    bad_mac = json.loads(json.dumps(body))
    bad_mac["mac_budget"] = 1
    status, resp = call(base_url, "POST", "/infer", bad_mac)
    err = resp.get("error", {})
    print(f"  HTTP {status} code={err.get('code')}")
    print(f"  reason: {err.get('message')}")
    if not (status == 400 and err.get("code") == "BUDGET_INFEASIBLE"):
        ok = False

    print("== 额度限制 2：强制 fused 且 weight_bytes_budget=1024（fused 需 1536 字节），应 400 拒绝 ==")
    bad_bytes = json.loads(json.dumps(body))
    bad_bytes["strategy"] = "fused"
    bad_bytes["weight_bytes_budget"] = 1024
    bad_bytes["mac_budget"] = 10**12
    status, resp = call(base_url, "POST", "/infer", bad_bytes)
    err = resp.get("error", {})
    print(f"  HTTP {status} code={err.get('code')}")
    print(f"  reason: {err.get('message')}")
    if not (status == 400 and err.get("code") == "BUDGET_INFEASIBLE"):
        ok = False

    print("== 对照：auto + 同样 1024 字节上限，规划器自动改走 lowrank，应成功 ==")
    fallback = json.loads(json.dumps(body))
    fallback["strategy"] = "auto"
    fallback["weight_bytes_budget"] = 1024
    fallback["mac_budget"] = 10**12
    status, resp = call(base_url, "POST", "/infer", fallback)
    if status == 200 and resp.get("ok"):
        print(f"  HTTP 200；峰值字节={resp['usage']['weight_bytes_peak']}；"
              f"策略={[g['strategy'] for g in resp['groups']]}")
    else:
        print(f"  意外失败 HTTP {status}: {resp}")
        ok = False

    print("CLIENT_OK budget" if ok else "CLIENT_FAIL budget")
    return 0 if ok else 1


def _sealed_factors(seed: int, rank: int) -> tuple[list[list[float]], list[list[float]]]:
    """生成确定性的 float64 风格 A(d×r)/B(r×c) 因子（纯标准库）。"""
    rnd = random.Random(seed)
    A = [[round(rnd.gauss(0.0, 0.25), 6) for _ in range(rank)] for _ in range(D)]
    B = [[round(rnd.gauss(0.0, 0.25), 6) for _ in range(C)] for _ in range(rank)]
    return A, B


def _features(seed: int, n: int) -> list[list[float]]:
    rnd = random.Random(seed)
    return [[round(rnd.uniform(-1.0, 1.0), 6) for _ in range(D)] for _ in range(n)]


def _print_quarantine_error(tag: str, status: int, resp: dict[str, Any]) -> bool:
    err = resp.get("error", {}) if isinstance(resp, dict) else {}
    details = err.get("details", {}) or {}
    print(f"  [{tag}] HTTP {status} code={err.get('code')}")
    print(f"  [{tag}] message: {err.get('message')}")
    print(
        f"  [{tag}] 受影响目标 affected={json.dumps(details.get('affected'), ensure_ascii=False)}"
    )
    print(
        f"  [{tag}] stage={details.get('stage')} "
        f"macs_consumed={details.get('macs_consumed')} "
        f"macs_planned={details.get('macs_planned')} "
        f"response_contains_logits={details.get('response_contains_logits')}"
    )
    has_logits = isinstance(resp, dict) and "logits" in resp
    ok = (
        status == 409
        and err.get("code") == "ADAPTER_VERSION_QUARANTINED"
        and bool(details.get("affected"))
        and isinstance(details.get("macs_consumed"), int)
        and not has_logits
    )
    print(f"  [{tag}] 校验{'通过' if ok else '失败'}（错误响应不含 logits={not has_logits}）")
    return ok


def demo_quarantine(base_url: str) -> int:
    """隔离某产线的误判版 LoRA → 整批拒绝 → 干净批次照常评分 → 换版恢复 → 重送隔离版被拒。"""
    line = "line_rework"
    bad_version = "qc-bad-v1"
    safe_version = "qc-safe-r3"
    bad_rank, safe_rank = 2, 3
    ok = True

    print("== Q0) GET /health：确认服务与当前隔离表 ==")
    status, health = call(base_url, "GET", "/health")
    if status != 200:
        print(f"健康检查失败 HTTP {status}: {health}")
        return 1
    print(
        f"  status={health['status']} "
        f"quarantine_count={health.get('quarantine', {}).get('count')} "
        f"adapters={[a['name'] + '@' + a['current_version'] for a in health['adapters']]}"
    )

    print(f"== Q1) 登记‘抽检确认误判’的坏版本 {line}@{bad_version}（r={bad_rank}）并使其成为当前版 ==")
    # 重复运行本示例时，先解除上一轮遗留的隔离（首次运行为 no-op），否则换版守卫会拒绝登记。
    call(base_url, "POST", "/admin/quarantine/release",
         {"adapter": line, "version": bad_version})
    A_bad, B_bad = _sealed_factors(20261208, bad_rank)
    status, resp = call(
        base_url,
        "POST",
        f"/admin/adapters/{line}/replace",
        {"A": A_bad, "B": B_bad, "rank": bad_rank, "version": bad_version},
    )
    if status != 200 or not resp.get("ok"):
        print(f"  登记坏版本失败 HTTP {status}: {json.dumps(resp, ensure_ascii=False)[:600]}")
        return 1
    print(f"  登记成功：{resp['adapter']['version']} rank={resp['adapter']['rank']}")

    # 把当前版显式切回坏版本（幂等重送时 replace 不会改 current，故用 activate 兜底）。
    status, resp = call(base_url, "POST", f"/admin/adapters/{line}/activate",
                        {"version": bad_version})
    if status != 200:
        print(f"  切换到坏版本失败 HTTP {status}: {resp}")
        return 1
    print(f"  当前版已置为 {line}@{bad_version}（模拟抽检时该误判版正在服役）")

    print("== Q2) 隔离前基线：同线 3 条样本正常评分 ==")
    feats0 = _features(11, 3)
    status, resp = call(base_url, "POST", "/infer",
                        {"items": [{"features": f, "adapter": line} for f in feats0],
                         "mac_budget": 10**12, "weight_bytes_budget": 10**9})
    if status == 200 and resp.get("ok") and resp["versions"][line] == bad_version:
        print(f"  基线 200：version={resp['versions'][line]} macs={resp['macs']} "
              f"logits[0][:3]={[round(x, 4) for x in resp['logits'][0][:3]]}")
    else:
        print(f"  基线异常 HTTP {status}: {json.dumps(resp, ensure_ascii=False)[:500]}")
        ok = False

    print(f"== Q3) 质检员用管理 API 按产线+版号隔离 {line}@{bad_version}（本进程立即生效）==")
    status, resp = call(
        base_url, "POST", "/admin/quarantine",
        {"adapter": line, "version": bad_version,
         "reason": "抽检复核确认该 LoRA 版本误判率异常，立即隔离",
         "operator": "qc-inspector"},
    )
    if status == 200 and resp.get("ok"):
        rec = resp["quarantined"][0]
        print(f"  隔离成功：{rec['adapter']}@{rec['version']} reason={rec['reason']!r} "
              f"operator={rec['operator']}")
    else:
        print(f"  隔离失败 HTTP {status}: {json.dumps(resp, ensure_ascii=False)[:600]}")
        return 1
    status, qlist = call(base_url, "GET", "/admin/quarantine")
    qkeys = [f"{q['adapter']}@{q['version']}" for q in qlist.get("quarantine", [])]
    print(f"  GET /admin/quarantine → count={qlist.get('count')} keys={qkeys}")

    print("== Q4) 新批只含被隔离版本 → 评分前整批 409 拒绝（无 logits，带产线/版号/MAC）==")
    feats1 = _features(22, 4)
    status, resp = call(base_url, "POST", "/infer",
                        {"items": [{"features": f, "adapter": line} for f in feats1],
                         "mac_budget": 10**12, "weight_bytes_budget": 10**9})
    if not _print_quarantine_error("Q4 单隔离线", status, resp):
        ok = False

    print("== Q5) 混批：被隔离线 + 两条干净线 → 整批拒绝，affected 只列被隔离目标 ==")
    feats_p = _features(33, 2)
    feats_a = _features(44, 2)
    mixed = [{"features": f, "adapter": line} for f in feats1[:2]]
    mixed += [{"features": f, "adapter": "line_packaging"} for f in feats_p]
    mixed += [{"features": f, "adapter": "line_assembly"} for f in feats_a]
    status, resp = call(base_url, "POST", "/infer",
                        {"items": mixed, "mac_budget": 10**12, "weight_bytes_budget": 10**9})
    if not _print_quarantine_error("Q5 混批", status, resp):
        ok = False
    affected = (resp.get("error", {}).get("details", {}) or {}).get("affected")
    if affected != [{"adapter": line, "version": bad_version}]:
        print(f"  [Q5] affected 不符合预期：{affected}")
        ok = False

    print("== Q6) 未用到隔离版本的批次（packaging + assembly）按原规则评分 ==")
    clean_items = [{"features": f, "adapter": "line_packaging"} for f in feats_p]
    clean_items += [{"features": f, "adapter": "line_assembly"} for f in feats_a]
    status, resp = call(base_url, "POST", "/infer",
                        {"items": clean_items, "mac_budget": 10**12,
                         "weight_bytes_budget": 10**9, "strategy": "auto"})
    if status == 200 and resp.get("ok") and len(resp["logits"]) == len(clean_items):
        print(f"  干净混批 200：versions={json.dumps(resp['versions'], ensure_ascii=False)} "
              f"macs={resp['macs']} groups={[g['adapter'] + '@' + g['version'] + ':' + g['strategy'] for g in resp['groups']]}")
    else:
        print(f"  干净批次意外失败 HTTP {status}: {json.dumps(resp, ensure_ascii=False)[:500]}")
        ok = False

    print(f"== Q7) 换版恢复：为 {line} 登记未隔离的干净版本 {safe_version}（r={safe_rank}）并切换 ==")
    A_safe, B_safe = _sealed_factors(20261209, safe_rank)
    status, resp = call(
        base_url, "POST", f"/admin/adapters/{line}/replace",
        {"A": A_safe, "B": B_safe, "rank": safe_rank, "version": safe_version},
    )
    if status != 200 or not resp.get("ok"):
        print(f"  干净换版失败 HTTP {status}: {json.dumps(resp, ensure_ascii=False)[:600]}")
        return 1
    # 显式激活保证重复运行（版本已存在且幂等返回）时当前版也确实切换。
    status, act = call(base_url, "POST", f"/admin/adapters/{line}/activate",
                       {"version": safe_version})
    if status != 200:
        print(f"  激活干净版本失败 HTTP {status}: {act}")
        ok = False
    print(f"  换版/激活成功：current={act.get('current', {}).get('current_version')}")

    print(f"== Q8) 恢复后新批次使用 {safe_version} 正常评分 ==")
    feats2 = _features(55, 5)
    status, resp = call(base_url, "POST", "/infer",
                        {"items": [{"features": f, "adapter": line} for f in feats2],
                         "mac_budget": 10**12, "weight_bytes_budget": 10**9})
    if status == 200 and resp.get("ok") and resp["versions"][line] == safe_version:
        print(f"  恢复评分 200：version={resp['versions'][line]} macs={resp['macs']} "
              f"item_versions={set(resp['item_versions'])}")
    else:
        print(f"  恢复后推理失败 HTTP {status}: {json.dumps(resp, ensure_ascii=False)[:500]}")
        ok = False

    print(f"== Q9) 重送被隔离版 {bad_version} 的换版请求（合法形状零权重）→ 仍 409 拒绝 ==")
    A_zero = [[0.0 for _ in range(bad_rank)] for _ in range(D)]
    B_zero = [[0.0 for _ in range(C)] for _ in range(bad_rank)]
    status, resp = call(
        base_url, "POST", f"/admin/adapters/{line}/replace",
        {"A": A_zero, "B": B_zero, "rank": bad_rank, "version": bad_version},
    )
    err = resp.get("error", {}) if isinstance(resp, dict) else {}
    print(f"  HTTP {status} code={err.get('code')} reason={err.get('details', {}).get('reason')}")
    print(f"  message: {err.get('message')}")
    if not (status == 409 and err.get("code") == "ADAPTER_VERSION_QUARANTINED"):
        print("  [Q9] 重送隔离版换版未被拒绝")
        ok = False

    print(f"== Q10) 对照：激活被隔离的 {bad_version} 同样被拒；当前仍为 {safe_version} ==")
    status, resp = call(base_url, "POST", f"/admin/adapters/{line}/activate",
                        {"version": bad_version})
    err = resp.get("error", {}) if isinstance(resp, dict) else {}
    st, detail = call(base_url, "GET", f"/adapters/{line}")
    cur = detail.get("adapter", {}).get("current_version")
    print(f"  activate 隔离版 → HTTP {status} code={err.get('code')}；GET 当前版={cur}")
    if not (status == 409 and err.get("code") == "ADAPTER_VERSION_QUARANTINED" and cur == safe_version):
        ok = False

    print("QUARANTINE_DEMO_OK" if ok else "QUARANTINE_DEMO_FAIL")
    return 0 if ok else 1


def main() -> int:
    parser = argparse.ArgumentParser(description="QC LoRA 服务 API 示例（纯标准库）")
    parser.add_argument("--base-url", default=__import__("os").environ.get("BASE_URL", "http://127.0.0.1:8000"))
    parser.add_argument("--replace-demo", action="store_true", help="演示运行中换适配器/换秩")
    parser.add_argument("--budget-demo", action="store_true", help="演示两项额度限制")
    parser.add_argument("--quarantine-demo", action="store_true",
                        help="演示隔离误判版 LoRA、混批拒绝与换版恢复")
    args = parser.parse_args()

    if args.budget_demo:
        return demo_budget(args.base_url)
    if args.quarantine_demo:
        return demo_quarantine(args.base_url)
    if args.replace_demo:
        return demo_replace(args.base_url)
    return demo_infer(args.base_url)


if __name__ == "__main__":
    sys.exit(main())
