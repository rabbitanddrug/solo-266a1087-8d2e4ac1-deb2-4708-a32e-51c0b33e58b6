# 实测报告：QC LoRA 混批推理服务

- 初版日期：2026-12-07；**版本隔离功能增补：2026-12-08**。
- 环境：Debian 12（Linux 6.8，x86_64），Python 3.11.2（系统解释器 `/usr/bin/python3`）；
  依赖按 `requirements.txt` 安装到用户 site：NumPy 2.4.6、FastAPI 0.165.2、
  Uvicorn 0.56.0、Pydantic 2.14.4、PyYAML 6.0.4（与 `requirements.lock` 同版本）。
- 运行方式：`scripts/selfcheck.py` 自动在 `127.0.0.1:18080` 拉起
  `uvicorn app.api:app` 子进程；另以 `--base-url` 对全新启动的常驻服务
  （与 `Dockerfile` 的 CMD、compose 环境变量相同的启动命令）复跑。
- 初版结论：三轮全套自测均为 247/247 PASS（自动拉起 2.0s / 外部常驻 0.9s /
  交付前最终复跑 2.2s），退出码 0。
- **2026-12-08 隔离功能结论：扩展后的自测为 287/287 PASS**（自动拉起 4.0s、
  全新常驻 8001 端口 `--base-url` 模式 2.8s，均退出码 0）；新增 40 项隔离相关
  检查（T13c + T15a–o + T16 + T17）全部通过；`examples/api_example.sh` 五步走查
  在全新 8000 端口服务上退出 0 并打印 `API_EXAMPLE_OK`。详见下文第 5 节。

原始证据：

- `reports/selfcheck_final.log`：初版交付前最终一轮（247 项逐条结果）；
- `reports/selfcheck_run.log`：**2026-12-08 扩展后自动拉起模式 287 项全绿日志**；
- `reports/selfcheck_external_run.log`：**扩展后对全新常驻服务的 287/287 复跑日志**；
- `reports/selfcheck_result.json`：结构化结果（检查名/是否通过/明细，当前为
  自动模式 287/287）；
- `reports/api_example_transcript.log`：**含隔离/换版恢复第 5 步的完整走查输出**；
- `reports/quarantine_reject_response.json`：受理阶段隔离拒绝真实响应样例（409）；
- `reports/quarantine_interleave_reject_response.json`：确定性交错下完成阶段
  隔离拒绝响应样例（`macs_consumed=8,786,944`，无 logits）；
- `reports/demo_infer_response.json`：`examples/sample_request.json` 的真实响应。

## 1. 自测矩阵（脚本 `scripts/selfcheck.py`）

| 组 | 检查内容 | 结果与关键实测 |
| --- | --- | --- |
| 权重加载 | `weights/W.npy` 为 `(32,6) float64`；三条线 v1 秩 4/8/2；manifest 齐全 | PASS |
| 服务启动 | 自动拉起 uvicorn 并通过 `/health`；外部 `--base-url` 模式同样通过 | PASS |
| T2 交错混批 | 10 条样本按 `packaging/assembly/rework/...` 交错、跨 3 线、双预算宽松、auto | 200；`logits=(10,6)`；与独立参考实现 `max_abs_err=0.000e+00`；实际 MAC 3668 = 三组之和；字节峰值 0（小 n 时 auto 选 lowrank） |
| T3 MAC 额度 | 预算 = 共同主乘下限 `10*32*6-1 = 1919` | HTTP 400 `BUDGET_INFEASIBLE` / `MAC_BUDGET_EXCEEDED`；中文原因含核算值 `3,668` 与下限 `1,920`；规划器与 `handle_infer` 直调均在引擎前抛错 |
| T4 MAC 边界 | 预算精确等于 auto 最小组合 `3668` | 200；`usage.macs == plan.macs == 3668`；数值复核 `max_abs_err=0` |
| T5 兼容性 | 别名 `max_macs/max_weight_bytes/mode`、`samples[].x/adapter_name`、`POST /score`；省略预算 | 均 200 |
| T6 字节额度（拒绝） | 强制 `strategy=fused`，`weight_bytes_budget=1024 < 所需 1536` | HTTP 400 `WEIGHT_BYTES_BUDGET_TOO_SMALL_FOR_FUSED`；消息给出 `1,536` 字节需求、原因与 lowrank 替代核算 |
| T7 字节额度（回退） | auto + 字节上限 1024 | 200；三组全部 `lowrank`；`weight_bytes_peak=0`；数值一致 |
| T8 字节边界 | 单组 16 条 assembly（r=4）：上限 `1536` 与 `1535` | `1536`（含等号）→ 选 fused，MAC=3840（< lowrank 5504），峰值 1536；`1535`（差 1）→ 回退 lowrank，MAC=5504，峰值 0；两路数值均 `max_abs_err=0` |
| T9 错误输入 | 未知适配器；特征长度 31；特征含 NaN | 分别 404 `ADAPTER_NOT_FOUND`（修复 `pin()` 后不再 500）、400 `FEATURE_INVALID`、400 `FEATURE_INVALID` |
| T10 换版/换秩 | `line_assembly` 替换为 r=6（A `(32,6)`、B `(6,6)`）；版本历史；秩不匹配替换 | 替换 200 得 `v2`；`/adapters/...` 版本含 `v1,v2`；新批使用 v2 且数值一致（MAC 2100）；`A(32,3)+B(5,6)` 秩矛盾 → 400 `WEIGHT_SHAPE_MISMATCH` |
| T11 并发交错压测 | 8 线程 × 8 批 = 64 个 HTTP 混批（每批 24 条、含 assembly+packaging），同时另一线程持续换版 7 次（秩 5/3/9/4/6/2/7/1…） | 64/64 返回 200；每批按响应版号从本地保留的对应版权重重算，**64/64 `max_abs_err=0`**；响应中出现 v2–v9 共 8 个 assembly 版号；MAC/字节台账逐批与规划一致 |
| T12 确定性换版交错 | 进程内大矩阵 `d=1024,c=128,r=32,n=4096` fused（主乘 536,870,912 MAC）；组开始回调后、组结束前替换为 `v2(r=16)` | 替换时工作线程仍存活、替换时刻早于组结束时刻；旧批结果与受理时 v1 参考 `max_abs_err=0`、`macs=541,065,216` 与规划精确相等；当前版=v2 且 v1 快照保留；换秩后新批（r=16）与 v2 参考 `max_abs_err=0`、MAC=10,485,760 |
| T13 示例客户端 | 用系统 `/usr/bin/python3`（无 numpy/fastapi）运行 `examples/client.py` 与 `--budget-demo` | 退出 0，输出 `CLIENT_OK infer` / `CLIENT_OK budget`；两项额度演示的 400/回退行为符合预期 |
| T14 容器交付物静态核对 | 解析 `docker-compose.yml`、检查 Dockerfile、requirements | Compose 含 `qc-lora-infer`、`8000:8000`、build、healthcheck；Dockerfile 基于 `python:3.11-slim` 且启动 `uvicorn app.api:app`；依赖清单含 numpy/fastapi/uvicorn 精确版本 |

## 2. 样例请求实测（`examples/sample_request.json`，19 条 / 3 线）

干净 v1 服务上的真实核算（`reports/demo_infer_response.json`）：

| 组 | n | r | auto 选择 | MAC（= m×k×n 逐项） | 额外完整权重峰值 |
| --- | --- | --- | --- | --- | --- |
| line_assembly | 10 | 4 | fused | `32·4·6 + 10·32·6 = 768 + 1920 = 2688` | 1536 B |
| line_packaging | 6 | 8 | fused | `32·8·6 + 6·32·6 = 1536 + 1152 = 2688` | 1536 B |
| line_rework | 3 | 2 | lowrank | `3·32·6 + 3·32·2 + 3·2·6 = 576+192+36 = 804` | 0 B |
| 整批 | 19 | — | 混合 | **6180**（7 次 GEMM） | **1536 B**（批峰值，非求和） |

服务端计时约 0.34 ms（含三次组计算，本机空闲）；`usage.mac_within_budget=true`、
`weight_bytes_within_budget=true`。

## 3. 走查脚本实测（`examples/api_example.sh`）

在 8000 端口常驻服务上完整执行，退出码 0，末尾打印 `API_EXAMPLE_OK`
（完整输出 `reports/api_example_transcript.log`）：

1. `GET /health` 返回 W `[32,6] float64` 与三条线 v1；
2. `POST /infer` 用 `sample_request.json` 返回 19 条原序 logits 与上表核算；
3. `client.py --replace-demo` 显式版号 `demo-r5`（秩 5）替换 assembly，随后 4 条
   新批返回 `versions={"line_assembly":"demo-r5"}`、lowrank MAC=1528
   （`4·32·6 + 4·32·5 + 4·5·6 = 768+640+120`）；
4. `client.py --budget-demo`：`mac_budget=1` → HTTP 400 `BUDGET_INFEASIBLE`；
   强制 fused + 1024 字节 → HTTP 400 且原因含 1,536；auto + 1024 → HTTP 200、
   三组全 lowrank、峰值 0。

## 4. 修复过程中发现并已修复的问题（首轮 158/163 → 最终 247/247）

1. `WeightRegistry.pin()` 对未知适配器名直接下标访问，抛 `KeyError` → 裸 500；
   已改为抛出 `AdapterNotFound`（HTTP 404），T9a 复测通过。
2. 强制 fused 且字节不足的拒因中，lowrank 替代 MAC 合计误算为 0（分支未填充
   `group_plans`）；已改为直接由各组规格计算，现给出正确替代值（样例批 7,600 /
   换版后 8,360 等，均与公式一致）。
3. 新增全局 `Exception` 处理，未预期错误返回结构化 500 并写堆栈到服务日志。
4. 自测断言自身的两处格式问题（千分位 `1,920/1,536` 与 `details.reason` 字段位置）
   已修正；T11 并发强度由 36 批/3 次换版加强为 64 批/7 次换版。

## 5. 版本隔离（quarantine）功能实测（2026-12-08 增补）

需求闭环：抽检确认某版 LoRA 误判 → 管理 API 按产线 + 版号隔离 → 新批评分前整批
拒绝；隔离先于整批结果确认时，已取权重/已算部分分数的批次也不给 logits；失败响应
列出受影响产线、版号与本批实际 MAC；换未隔离版恢复；重送隔离版换版仍拒；未用
隔离版的批次按原规则评分。实现见 `app/weights.py`（隔离表/守卫）、`app/errors.py`
（`AdapterVersionQuarantined`，HTTP 409）、`app/api.py`（双闸门 + 管理路由）、
`examples/client.py --quarantine-demo`。

### 5.1 自测新增检查（T13c、T15a–o、T16、T17，共 40 项，全部 PASS）

| 组 | 检查内容 | 关键实测 |
| --- | --- | --- |
| T13c | 系统 `/usr/bin/python3`（无第三方包）运行 `client.py --quarantine-demo` | 退出 0，输出 `QUARANTINE_DEMO_OK`；Q0–Q10 全部分支符合预期；同服务重复运行仍 OK（演示自带 release→activate 重入清理） |
| T15a–o | HTTP 隔离生命周期（专用线 `line_qc_iso`，版号带时间戳+pid 唯一，可对常驻服务重复跑） | 登记坏版 `bad-<tag>`(r=2) → `POST /admin/quarantine`（中文 reason/operator）200；`GET /admin/quarantine`、`/health.quarantine`、适配器 `quarantined_versions` 均可见且 `is_current=true`；隔离线批 409 `ADAPTER_VERSION_QUARANTINED`，`stage=admission`、`affected=[{line_qc_iso,bad}]`、`macs_consumed=0`、响应无 `logits`；与 packaging 的混批 409 且 affected 仅隔离目标；干净 packaging 批 200 且数值 `max_abs_err=0`；换 `safe-<tag>`(r=3) 后新批 200、版号切换、数值 `max_abs_err=0`、MAC=1530；重送隔离版换版（合法零权重）409 `QUARANTINED_VERSION_REPLACE_BLOCKED` 且当前版仍 safe；隔离不存在版号 404；路径式 `.../versions/{v}/isolate` 幂等 200；`/admin/quarantine/release` 后 activate 旧 bad 版 200、评分 200 数值一致；路径式 release 200；产线作用域别名 `POST /admin/adapters/{name}/quarantine`（体带 version，回显 `is_current=true`）与 `/unquarantine` 均 200 |
| T16a–f | **确定性“隔离 × 混批执行”交错**（进程内 `handle_infer`，monkeypatch 执行器在第一组 `group_start` 回调中隔离 `slow_line@v1` 并把该线 replace 为 `v2(r=8)`） | 混批 = slow 512 条 `d=256,c=64,r=16`（auto 选 fused）+ fast 8 条 `r=2`（lowrank）。批次执行完 5 次 GEMM 后被**结果确认闸门**拒绝：`stage=completion`、`affected=[{slow_line,v1}]`、**`macs_consumed=8,786,944` 与执行器 `MacLedger` 台账及 `macs_planned` 三者精确相等**；被丢弃 logits 形状 `(520,64)` 且全部有限（证明分数确已算出但未进入响应）；注册表当前版已是 v2 且 v1 仍在隔离表；恢复批改用 v2 → 200，与 `X2@((A2@B2)+W)` 参考 `max_abs_err=2.22e-15`、MAC=303,104；另隔离 `fast@v1` 后混批在**受理闸门**被拒，`stage=admission`、`affected=[{fast_line,v1}]`、`macs_consumed=0` |
| T17a–d | HTTP 并发交错不变量压测：专用线 `line_qc_race` 登记 r=96、版号 `race-<tag>`；8 线程 × 3 轮共 24 个 `n=2048,d=32` 强制 lowrank 大批（单批规划约 7.9M MAC、请求体约 1.3MB）；启动 0.1s 后主线程发一次隔离 | 隔离请求 200；24/24 响应满足不变量 `invariant_bad=0`：200 批逐批按 `race-v1` 独立参考重算全部通过（三轮实测 200 计数分别为 5/9/6，数值复核 0 误差级），409 批 code/affected/整数 `macs_consumed`/无 logits 全部正确，观察到的 409 阶段集合随调度在 `['admission']` 与 `['admission','completion']` 间变化（首轮扩展运行同时命中两阶段）；隔离后新批稳定 409 且 `macs_consumed=0` |

产物样例：

- `reports/quarantine_reject_response.json`：对 8001 服务实测的受理阶段 409 响应
  （`stage=admission`，`macs_consumed=0`，`affected` 为 `line_qc_race@race-...`）；
- `reports/quarantine_interleave_reject_response.json`：T16 同构的完成阶段
  错误响应体（`stage=completion`，`macs_consumed=8786944`）；
- `reports/api_example_transcript.log` 第 [5/5] 步：`client.py --quarantine-demo`
  Q0–Q10 完整中文输出（隔离、Q4/Q5 两种拒绝、Q6 干净批、Q7/Q8 换版恢复、
  Q9 重送隔离版被拒、Q10 激活隔离版被拒），末尾 `QUARANTINE_DEMO_OK` 与
  `API_EXAMPLE_OK`。

### 5.2 与既有语义的一致性

- 隔离闸门不改变预算/数值链路：基线 T2–T14 全部 247 项在扩展后仍全绿
  （最终自动模式 287/287 中包含原 247 项、T13a/b 与新增 40 项）。
- 隔离状态与换版一样受同一把 `threading.RLock` 保护、只存进程内存；隔离写入
  不获取任何推理锁、不等待在途线程，满足“立即生效、无需等待在途推理”。
- 拒绝响应沿用既有 `QcError` → 统一异常处理器结构
  `{"ok": false, "error": {"code", "message", "details"}}`，新增 code
  `ADAPTER_VERSION_QUARANTINED`（HTTP 409），不破坏既有客户端对 400/404/409
  的处理。

### 5.3 验证命令与结果汇总（2026-12-08 本机）

| 命令 | 结果 |
| --- | --- |
| `python3 -m compileall -q app scripts/selfcheck.py` | 通过 |
| `/usr/bin/python3 -m py_compile examples/client.py`（系统 3.11） | 通过 |
| `bash -n examples/api_example.sh scripts/docker_entrypoint.sh` | 通过 |
| `python3 scripts/selfcheck.py`（自动拉起 18080） | **287/287 PASS，约 4.0s，退出 0** |
| `python3 scripts/selfcheck.py --base-url http://127.0.0.1:8001`（全新常驻服务） | **287/287 PASS，约 2.8s，退出 0** |
| `BASE_URL=http://127.0.0.1:8000 bash examples/api_example.sh`（全新服务，最终代码） | 退出 0，5 步全过，`API_EXAMPLE_OK`；第 2 步 sample 批复现 19 条 / MAC 6180 / 三线上 v1（2688+2688+804），第 5 步 `QUARANTINE_DEMO_OK` |
| `docker compose config` / `docker compose up` | **未能执行**：沙箱无 docker/compose 二进制与 socket、无 root、用户命名空间被禁（`unshare -Urn` Operation not permitted）；已用容器同款 uvicorn 命令与环境变量在 8000/8001 端口完成等价端到端验证 |

## 6. 未覆盖 / 受限项

- 本沙箱无 Docker 二进制与守护进程、无 root/sudo、用户命名空间不可用，**未实际执行
  `docker compose up --build`**；容器相关仅完成 YAML 解析、Dockerfile/脚本语法与
  启动命令一致性核对，并以容器内完全相同的 uvicorn 启动命令 + 相同环境变量在本机
  8000/8001 端口完成 287/287 两模式自测与全新服务上的五步走查。建议在有 Docker 的环境执行
  `docker compose up --build` 后运行 `bash examples/api_example.sh` 做最终验收
  （新功能无新依赖、无新挂载，compose/Dockerfile 无需改动）。
- 未做真实模型精度评估（权重为确定性随机样例）；未做压测/性能基准与鉴权。
- 隔离为单进程内存状态，无持久化与多副本共享；完成闸门语义为“执行完再丢弃”，
  交错命中时已消耗的 MAC 如实计入失败响应（详见 README 第 7 节第 6 条）。
