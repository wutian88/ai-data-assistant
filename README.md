# AI Data Assistant

[![Offline regression](https://github.com/wutian88/ai-data-assistant/actions/workflows/ci.yml/badge.svg)](https://github.com/wutian88/ai-data-assistant/actions/workflows/ci.yml)

## 1. Project Overview

AI data assistant backend prototype with FastAPI, LangGraph, MCP, RAG and safe SQL querying, including auth, observability, regression tests and Docker deployment.

这是一个用于求职展示的 **portfolio project**：用户用自然语言查询合成电商数据，或检索公司政策知识库。重点展示从 HTTP 接口、工具权限控制到测试和部署的完整后端链路。

- **业务数据问答**：SQLite 中有 1,000 位用户、200 种商品、10,000 笔订单，支持城市分布、订单时间窗口和商品统计。
- **政策知识问答**：从版本化 Markdown 文档生成知识库，回答退款、配送、会员、支付和商品规则，并返回来源。
- **轻量展示**：Streamlit 通过 HTTP 调用 FastAPI，展示路由、来源、Request ID、Token 和耗时。
- **可验证的工程行为**：离线 pytest、8 模块 regression、GitHub Actions 工作流以及 Docker SQL/RAG 实际链路验证。

当前数据和政策都是合成演示资料；项目定位是后端原型，不用于真实退款审批或支付操作。聊天模型为 `qwen3.7-flash-2026-07-15`，Embedding 为 `text-embedding-v4`，使用 DashScope 服务。

## 2. Features

| 能力 | 实现 |
| --- | --- |
| API | FastAPI 请求校验、Swagger、liveness/readiness |
| 路由 | LangGraph 将问题分为 `sql`、`rag`、`fallback` |
| 工具协议 | 唯一正式 MCP stdio Server，提供 `business_query` 和 `knowledge_query` |
| RAG ingestion | Markdown → 分块 → Embedding → Milvus Lite，带来源元数据和成功 marker |
| SQL | SELECT-only、表/列白名单、AST 校验、只读连接、行数和超时限制、审计 |
| 用户隔离 | API Key、Session Key、thread ownership、SQLite checkpoint |
| 可观测性 | Request ID、路由、错误码、Token usage、请求/节点耗时 |
| 展示与验证 | 独立 Streamlit UI、离线 CI、工程回归、手动模型评测、Docker |

## 3. Architecture

```mermaid
flowchart TD
    UI[Streamlit] -->|HTTP POST /ask| API[FastAPI]
    Client[API Client] --> API
    API --> Auth[API Key / Rate Limit / Concurrency]
    Auth --> Graph[LangGraph Router]
    Graph -->|rag / sql| MCPClient[MCP Client]
    Graph -->|fallback| Fallback[澄清提示]
    MCPClient -->|stdio subprocess| MCP[app.mcp.server]
    MCP -->|knowledge_query| RAG[RAG Service]
    MCP -->|business_query| SQL[SQL Agent]
    RAG --> Milvus[Milvus Lite / knowledge]
    SQL --> SafeSQL[Safe SQL Tools]
    SafeSQL --> DB[(SQLite shop.db)]
    Graph --> Chat[DashScope Chat Model]
    RAG --> Chat
    SQL --> Chat
    RAG --> Embed[DashScope Embedding]
    Docs[Markdown Documents] --> Ingest[Knowledge Initialization]
    Ingest --> Embed
    Ingest --> Milvus
    API -->|/threads endpoints| Session[Session Key / Thread Ownership]
    Session --> SessionGraph[Same Workflow with Checkpointer]
    SessionGraph --> Graph
    SessionGraph --> Checkpoint[(SQLite Checkpoint)]
    Session --> Owners[(SQLite Thread Owners)]
```

Streamlit 不 import 后端 workflow 或 service。FastAPI 使用 `app.main:app`；MCP Client 使用同一解释器启动 `python -m app.mcp.server`。MCP 是 stdio 子进程，不单独暴露 HTTP 端口。Session 使用相同 workflow 定义，额外编译带 SQLite checkpointer 的实例。

## 4. Request Flow

1. 客户端提交 `{"question": "..."}`；HTTP middleware 先生成 `request_id` 并记录请求上下文。
2. FastAPI 接口校验问题、鉴权、限流并获取并发槽位；将该 `request_id` 传入 Graph state，响应头也返回 `X-Request-ID`。
3. Router 分类；SQL/RAG 节点通过 MCP 调用对应工具，`fallback` 返回澄清提示。
4. 后端返回答案、来源、错误码、可观测 Token 和耗时。
5. Session 接口在读取或执行 Graph **之前**检查 thread 归属，并持久化状态。

| 接口 | 凭证 | 行为 |
| --- | --- | --- |
| `GET /health/live` | 无 | 检查 Web 进程存活 |
| `GET /health/ready` | 无 | 检查 SQLite 可读、模型凭证配置存在 |
| `POST /ask` | `X-API-Key`；SQL 分支另需有效 `X-Session-Key` | 单次问答，不保存 Session checkpoint |
| `POST /ask/stream` | `X-API-Key`；SQL 分支另需有效 `X-Session-Key` | SSE 阶段状态和最终答案分块，不保存 Session checkpoint |
| `POST /threads` | 两种 Key | 创建用户所属 thread，返回 201 |
| `GET /threads/{thread_id}` | 两种 Key | 读取该用户最新 thread 状态 |
| `POST /threads/{thread_id}/ask` | 两种 Key | 执行隔离问答并写入 checkpoint |
| `GET /rate-limit-test` | `X-API-Key` | 限流验证接口 |

问题去掉首尾空白后不能为空，最长 1,000 字符。鉴权失败返回 401；未知 thread 或其他用户的 thread 返回 404；限流/并发槽位不足返回 429。业务失败也可能以 HTTP 200 返回 `error` 和 `error_code`，客户端应同时检查。

`/ask` 与 `/ask/stream` 的 RAG 分支可以不带 Session Key，但仍需应用 API Key。SQL 分支统一要求服务端可解析的身份，包括仅查询公共 `products` 表的 HTTP 请求；缺少 Session Key 时，SQL 节点返回 `SQL_IDENTITY_REQUIRED`（`/ask` 为 JSON 业务错误，SSE 为流内 `error` 事件）。显式提供无效 Session Key 会在进入图之前返回 401，Session 凭证配置缺失或重复时返回 503。`/threads` 接口始终要求两种 Key，并检查 thread 归属。

## 5. RAG Pipeline

知识输入位于 `data/knowledge/`，随源码版本管理：

| 文件 | 展示来源 |
| --- | --- |
| `refund_policy.md` | 售后规则 |
| `shipping_policy.md` | 物流规则 |
| `membership.md` | 会员规则 |
| `payment.md` | 支付规则 |
| `product_policy.md` | 商品规则 |

`python -m scripts.init_knowledge` 读取所有非空 Markdown，按中文标点和段落进行 recursive character splitting：`chunk_size=500`、`chunk_overlap=80`，以字符数计量。每个 chunk 保存 `source`、`source_path`、`chunk_index`；来源名优先使用一级标题。当前 5 份短文档生成 5 个 chunk；文档增长后可生成更多分块。

- 保留 `text-embedding-v4`、Milvus Lite `knowledge` collection、`FLAT` 索引、`COSINE` 距离和 Top-3 检索。
- Fingerprint 包含文档内容/相对路径、分块参数、Embedding 模型及 collection/index 配置。
- 只有 marker 的版本、fingerprint、chunk 数量与实际 collection 行数均一致时，才跳过初始化。
- 先校验全部输入，再重建 `knowledge` collection；写入完成并核对行数后原子发布 marker。失败不会留下成功 marker。
- 输入文档来自源码目录；运行库和 marker 位于 `APP_DATA_DIR`。Docker 中分别是 `/app/data/knowledge/` 与 `/data/`。

检索材料与系统指令分开传给模型，答案返回有意义的来源。退款资料规定：**签收后 7 天内申请退款，审核通过后 3 个工作日内原路退回**；资料没有承诺审核耗时。

## 6. Safe SQL Agent

Agent 只能使用授权的表列表、schema 和 `safe_sql_query` 工具；权限由代码验证，不能靠 Prompt 放宽。

| 表 | 授权字段 | 演示数量 |
| --- | --- | --- |
| `users` | `id, name, city, created_at` | 1,000 |
| `products` | `id, name, price, category` | 200 |
| `orders` | `id, user_id, product_id, quantity, status, created_at` | 10,000 |

执行前进行单条 SELECT、查询作用域、表和列白名单检查；拒绝写操作、多语句、`SELECT *`、CTE、子查询、UNION 等未支持的语法。允许受控的单层 SELECT、显式 JOIN、聚合和日期分组；最多返回 100 行，SQLite 只读连接配合 progress handler 将执行时间限制为 2 秒。表列表/schema 也只返回授权元数据，`demo_metadata` 不对 Agent 开放。

数据通过 `python -m scripts.init_demo_db` 自动生成，固定 `seed=42` 和观察日 **2026-10-01**，使用合成用户名称。数据库内保存版本、种子、时间口径和 fingerprint，便于复现及评测核对。

统计口径：

- “最近 30 天”包含观察日：`2026-09-02 <= created_at < 2026-10-02`，不随系统日期变化。
- 订单笔数默认包含全部状态；只有问题明确要求时才筛选状态。
- 销量和金额默认排除 `cancelled`；用户明确指定的状态口径优先。
- 金额是 `quantity × 当前 products.price` 的估算，**不是历史成交金额**。

正常初始化不覆盖已有数据库。已有精确匹配的旧 4 用户/3 商品/5 订单演示库，可显式使用 `--upgrade-demo`：脚本验证完整旧数据，保留经校验的 SQLite 备份并在事务内升级；修改过的旧库和未知数据库会被拒绝，不会自动替换。

SQL 审计记录执行状态（success、blocked、timeout、failed）与 SQL 文本。未设置 `APP_AUDIT_LOG_PATH` 时，日志默认写入当前工作目录的 `sql_audit.log`。仓库的 Compose 配置将路径指定为 `/data/sql_audit.log`，日志随 `/data` 数据卷持久化。Git 忽略该日志，离线测试将输出重定向到临时目录。

## 7. Security

| 控制 | 范围与边界 |
| --- | --- |
| 应用鉴权 | 受保护接口要求 `X-API-Key`，服务端使用 `secrets.compare_digest` 做常量时间比较 |
| Session 身份 | `X-Session-Key` 映射两个固定演示用户，不接受客户端传入的用户身份 |
| Thread 隔离 | 服务端生成 `thread_id`；访问前核对所有者，避免跨用户读取/执行 |
| 并发 | 进程内 semaphore；同一 thread 还有写锁 |
| Rate Limit | 按应用 API Key 的哈希分桶，不直接以真实 Key 作为字典键 |
| SQL 权限 | 工具级 AST/allowlist/只读/行数/超时检查；原始 AST 校验后由服务端按绑定参数注入 `users.id`、`orders.user_id` 归属条件，仅覆盖这两张表，不是通用租户权限 |
| RAG 防护 | 将检索资料作为数据处理，测试覆盖已知注入场景 |
| 配置保护 | 根目录 `.env` 及运行数据库不提交，也不复制进镜像 |

Streamlit 从环境变量或根 `.env` 读取 Key，也可使用密码输入框；不把凭证写入请求 URL。保存和展示响应前会脱敏，不展示可能含凭证的网络异常字符串；客户端不会自动重发整个 HTTP 请求。服务端仅在模型调用层对可重试的暂时性错误做有限重试：默认端到端 90 秒、单次模型调用 20 秒、最多 2 次尝试（含首次，即最多重试 1 次），SDK 内置重试关闭；MCP 与 SQL 不重试。

## 8. Observability

`/ask` 保留以下字段，Session 响应另包含 `thread_id` 和汇总 usage：

| 字段 | 含义 |
| --- | --- |
| `request_id` | HTTP、Graph 与日志关联；响应头也提供 `X-Request-ID` |
| `route` | `sql` / `rag` / `fallback` |
| `answer`, `sources` | 答案及检索来源 |
| `error`, `error_code` | 业务失败信息和稳定错误码 |
| `total_cost` | **后端耗时，单位秒；不是金额** |
| `router_tokens` | Router 返回的 input/output/total/reasoning usage |
| `service_tokens` | RAG 或 SQL 服务可观测的 LLM usage |
| `observed_request_tokens` | 可完整汇总时的 Router + service usage；fallback 使用 Router usage |

缺失 usage 保持 `null`，UI 显示“未知”，不把未知值记为 0。这些是可观测的聊天模型 Token，**不是完整账单**，不包含无法取得的 Embedding Token。日志记录路由、状态、错误码及请求/节点计时；UI 同时展示客户端 HTTP 耗时与后端耗时。

## 9. Testing

安装开发依赖后，在项目根目录执行，无需真实 `.env` 或模型 Key：

```sh
python -m pytest tests
python -m scripts.run_regression
```

pytest 和 regression 使用测试专用隔离：无效测试凭证、项目外临时 SQLite 数据、隔离的模型、HTTP 与检索测试组件、socket/DNS guard；阻止读取私有根 `.env`，RAG 回归不启动 Milvus。测试保护不进入正常业务启动链路。原 8 个 regression 模块继续通过 subprocess 执行，pytest 包含这 8 个包装用例。

### 增强版验收（2026-12-24）

当前增强版的验证基线为 [a7efe48](https://github.com/wutian88/ai-data-assistant/commit/a7efe48554f74409df87aebae5f63cd6bb538d68)。本地 pytest 通过 **173 项**，另有 2 条依赖弃用警告。独立运行八模块回归通过 **8/8**，对应包装用例已包含在 173 项中。[GitHub Actions 运行记录](https://github.com/wutian88/ai-data-assistant/actions/runs/51541199194) 显示离线测试和 Docker 构建均通过。该流程不推送镜像，也不自动部署。容器启动验证及限制见第 15 节。

### 历史验收记录（2026-10-02）

下表中的 96 项对应 10 月 2 日版本。后续两次验收分别通过 125 项和 138 项。各版本单独计数，独立运行的 8 个模块也不重复计入 pytest 总数。

| 检查 | 实际结果 |
| --- | --- |
| Windows Python 3.13 pytest | 96 passed，27.50 秒 |
| Linux Python 3.13 pytest | 96 passed，28.10 秒；容器断网、仓库只读 |
| 8 模块 regression | Windows / Linux 均 8/8 PASS |
| Streamlit UI 离线 AppTest | 18 个用例通过，覆盖输入、显示、鉴权、限流、超时、异常响应及状态清理 |
| SQL 实际 HTTP | 用户数 1,000；北京用户 116；最近 30 天订单 3,371，`route=sql` |
| RAG 实际 HTTP | `route=rag`，退款回答正常，来源包含“售后规则” |
| Retriever | 实际返回 3 条文档，包含售后规则/商品规则/支付规则 |
| Streamlit → FastAPI | 实际 AppTest 提交 SQL/RAG 问题成功；本机 UI 服务健康 |
| Docker | Compose config/build/up、healthy、liveness/readiness 通过 |

96 是 pytest 用例数量，不是所有原脚本内部断言的总数，也不是模型正确率。

### 历史验证记录（2026-10-15）

行级权限与有限重试合并前，SSE 与命名兼容改造后，本地 `python -B -m pytest -q -p no:cacheprovider` 为 **125 passed, 2 warnings in 51.31s**，独立八模块回归 8/8 通过。该次 125 项包含原有 97 项、13 项 SSE 检查及 15 项命名兼容检查；8 个回归包装已包含在总数中。两个警告来自现有依赖弃用提示。真实模型评测未运行；本机 SSE 验证使用禁止外网访问的离线工作流。此数字是当时的历史结果，不是当前 main 的总数。

### 行级权限与有限重试功能验收（2026-10-21）

快进合并到 `main` 的验收提交为 `6130e401ec623102bc7af1ec552ec62011e03062`。该提交上的本地 pytest 为 **138 passed, 2 warnings in 49.25s**（在此前 125 项上新增 13 项）；独立八模块回归 8/8 通过，`git diff --check` 通过。GitHub Actions [run #6](https://github.com/wutian88/ai-data-assistant/actions/runs/39533548061) 对应此功能验收提交并成功。该记录仅对应上述提交。

GitHub Actions 在 push、pull request 或手动触发时使用 Python 3.13，分别执行依赖安装、pytest、8 模块 regression；checkout/setup-python 固定版本 SHA，权限为 `contents: read`。2026-10-15 将 SSE 与命名兼容改造快进推送到 `main` 后，远程 `Offline regression` 已成功完成；远程状态仍以工作流运行页面和上方 badge 为准。历史本地验证记录不能代替远程执行结果。

`tests/manual/` 和 `evals/` 不由默认 pytest 收集。模型效果评测需要真实服务，可能产生费用，单独手动运行：

```sh
python -m evals.router
python -m evals.rag_retrieval
python -m evals.rag_answers
python -m evals.sql_answers
```

输入位于 `evals/datasets/`，新报告写入 Git 忽略的 `evals/reports/`。SQL 数据集有 16 个 gold SQL 案例，已验证标注 SQL 的安全执行和实际结果；**这不等于 SQL Agent 的 16 题回答评分**。模型答案保留人工判断字段，不将关键词命中当作完整质量结论。`evals/examples/` 是旧 4 用户/5 订单数据的历史输出，不代表本次评测结果。

本次离线开发没有调用付费模型；真实评测状态、题集条数和后续命令见 [评测说明](docs/evaluation.md)。

### SSE 状态与答案分块

`POST /ask/stream` 复用 `/ask` 的请求校验、`X-API-Key`、滑动窗口限流与并发保护；原 `/ask` 继续一次性返回 JSON。鉴权或超限在流开始前返回 HTTP 401 / 429。流开始后，节点失败用 `error` 事件表达，不再发送答案或 `done`。

这是**阶段状态加最终答案分块推送**：使用图的节点更新发送状态，图完整运行成功后，再按最多 80 个字符分块发送答案。它不是模型 token 级流式，也不能缩短模型生成首个答案的等待时间。SQL、JSON 工具参数完整校验后执行，不向客户端发送它们的生成过程。

每个事件以空行结束，`data` 是单行 JSON，文本内的换行会转义。事件顺序：

```text
event: status
data: {"stage":"routing"}

event: status
data: {"stage":"retrieving"}

event: delta
data: {"text":"最终答案的一个片段"}

event: done
data: {"status":"completed","request_id":"...","route":"rag","sources":[],"usage":{"total_tokens":null}}

```

SQL 分支的第二个状态为 `querying`；fallback 没有检索/查询状态。`done.usage` 还含观测到的输入、输出和 reasoning Token，缺失的 Token 数为 `null`。失败终止事件为：

```text
event: error
data: {"error_code":"MCP_TIMEOUT","request_id":"..."}

```

响应存活期间保留并发名额。客户端断开会取消图消费、关闭迭代器，并由原并发依赖的 `finally` 释放名额；这不保证厂商立即停止计算或计费。日志分别记录连接、首个 status、首个 delta 和结束时间，不记录明文凭据。当前保护仍仅单进程有效。

`answer_events` 已通过 `asyncio.timeout` 对图计算和 SSE 迭代施加应用等待预算，由 `END_TO_END_TIMEOUT_SECONDS` 配置，默认 90 秒；超时以 `END_TO_END_TIMEOUT` 错误事件结束。该预算不能等同于每次网络发送、屏蔽取消的清理过程或上游实际计算的硬截止时间。当前没有单独设置每次 `send` 和 shield 清理的超时；慢客户端、代理和真实 MCP 子进程取消边界尚未专项实测，仍可能延长名额占用。MCP 工具调用的 45 秒超时不能代替这些发送与清理限制。`/threads` 暂无流式接口，Streamlit 仍使用 `/ask`，本轮演示通过 curl。

零模型费用的本机演示（假凭据、临时数据、阻断外部网络；服务默认 60 秒后退出）：

```sh
python -m tests.manual.sse_offline_demo --port 8765
```

在另一个终端执行：

```sh
curl -N -H "Content-Type: application/json" -H "X-API-Key: offline-app-key" --data '{"question":"demo"}' http://127.0.0.1:8765/ask/stream
```

PowerShell 使用 `curl.exe`。真实服务改用自己的地址和凭据，调用可能产生模型费用。本轮只验证直接访问的本机 HTTP，不声称经过 Nginx 等代理验证或完成生产压测。`X-Accel-Buffering: no` 是响应提示，不能替代代理配置与实测。验证记录见 [SSE 验证](docs/sse_validation.md)。

## 10. Docker

完整后端优先使用 Docker Desktop 的 Linux 容器。先按下一节填写根 `.env`，再在项目根目录执行：

```sh
docker compose config --quiet
docker compose build
docker compose up -d
docker compose ps
```

服务地址：`http://localhost:8000`；Swagger：`http://localhost:8000/docs`。Compose 按顺序初始化 SQL、初始化知识库，然后启动 `app.main:app`。Docker 健康检查只调用 liveness，不调用模型。

```sh
curl http://localhost:8000/health/live
curl http://localhost:8000/health/ready
docker compose logs --tail 100 app
```

PowerShell 也可用 `Invoke-RestMethod http://localhost:8000/health/live`。预期状态分别为 `alive` 和 `ready`。

`APP_DATA_DIR=/data`，默认 Compose 项目 `ai-data-assistant` 使用 `ai-data-assistant_app-data` 卷。若迁移已有部署并更换目录，使用 `docker compose -p <原项目名> ...` 保持原项目名，从而继续连接原 Volume。普通 `docker compose down` 保留卷，带 `-v` 会删除持久化数据。

镜像只包含后端、初始化脚本和 Markdown 输入，不包含 UI、测试、评测、真实 `.env` 或运行数据库。UI 在宿主机单独运行，通过 HTTP 调用容器后端。

需要升级精确匹配的旧演示库时，先停止业务写入，显式执行一次升级，再恢复服务：

```sh
docker compose stop app
docker compose run --rm --no-deps app python -m scripts.init_demo_db --upgrade-demo
docker compose up -d
```

这是可选的旧演示数据迁移，新部署无需此步骤；普通启动不会自动升级已有库，未知数据不能用此命令替换。

## 11. Local Quick Start

使用 Python 3.13。三个依赖文件的关系：`requirements.txt` 是后端运行依赖，`requirements-ui.txt` 是独立展示层依赖，`requirements-dev.txt` 包含前两者和 pytest/本机测试依赖。只运行 UI 时无需安装后端技术栈。

PowerShell：

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements-dev.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
notepad .env
```

Linux：

```sh
python3.13 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-dev.txt
[ -f .env ] || cp .env.example .env
```

填写 `.env` 后初始化并启动后端：

```sh
python -m scripts.init_demo_db
python -m scripts.init_knowledge
python -m uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```

在另一个已激活同一虚拟环境的终端启动 UI；使用 Docker 后端时也可以采用此方式：

```sh
python -m streamlit run ui/app.py --server.address 127.0.0.1 --browser.gatherUsageStats false
```

打开 `http://127.0.0.1:8501`，侧栏确认 API Base URL、API Key 和 Session 身份（默认 `user_a`，可切换 `user_b`），输入问题后发送。根 `.env` 中需配置非空且不同的 `SESSION_USER_A_KEY`、`SESSION_USER_B_KEY`；UI 读取所选身份对应的 Key，并同时发送 `X-API-Key` 和 `X-Session-Key`。UI 当前使用 `/ask` 单次问答，缺少所选身份的 Session Key 时会在发送前提示配置错误，即使问题走 RAG 也不会发送。Thread API 仍可通过 `/docs` 单独演示。

运行后可对照文末的 [SQL 数据查询截图](docs/images/sql_demo.png) 和 [RAG 问答截图](docs/images/rag_demo.png)，查看两类回答的展示效果。

配置仅从项目根 `.env` 读取，已有进程环境变量优先：

| 配置 | 用途 |
| --- | --- |
| `DASHSCOPE_API_KEY` | 聊天模型和 Embedding 服务；完整请求/知识初始化需要真实有效凭证 |
| `APP_API_KEY` | 后端 `X-API-Key`，也供本机 UI 使用 |
| `SESSION_USER_A_KEY`, `SESSION_USER_B_KEY` | 两个非空且不同的 Session 演示凭证；新部署使用这组名称 |
| `API_BASE_URL` | UI 的后端地址，默认 `http://127.0.0.1:8000` |
| `MAX_CONCURRENT_REQUESTS` | 单进程 AI 并发上限；示例 2，代码默认 4 |
| `CONCURRENCY_WAIT_SECONDS` | 并发槽位等待时间，默认 0.2 秒 |
| `RATE_LIMIT_REQUESTS` | 每窗口应用 Key 请求上限；示例 5，代码默认 20 |
| `RATE_LIMIT_WINDOW_SECONDS` | 限流窗口，默认 60 秒 |
| `APP_DATA_DIR` | 本机默认根目录 `data/`；Compose 固定 `/data` |

本机安装保留 Windows `milvus-lite==3.2.1` 测试依赖；完整服务仍建议使用已验证的 Linux Docker 环境。离线工程测试无需知识初始化或真实凭证；知识初始化与实际 AI 问答需要外部 DashScope 服务。

## 12. Example Questions

以下 SQL 预期按当前身份的可见范围描述：`user_a` 映射 `users.id=1` / `orders.user_id=1`，`user_b` 映射对应的 `2`；`products` 为公共表。具体结果须按所选身份和当前初始化数据核对。第 9 节 2026-10-02 记录中的用户数 1,000、北京用户 116、近 30 天订单 3,371 是行级权限引入前的全库历史结果，不能作为当前 HTTP 用户的统一预期。

| 问题 | 路由 / 预期 |
| --- | --- |
| 数据库一共有多少位用户？ | SQL，仅统计当前身份可见的用户 |
| 北京用户有多少？ | SQL，仅统计当前身份可见且城市为北京的用户 |
| 最近 30 天订单量是多少？ | SQL，仅统计当前身份的订单；固定观察日 2026-10-01，包含所有订单状态 |
| 各城市用户数量分别是多少？ | SQL，对当前身份可见的用户按城市分组 |
| 排除取消订单，各类商品销量分别是多少？ | SQL，按当前身份的订单关联商品类别，统计购买件数 |
| 排除取消订单，按当前商品价格估算，订单金额最高的商品是什么？ | SQL，按当前身份的订单与公共商品价格估算，非历史成交额 |
| 公司的退款规则是什么？ | RAG，来源包含“售后规则” |
| 公司支持哪些支付方式？ | RAG，支付规则 |

可直接在 Streamlit 或 `/docs` 中发送。Streamlit 按侧栏所选身份自动附带两种 Key；Swagger 的 Authorize 中配置应用 `X-API-Key`，查询 SQL 或演示 Thread API 时还须配置所选演示身份的 `X-Session-Key`。RAG HTTP 请求可不带 Session Key，但显式提供的 Key 必须有效。创建 thread 后使用服务端返回的 ID，不能替换为其他用户的 thread。

## 13. Project Structure

```text
app/
├── main.py                         # FastAPI
├── api/sessions.py                 # Session 路由 / lifecycle
├── core/
│   ├── config.py                    # 鉴权、并发、限流配置
│   ├── paths.py                     # 根 .env / 源文档与运行数据路径
│   ├── llm.py                       # Chat / Embedding
│   ├── observability.py             # Token usage
│   └── thread_access.py             # SQLite ownership
├── workflow/{graph.py,router.py}    # LangGraph
├── services/
│   ├── knowledge.py                 # 文档、分块、fingerprint
│   ├── rag.py
│   ├── sql_agent.py
│   └── vector_store.py
└── mcp/{client.py,server.py}        # 唯一正式 MCP Server
ui/app.py                           # 独立 HTTP 展示
scripts/
├── init_demo_db.py                  # seed / 旧演示库显式升级
├── init_knowledge.py                # ingestion / marker
└── run_regression.py
tests/                              # pytest / regression / offline guards
├── regression/
├── manual/                         # 手动真实服务探测
├── bootstrap/sitecustomize.py
└── test_*.py
evals/                              # 小规模效果评测
├── datasets/
├── examples/                       # 历史输出
└── reports/                        # 生成报告，Git 忽略
data/
├── knowledge/*.md                  # 提交到 Git 的输入文档
└── 运行数据库与 marker              # Git 忽略
.github/workflows/ci.yml
Dockerfile
compose.yaml
requirements{,-ui,-dev}.txt
.env.example
README.md
```

`app/core/paths.py` 统一定义运行数据路径。以下旧 basename 为兼容已有 Volume 而保留，不依赖旧学习目录：

| 运行文件/目录 | 用途 |
| --- | --- |
| `shop.db` | 合成业务数据和数据集元信息 |
| `milvus.db` | Milvus Lite；当前运行时表现为目录 |
| `.milvus_initialized` | 已验证成功的知识 fingerprint marker |
| `thread_owners.db` | Thread ownership |
| `session_checkpoints.db` | LangGraph checkpoint |

真实 `.env`、SQLite/WAL/SHM、Milvus 数据、日志、升级备份和生成评测报告均忽略；`data/knowledge/**/*.md` 是需要提交的源资料。

### 旧部署命名兼容

新部署使用 `SESSION_USER_A_KEY` / `SESSION_USER_B_KEY`。只有两个新变量都未设置时，才整对读取旧 `DAY19_USER_A_KEY` / `DAY19_USER_B_KEY`；新变量只设置一个、为空或重复时拒绝服务，不混合新旧身份。真实 `.env` 不由这次代码修改自动重写；Compose 仍用 `env_file` 原样注入，CI 与示例配置采用新名。

新数据目录采用上表的项目名。Milvus 新名不存在而旧 `milvus_day14.db` 存在时继续原地使用旧库，marker 跟随选中的库使用 `.milvus_day14_initialized` 或 `.milvus_initialized`。线程归属库和 checkpoint 库成对选择：只有旧 `day19_thread_owners.db` / `day19_session_checkpoints.db` 存在时继续整对使用旧名；有完整新对时整对用新名，新旧都存在会记警告；新对不完整且存在旧数据时拒绝启动，需管理员确认数据布局。代码不自动删除或移动文件。上述旧字符串只保留在兼容路径、兼容测试及这段说明中。

## 14. Known Limitations

- SQLite、Milvus Lite 和当前数据规模适合单机原型；没有独立数据库服务、分布式索引或多副本协调。
- Session Key 只演示两个固定身份，未接注册、登录、JWT 或凭证轮换；checkpoint 保存最新状态，不自动组成多轮聊天历史。
- 行级权限只对 `users.id` 和 `orders.user_id` 注入服务端归属条件；`products` 等公共表不按用户过滤，也不构成通用租户权限。
- 限流和并发位于单进程内存，重启会重置，不能跨多 worker/副本共享；限流按应用 Key 而非独立 Session 用户分桶。
- `/health/ready` 只检查 SQLite 和配置存在，不实际验证 Embedding、LLM 可用性或 Milvus 检索；完整链路仍需要真实请求验收。
- SQL AST 规则采用默认拒绝，受限语法不等于完整 SQLite 沙箱；审计仍需单独考虑脱敏、权限、持久化和保留期限。
- 知识库只有 5 份合成文档，小规模评测不能代表真实业务泛化能力；指令分离不保证阻挡所有 Prompt Injection。
- 知识重建不是零停机索引切换；修改文档后应在停止业务写入的维护窗口初始化，失败时不会保留成功 marker。
- 固定日期使数据可复现，不能把“最近 30 天”解释成运行当天；当前价格估算不能冒充历史交易收入。
- Token usage 是可观测子集，缺失部分保持未知，不用于直接核对账单。
- API 与工具 metadata 使用项目名，旧配置及数据文件名保留兼容读取；核心直接依赖已固定，但未完整锁定所有传递依赖。
- CI 使用离线测试和隔离数据，不验证真实模型回答质量或供应商可用性；真实模型评测需通过 `evals/` 单独执行。
## 15. Production Hardening & Release Verification (2026-12-24)

在原 `main`（`41601377`）基础上合入并完成多轮独立审查与修复的生产化加固：

### 主要新增能力与配置

| 维度 | 核心能力 | 关键环境变量（详见 `.env.example`） |
| --- | --- | --- |
| 结构化日志与脱敏 | JSON / 文本日志切换、`ContextVar` 自动透传 `X-Request-ID`（仅接受合法值，否则生成 UUID4）、统一脱敏 Bearer/Basic/Digest/Cookie/JSON 引号键/带前缀环境变量/`sk-*`（放行 `*_tokens` 指标键，线性时间正则无 O(n²) 回溯）、`sql_audit.log` 线程安全轮转与敏感字面量脱敏（UTC + `request_id`） | `LOG_FORMAT=json`、`LOG_LEVEL=INFO`、`APP_AUDIT_LOG_PATH=/data/sql_audit.log`、`APP_AUDIT_LOG_MAX_BYTES=10485760`、`APP_AUDIT_LOG_BACKUP_COUNT=3` |
| 监控与 `/metrics` | 线程安全 `MetricsRegistry`（Counter / Gauge / Histogram），支持 Prometheus 0.0.4 与 `?format=json`（未知格式返回 `400`）；**默认 fail-closed**（`METRICS_ALLOW_UNAUTHENTICATED=false`，未配置 `METRICS_TOKEN` 返回 `503`；支持 `X-Metrics-Token` 与 `Authorization: Bearer` 常量时间 UTF-8 字节校验） | `METRICS_TOKEN`、`METRICS_ALLOW_UNAUTHENTICATED=false` |
| 重试预算与抖动 | 滑窗比例 `RetryBudget`、剩余 `deadline` 检查、`RETRY_JITTER`（严格不低于 `Retry-After`）、RFC 9110 `Retry-After` 秒数/HTTP-date 解析、排除非幂等 `409` 并识别 `httpx` 传输/超时错误 | `RETRY_BUDGET_RATIO=0.2`、`RETRY_BUDGET_WINDOW_SECONDS=60`、`RETRY_BUDGET_MIN_RETRIES=2`、`RETRY_JITTER=0.2` |
| 限流、取消与锁边界 | 支持滑窗与令牌桶（`TokenBucketLimiter` 锁内时钟/原子 `configure`/LRU+TTL 有界键，严格不超 `max_keys`）；并发 `429` 返回 `Retry-After`；SSE `answer_events` 使用 `aclosing()` 并通过 `timeout_ctx.expired()` 准确区分超时与取消，移除并发 `request.is_disconnected()` 竞争；`/threads/{id}/ask` 锁释放与回收原子化；`/rate-limit-test` 默认关闭（未启用时在限流前直接返回 `404`） | `RATE_LIMIT_ENABLED=true`、`RATE_LIMIT_MODE=sliding_window`、`RATE_LIMIT_MAX_KEYS=4096`、`RATE_LIMIT_IDLE_TTL_SECONDS=600`、`CONCURRENCY_RETRY_AFTER_SECONDS=1`、`THREAD_LOCKS_MAX_SIZE=1024`、`ENABLE_DEBUG_ENDPOINTS=false` |
| RAG 检索加固与隔离缓存 | 有界共享线程池 + 非阻塞信号量防止超时泄漏线程；可选 `score_threshold` / `metadata_filter` / 去重；`source`、正文与问题均中和带属性 XML 闭合标签及控制/零宽/bidi 字符；`ScopedTTLLRUCache`（深拷贝、`None` 与 `"anonymous"` 分离、类型化 canonical key、`st_mtime_ns + fstat` 版本指纹，命中清零 `usage` 防止重复计费）；**`rag_node -> mcp.client -> mcp.server:knowledge_query` 通过独立环境变量 `APP_RAG_CACHE_SCOPE_USER` 传递可信身份**（与 SQL 的 `APP_AUTHENTICATED_USER_ID` 分离），`user_a`/`user_b`/匿名隔离，未识别环境身份 fail-safe 禁用缓存 | `RAG_CACHE_ENABLED=true`、`RAG_CACHE_MAX_SIZE=256`、`RAG_CACHE_TTL_SECONDS=300`、`RAG_RETRIEVAL_TIMEOUT_SECONDS=10`、`RAG_SCORE_THRESHOLD`、`KB_VERSION`（可选覆盖） |
| 容器与 CI 加固 | `Dockerfile` 非 root `USER 10001:10001`、`HOME=/tmp`、`APP_DATA_DIR=/data`、无代理 `HEALTHCHECK`（`start_period=60s`）；`compose.yaml` 增加 `read_only: true`、限额 `tmpfs /tmp`（`128m,nosuid,nodev,mode=1777`）、`cap_drop: [ALL]`、`no-new-privileges:true`、`mem_limit: 1g`、`cpus: 1.0`、`json-file` 日志轮转与回环绑定；CI 增加 `concurrency`、`pip check`、`compileall`、跟踪文件与密钥扫描、`persist-credentials: false` 与无网络非 root 只读容器 import smoke | 无 |

### 旧版 root 卷原地升级提示

历史版本镜像以 `root` 运行；原地升级至 `USER 10001:10001` 前，请先备份数据卷并执行一次性属主迁移（否则会出现 `PermissionError`）：

```sh
docker compose stop app
docker run --rm -v ai-data-assistant_app-data:/data alpine chown -R 10001:10001 /data
docker compose up -d
```

若使用自定义 `-p` 项目名，请替换对应卷名。

### 实测验证结果（2026-12-24，仅合成数据与占位配置）

| 检查项 | 实际结果 |
| --- | --- |
| `python -m compileall -q app scripts tests` | exit `0` |
| `python -m pip check` | exit `0`（`No broken requirements found.`） |
| `python -m pytest tests -p no:cacheprovider -q` | **`173 passed, 2 warnings in 32.44s`**（exit `0`；2 条上游 DeprecationWarning） |
| `python -m scripts.run_regression` | **`8/8 passed`**（exit `0`） |
| `docker compose config --quiet` | exit `0`（临时占位 `.env`，校验后即删除） |
| `docker build --tag ai-data-assistant:release-verify` | exit `0`；镜像 ID `sha256:76a9a21447b1e06608b53b61458bf2c0b48e6819a26529260f518d09793b622d`（原 `ai-data-assistant:latest` `9cf941386879` 保持未改） |
| 隔离只读容器启动与健康检查 | `uid=10001(appuser)`、`DOCKER_HEALTH=healthy`、`/health/live=200`、`/health/ready=200`、`/metrics` 无令牌 `401` / 带令牌 `200`（Prometheus 与 JSON）、`/rate-limit-test=404`、JSON 日志正常且无泄密 |

### 明确实测限制

- **离线验证边界**：本轮未读取私有 `.env`，未调用真实 DashScope LLM 或 Embedding API，未执行 `scripts.init_knowledge` 连接外部服务，也未做线上真实流量压测与 P95/P99 测算。
- **隔离容器范围**：隔离容器验证使用 `scripts.init_demo_db` + `uvicorn` 和临时 `tmpfs /data`，未执行 `init_knowledge` 与 `milvus-lite` 真实写入；`mem_limit: 1g` / `cpus: 1.0` 在高并发 stdio MCP 子进程场景下须上线前实测 RSS 调整。
- **单进程内存态与 MCP 子进程局限**：`MetricsRegistry`、限流器、`RetryBudget` 与 `rag_cache` 均为单进程内存态；当前每次 `/ask`、`/ask/stream`、`/threads/{id}/ask` 通过 stdio 启动新的 `python -m app.mcp.server` 子进程，`rag_cache` 仅在同进程调用或未来改用常驻 MCP / Redis 时获得跨请求命中；独立执行 `scripts/init_knowledge.py` 无法直接清空运行中 API 进程的内存缓存，依赖 `.milvus_initialized` 指纹更新。
- **慢客户端超时边界**：`answer_events` 在 `asyncio.timeout` 覆盖 `yield` 的场景下，若客户端在 `send()` 阶段长时间阻塞，超时可能表现为任务取消；生产环境建议配合反向代理写超时与流式监控。
- **生产部署建议**：对外暴露前需接入 HTTPS/TLS 网关、真实 OAuth2/JWT/OIDC 身份系统、Redis（共享限流/缓存）、Prometheus/Grafana/Alertmanager 与集中式日志平台。

## Demo 演示示例

### SQL 数据查询

通过自然语言对合成电商业务数据进行受控 SQL 查询：

![SQL Demo](docs/images/sql_demo.png)

### 知识库 RAG 问答

检索业务规则文档并生成带来源溯源的回答：

![RAG Demo](docs/images/rag_demo.png)
