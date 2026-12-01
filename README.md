# GraphRAG 多 Agent 知识检索系统（v2.3）

面向企业级文档库的问答系统：融合**知识图谱 + 向量 + BM25** 三路召回，用 **LangGraph 多 Agent 状态机**编排，内置**证据验证与拒答**机制防幻觉，支持**多业务域隔离**，并完成**服务化、可观测性与高可用**的工程化落地。

> **一句话定位**：检索到相关内容 ≠ 能回答你的问题——用确定性规则验证证据是否足以支撑结论，不足就补召回、仍不足就**拒答**；图谱与文本冲突时按时间/来源/置信度裁决。
> **v2.3 重点**：FastAPI 服务层 · SSE 流式输出 · Prometheus 语义化指标 · Redis 分布式语义缓存 · 多 Provider 热备 · 压测数据（P95 64ms / 27 RPS）

> **企业域扩展（2026-11）**：新增企业制度域（**14 实体 / 15 关系**），并叠加**真实上市公司 PDF 语料**；评测扩至 **9 套 201 题**
> （调优 20 / 开发 20 / 验收 20 / 新语料 20 / 跨文档多跳 10 / 原域回归 15 / 真实制度 40 / 年报人事 8 / **口语版 48**）。
> 自动判分 **190/191**；跨文档多跳 10/10；**口语化提问 81% → 98%**（拒答阈值按提问分布重标定，0.55 → 0.40）。
>
> **两套语料同库隔离**：手写制度 10 篇 + 真实 PDF 7 份（344 条款块），合计 **414 块 / 2136 节点**，
> 通过 `domain` 参数按业务域过滤——隔离必须同时覆盖**三路召回 + 图谱实体**（只隔离向量层会串味）。
> **完整过程与踩坑记录**：[`docs/完整记录-2026-11-04.md`](docs/完整记录-2026-11-04.md) · 评测报告：[`reports/2026-11-04-simco-eval.md`](reports/2026-11-04-simco-eval.md)

---

## 系统架构

```
┌────────────────────────────────────────────────────────────────┐
│  客户端（Web / App / 其他服务）                                  │
└───────────────────────────┬────────────────────────────────────┘
                            │ HTTP · SSE 流式
                            ▼
┌────────────────────────────────────────────────────────────────┐
│  服务层  api.py（FastAPI）                                      │
│    POST /ask           问答                                     │
│    POST /ask/stream    SSE 流式问答（证据验证前置）               │
│    GET  /health        健康检查（依赖深度探测）                   │
│    GET  /metrics       Prometheus 指标                          │
│    GET  /docs          Swagger 接口文档                          │
│  横切：Pydantic 校验 · 超时控制 · 降级兜底 · 请求ID · 优雅关闭      │
└───────────────────────────┬────────────────────────────────────┘
                            ▼
┌────────────────────────────────────────────────────────────────┐
│  编排层  AgentOrchestratorV2 —— LangGraph 8 节点状态机           │
│    router → local/global → evidence_validator                   │
│              → answer / targeted_graph / refuse / conflict       │
└───────────────────────────┬────────────────────────────────────┘
                            ▼
┌────────────────────────────────────────────────────────────────┐
│  检索层  HybridRetriever（图谱 + 向量 + BM25 三路 → RRF k=60 + 保底配额）→ Reranker │
└──────────┬──────────────────────────────────┬──────────────────┘
           ▼                                  ▼
┌────────────────────────┐        ┌────────────────────────────┐
│ Neo4j  图数据库         │        │ Milvus 向量库               │
│ 实体关系 + 两跳邻居      │        │ document_chunks（384 维）    │
└────────────────────────┘        └────────────────────────────┘
           ▲                                  ▲
           └──────────┬───────────────────────┘
                      │
        ┌─────────────┴──────────────┐
        │  Redis 语义缓存（分布式）    │  多实例共享 · 重启不丢 · 故障自动降级
        └────────────────────────────┘
```

### LangGraph 状态机（查询链路）

```
query
  │
  ▼
router ──→ local ──→ evidence_validator ──┬─→ answer
  │          │                            ├─→ targeted_graph ─┐
  │          │ 检索失败 3 次                ├─→ refuse         │（定向补召回后
  │          └──────────→ global           └─→ conflict       │  二次判断）
  │                            │                              │
  └────────────────────────────┴──────────────────────────────┘
                          answer / refuse → END
```

---

## 核心设计

### 1. 三路混合检索 + RRF 融合 + 保底配额
- **Neo4j 图谱**：实体关系三元组（统一 `RELATES_TO` + 属性 `relation_type`），支持**两跳邻居扩展**回答依赖链类问题
- **Milvus 向量**：文档块 embedding（IVF_FLAT + COSINE 度量），负责语义相近——口语问法能对上书面条文
- **BM25**：中文按**字符二元组**切词（零分词依赖），负责精确术语——「第十五条」「净资产 50%」这类字面唯一的词，向量不敏感
- **RRF 融合**：三路分数量纲不同（余弦 / BM25 分数 / 图谱置信度），RRF 只按排名融合（`1/(k+rank)`，k=60），免疫量纲问题
- **⚠ 保底配额（关键修复）**：RRF 只看排名、不看来源。实测图谱一路返回 **90 条**、向量只有 **8 条**，
  融合后**向量被整体挤出窗口** —— 而向量是唯一携带原文的一路，它一缺席，模型就看不到证据。
  修复：**向量结果全量保留 + BM25 前 2 名保底**，不参与融合淘汰。
  （试过两版无效修法：补「向量前 2 名」——它们本就在融合结果里；补「未入选前 2 条」——第 5 名仍会丢。）
- **Reranker 精排**：只打分不截断，截断交给 token 预算

### 2. LangGraph 状态机编排
- 节点：`router → local/global → evidence_validator → answer/targeted_graph/refuse/conflict`
- **条件边强约束路由轨迹**，解决纯 ReAct 的**路由漂移**与**无限循环**
- `max_steps` + `error_count` 双保险丝；`targeted_retried` 保证补召回只做一次

### 3. 证据验证与拒答（防幻觉核心）
- **"相关" ≠ "支持结论"**：图谱返回"张三**参与**项目A"绝不推导成"**负责**项目A"
- `relation` 不匹配**只判 insufficient，绝不判 negative**（"没证据证明负责" ≠ "证明不负责"）
- 证据不足 → **定向图谱补召回**（entity + relation_type 精确查询）→ 仍不足 → **拒答**
- 冲突证据（图谱"负责" vs 文本"已不再负责"）→ **确定性裁决**（时间信号→来源→置信度），裁决不了就拒答

### 4. 工程化落地（v2.3）

| 能力 | 实现 | 说明 |
|---|---|---|
| **服务化** | FastAPI | `/ask`、`/ask/stream`、`/health`、`/metrics`、`/docs`；Pydantic 校验、超时控制、优雅关闭 |
| **健康检查** | 依赖**深度探测** | 真实执行一次查询验证可用——driver 创建成功 ≠ 认证可用（懒连接陷阱） |
| **降级链** | 重试退避 → 切备用链路 → 兜底文案 | 任何一层挂掉用户都能拿到可读响应 |
| **语义缓存** | L1 精确 + L2 语义（余弦 ≥0.92） | 支持**进程内 / Redis 分布式**切换，Redis 故障自动回退；带 `knowledge_version` 失效 |
| **可观测性** | Prometheus 指标 + Span 链路追踪 | HTTP 层 + **业务语义层**（证据状态分布、拒答率、缓存命中率） |
| **LLM 高可用** | 多 Provider 有序热备 | 主供应商故障自动切换；全部失败降级为模板生成（不返回 500） |
| **流式输出** | SSE（meta/token/refusal/done） | **证据验证前置**：避免"流到一半才发现证据不足" |

---

### 多域隔离（两套语料同库共存）

**要解决的问题**：手写制度域与真实 PDF 域主题相近（都讲「审批」「合同」「金额」），混在一张库里检索会互相挤占；
但两套语料又必须同时在线（不能来回清库）。

**做法**：
- 向量 / BM25 两路按 `doc_id` 前缀判域（`1_对外担保管理制度` → pdf，其余 → simco）
- **图谱一路必须单独处理**：图里没有 `source_chunk`，实体判不了域
  → 用「实体名出现在哪个域的块文本里」反推归属，再用文档标题兜底（实体名常是拼接出来的，如「对外担保管理制度第四条」）
  → 判定时取**域集合更小的一端**（一条边归哪个域，看它最特殊的那个端点，而不是最通用的「公司」）
- 有域过滤时 `fetch_k = top_k * 4`，先多取再过滤，避免过滤后候选不足

**踩过的坑（五层，逐层都表现为「隔离没生效」）**：
1. 只隔离向量/BM25，忘了图谱 → 答出了另一家公司的人数
2. 图里没有来源字段 → 无法判域（重灌要 400+ 次抽取，改用文本反推）
3. 拼接实体名在原文中不存在 → 加文档标题兜底
4. 通用实体「公司」两域都有 → 稀释判断（改为取更小域集合）
5. **LangGraph 只保留 `AgentState` 里声明过的字段** → 传进去的 `domains` 被静默丢弃，代码全对但行为不变

**一句话结论**：隔离的边界不是「数据放哪」，而是**每一条能到达模型的路径**——漏一条就等于没隔离。

---

### 图谱实体名的规范化（本轮新增）

**问题**：图谱节点用**实体名**做唯一键（`MERGE (e:Entity {name})`），
于是"同一个实体的不同写法"会变成两个节点 —— 而且是**静默失效**：
不报错、不告警、日志里看不出来，只表现为"检索效果不太好"。这类"**损坏得悄无声息**"
的失效是最难防的一种。

| 类型 | 例子 |
|---|---|
| 空白差异 | `"张三 "` / `" 张三"` / `"张  三"` / `"张\t三"` |
| 全半角差异 | `"Ａ项目"`（全角 A） / `"A项目"` |
| 大小写差异 | `"Python"` / `"python"` |
| 不可见字符 | `"张三\u200b"`（零宽空格，从网页复制粘贴带进来的） |

**做法**：`src/utils/entity_normalizer.py`，四步归一（顺序不能换）：

1. **NFKC** —— 全角转半角、兼容字符统一（用 stdlib，不引入新依赖）
2. **删掉所有空白** —— 实体名是短标签，内部空格不承载语义
3. **删掉不可见字符**（Unicode 类别 `Cf` / `Cc`）
4. **仅当结果是纯 ASCII 时**才做大小写归一（避免其他语言的意外映射）

三个设计要点：

- **`name` 和 `display_name` 分开存**：`name` 是规范键（用于 MERGE），
  `display_name` 保留原始写法（用于展示），用 `coalesce` 让**首次写入**的那份留下 ——
  否则展示名会随抽取顺序变，不稳定。
- **规范化后为空必须 `raise ValueError`**，不能返回空串。空串会让所有"空名字"的
  实体合并到同一个节点上 —— 那比"不合并"严重得多（数据被污染且很难还原）。
- **写入和查询都要规范化**。只在写入时做、查询用原名字，会出现
  "数据明明写进去了却查不到"这种极难排查的现象。

**它解决什么、不解决什么（划清界限）**：

| | 说明 |
|---|---|
| ✅ 解决 | **格式层面的同一性**：空白 / 全半角 / 大小写 / 不可见字符 |
| ❌ 不解决 | **语义层面的同一性**：同义实体（"张三" vs "张伟老师"）、同名实体（两个"张三"）→ 需要实体消歧，本项目未实现 |

`find_similar_candidates()` 只产出**候选报告**供人工确认，**绝不自动合并** ——
自动合并的风险是把两个真实实体错误地并成一个，数据被污染且很难还原，
比"没合并"更糟。所以这里刻意不做"看起来更聪明"的自动合并。

**⚠️ 存量数据需要迁移**：这次改动在**写入路径**上生效，所以**改动之前写进库的节点
名字是没规范化的**，规范化后的查询会命不中它们。检查工具：

```bash
python tests/check_entity_normalization.py
```

它报告三类：未规范化的节点、规范化后会撞在一起的节点、疑似同义实体候选。
演示库建议**清库重灌**（`python tests/seed_demo_data.py`）；
生产环境不能清库，需要做真正的节点重命名 + 合并迁移 —— 那是另一套工作，
脚本只**如实报告**，不假装能自动搞定。

---

## 性能实测（v2.3）

**压测环境**：locust，10 并发 × 30 秒，单 uvicorn worker，8GB 内存机器。

| 场景 | 吞吐 | P50 | P90 | P95 | P99 | 失败率 |
|---|---|---|---|---|---|---|
| 混合负载（缓存 + 完整检索） | **27 RPS** | 22 ms | 63 ms | **82 ms** | 210 ms | **0%** |
| 完整检索链路 | — | 23 ms | 69 ms | 88 ms | 240 ms | 0% |

**缓存效果**：同一问题首次 **308 ms** → 命中缓存 **9.7 ms**（约 30 倍）；Redis 版在**服务重启后仍命中**。

**启动时间优化**：45 s（联网加载模型 + 组件重复实例化）→ **22 s**（HF 离线模式 + 组件复用）。

### 一轮真实的问题定位与修复（同时带来性能收益）

用自研 **Span 链路追踪**定位到一个**导致核心功能失效**的 bug，修复前后对比：

| 指标 | 修复前 | 修复后 | 变化 |
|---|---|---|---|
| 图谱检索结果数 | **0 条**（异常被吞） | 3-6 条（含两跳） | 功能恢复 |
| 吞吐 | 20.7 RPS | **27.7 RPS** | **+34%** |
| P50 | 36 ms | **17 ms** | −53% |
| P90 | 460 ms | **49 ms** | −89% |
| P95 | 640 ms | **64 ms** | **−90%** |
| P99 | 910 ms | **110 ms** | −88% |

**根因**：`Session.run(cypher, query=query)` 与 neo4j driver 形参名冲突 → 每次调用抛 `TypeError` 并被 `except` 吞掉 → 图谱检索恒为空 → 证据永远 insufficient → **每个请求都在走"证据不足→定向补召回"的慢路径**。修一个正确性 bug 同时解决了性能问题。

---

## 迭代记录

| 版本 | 变更 |
|---|---|
| v1.0 | 关键词 Router + if-else 编排，双路检索 + RRF |
| v2.0 | LangGraph StateGraph 重构；语义缓存、Ragas 评估、链路追踪 |
| v2.1 | 修复 7 处：缓存写入时机、RRF key 坍缩、图谱检索 LIMIT 截断、补多跳扩展、LLM 兜底路由、max_steps 生效、local 失败切 global |
| v2.2 | 证据验证与拒答、定向图谱补召回、冲突裁决、缓存参数配置化、Evaluation 闭环 |
| **v2.3** | **服务化（FastAPI）· SSE 流式 · Prometheus 语义化指标 · Redis 分布式缓存 · 多 Provider 热备 · 压测与性能优化** |

### v2.3 修复清单

| 类型 | 问题 | 修复 |
|---|---|---|
| 🔴 致命 | `Session.run(..., query=query)` 参数名冲突 → **图谱检索 100% 抛异常**（核心功能从未工作） | Cypher 参数改 `$q` |
| 🔴 致命 | 无目标关系时只看"有没有检索到内容" → **无关问题答非所问** | 补证据相关性校验 |
| 🟠 严重 | 实体抽取全局删除"项目" → 抽出"C通信协议"这类错误实体 → 误拒答 | 改为**只在词尾**去宾语中心词 + 长度限制 |
| 🟠 严重 | `AgentOrchestratorV2` 重复实例化组件 → **缓存命中率统计恒为 0** + 模型重复加载 | 暴露图内组件供复用 |
| 🟠 工程 | 无 `.env` / `.env.example` → 部署必踩配置坑 | 补配置模板 |
| 🟠 工程 | Milvus collection 未加载时 `search` **静默返回空** | 启动时附加并 load |
| 🟠 工程 | 健康检查只看连接对象 → **误报 ready** | 改为依赖深度探测 |
| 🟡 优化 | HF Hub 每次联网检查 + 组件重复加载 → 启动慢 | 离线模式 + 组件复用：**45 s → 22 s** |

---

## 评测

### Ragas（脚本已就绪，完整结果未归档）

`tests/test_ragas_eval.py` 可调用 Ragas 四项指标（Faithfulness / Answer Correctness / Context Precision / Context Recall），
但**默认走简化评估**（`use_ragas=False`），且**完整 Ragas 结果没有归档**到仓库。

> **因此本 README 不给出「相对基线提升 X%」这类数字。**
> 没有归档的结果不能当结论——这条标准和本项目其他部分保持一致。

如果要补：装上 `ragas`，跑 `use_ragas=True`，把结果 JSON 落到 `reports/` 并在下面附链接。

### Evaluation 闭环
`tests/evaluation/` 走真实生产链路（Router→Retrieval→RRF→Rerank→Validator→Resolver→Answer/Refuse），13 条场景数据集覆盖正常事实/多跳/冲突裁决/证据不足拒答/知识库外/语义陷阱等，量化 **Retrieval Recall / Evidence Validation Accuracy / Refusal Accuracy / Answer Accuracy**，任何模块改动后可回归验证。

### 测试与验证脚本

**合计 129 项自动化测试与验证**（均可本地复现；其中实体名规范化相关的 63 项**不需要 Neo4j**）：

| 类别 | 数量 | 命令 |
|---|---|---|
| pytest 单元测试 | **16**（证据验证 8 / 冲突裁决 6 / 抽取 2） | `python -m pytest tests/ -v` |
| **实体名规范化** | **44**（空白/全半角/大小写/不可见字符 + 反向验证 + 幂等性） | `python tests/test_entity_normalizer.py` |
| **写入路径规范化** | **19**（两条写路径共用同一逻辑 + 反向验证） | `python tests/test_neo4j_write_normalization.py` |
| 核心逻辑回归 | 14 | `python tests/sanity_check_fixes.py` |
| 降级路径验证 | 8 | `python tests/sanity_check_fallback.py` |
| 多 Provider 热备 | 11 | `python tests/sanity_check_providers.py` |
| 服务接口自测 | 4 场景 | `python tests/api_check.py`（需服务已启动） |
| Evaluation 闭环 | 13 条场景 | `python tests/evaluation/run_evaluation.py` |

```bash
python -m pytest tests/ -q                  # 单元测试（无外部依赖，缺 API key 的用例自动 skip）
python tests/test_entity_normalizer.py      # 实体名规范化（44 项，不需要 Neo4j）
python tests/test_neo4j_write_normalization.py  # 写入路径确实用了规范化（19 项，不需要 Neo4j）
python tests/check_entity_normalization.py  # 检查存量数据是否已规范化（需要 Neo4j）
python tests/sanity_check_fixes.py          # 核心逻辑回归
python tests/sanity_check_fallback.py       # 降级路径验证（local 失败切 global）
python tests/sanity_check_providers.py      # 多 Provider 热备（故障切换 / 全挂降级 / 密钥脱敏）
python tests/api_check.py                   # 服务接口四场景（需服务已启动）
python tests/evaluation/run_evaluation.py   # Evaluation 闭环
python tests/manual_agent_demo.py           # 手工端到端演示（需 Neo4j/Milvus）

# —— 企业域（2026-11 新增）——
python tests/demo.py                        # 30 秒演示：数值定位 / 跨文档多跳 / 权限边界 / 拒答
python tests/run_all.py                     # 一键跑全部评测集（需服务已启动）
python tests/test_static.py                 # 静态检查 40 项（无外部依赖，CI 跑这个）
python tests/ingest_simco.py --reset        # 灌企业域语料（图 + 向量）
python tests/ingest_simco.py --dir data/project  # 追加项目域，验证多域共存
python tests/check_graph.py                 # 图结构 / 再化连通 / 两跳可达
python tests/debug_retrieval.py "查询" --top 5 --contains 关键词  # 召回诊断
python tests/debug_fusion.py "查询" --needle 关键词              # 三路召回对比

# —— 真实 PDF 语料（2026-11 新增）——
python tests/ingest_pdf.py --reset          # 解析 data/pdf/*.pdf → 条款级切块 → 灌库
python tests/ingest_pdf.py --dir data/pdf_extra --pages 51-53   # 只取年报的指定页
python tests/ingest_pdf.py --dry-run        # 只解析不灌库，看切块统计
python tests/run_eval.py --file datasets/weijin40.jsonl      # 真实制度 40 题
python tests/run_eval.py --file datasets/weijin48_kouyu.jsonl # 同一批题的口语版
python tests/ab_retrieval.py                # 检索层 A/B：BM25 开/关
```

**两套语料只能同时存在一套**（`--reset` 会清库）：
`ingest_simco`（手写制度 + 项目域，配 simco_eval/holdout/project15）与
`ingest_pdf`（真实 PDF，配 weijin40/weijin_hr/kouyu）。

---

## 文档索引（2026-11 改造全过程）

| 文档 | 内容 |
|---|---|
| [`docs/完整记录-2026-11-04.md`](docs/完整记录-2026-11-04.md) | 82 步改造全过程：为什么改、怎么改、怎么验证 |
| [`docs/测试手册.md`](docs/测试手册.md) | 起服务、自己提问、10 个可试问题、排查顺序 |
| [`docs/线上评测方案.md`](docs/线上评测方案.md) | 三层评测、影子流量、北极星与护栏、样本量 |
| [`reports/2026-11-04-simco-eval.md`](reports/2026-11-04-simco-eval.md) | 评测报告：13 个问题的因果表 |

---

## 快速开始

### 1. 启动基础设施（Neo4j + Milvus + etcd + MinIO + Redis）
```bash
docker compose up -d
docker compose ps
```

### 2. 配置环境变量
```bash
cp .env.example .env
# 编辑 .env：填入 DEEPSEEK_API_KEY
# 注意：NEO4J_PASSWORD 必须与 docker-compose.yml 的 NEO4J_AUTH 一致
```

### 3. 安装依赖
```bash
pip install -r requirements.txt
```

### 4. 灌入演示数据（可选，用于快速验证链路）
```bash
python tests/seed_demo_data.py
```

### 5. 启动服务
```bash
python -m uvicorn api:app --host 127.0.0.1 --port 8000
# 接口文档：http://127.0.0.1:8000/docs
# 指标：   http://127.0.0.1:8000/metrics
```

### 6. 调用与压测
```bash
# 问答
curl -X POST http://127.0.0.1:8000/ask \
  -H "Content-Type: application/json" \
  -d '{"query": "智能客服系统用了哪些技术？"}'

# 接口自测
python tests/api_check.py

# 压测（10 并发 30 秒）
python -m locust -f tests/locustfile.py --host http://127.0.0.1:8000 \
       --headless -u 10 -r 2 -t 30s --only-summary
```

---

## 目录结构

```
graphrag_system/
├── api.py                      # FastAPI 服务层（SSE 流式 / 指标 / 健康检查）
├── docker-compose.yml          # Neo4j + Milvus + etcd + MinIO + Redis
├── .env.example                # 环境变量模板
├── requirements.txt
├── src/
│   ├── agents/
│   │   ├── orchestrator_v2.py       # LangGraph 编排器（8 节点状态机）
│   │   ├── evidence_validator.py    # 证据验证器（含相关性与实体抽取）
│   │   └── conflict_resolver.py     # 冲突裁决器（时间→来源→置信度）
│   ├── database/
│   │   ├── neo4j_client.py          # 图库客户端
│   │   └── milvus_client.py         # 向量库客户端
│   ├── extractors/
│   │   └── triple_extractor.py      # LLM 三元组抽取（白名单 + JSON Schema）
│   ├── retriever/
│   │   └── hybrid_retriever.py      # 三路检索 + 两跳扩展 + RRF + 保底配额
│   ├── reranker/
│   │   └── reranker.py              # 轻量精排（MiniLM bi-encoder）
│   ├── schemas/
│   │   └── graph_schema.py          # Pydantic 图谱模型
│   ├── utils/
│   │   ├── semantic_cache.py        # 进程内语义缓存（L1 精确 + L2 语义）
│   │   ├── redis_cache.py           # Redis 分布式语义缓存（自动降级）
│   │   ├── metrics.py               # Prometheus 指标定义
│   │   ├── llm_provider.py          # 多 Provider 热备
│   │   ├── tracing.py               # Span 链路追踪
│   │   ├── entity_normalizer.py     # ★ 实体名规范化（防"同实体多写法"静默分裂）
│   │   └── retry_decorator.py       # 指数退避重试
│   └── config.py                    # 全局配置 + fail-fast 校验
├── tests/
│   ├── api_check.py                 # 服务接口自测
│   ├── seed_demo_data.py            # 演示数据种子
│   ├── locustfile.py                # 压测脚本
│   ├── sanity_check_fixes.py        # 核心逻辑回归
│   ├── sanity_check_fallback.py     # 降级路径验证
│   ├── sanity_check_providers.py    # Provider 热备验证
│   ├── test_entity_normalizer.py    # ★ 实体名规范化（44 项，不需 Neo4j）
│   ├── test_neo4j_write_normalization.py  # ★ 写入路径用了规范化（19 项，不需 Neo4j）
│   ├── check_entity_normalization.py      # ★ 存量数据规范化检查（需 Neo4j）
│   ├── test_evidence_validator.py / test_conflict_resolver.py / ...
│   └── evaluation/                  # Evaluation 闭环（场景数据集 + Runner）
└── data/eval_queries.json
```

## 技术栈

Python · FastAPI · LangGraph · DeepSeek API · Neo4j · Milvus · Redis · SentenceTransformer · RRF · Prometheus · OpenTelemetry · Pydantic
