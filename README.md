# DeepDoc · 多文档问答与证据引用工作台

DeepDoc 用于在自己上传的文档中提问、抽取信息和比较材料。Agent 可以检索片段、查找原文、分页阅读文档；回答中的 `[n]` 引用可打开对应的原文位置，方便用户核对结论。

## 界面预览

![DeepDoc Agent 对话工作台](assets/deepdoc-workspace.png)

## 核心功能

- **文档工作台**：按知识库管理 PDF、DOCX、Markdown、TXT、CSV、XLSX 和 PPTX。上传后由后台 Worker 解析、切块并建立检索索引。
- **多轮文档 Agent**：基于 Deep Agents 调用 `search_chunks`、`find_in_document`、`read_document` 等工具，处理问答、字段抽取、文档比较和综合分析；信息抽取、文档比较、综合分析 Skills 按任务使用。
- **混合检索**：以 pgvector 召回语义相近的片段，以 BM25 匹配关键词，再用 RRF 融合结果。搜索可限制目标文档、按文档分组，并避免在同一次运行中反复返回相同片段的完整原文。
- **可核对的引用**：服务端为同一会话中的 Evidence 分配稳定数字编号。接受回答引用前，检查编号映射、用户权限、知识库和选中文档范围，以及文档版本与原文内容；前端可点击引用查看来源。
- **可恢复的执行过程**：PostgreSQL 保存运行状态、事件、Evidence 和 Agent Checkpoint。前端通过 SSE 查看进度，断线后可从已保存的事件继续读取。

## 工作流程

```text
上传文件 → Worker 解析正文 → 切块与 Embedding / BM25 索引 → 发布文档版本
                                                     ↓
用户提问 → Agent 调用文档工具 → 登记 Evidence 与会话编号 → 生成回答
                                                     ↓
                  校验引用 → 保存回答与来源 → SSE 展示 → 点击定位原文
```

## 快速开始（Docker Compose）

需要 Docker Compose，以及提供 Tool Calling 和流式输出的 OpenAI 兼容 Chat 服务、Embedding 服务。项目不附带模型或模型密钥。

1. 将 [`.env.example`](.env.example) 复制为 `.env`，填写数据库密码、独立的 `JWT_SECRET`、Chat 与 Embedding 的模型名称、接口地址和密钥。`EMBEDDING_DIMENSION` 必须与实际 Embedding 输出维度一致。不要提交填好值的 `.env`。
2. 在仓库根目录启动：

   ```sh
   docker compose config --quiet
   docker compose up -d --build
   docker compose ps
   ```

3. 打开 `http://127.0.0.1:8000`，注册账号并创建知识库。`/health` 检查后端进程，`/ready` 检查依赖状态。

Compose 启动 PostgreSQL、后端和文档处理 Worker；后端同时提供构建后的 React 页面。数据库和上传文件保存在 Docker 命名卷中。后端端口默认只绑定 `127.0.0.1`；远程访问需要自行配置网络边界、认证与反向代理。

## 本地开发

直接运行后端需要 Python 3.13、带 pgvector 的 PostgreSQL，以及与 [`.env.example`](.env.example) 对应的本地配置。前端使用 Node.js 22 和 npm。

```sh
python -m pip install -e ".[dev]"
python -m alembic upgrade head
python -m uvicorn app.main:app --reload
```

在另一终端运行 `python -m app.document_worker`，处理上传文档。

```sh
cd frontend
npm ci
npm run dev
```

Docker 启动时会自动执行数据库迁移；本地运行后端时需先执行上面的迁移命令。开发环境的数据库和上传文件不要用于自动化测试。

## 测试与评测

仓库包含 [25 道公开 FastAPI 文档题目](evaluation/benchmarks/fastapi_agent_v1.jsonl)和[固定语料](evaluation/corpus/fastapi_v1/)：问答 6 道、总结 5 道、比较 5 道、追问 5 道、边界场景 4 道。以下命令只校验题目、来源行与语料 SHA-256，不调用模型：

```sh
python -m evaluation.agent_benchmark --validate
```

公开题集的真实执行入口为 `python -m evaluation.agent_benchmark --execute`，需要配置 Chat、Embedding、Judge 和专用 PostgreSQL 测试数据库。测试库必须通过 `TEST_DATABASE_URL` 指定，不能指向日常使用的应用数据库；[测试 Compose 配置](tests/compose.test.yml)提供独立的 PostgreSQL 实例。

`evaluation/runner.py` 负责运行和采集轨迹；`evaluation/offline/` 检查原始记录并离线评分。正式评测所用的部分题集、Gold 与原始运行记录没有公开，当前也未发布上述公开题集的模型成绩。

配置专用测试数据库后，可运行后端测试；前端测试无需数据库：

```sh
python -m pytest -q tests evaluation/tests
```

```sh
cd frontend
npm test
npm run typecheck
npm run build
```

## 项目结构

后端采用 FastAPI、SQLAlchemy、PostgreSQL / pgvector 和 Deep Agents / LangGraph；前端采用 React、TypeScript、Vite。

```text
DeepDoc/
├── assets/                  # README 界面截图
├── app/
│   ├── agent/               # Agent 工具、Skills、引用与运行管理
│   ├── api/                 # HTTP API 与运行事件流
│   ├── db/                  # 数据模型与数据库访问
│   ├── document_worker.py   # 后台文档任务
│   ├── document_processing.py  # 文档解析与索引更新
│   ├── lexical_index.py     # BM25 索引
│   └── retrieval.py         # 向量检索与 RRF 融合
├── frontend/
│   ├── src/                 # React 页面与组件
│   └── package.json
├── evaluation/
│   ├── benchmarks/          # 公开题集
│   ├── corpus/              # 公开测试语料
│   ├── offline/             # 原始记录检查与离线评分
│   ├── agent_benchmark.py   # 公开题集执行入口
│   └── runner.py            # 执行与轨迹采集
├── migrations/              # 数据库迁移
├── tests/                   # 后端自动化测试
├── .env.example             # 配置模板
├── docker-compose.yml
├── Dockerfile
└── pyproject.toml
```

## 来源与许可

项目沿用 [DDRAG](https://github.com/drZania/ddrag) 的 MIT 授权代码，原作者 Dino Rey Barliso 的版权声明保留在 [LICENSE](LICENSE)。公开 FastAPI 语料保留[上游许可文件](evaluation/corpus/fastapi_v1/LICENSE.fastapi.txt)。
