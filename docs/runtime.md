# 运行与部署

开发环境可用两个终端分别运行后端与 `npm --prefix frontend run dev`。Vite 默认在 5173 端口提供页面，将 API 和资料图片请求转发到本机 7860 端口。发布时先执行 `npm --prefix frontend run build`，由 FastAPI 提供构建后的静态文件。

前端资料管理页使用 `/docs`。FastAPI 的 Swagger UI 在 `/api-docs`，OpenAPI 描述文件在 `/openapi.json`。

## 用户与资料

首次注册创建管理员。默认关闭后续注册，具体选项见 [环境变量模板](../.env.example)。对话和附件归属于登录用户。演示时建议使用独立账户和示例文档。部署前应按环境配置 HTTPS、Cookie 和访问范围。

## 多进程部署（多 uvicorn worker）

```bash
python -m src.main --host 127.0.0.1 --port 7860 --workers 4
```

多 worker 时 `src/main.py` 会自动启动本地 Chroma 服务（默认 8001 端口），所有 worker 通过 HTTP 访问它；也可以自己先 `chroma run --path ./data/chroma --host 127.0.0.1 --port 8001`，再设置 `CHROMA_SERVER_URL`。原因是 Chroma 的嵌入式 `PersistentClient` 只允许一个进程打开同一目录，多进程直接打开会出现索引不可见甚至 collection 丢失。

跨进程共享的状态已经收敛到 SQLite/磁盘：

| 状态 | 存放位置 | 多进程行为 |
|---|---|---|
| 章节检测缓存 | `storage/memory.db` 的 `chapter_cache` 表 | 任意 worker 可读；进程内 dict 只做 L1 |
| 上传文件 | `uploads/<owner>/` | 磁盘是事实来源，内存表只是缓存 |
| 章节列表 | `storage/memory.db` 的 `doc_chapters` 表 | 已按 `(owner_id, filename)` 隔离 |
| 知识图谱 / 会话 / 附件 | SQLite | WAL + 30s busy timeout |
| RAG 升级状态 | `storage/rag_state.db` | 用户在 A worker 反馈“没听懂”，B worker 再检索也会升级 |
| 概念索引 | `data/kg_concepts*.npy` | 临时文件 + 原子替换，避免读到半截矩阵 |
| 向量索引 | Chroma 服务 | 写操作另有跨进程文件锁，串行化“去重→分配 id→写入” |
| BM25 缓存 | `data/chroma/bm25_cache.db` | 缓存带版本号，其他 worker 写入后自动失效重建 |

单 worker（默认）仍使用嵌入式 Chroma，不需要额外进程。`--reload` 与 `--workers > 1` 不能同时使用。

Windows 下 uvicorn 原生的 `--workers` 会把同一个监听 socket 复制给所有子进程，第二个进程再 `listen()` 时偶发 `WinError 10022`（uvicorn 已知问题，0.50.2 仍存在）。因此 Windows 上 `--workers > 1` 改为启动 N 个单进程 uvicorn（各自监听私有端口），前面套一个本地 TCP 轮询代理；代理只做字节转发，SSE 不受影响。Linux/macOS 仍使用 uvicorn 原生 workers。

启动时多个 worker 会同时初始化 Chroma collection，可能出现 404/409 竞态；bootstrap 会重试并复用先创建者的 collection，只有 collection 确实存在却加载失败时才报错退出（绝不重建，避免清空数据）。

并发压测脚本（启动真实多 worker 应用、跑一批只读接口、输出吞吐与延迟分位）：

```bash
python scripts/concurrency_smoke.py --workers 4 --requests 720 --concurrency 24
```

该脚本测量只读接口的响应，不代表模型生成吞吐量。
