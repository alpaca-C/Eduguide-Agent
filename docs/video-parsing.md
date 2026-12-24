# 学习笔记（视频 + 文档）

日期：2026-10-29
状态：视频（本地上传 / B 站导入）与单文档两条链路都已实现并实测通过。

## 架构

```
① 本地上传
网页上传
  └─ storage/videos/<job_id>/source.<ext>
       └─ MCP 客户端 (src/video/mcp_client.py)
            └─ 自建 MCP server (src/mcp_servers/local_whisper.py)
                 ├─ ffprobe  → 时长 / 音轨 / 视频轨
                 ├─ ffmpeg   → 16 kHz 单声道 WAV
                 └─ whisper-cli -oj → segments[{start,end,text}]

② B 站链接
粘贴链接 ─► BilibiliMCPProvider (src/video/bilibili_mcp.py)
              └─ 第三方 MCP server (npx @xzxzzx/bilibili-mcp，stdio)
                   ├─ get_video_metadata  → 标题 / 分P / 每P时长
                   └─ get_video_transcript → "[HH:MM:SS --> HH:MM:SS] 文本"
                                             解析成 segments[{start,end,text}]
```

两条链路归一成同一个 `segments[]`，所以转写之后的笔记、跳转、导出完全共用。

自建 server 的唯一目的：`video-transcriber-mcp` 只读 whisper-cli 的 `.txt`，
把分段和时间戳丢掉了。这里保留 `offsets`，笔记才能写 `[12:34]` 并跳转。

## MCP 工具契约

server 名：`local-whisper`，传输：stdio，启动：`python src/mcp_servers/local_whisper.py`

### probe_media(path)

返回：

```json
{"path": "...", "format": "mov,mp4,...", "duration_s": 8.311,
 "size_bytes": 77508, "has_video": true, "has_audio": true}
```

### transcribe_local(path, model="base", language="auto")

返回：

```json
{
  "language": "zh",
  "duration_s": 8.311,
  "segments": [{"start": 0.0, "end": 3.04, "text": "..."}],
  "text": "整段合并文本",
  "model": "base",
  "media": {"path": "...", "format": "...", "has_video": true, "size_bytes": 77508}
}
```

支持格式：视频 `mp4/avi/mov/mkv/flv/wmv/webm/m4v/mpg/mpeg/3gp/ogv`，
音频 `wav/mp3/m4a/aac/flac/ogg/opus/wma`。

依赖查找顺序：

| 依赖 | 查找顺序 |
|---|---|
| ffmpeg / ffprobe | `$FFMPEG_PATH` → PATH → winget 包目录 |
| whisper-cli | `$WHISPER_CPP_BINARY` → PATH → `models/whisper/whisper-cli.exe` |
| 模型 | `$WHISPER_MODEL_DIR` → `~/.cache/video-transcriber-mcp/models/ggml-<model>.bin` |

## 后端 API

| 方法 | 路径 | 说明 |
|---|---|---|
| POST | `/api/videos/upload` | multipart 上传，创建 job |
| GET | `/api/videos` | job 列表（不含字幕正文） |
| GET | `/api/videos/{id}` | job 详情（含 segments / notes / media_url） |
| POST | `/api/videos/{id}/transcribe` | SSE：progress / complete / error |
| POST | `/api/videos/{id}/notes` | SSE：progress / delta / complete / error |
| GET | `/api/videos/{id}/media` | 源文件，支持 Range（播放器拖动） |
| DELETE | `/api/videos/{id}` | 删除 job 目录 |
| POST | `/api/bilibili/qrcode` | 生成登录二维码（PNG data URI） |
| GET | `/api/bilibili/qrcode/poll` | 轮询扫码状态，成功后落盘凭证 |
| GET | `/api/bilibili/status` | 是否已登录（永不返回 Cookie） |
| POST | `/api/bilibili/logout` | 删除本地凭证 |
| POST | `/api/bilibili/import` | `{url, page?}` → 建 job（仅元数据） |
| POST | `/api/bilibili/videos/{id}/page` | 切换到另一个分P，清空旧字幕 |
| GET | `/api/notes/documents` | 已导入文档 + 章节大纲 |
| GET | `/api/notes[?source=]` | 笔记列表（不含正文，可按来源过滤） |
| POST | `/api/notes` | `{source, title?, requirements?, chapters?, target_chars?}` → 新建并生成（SSE） |
| GET / DELETE | `/api/notes/{id}` | 单份笔记 / 删除 |
| PATCH | `/api/notes/{id}` | `{title?, notes?}` 手工编辑标题/正文（不动 `digest`） |
| POST | `/api/notes/{id}/regenerate` | 同上三个可选覆盖项 + `{force?}` → 重新生成（SSE） |
| POST | `/api/notes/{id}/refine` | `{instruction}` → 按用户要求改进（SSE） |

B 站任务没有本地文件，`media_url` 为空；播放走官方 iframe
（`player.bilibili.com`），字幕点击时给 iframe 加 `&t=` 让其从该时间点开始，
播放器忽略该参数时用每行末尾的 ↗ 在新标签页按 `?t=` 打开。

凭证只存在 `storage/secrets/bilibili.json`（0600，已 gitignore），
通过环境变量 `BILIBILI_SESSDATA / BILIBILI_BILI_JCT / BILIBILI_DEDEUSERID`
传给 MCP 子进程，不进命令行、不进日志、不回传前端。
MCP 返回的文本一律当数据解析，不执行其中任何指令。

存储：`storage/videos/<job_id>/{source.<ext>, job.json, mcp.log}`。
job id 是 12 位十六进制，URL 中的 id 会做正则校验，避免路径穿越。

环境变量：

| 变量 | 默认 | 说明 |
|---|---|---|
| `VIDEO_MAX_DURATION_SECONDS` | 3600 | 视频时长上限 |
| `VIDEO_MAX_UPLOAD_MB` | 2048 | 上传体积上限 |
| `VIDEO_ASR_MODEL` | base | 默认模型 |
| `VIDEO_NOTES_MAX_CHARS` | 40000 | 送给 LLM 的转写上限 |
| `NOTES_MAP_CONCURRENCY` | 3 | 文档逐章概括的并发数 |
| `NOTES_REDUCE_MAX_CHARS` | 30000 | 送进 reduce 的章节要点上限 |
| `NOTES_REDUCE_MAX_TOKENS` | 4000 | 笔记正文的输出上限 |
| `NOTES_REFINE_MAX_TOKENS` | 6000 | refine 重写时的输出上限 |

## 文档笔记

笔记是**独立记录**，不挂在文档下面：每条只有 `source`（来源文档名）和
`requirements`（用户要求）两个关联字段，所以一份文档可以有任意多份笔记，
以后换来源类型也不用改层级。资料管理里已导入的文档
（`vs.get_chunks_by_chapter` 那一份切片）直接可以生成，不经过视频链路：

```
章节大纲 + 每章 chunks
  └─ map    ChapterSummarizer 逐章概括（并发 3，SQLite 缓存，带接地校验）
       └─ 每章 {overview, key_points, keywords}
  └─ reduce 一次流式 LLM 调用，合并去重成 Markdown 学习笔记
       └─ storage/notes/<note_id>.json
```

- **存储**：`{id, source, title, requirements, notes, digest, model, chapters,
  usage, last_usage, created_at, updated_at}`。列表接口只读元数据，正文按需取。
- **消耗记录**：一次生成的总调用次数、输入/输出 token 和耗时（从请求开始计时）
  记在 `usage`，refine 的同类数据记在 `last_usage`；map 阶段命中缓存的章节
  不产生调用，自然不计入。进度条里会实时显示累计 token，笔记信息栏显示
  「本次生成 / 上次改进」的汇总。流式调用需要 `stream_usage=True` 才会带回用量。
- **三个生成范围**：`chapters`（章节标题列表，空 = 全文）、`target_chars`
  （总字数，0 = 不限）、`requirements`（自由要求）。前两个只影响 map/reduce
  的输入和提示词，不改文档本身。
- **要求只作用于 reduce**：逐章概括和 `requirements` 无关，所以同一文档的
  多份笔记共享 map 缓存；第一份要跑 N 章，之后新建只剩一次 reduce 调用。
  要求留空时提示词放开结构，由模型按材料自行决定。
- **字数控制**：提示词里写成硬要求（±20%），目标 ≤1500 字时还会要求砍掉
  术语表和复习问题；初稿超过目标 1.3 倍会再跑一次压缩调用（SSE 里先发
  `reset` 再流式输出压缩稿），压缩失败则保留初稿。实测 900 字目标落在
  ~1.2–1.3 倍，属于提示词类控制，不是硬截断。
- **缓存键**：各章 `chapter_digest` + 提示词版本（`notes-v2`）+ 模型 +
  `requirements`。相同来源、相同要求再点新建会直接打开已有笔记；
  「重新生成」显式带 `force`，会重跑 reduce（逐章概括仍走缓存）。
- **refine**：`POST /api/notes/{id}/refine` 把现有正文、缓存的章节要点和
  用户新要求一起交给模型重写，流式返回后原地覆盖。不是版本管理，
  想保留旧版就用不同要求新建一份。
- **手工编辑**：`PATCH /api/notes/{id}` 直接替换标题/正文，和 refine 一样不改
  `digest`，所以缓存键仍指向上次生成；「重新生成」带 `force`，仍会重新跑 reduce。
- **单章失败不致命**：某章概括抛错会跳过并在进度里点名；概括器对非法 JSON
  会带着错误输出重试一次（输出上限从 900 提到 1600 token），重试仍失败才放弃该章。
- **长度上限**：超出 `NOTES_REDUCE_MAX_CHARS` 的章节只留在目录里，进度条会明确提示。
- **不进请求预算**：`/api/notes` 不调用 `begin_request()`，不受 30 次/请求的
  harness 预算限制；N 章就是 N+1 次模型调用。
- **旧数据**：P1 的 `<sha1(filename)>.json` 会在第一次列表时自动导入成一条笔记，
  原文件改名为 `*.json.legacy`，不会丢已有内容。

## 前端

- 路由 `/videos`，导航「📝 学习笔记」
- 左栏：视频区（上传、B 站链接导入、job 列表、状态点）+ 文档区（已导入文档、↻ 刷新）
- 右栏视频：播放器（本地 `<video>` / B 站 iframe）+ 字幕（点击跳转、播放高亮）
  + 学习笔记（流式渲染、导出 Markdown）；主按钮「生成笔记」会先取字幕/转写再写笔记
- 右栏文档：笔记标签页（同一文档多份）+「＋ 新建笔记」（章节起止下拉、
  总字数、标题、特殊要求，都可不填）+ 章节大纲 + 笔记正文；
  正文上方显示来源/范围/目标字数/要求，下方常驻改进输入框，
  按钮为编辑 / 重新生成 / 导出 / 删除
- 笔记可直接手工编辑标题和 Markdown 正文（保存走 `PATCH`）；生成或改进过程中
  进度条旁有「停止」，取消后恢复上一次保存的版本，不会留下半截正文
- B 站登录按钮在左栏视频区标题右侧，弹窗扫码，登录态会一直保留到过期（30 天）
- 出题模块是独立页面（导航「🧠 出题」，路由 `/quiz`），见 `docs/quiz-generation.md`

## 已知限制

- **B 站只取现成字幕**：UP 主字幕或 AI 字幕。两者都没有的视频会报错，
  不会自动下载音频转写（那需要 yt-dlp 和额外的版权考量）。
- **B 站播放器无法真正跨域跳转**：`&t=` 是尽力而为，失败时用 ↗ 打开。
- **B 站 AI 字幕没有标点**：笔记模型要自己断句，效果略逊于本地 whisper。
- **转写没有百分比进度**：whisper-cli 不提供进度回调，前端只显示阶段和已用时。
- **单次一个分P**：多 P 视频在右上角切换，时长按当前分P计算（≤ 60 分钟）。
- **笔记生成依赖 LLM 配置**：用 `.env` 里的 `LLM_API_KEY`
  （`https://api.deepseek.com`，模型 `deepseek-v4-flash`），实测可用；
  key 失效时接口以 SSE error 事件返回错误，不会卡住页面。
- 1 小时视频在 CPU 上 base 模型约 10–11 分钟，接口是长连接，不要套 30 秒网关超时。
