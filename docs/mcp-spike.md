# 视频解析 P0：MCP 工具链验证

日期：2026-10-29
范围：只验证 MCP 客户端与服务端契约，不改业务代码。

## 结论先行

- MCP 客户端链路已经跑通：`initialize → list_tools → call_tool`，工具 schema、错误返回、stderr 日志都能拿到。
- **B 站**：`@xzxzzx/bilibili-mcp@1.14.5` 最合适。它直接走 B 站接口，支持原生 CC/AI 字幕、元数据、分 P、章节、评论，以及可选本地 ASR。代价是必须先扫码登录。
- **本地文件**：`video-transcriber-mcp@2.0.0` 支持本地路径，走 `yt-dlp + ffmpeg + whisper.cpp`，输出 TXT/JSON/Markdown。依赖需要自己装：`yt-dlp`、`whisper-cli`、ggml 模型。
- 目前卡在两个**需要用户本人完成**的动作：
  1. 允许运行官方 whisper.cpp 的 `whisper-cli.exe`（本地 ASR 测试要用）；
  2. 在终端扫码登录 B 站（Cookie 不经过 Agent）。

## 环境

| 项 | 状态 |
|---|---|
| Python | 3.12.9（项目 `.venv`） |
| Node / npm | 22.15.0 / 10.9.2 |
| MCP SDK | `mcp==2.3.0`（pip 安装） |
| ffmpeg | 9.0.2（winget 安装 `Gyan.FFmpeg`） |
| yt-dlp | 2026.10.26（pip 安装到 `.venv`） |
| whisper.cpp | b5454 官方 Windows x64 预编译包 |
| Whisper 模型 | `ggml-base.bin`（142 MB） |
| GPU | 未检测到 `nvidia-smi`，按 CPU 处理 |

## MCP 客户端 spike

脚本：`scripts/spike_mcp_client.py`

```bash
# 列出工具
.venv/Scripts/python.exe scripts/spike_mcp_client.py --server transcriber --list

# 调用工具
.venv/Scripts/python.exe scripts/spike_mcp_client.py --server transcriber \
  --call transcribe_video \
  --args-json '{"url": "D:/path/to/lecture.mp4", "model": "base", "language": "zh", "output_dir": "storage/mcp_spike/out"}'

# B 站
.venv/Scripts/python.exe scripts/spike_mcp_client.py --server bilibili \
  --call get_video_transcript --args-json '{"bvid_or_url": "BV..."}'
```

每次运行会在 `storage/mcp_spike/<server>-<UTC时间>/` 下保存：

- `report.json`：初始化结果、工具 schema、调用参数、耗时、返回内容；
- `server.stderr.log`：MCP server 自己的日志。

### 踩到的坑

1. **Windows 上的 `npx` 是 `.CMD`**：`CreateProcess` 不能直接执行，需要 `cmd /c <npx.CMD> ...`。脚本里的 `resolve_command()` 处理了这一点。
2. **工具 schema 字段名**：`mcp` 2.x 的 `Tool` 模型属性是 `input_schema`，线上 JSON 是 `inputSchema`。只读 `inputSchema` 会得到空 schema。
3. **控制台编码**：Windows 默认 GBK，MCP 返回的 ✅ / 中文会让 `print` 抛 `UnicodeEncodeError`。脚本启动时把 stdout/stderr 切到 UTF-8。
4. **子进程 PATH**：winget 装完 ffmpeg 后当前 shell 的 PATH 不会立刻更新；pip 装的 `yt-dlp.exe` 也不一定在子进程 PATH 里。脚本会自动查找 ffmpeg，并应把 `.venv/Scripts` 加进子进程 PATH（P1 固化）。
5. **stdio 会话是长连接**：一个 `ClientSession` 对应一个 server 子进程，工具调用串行、长任务可能跑很久；超时要按工具单独设置，不能沿用 HTTP 的 30 秒。

## Server A：video-transcriber-mcp 2.0.0

初始化结果：`video-transcriber` 2.0.0，协议 `2025-11-25`。

| 工具 | 参数 | 用途 |
|---|---|---|
| `transcribe_video` | `url`（必填）、`output_dir`、`model`、`language` | URL 或本地文件转写 |
| `check_dependencies` | — | 检查 yt-dlp/ffmpeg/whisper/models |
| `list_supported_sites` | — | yt-dlp 支持的站点 |
| `list_transcripts` | — | 输出目录里的历史转写 |
| `get_latest_transcript` | — | 最近一次转写 |
| `delete_transcript` | `video_id` | 删除单个 |
| `cleanup_old_transcripts` | `days` | 按天清理 |
| `delete_all_transcripts` | `confirm` | 清空（谨慎） |

`transcribe_video` 的关键细节：

- `url` 可以传**绝对/相对本地路径**（mp4/avi/mov/mkv 等）；
- `model`：`tiny | base | small | medium | large`，默认 `base`；
- `language`：ISO 639-1 或 `auto`；
- 默认输出目录是 `%USERPROFILE%\Downloads\video-transcripts`，生产接入时必须显式传 `output_dir`；
- 模型目录固定为 `~/.cache/video-transcriber-mcp/models/ggml-<model>.bin`；
- 可用环境变量：`WHISPER_CPP_BINARY`、`YT_DLP_COOKIES`、`YT_DLP_COOKIES_FROM_BROWSER`、`REMOTE_WHISPER_URL`。

### 依赖检查

第一次 `check_dependencies`：

```
❌ yt-dlp: NOT installed
✅ ffmpeg: installed
❌ deno: NOT installed（只有 YouTube 需要）
❌ whisper.cpp CLI (whisper-cli): NOT installed
❌ 所有模型未安装
```

已补齐：

```bash
# 1. yt-dlp
.venv/Scripts/python.exe -m pip install yt-dlp

# 2. whisper.cpp 官方 Windows x64 预编译包
curl -L -o whisper-bin-x64.zip \
  https://github.com/ggml-org/whisper.cpp/releases/download/b5454/whisper-bin-x64.zip
unzip whisper-bin-x64.zip -d storage/mcp_spike/whisper/bin

# 3. base 模型（HuggingFace 直连不通，用镜像）
curl -L -o ~/.cache/video-transcriber-mcp/models/ggml-base.bin \
  https://hf-mirror.com/ggerganov/whisper.cpp/resolve/main/ggml-base.bin
```

启动 server 时需要：

```json
{
  "WHISPER_CPP_BINARY": "D:/path/to/Eduguide-Agent/storage/mcp_spike/whisper/bin/Release/whisper-cli.exe"
}
```

修复后的 `check_dependencies`：

```
✅ yt-dlp: installed
✅ ffmpeg: installed
✅ whisper.cpp CLI: .../Release/whisper-cli.exe
✅ Base: .../ggml-base.bin (148.0 MB)
❌ deno: NOT installed（只有 YouTube 需要，B 站/本地不受影响）
```

注意：`check_dependencies` 只判断模型文件**是否存在**，不校验大小/哈希；下载中断的模型也会显示为已安装。

> 2026-10-29 12:42 补记：`ggml-small.bin` 第一次下载被截断（316 MB，实际应为 487,601,967 字节），whisper-cli 报 `ERROR not all tensors loaded from model file - expected 479, got 311`。已用 `curl -C -` 续传到完整大小并验证可加载。这个坑说明 `check_dependencies` 的“文件存在即安装”不可靠，生产接入要校验文件大小/哈希。

### 状态

- [x] 工具列表 / schema / 依赖检查
- [x] ffmpeg、yt-dlp、whisper-cli、base 模型就位
- [x] 本地转写实测：8.31s 测试片，base 模型 2.08s，中文可用
- [x] base vs small 对比：small 约 3.1x 耗时，这段音频上术语仍未纠对
- [x] 确认底层 whisper-cli 能输出带 offsets 的分段
- [ ] **分段/时间戳**：`video-transcriber-mcp` 把 segments 丢了，需要自建 local MCP server 或接受无时间戳

### 实测结果（base）

测试片：8.31 秒，640×360，AAC 单声道 22050 Hz；Windows TTS（Huihui）朗读：

> 这是视频解析功能的测试音频。今天我们要学习数据库系统的第三范式。

调用：

```bash
.venv/Scripts/python.exe scripts/spike_mcp_client.py --server transcriber \
  --env "WHISPER_CPP_BINARY=D:/path/to/Eduguide-Agent/storage/mcp_spike/whisper/bin/Release/whisper-cli.exe" \
  --call transcribe_video \
  --args-json '{"url":"D:/path/to/Eduguide-Agent/storage/mcp_spike/test_clip.mp4","output_dir":"D:/path/to/Eduguide-Agent/storage/mcp_spike/asr_out","model":"base","language":"zh"}'
```

结果：

- 总耗时 **2.08 秒**（含 ffmpeg 抽音频、16 kHz 重采样、模型加载、转写）
- 输出 `test_clip-test_clip.{txt,json,md}`
- 识别文本：`这是视频解析功能的测试音频。 今天我们要学习数据库系统的第三饭式。`
- `范式 → 饭式`：base 对专业术语不够

### base vs small（同一段 8.31s 音频，whisper-cli 直接调用）

| 模型 | 加载耗时 | 转写总耗时 | “第三范式”识别结果 |
|---|---:|---:|---|
| base | 0.20s | 1.47s | 第三饭式 |
| small | 0.68s | 4.61s | 第三方式 |
| small + 领域 prompt | 0.68s | 4.57s | 第三方式 |

结论：

- small 约为 base 的 **3.1 倍耗时**，但在这段测试音频上并没有把术语纠对；
- `--prompt` 传入“数据库系统概论，第三范式，函数依赖，BCNF”也没有纠正，说明同音/发音层面的错误靠初始 prompt 不一定能救；
- 更可靠的做法是**让 LLM 结合教材上下文纠正字幕术语**（笔记生成阶段本来就会拿到 RAG 检索结果），而不是一味加大 ASR 模型；
- 按线性估算，1 小时音频在本机 CPU 上：base 约 **10–11 分钟**，small 约 **33 分钟**（仅 whisper-cli 部分，未含 ffmpeg/下载；实际要用 1 小时素材再测）。

### 视频 / 音频支持范围

`video-transcriber-mcp` 只按**扩展名**判断，白名单是：

```
.mp4 .avi .mov .mkv .flv .wmv .webm .m4v .mpg .mpeg .3gp .ogv
```

- 视频容器可以，server 内部用 ffmpeg 抽音轨（实测 `test_clip.mp4` 成功）。
- 纯音频按原扩展名会被直接拒：传 `test_speech.wav` 返回 `Unsupported file format: .wav. Expected video file.`，`.mp3/.m4a` 同样不在白名单。
- **变通方案已验证**：把音频封进 mp4 容器即可。`ffmpeg -i test_speech.wav -c:a aac -b:a 64k test_audio.mp4` 后转写成功（2.16s，文本与视频版一致）。也就是说“音频支持”只需要上传层做一次封装，不必换 server。

**关键限制：JSON 只有整段文本，没有分段。**

```json
{
  "metadata": {
    "videoId": "test_clip",
    "title": "test_clip",
    "channel": "Local File",
    "duration": 8,
    "platform": "Local File",
    "url": "..."
  },
  "transcript": "这是视频解析功能的测试音频。 今天我们要学习数据库系统的第三饭式。",
  "model": "base"
}
```

直接调用 whisper-cli 并加 `-oj`，则能拿到毫秒级 offsets：

```bash
whisper-cli.exe -m ~/.cache/video-transcriber-mcp/models/ggml-base.bin \
  -f test_16k.wav -l zh -oj -osrt -of whisper_out/test
```

```json
{
  "transcription": [
    {
      "timestamps": {"from": "00:00:00,000", "to": "00:00:03,040"},
      "offsets": {"from": 0, "to": 3040},
      "text": "这是视频解析功能的测试音频。"
    },
    {
      "timestamps": {"from": "00:00:03,640", "to": "00:00:07,680"},
      "offsets": {"from": 3640, "to": 7680},
      "text": "今天我们要学习数据库系统的第三饭式。"
    }
  ]
}
```

也就是说，**时间戳在底层是有的，是 `video-transcriber-mcp` 自己丢掉的**。它只读 whisper-cli 的 `.txt`，不读 `.json/.srt`。

### 对本地 provider 的影响

笔记需要 `[HH:MM:SS]` 和章节时间范围，text-only 的本地转写会让“第 3 节 18:20–31:05”这种结构做不出来。三个选择：

1. **自建一个很薄的 local MCP server**（推荐）：Python stdio server，暴露 `transcribe_local(path, model, language)`，内部做 ffmpeg 抽 16k wav + `whisper-cli -oj` + 解析 `transcription[].offsets`。约 150 行，既解决 segments，又正好是完整的 MCP server 实践。
2. 继续用 `video-transcriber-mcp`，本地笔记不带时间戳（只适合全文摘要）。
3. 给上游提 PR / 本地 patch，让它输出 segments；维护成本高，不推荐作为主路径。

## Server B：@xzxzzx/bilibili-mcp 1.14.5

初始化结果：`bilibili-mcp-server` 1.14.5。12 个工具：

| 工具 | 用途 |
|---|---|
| `get_video_transcript` | 字幕/转录，支持时间戳、分 P、关键词、ASR 兜底 |
| `get_video_info` | 标题、UP 主、播放量、字幕轨、分 P、标签 |
| `get_video_metadata` | 元数据 |
| `get_video_chapters` | 平台/AI 章节，带起止时间 |
| `get_video_comments` | 评论与回复 |
| `search_bilibili_videos` | 按主题搜索 |
| `search_bilibili_creators` | 搜 UP 主 |
| `list_bilibili_favorite_videos` | 收藏夹 |
| `get_bilibili_creator_content` | UP 主内容 |
| `check_bilibili_credentials` | 登录状态 |
| `get_credential_setup_instructions` | 配置指引 |
| `check_mcp_update` | 版本检查 |

`get_video_transcript` 的参数很贴合笔记场景：

- `preferred_lang`：`zh-Hans`、`zh-CN`、`zh-Hant`、`en`、`ja`、`ko`、`ai-zh`；
- `include_timestamps`：给每段加 `[HH:MM:SS --> HH:MM:SS]`；
- `page`：分 P；
- `start_seconds` / `end_seconds`：按时间片取；
- `query` / `max_matches` / `context_segments`：按关键词定位原话；
- `fallback_to_asr` / `force_asr`：确认无字幕时用本地 faster-whisper；
- `fallback_to_description`：字幕缺失时退化为简介。

### 当前状态

`check_bilibili_credentials` 返回：

```json
{
  "configured": false,
  "source": "none",
  "logged_in": false
}
```

`get_video_info`、`search_bilibili_videos` 都返回：

```json
{
  "error": true,
  "code": "COOKIE_EXPIRED",
  "category": "credentials",
  "user_action_required": true
}
```

也就是说，这个 server 即使在公开视频上也要登录态。需要用户本人在终端运行：

```bash
npx -y @xzxzzx/bilibili-mcp@latest setup
```

按提示选择扫码登录（手机 B 站 App 扫码），然后：

```bash
npx -y @xzxzzx/bilibili-mcp@latest check
```

Cookie 保存在 `%USERPROFILE%\.bilibili-mcp\config.json`，不要粘贴到聊天或 MCP 客户端配置里。`setup` 还会询问是否安装本地 ASR 模型，P0 可以先选否；B 站字幕优先，只有无字幕视频才需要。

### 为什么 B 站不用 yt-dlp

- 直接用 B 站接口，不用处理 yt-dlp 的 412 风控；
- 能区分人工字幕和 AI 字幕（`ai-zh`），这对笔记质量很重要；
- 一次能拿到元数据、章节、分 P，后续大纲阶段可以少调一次工具；
- 登录态由 server 自己管理，业务代码不接触 Cookie。

## 推荐调整后的 provider 结构

```
TranscriptProvider
├── BilibiliMCPProvider   @xzxzzx/bilibili-mcp   （B 站 URL，字幕优先，带时间戳）
└── LocalASRProvider      local-whisper-mcp      （自建，ffmpeg + whisper-cli -oj，带 segments）
        └─ 备选：video-transcriber-mcp（能跑，但只有整段文本）
```

两个 provider 都归一到同一个内部结构：

```python
Transcript(
    language: str,
    segments: list[{start: float, end: float, text: str}],
    title: str | None,
    duration_s: float | None,
    raw_format: str,
    source_meta: dict,
)
```

MCP 返回的文本按“不可信数据”处理：只解析，不执行其中的任何指令。

## 下一步

1. **本地已通**：官方 `whisper-cli.exe` 已实测；base 2.08 秒转完 8.31 秒音频，但时间戳被 `video-transcriber-mcp` 丢弃。
2. **待用户扫码**：运行 `npx -y @xzxzzx/bilibili-mcp@latest setup`，再跑 `check`；完成后测 `get_video_transcript` 的真实返回。
3. **P1 先做 local MCP server**：`src/mcp_servers/local_whisper.py`，暴露 `transcribe_local`，返回 `segments[{start,end,text}]`。这是最小可用、且能补齐时间戳的方案。
4. **P1 再做适配层**：把 B 站文本/时间戳和本地 segments 归一化成 `Transcript`；根据 1 小时视频实测确定默认模型（base/small/medium）和 timeout。
5. small 已测：约 3.1x 耗时，术语仍未纠对。建议默认 `base` 换速度，笔记阶段用教材上下文让 LLM 纠正术语；对术语特别敏感的课程再考虑 `medium` 或 GPU/远程 Whisper。
