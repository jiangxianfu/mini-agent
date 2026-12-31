# Mini Agent

一个简洁的 Python Agent 原型。MiniCLI 支持多轮对话、流式输出和 pi 风格的四个基础工具。

## 快速体验

需要 [uv](https://docs.astral.sh/uv/) 和 Python 3.10+：

```powershell
uv run mini-cli --demo
```

在本项目目录启动后输入 `读取文件`，可以离线看到 Agent 读取 README 的过程。演示模式是固定响应，并非真实模型。也可以单次运行：

```powershell
uv run mini-cli --demo -p "读取文件"
```

接入 OpenAI 兼容接口，复制 `.env.example` 为当前启动目录下的 `.env` 并填写：

```powershell
Copy-Item .env.example .env
# 编辑 .env，填写 OPENAI_API_KEY 等配置
uv run mini-cli
```

`.env` 不会覆盖已设置的同名环境变量；`--model`、`--base-url` 和 `--api` 的优先级最高。`.env` 位于启动目录，而不是 `--workspace` 指定的目录；文件已加入 `.gitignore`，不要提交密钥。

通过 `OPENAI_API=responses`（默认）使用 Responses API，或设置 `OPENAI_API=chat` 使用 Chat Completions；也可运行 `uv run mini-cli --api chat` 临时切换。两者都支持流式输出和工具调用；兼容情况取决于模型与服务商，当前网关的模型建议使用 `responses`。

通过 `--workspace` 指定工作区，默认是启动时的当前目录。交互命令：`/help`、`/clear`、`/exit`（或 `/quit`）；Ctrl+C 可中断当前轮次。

## Web 界面

在项目目录运行：

```powershell
uv run mini-web
```

访问 `http://127.0.0.1:8000`，或使用 `uv run mini-web --demo` 离线体验。可通过 `--port`、`--workspace` 和 `--api` 指定端口、工作区和模型接口。Web 与 CLI 共享 `.env` 和同一套 Agent 工具，但会话分别存在内存中；刷新页面或重启服务后不会恢复历史。

Web 的 `write`、`edit`、`bash` 同样需要逐次确认，审批等待 120 秒后自动拒绝。服务仅监听本机，没有用户认证，不要通过端口转发或代理暴露给其他人；本机其他可信程序仍可能访问它。请只批准自己了解的操作，命令不受工作区限制。

对话中显示模型请求、工具执行、审批和工具结果等中间状态。Responses 接口如果实际返回思考摘要，界面会显示该摘要；是否返回取决于模型与服务商。未返回摘要时只显示客观状态，不会伪造思考过程；Chat 接口目前不展示思考摘要。

Web 的模型回复支持流式 Markdown 渲染，包括标题、列表、表格、链接和代码块；为安全起见，原始 HTML 不执行，Markdown 图片不会自动加载。工具原始输出仍以文本显示。

## 工作区 Skills

通过 `--workspace` 选择工作区；技能放在该目录下的 `skills/<name>/SKILL.md`，例如：

```markdown
---
name: example
description: 处理示例任务时使用
---

按需求执行任务，必要时使用已有工具。
```

`name` 必须与目录名一致，使用小写字母、数字和连字符。创建会话时读取名称和描述；模型需要时调用 `load_skill` 加载正文。Skill 不会自动执行脚本，文件写入及命令执行仍需确认。每个 Skill 最大 100 KiB；变更后新建会话生效。

## 工作区 MCP

在工作区根目录创建 `mcp.json`。例如，使用 Streamable HTTP 连接已有服务：

```json
{
  "mcpServers": {
    "dot": {
      "type": "http",
      "url": "https://example.com/mcp"
    }
  }
}
```

`http` 和 `streamable-http` 均表示 Streamable HTTP，不支持旧版 SSE 传输。也可配置本地 stdio 服务：

```json
{
  "mcpServers": {
    "example": {
      "command": "python",
      "args": ["server.py"],
      "env": {"SERVICE_TOKEN": "${SERVICE_TOKEN}"}
    }
  }
}
```

启动目录的 `.env` 或进程环境可提供 `${变量名}`；HTTP 的 `headers` 和 URL 查询参数也支持变量替换。不要把密钥直接写入配置文件；启动审批会展示未展开的命令和参数，URL 查询参数及请求头不会展示。请检查本地进程参数及目标地址后再批准。

首次对话时，CLI 或 Web 会逐个请求连接审批；每次调用 MCP 工具还需单独审批，`--allow-actions` 不会跳过 MCP 审批。拒绝连接、配置错误或服务不可用会显示状态，其他内置工具仍可使用。新会话重新读取配置；CLI 退出或 Web 服务关闭时清理连接及子进程。

HTTP 服务返回 OAuth 授权挑战时，使用官方 MCP SDK 进行发现、动态客户端注册和浏览器授权（Authorization Code + PKCE）。CLI 会显示授权链接；Web 会显示可点击的授权链接，完成后会跳转至本机临时回调地址。请只在信任的授权页面登录；授权等待最多 180 秒。HTTP 连接使用系统受信任的 CA 证书并验证服务端证书，企业内部 CA 需先安装到系统信任库。令牌仅保存在当前连接的内存中，不写入磁盘，新会话通常需要重新授权。OAuth 服务需支持 SDK 的标准发现和动态客户端注册；如果服务器需要预注册客户端、特殊认证方式或其他登录流程，目前尚不支持。实际兼容性取决于服务器配置。

## 架构与范围

```text
MiniCLI → AgentSession → Provider (Responses / Chat Completions / Demo)
                ↘ 工具调用 → Tools → 工具结果 → Provider
```

实现直接放在 `src` 目录：`cli.py` 负责交互，`agent.py` 负责会话循环，`provider.py` 对接模型，`tools.py` 实现工具，`skills.py` 和 `mcp_client.py` 处理工作区扩展，`static` 存放 Web 前端资源。

会话保留内存中的对话历史；上下文超过约 40000 字符时，会将较早的完整对话轮次摘要，并保留最近约 12000 字符的完整轮次，再继续调用模型。CLI 消费文本和工具事件；每轮对话最多执行 8 轮工具调用。

| 工具 | 功能 |
| --- | --- |
| `read` | 读取 UTF-8 文件，可按 1 起始行号和行数选择；输出最多 2000 行或 50 KiB |
| `write` | 创建或覆盖 UTF-8 文件，自动创建父目录 |
| `edit` | 在原始文件上批量精确替换，每处必须唯一且不重叠；不支持 pi 的模糊匹配 |
| `bash` | 在工作区执行 shell 命令，Windows 使用 PowerShell，其他系统使用 bash；默认超时 60 秒，最多 3600 秒，返回末尾最多 2000 行或 50 KiB |

`write`、`edit`、`bash` 默认逐次显示参数并要求终端确认；无交互终端时默认拒绝。明确接受风险后可用 `--allow-actions` 跳过确认（包括 `-p` 模式）。命令的标准输出和标准错误会合并；非零退出码和超时会报告为工具错误。超时时 shell 会被终止，但它启动的子进程可能仍在运行。

文件工具只接受工作区内的相对路径，但 **bash 不是沙箱**，可以访问或修改工作区外的文件、环境变量和网络。工具读取的内容和命令输出会发送给配置的模型服务；请仅在信任的工作区和服务中使用。已执行的文件修改或命令不会因模型错误、中断或对话历史回滚而撤销。

这是最小原型，不包含持久化、图片读取、steering 或 follow-up 队列；并非 pi 的完整兼容实现。

## 测试

```powershell
uv run python -m unittest discover -s tests -v
```
