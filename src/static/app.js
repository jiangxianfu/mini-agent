"use strict";

(() => {
  const $ = (id) => document.getElementById(id);
  const ui = {
    sessions: $("sessions"), messages: $("messages"), welcome: $("welcome"),
    form: $("chat-form"), input: $("message-input"), send: $("send-button"),
    newChat: $("new-chat"), clear: $("clear-chat"), error: $("global-error"),
    conversation: $("conversation"), sidebar: $("sidebar"), backdrop: $("backdrop")
  };
  const sessions = [];
  let current = null;
  let creating = false;
  let streaming = false;
  let approvalRequests = 0;

  const locked = () => creating || streaming || approvalRequests > 0;
  const node = (tag, className, text) => {
    const element = document.createElement(tag);
    if (className) element.className = className;
    if (text !== undefined) element.textContent = text;
    return element;
  };

  function showError(text) {
    ui.error.textContent = text || "";
    ui.error.hidden = !text;
  }

  function updateControls() {
    const busy = locked();
    ui.newChat.disabled = busy;
    ui.clear.disabled = busy;
    ui.input.disabled = busy || !current;
    ui.send.disabled = busy || !current || !ui.input.value.trim();
    document.querySelectorAll(".session").forEach((button) => { button.disabled = busy; });
    document.querySelectorAll(".suggestion").forEach((button) => { button.disabled = busy || !current; });
  }

  function renderSessions() {
    ui.sessions.replaceChildren();
    for (const session of sessions) {
      const button = node("button", `session${session === current ? " active" : ""}`);
      button.type = "button";
      button.setAttribute("aria-current", session === current ? "page" : "false");
      button.append(node("span", "session-icon", "◇"), node("span", "session-title", session.title));
      button.addEventListener("click", () => {
        if (locked()) return;
        current = session;
        showError("");
        renderSession();
        closeSidebar();
      });
      ui.sessions.append(button);
    }
    updateControls();
  }

  function renderSession() {
    ui.messages.replaceChildren(...(current ? current.items : []));
    ui.welcome.hidden = Boolean(current && current.items.length);
    renderSessions();
    scrollDown();
  }

  function scrollDown() {
    ui.conversation.scrollTop = ui.conversation.scrollHeight;
  }

  function closeSidebar() {
    ui.sidebar.classList.remove("open");
    ui.backdrop.classList.remove("open");
  }

  async function responseError(response) {
    try {
      const data = await response.json();
      if (data && data.error) return String(data.error);
    } catch (_) {
      // Some network intermediaries return non-JSON errors.
    }
    return `请求失败（HTTP ${response.status}）`;
  }

  async function newSession() {
    if (locked()) return;
    creating = true;
    showError("");
    updateControls();
    try {
      const response = await fetch("/api/sessions", { method: "POST" });
      if (!response.ok) throw new Error(await responseError(response));
      const data = await response.json();
      if (!data || typeof data.session_id !== "string" || !data.session_id) {
        throw new Error("服务器未返回有效的会话 ID");
      }
      current = { id: data.session_id, title: "新对话", items: [] };
      sessions.unshift(current);
      ui.input.value = "";
      resizeInput();
      renderSession();
      closeSidebar();
    } catch (error) {
      showError(`无法创建会话：${error.message || "网络连接失败"}。请点击“新建对话”重试。`);
    } finally {
      creating = false;
      updateControls();
    }
  }

  function resizeInput() {
    ui.input.style.height = "auto";
    ui.input.style.height = `${Math.min(ui.input.scrollHeight, 160)}px`;
    updateControls();
  }

  function addItem(session, element) {
    session.items.push(element);
    if (session === current) {
      ui.welcome.hidden = true;
      ui.messages.append(element);
      scrollDown();
    }
  }

  function assistantMessage(session) {
    const row = node("article", "message assistant");
    const body = node("div", "message-body");
    body.append(node("div", "message-label", "Mini Agent"));
    row.append(node("div", "avatar assistant-avatar", "✳"), body);
    addItem(session, row);
    return body;
  }

  function formatArguments(value) {
    if (typeof value === "string") return value;
    try {
      const result = JSON.stringify(value, null, 2);
      return result === undefined ? "无参数" : result;
    } catch (_) {
      return String(value);
    }
  }

  function approvalCard(session, event, approvals) {
    const card = node("div", "approval-card");
    const title = node("div", "approval-title", `需要你的确认 · ${String(event.name || "工具操作")}`);
    const description = node("div", "", "此操作需要授权，请确认以下参数：");
    const args = node("pre", "approval-args", formatArguments(event.arguments));
    const actions = node("div", "approval-actions");
    const allow = node("button", "approve", "允许");
    const deny = node("button", "", "拒绝");
    const status = node("span", "approval-status", "等待确认");
    const error = node("div", "approval-error");
    allow.type = deny.type = "button";
    actions.append(allow, deny, status);
    card.append(title, description, args, actions, error);
    const approval = { allow, deny, status, error, pending: false, settled: false };
    approvals.push(approval);

    async function respond(approved) {
      if (!streaming || approval.pending || approval.settled) return;
      approval.pending = true;
      approvalRequests++;
      allow.disabled = deny.disabled = true;
      status.textContent = "正在提交…";
      error.textContent = "";
      updateControls();
      try {
        const response = await fetch("/api/approvals", {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ session_id: session.id, approval_id: event.approval_id, approved })
        });
        if (!response.ok) throw new Error(await responseError(response));
        const data = await response.json();
        if (!data || data.ok !== true) throw new Error(data && data.error ? String(data.error) : "服务器未确认审批结果");
        approval.settled = true;
        status.textContent = approved ? "已允许" : "已拒绝";
      } catch (err) {
        error.textContent = `审批提交失败：${err.message || "网络连接失败"}${streaming ? "，请重试。" : "。"}`;
        status.textContent = streaming ? "等待确认" : "对话已结束";
      } finally {
        approval.pending = false;
        approvalRequests--;
        allow.disabled = deny.disabled = approval.settled || !streaming;
        updateControls();
      }
    }
    allow.addEventListener("click", () => respond(true));
    deny.addEventListener("click", () => respond(false));
    return card;
  }

  async function consumeStream(response, handle) {
    if (!response.body) throw new Error("浏览器无法读取流式响应");
    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let dataLines = [];
    let terminal = false;
    function processLine(line) {
      if (line === "") {
        if (!dataLines.length) return;
        let event;
        try {
          event = JSON.parse(dataLines.join("\n"));
        } catch (_) {
          throw new Error("服务器返回了无法解析的事件");
        }
        dataLines = [];
        terminal = handle(event) || terminal;
      } else if (line.startsWith("data:")) {
        dataLines.push(line.slice(5).replace(/^ /, ""));
      }
    }
    try {
      while (!terminal) {
        const chunk = await reader.read();
        buffer += decoder.decode(chunk.value || new Uint8Array(), { stream: !chunk.done });
        let newline;
        while (!terminal && (newline = buffer.indexOf("\n")) !== -1) {
          let line = buffer.slice(0, newline);
          buffer = buffer.slice(newline + 1);
          if (line.endsWith("\r")) line = line.slice(0, -1);
          processLine(line);
        }
        if (chunk.done) {
          if (buffer) processLine(buffer.endsWith("\r") ? buffer.slice(0, -1) : buffer);
          if (dataLines.length) processLine("");
          break;
        }
      }
      if (!terminal) throw new Error("连接意外结束，未收到完成事件");
    } finally {
      await reader.cancel().catch(() => {});
      reader.releaseLock();
    }
  }

  async function sendMessage(message) {
    if (locked() || !current || !message.trim()) return;
    const session = current;
    streaming = true;
    showError("");
    ui.input.value = "";
    resizeInput();
    if (session.title === "新对话" && !session.items.length) {
      session.title = message.trim().replace(/\s+/g, " ").slice(0, 30);
      renderSessions();
    }
    const user = node("article", "message user");
    user.append(node("div", "bubble", message));
    addItem(session, user);
    const body = assistantMessage(session);
    let status = node("div", "activity", "正在连接…");
    body.append(status);
    const approvals = [];
    let textBlock = null;
    let textTail = null;
    let tool = null;
    let toolName = "";
    let summary = null;
    try {
      const response = await fetch("/api/chat", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ session_id: session.id, message })
      });
      if (!response.ok) throw new Error(await responseError(response));
      if (!/^text\/event-stream(?:\s*;|$)/i.test(response.headers.get("content-type") || "")) {
        throw new Error("服务器未返回事件流");
      }
      await consumeStream(response, (event) => {
        if (!event || typeof event.kind !== "string") throw new Error("服务器返回了无效事件");
        switch (event.kind) {
          case "extension_status":
            body.append(node("div", "activity", `◇  ${String(event.text ?? "")}`));
            break;
          case "oauth_authorization": {
            const url = new URL(String(event.url));
            if (url.protocol !== "https:" && !(url.protocol === "http:" &&
                (url.hostname === "127.0.0.1" || url.hostname === "localhost"))) {
              throw new Error("OAuth 授权地址不安全");
            }
            const notice = node("div", "activity", `MCP ${String(event.name)} 需要授权：`);
            const link = node("a", "", "打开授权页面");
            link.href = url.href;
            link.target = "_blank";
            link.rel = "noopener noreferrer";
            notice.append(link);
            body.append(notice);
            break;
          }
          case "model_start":
            textBlock = null;
            summary = null;
            if (status.textContent === "正在连接…") status.remove();
            status = node("div", "activity", `◌  ${String(event.text || "正在请求模型")}`);
            body.append(status);
            break;
          case "reasoning_summary":
            if (!summary) {
              summary = node("details", "summary-card");
              summary.open = true;
              summary.append(node("summary", "", "模型返回的思考摘要"), node("div", "summary-content"));
              body.append(summary);
            }
            summary.lastElementChild.textContent += String(event.text ?? "");
            status.textContent = "◌  正在接收模型摘要";
            break;
          case "text":
            if (status.textContent.startsWith("◌")) {
              status.textContent = status.textContent.replace(/^◌/, "✓").replace("正在继续处理", "模型已处理");
            }
            if (!textBlock) {
              textBlock = node("div", "bubble markdown");
              textTail = node("span", "markdown-tail");
              textBlock.append(textTail);
              body.append(textBlock);
            }
            textTail.textContent += String(event.text ?? "");
            break;
          case "markdown":
            if (!textBlock || typeof event.html !== "string") {
              throw new Error("服务器返回了无效的 Markdown 内容");
            }
            textBlock.innerHTML = event.html;
            textBlock.querySelectorAll("a").forEach((link) => {
              link.target = "_blank";
              link.rel = "noopener noreferrer";
            });
            textTail = node("span", "markdown-tail");
            textBlock.append(textTail);
            break;
          case "tool_start":
            textBlock = null;
            summary = null;
            status.textContent = "✓  模型已请求工具";
            toolName = String(event.text ?? "");
            tool = node("div", "tool-card", `◌  正在使用工具 · ${toolName}`);
            body.append(tool);
            break;
          case "tool_end":
          case "tool_error":
            textBlock = null;
            if (!tool) {
              tool = node("div", "tool-card");
              body.append(tool);
            }
            tool.className = `tool-card${event.kind === "tool_error" ? " error" : ""}`;
            const details = node("details", "tool-details");
            details.append(node("summary", "tool-title", `${event.kind === "tool_error" ? "！ 工具执行失败" : "✓ 工具执行完成"} · ${toolName}`),
                           node("pre", "tool-output", String(event.text ?? "")));
            if (event.kind === "tool_error") details.open = true;
            tool.replaceChildren(details);
            tool = null;
            break;
          case "approval":
            textBlock = null;
            body.append(approvalCard(session, event, approvals));
            break;
          case "error":
            throw new Error(String(event.text || "服务器发生错误"));
          case "done":
            if (status.textContent.startsWith("◌")) status.textContent = "✓  模型处理完成";
            return true;
          default:
            break;
        }
        scrollDown();
        return false;
      });
    } catch (error) {
      status.textContent = "！ 处理未完成";
      body.append(node("div", "message-error", `出错了：${error.message || "网络连接失败"}`));
    } finally {
      if (status.textContent === "正在连接…") status.remove();
      streaming = false;
      approvals.forEach((approval) => {
        approval.allow.disabled = approval.deny.disabled = true;
        if (!approval.settled && !approval.pending) approval.status.textContent = "对话已结束，无法继续审批";
      });
      updateControls();
      scrollDown();
    }
  }

  ui.form.addEventListener("submit", (event) => {
    event.preventDefault();
    sendMessage(ui.input.value);
  });
  ui.input.addEventListener("input", resizeInput);
  ui.input.addEventListener("keydown", (event) => {
    if (event.key === "Enter" && !event.shiftKey && !event.isComposing && event.keyCode !== 229) {
      event.preventDefault();
      sendMessage(ui.input.value);
    }
  });
  ui.newChat.addEventListener("click", newSession);
  ui.clear.addEventListener("click", newSession);
  $("open-sidebar").addEventListener("click", () => {
    ui.sidebar.classList.add("open");
    ui.backdrop.classList.add("open");
  });
  $("close-sidebar").addEventListener("click", closeSidebar);
  ui.backdrop.addEventListener("click", closeSidebar);
  document.querySelectorAll(".suggestion").forEach((button) => {
    button.addEventListener("click", () => {
      if (locked() || !current) return;
      ui.input.value = button.dataset.prompt;
      resizeInput();
      ui.input.focus();
    });
  });
  updateControls();
  newSession();
})();
