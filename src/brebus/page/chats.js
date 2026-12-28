/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/* chats.js - Brebus's page (app.html): the conversations, their messages drawn, the tools, the attachments. build.sh puts it into
   the page where app.html includes it. */
/* conversations, a file each in Brebus's data folder */
let convs = [], cur = null;
const newId = () => Date.now().toString(36) + "-" + Math.random().toString(36).slice(2, 8);
/* what a chat is doing now, never kept: a summary being written */
const CONV_NOW = new Set(["compacting"]);
/* a chat's title as shown: "New chat", the one kept for a chat with no
   words to name it (provisionalTitle), in the page's language */
const chatTitle = (t) => !t || t === "New chat" ? T("New chat") : t;
/* the chats whose last save the workspace did not keep (saveConv) */
const unsaved = new Set();
/* one POST of a chat's file: "" when the workspace kept it, else why not */
async function postConv(id, body) {
  try {
    const r = await fetch("/brebus/chats/" + id, {method: "POST", body});
    if (r.ok) return "";
    return (await r.json().catch(() => ({}))).error || "HTTP " + r.status;
  } catch (e) { return e.message || "no answer"; }
}
/* a chat written to its file: true when the workspace kept it. fetch does
   not fail on a refusal (HTTP 400: the disk full, the folder gone), and a
   save that failed left the file as it was before with nothing said - the
   messages since gone at the next start (issue #103). Now tried three
   times, then said, once a chat until a save of it goes through; the chat
   stays in the page, and saveLater tries again. */
async function saveConv(c) {
  c.updated = Date.now();
  const body = JSON.stringify(c, (k, v) => CONV_NOW.has(k) ? undefined : v);
  let why = "";
  for (let tries = 0; tries < 3; tries++) {
    if (tries) await new Promise((r) => setTimeout(r, 300 * tries));
    why = await postConv(c.id, body);
    if (!why) break;
  }
  if (!why) unsaved.delete(c.id);
  else if (!unsaved.has(c.id)) {
    unsaved.add(c.id);
    say(T("This chat could not be written to the workspace: {why}. Its messages are still here; Brebus tries again every half minute, and at the next message. Do not close Brebus until it is saved, or copy what you need.", {why}), T("Chat not saved"));
  }
  refreshTree(); /* its title, its place among the newest */
  return !why;
}
/* the open chat, where its last save failed, written again when nothing
   is being written to it */
setInterval(() => { if (cur && unsaved.has(cur.id) && !busy) saveConv(cur); }, 30000);
/* a reply or a summary being written to the open chat (busy): when it is
   over and kept (runTurn, compactChat) */
let turnEnd = null;
/* before another chat takes the open one's place: true when it may. A
   turn works on the open chat (cur, the page's log); leaving in the middle
   of one put the rest of the reply into the chat opened and saved that
   one, the reply's own chat never written (issue #103). So the user is
   asked, the reply stopped, and what it wrote kept first. */
async function leaveChat() {
  if (!busy) return true;
  if (!await yes(T("A reply is being written in this chat. Leaving stops it; what it has written so far is kept."), T("Stop the reply?"), T("Stop and leave"))) return false;
  if (busy) busy.abort();
  await turnEnd;
  return true;
}
async function readConvs() {
  /* those the first Brebus kept in the browser, moved once */
  let old = [];
  try { old = JSON.parse(localStorage.getItem("brebus.convs") || "[]"); } catch (e) {}
  if (old.length) {
    for (const c of old) {
      c.id = newId(); c.updated = Date.now();
      await saveConv(c);
    }
    try { localStorage.removeItem("brebus.convs"); } catch (e) {}
  }
  convs = (await ask("chats")).chats;
}
async function openConv(id) {
  followLog = true; /* a chat opened at its end */
  const r = await fetch("/brebus/chats/" + id);
  cur = r.ok ? await r.json() : null;
  /* a chat saved while it was being summarized, by a Brebus before this
     one: nothing is being written now */
  if (cur) for (const k of CONV_NOW) delete cur[k];
  /* its tools allowed always: those unused for longer than the user allows
     ask again (Settings, Services) */
  if (cur && cur.approvals) {
    const age = settings._approvals ? settings._approvals.age : 86400;
    for (const [k, a] of Object.entries(cur.approvals))
      if (age === 0 || !(typeof a.used === "number" && a.used <= Date.now()) ||
          (age > 0 && Date.now() - a.used > age * 1000)) delete cur.approvals[k];
  }
  listConvs(); drawLog();
  if (typeof thinkButton === "function") thinkButton();
}
/* the chats of every recent workspace, searched as the user types */
let searchTimer = null;
async function searchChats() {
  const q = $("#csearch").value.trim();
  const box = $("#hits");
  box.innerHTML = "";
  $("#tree").classList.toggle("finding", !!q);
  if (!q) return;
  const j = await ask("chats/search?q=" + encodeURIComponent(q));
  if (!j.chats.length) {
    const n = document.createElement("div"); n.className = "hitnote note"; n.textContent = T("Nothing found.");
    box.appendChild(n); return;
  }
  for (const h of j.chats) {
    const d = document.createElement("div");
    d.className = "hit";
    d.innerHTML = `${esc(chatTitle(h.title))}<small>📁 ${esc(h.workspace_name)}${h.snippet ? " · " + esc(h.snippet) : ""}</small>`;
    d.title = h.workspace;
    d.onclick = async () => {
      $("#csearch").value = ""; searchChats();
      await goChat(h.workspace, h.id);
    };
    box.appendChild(d);
  }
  if (j.more) {
    const n = document.createElement("div"); n.className = "hitnote note";
    n.textContent = Tn(j.more, "and {n} more: say more words", "and {n} more: say more words"); box.appendChild(n);
  }
}
$("#csearch").addEventListener("input", () => {
  clearTimeout(searchTimer); searchTimer = setTimeout(() => searchChats().catch(() => {}), 250);
});
/* the side bar's chats and the chat's own bar, drawn again */
function listConvs() {
  markTree();
  chatBar();
}
function newConv() {
  followLog = true;
  /* written, and listed, with its first message (sendAsk) */
  cur = {id: newId(), title: "", model: "", system: "", messages: [], updated: Date.now()};
  show("chat");
  listConvs(); drawLog();
  if (typeof thinkButton === "function") thinkButton();
}
/* a new chat of no project: in the free chats' place */
async function newFree() {
  if (!await leaveChat()) return;
  if (!ws.free) { await wsOpen("", "free", "new"); show("chat"); return; }
  newConv();
}
async function renameConv() {
  const t = await input(T("A title for this chat"), cur.title || "");
  if (t === null) return;
  cur.title = t.trim();
  delete cur.autoTitle; /* the user's: no title of the model's over it */
  await saveConv(cur);
  const e = convs.find((c) => c.id === cur.id); if (e) e.title = cur.title;
  listConvs(); refreshTree();
}
async function deleteConv() {
  if (!await leaveChat()) return;
  if (!await yes(T('"{title}" and its messages are deleted from the workspace.', {title: chatTitle(cur.title)}), T("Delete this chat?"), T("Delete"))) return;
  await fetch("/brebus/chats/" + cur.id, {method: "DELETE"});
  convs = convs.filter((c) => c.id !== cur.id);
  cur = null;
  const live = convs.filter((c) => !c.archived);
  if (live.length) await openConv(live[0].id); else newConv();
  refreshTree();
}
async function exportConv(c) {
  if (!c || c instanceof Event) c = cur;
  /* a PDF is printed from the page that shows the chat: offered for the
     chat open only */
  const open = c === cur;
  const how = await dialog({title: T("Export this chat"), text: open
      ? T("As a Markdown or plain text file in the project's exports/, or as a PDF through the system's print dialog (Print to file).")
      : T("As a Markdown or plain text file in the project's exports/. A PDF: open the chat, then Export in its menu."),
    buttons: [{label: "Markdown", value: "md", primary: true}, {label: T("Text"), value: "txt"},
              ...(open ? [{label: "PDF", value: "pdf"}] : []), {label: T("Cancel"), value: "no"}]});
  if (how.button === "no") return;
  if (how.button === "pdf") {
    document.title = chatTitle(cur.title); window.print(); document.title = "Brebus"; return;
  }
  /* the words said, not the tools' calls and answers */
  const said = c.messages.filter((m) => (m.role === "user" || m.role === "assistant") && m.content);
  /* the file in the page's language: its headings, who said what */
  const title = chatTitle(c.title), out = [];
  if (how.button === "txt") {
    out.push(title, "=".repeat(Math.min(title.length, 72)), "");
    for (const m of said) out.push(m.role === "user" ? T("You:") : T("Assistant:"), m.content, "");
  } else {
    out.push(`# ${title}`, "");
    for (const m of said) out.push(`## ${m.role === "user" ? T("You") : T("Assistant")}`, "", m.content, "");
  }
  /* saved by Brebus where the chat is kept: a window has no downloads */
  const r = await fetch("/brebus/export", {method: "POST",
    body: JSON.stringify({name: c.title || "chat", ext: how.button, text: out.join("\n")})});
  const j = await r.json();
  say(r.ok ? j.path : j.error || T("not saved"), r.ok ? T("Exported") : T("Not exported"));
}

/* a copy of a chat, whole or up to one of its replies, beside it: to take
   the conversation another way and keep the first. where: the project (or
   the free chats) of a chat of the side bar that is not the one open */
async function branchConv(c, upto, where) {
  if (busy) return;
  if (c !== cur && !c.messages) return;
  const ms = upto === undefined ? c.messages : c.messages.slice(0, upto + 1);
  const n = {...JSON.parse(JSON.stringify(c)), id: newId(), messages: JSON.parse(JSON.stringify(ms)),
    /* named first by what it is: the side bar shows a title's beginning */
    /* in the page's language, as a title the user gave: kept so */
    title: upto === undefined ? T("Copy of {title}", {title: chatTitle(c.title)}) : T("Branch of {title}", {title: chatTitle(c.title)}), archived: false, updated: Date.now()};
  delete n.approvals; /* a new chat: its tools ask again */
  if (where !== undefined && where !== ws.path) {
    await fetch(`/brebus/chats/${n.id}?ws=${encodeURIComponent(where)}`, {method: "POST", body: JSON.stringify(n)});
    refreshTree(); say(T('"{title}" is beside it.', {title: n.title}));
    return;
  }
  await saveConv(n);
  /* the artifacts written in the messages it takes keep the data they had
     saved (window.storage) as they were at that point; the later ones'
     stay behind */
  const titles = [...new Set(n.messages.filter((m) => m.role === "assistant" && m.content)
    .flatMap((m) => artParts(m.content)).filter((p) => p.art && !p.art.open).map((p) => p.art.title))];
  if (titles.length)
    await fetch("/brebus/artifact-store/copy", {method: "POST",
      body: JSON.stringify({from: c.id, to: n.id, titles, upto: n.messages.length})}).catch(() => {});
  convs.unshift({id: n.id, title: n.title, model: n.model || "", updated: n.updated, messages: n.messages.length});
  await openConv(n.id);
}

/* the reasoning and the tools' boxes the user opened: a message is drawn
   anew at each piece of a reply, and a box would close again at once */
const opened = new WeakSet();
function keepOpen(t, m) {
  if (opened.has(m)) t.open = true;
  t.addEventListener("toggle", () => { if (t.open) opened.add(m); else opened.delete(m); });
}

/* the pictures a reply names from the workspace - ![a circle](circle.svg),
   a file its Python code wrote - shown in it, read through Brebus (an img
   runs no script, an SVG's neither); addresses of the web are not loaded */
const PICTURE = /!\[([^\]\n]*)\]\(\s*<?([^()\s<>]+\.(?:png|jpe?g|gif|webp|svg|bmp))>?\s*\)/gi;
function wsFile(name) {
  if (!ws.path) return null;
  name = name.replace(/^sandbox:/, "");
  const m = name.match(/^\/mnt\/data\/(.*)$/); /* the cage's own name for the workspace */
  if (m) name = m[1];
  else if (/^[a-z][a-z0-9+.-]*:\/\//i.test(name)) return null; /* the web's */
  else if (/^([A-Za-z]:)?[\\/]/.test(name)) return name; /* a whole path: Brebus decides */
  const sep = ws.path.includes("\\") ? "\\" : "/";
  return ws.path.replace(/[\\/]+$/, "") + sep + name.replace(/^\.[\\/]/, "").replace(/[\\/]/g, sep);
}
/* a picture of the workspace, beside the chat in the artifacts' pane: as
   the picture it is, its SVG's text under Code, the file kept where it is */
let fileShown = null;
async function artShowFile(path, title) {
  artShown = null; artFrame = null; fileShown = {path, title}; viewShown = null;
  $("#artzoom").hidden = false;
  /* the file is in the workspace already: nothing to download or copy */
  $("#artdown").hidden = $("#artcopy").hidden = true;
  if ($("#artpane").hidden && innerWidth < 1500 && !$("#side").classList.contains("mini")) {
    navMini(true, false); navAuto = true;
  }
  $("#artpane").hidden = false;
  $("#arttitle").textContent = title;
  $("#artver").hidden = true;
  $("#arterr").hidden = true;
  $("#artview").hidden = !/\.svg$/i.test(path);
  for (const b of $("#artview").children) b.classList.toggle("on", b.dataset.v === artMode);
  $("#artpath").textContent = path;
  $("#artopen").hidden = false;
  const body = $("#artbody");
  body.innerHTML = "";
  try {
    const blob = await fileBlob(path);
    if (artMode !== "preview" && /\.svg$/i.test(path)) {
      const pre = document.createElement("pre"); pre.textContent = await blob.text();
      pre.dataset.lang = "xml"; body.append(pre); highlight(pre);
    } else {
      /* an img runs no script, an SVG's neither; as a data: address, the
         only kind the page's policy lets in */
      const img = document.createElement("img");
      img.className = "artpic"; img.alt = title;
      img.src = await dataURL(blob.type === "application/octet-stream" && /\.svg$/i.test(path)
                              ? new Blob([await blob.text()], {type: "image/svg+xml"}) : blob);
      body.append(img);
    }
  } catch (e) {
    const p = document.createElement("p"); p.className = "note";
    p.textContent = T("{title}: not found in the workspace ({path})", {title, path}); body.append(p);
  }
  artZoomApply();
}
/* the pictures a reply names, by their paths */
function picRefs(text) {
  const out = [];
  for (const m of (text || "").matchAll(PICTURE)) {
    const path = wsFile(m[2]);
    if (path) out.push({path, title: m[1] || m[2].split(/[\\/]/).pop()});
  }
  return out;
}
/* a reply's text: a picture it names from the workspace a card that opens
   it beside the chat, where the Markdown puts it (inside a list, a table) */
function renderText(el, text) {
  render(el, text, {image: (src, alt) => {
    if (!/\.(?:png|jpe?g|gif|webp|svg|bmp)$/i.test(src)) return null;
    const path = wsFile(src);
    if (!path) return null;
    const title = alt || src.split(/[\\/]/).pop();
    const c = document.createElement("button");
    c.className = "artcard";
    c.innerHTML = `<span>🖼</span><span><b>${esc(title)}</b><br><small>${esc(src)} · ${T("open it beside the chat")}</small></span>`;
    c.title = T("Open it beside the chat");
    c.onclick = () => artShowFile(path, title);
    return c;
  }});
}

function bubble(m) {
  const d = document.createElement("div");
  d.className = "msg " + m.role;
  if (m.think) {
    const t = document.createElement("details");
    t.className = "think";
    /* Markdown, as the model writes it there too */
    t.innerHTML = `<summary>${T("Reasoning")}</summary><div class="thinktext text"></div>`;
    renderText(t.lastChild, busy && cur && m === cur.messages.at(-1) ? mdStreaming(m.think) : m.think);
    keepOpen(t, m);
    d.append(t);
  }
  if (m.role === "tool") {
    const t = document.createElement("details");
    keepOpen(t, m);
    t.innerHTML = `<summary>${esc(toolLabel(m))}${m.denied ? " " + T("(not allowed)") : ""}</summary>`;
    const pre = document.createElement("pre");
    pre.textContent = (m.args ? T("arguments:") + " " + m.args + "\n\n" : "") + (m.content || "");
    t.append(pre); d.append(t);
    /* its server's view (MCP Apps): beside the chat, a card here opens it */
    if (m.view && m.raw) {
      const c = document.createElement("button");
      c.className = "artcard";
      c.innerHTML = `<span>🗺</span><span><b>${esc(svcLabel(toolService(m.name)) || toolLabel(m))}</b><br><small>${T("open it beside the chat")}</small></span>`;
      c.title = T("Open it beside the chat");
      c.onclick = () => artShowView(m);
      d.append(c);
    }
    return d;
  }
  const body = document.createElement("div");
  if (m.role === "assistant") {
    const parts = m.content ? artParts(m.content) : [];
    const writing = busy && cur && m === cur.messages.at(-1);
    for (const p of parts) {
      if (p.text !== undefined) {
        if (!p.text.trim()) continue;
        /* the part still coming: its marks closed for now (mdStreaming) */
        const t = document.createElement("div"); t.className = "text";
        renderText(t, writing && p === parts.at(-1) ? mdStreaming(p.text) : p.text); body.append(t);
        if (!busy || m !== cur.messages.at(-1)) decorate(t);
      } else {
        const c = document.createElement("button");
        c.className = "artcard";
        c.innerHTML = `<span>📄</span><span><b>${esc(p.art.title)}</b><br><small>${esc(p.art.type)}${p.art.open ? " · " + T("being written…") : " · " + T("open it beside the chat")}</small></span>`;
        c.title = p.art.open ? T("Being written") : T("Open it beside the chat");
        if (!p.art.open) c.onclick = () => artShow(p.art.title);
        body.append(c);
      }
    }
    if (!parts.length && m.tool_calls) body.textContent = "…";
    /* the reply being written and nothing of it yet: a sign it works */
    else if (!parts.length && m.think && busy && cur && m === cur.messages.at(-1)) {
      /* reasoning, folded: still a sign it works, its seconds and the line
         it is writing; a click opens it */
      const line = m.think.trim().split("\n").filter((x) => x.trim()).at(-1) || "";
      const s = Math.max(0, Math.round((Date.now() - (m.thinkAt || m.t)) / 1000));
      body.className = "reasoning";
      body.title = T("Open the reasoning");
      body.innerHTML = `<span class="working" role="status" aria-label="${T("Reasoning")}">${PINTA}</span><span class="reading">${T("Reasoning… {s} s", {s: num(s)})}</span><span class="thinkline"></span>`;
      body.lastChild.textContent = line.length > 160 ? "…" + line.slice(-160) : line;
      body.onclick = () => { const t = d.querySelector("details.think"); if (t) t.open = true; };
    } else if (!parts.length && busy && cur && m === cur.messages.at(-1))
      /* the five points of Prabanta's pintadera, swelling in turn */
      body.innerHTML = `<span class="working" role="status" aria-label="${T("Thinking")}" title="${T("Thinking")}">${PINTA}</span>${m.reading && m.reading.total ? `<span class="reading">${T("Reading your message… {p}%", {p: num(Math.floor(100 * m.reading.done / m.reading.total))})}</span>` : ""}`;
  } else body.textContent = m.content || "";
  d.append(body);
  if (m.attached && m.attached.length) {
    const a = document.createElement("div");
    a.className = "att";
    a.textContent = "📎 " + m.attached.map((x) => x.name).join(", ");
    d.append(a);
  }
  if (m.found) {
    const f = document.createElement("details");
    f.className = "att";
    f.innerHTML = `<summary>${T("Passages found in the documents")}</summary>`;
    const pre = document.createElement("pre");
    pre.style.whiteSpace = "pre-wrap"; pre.textContent = m.found;
    f.append(pre); d.append(f);
  }
  return d;
}
/* a reply being written, drawn again in place: its reasoning's box kept,
   only its text changed - a box replaced at every piece could not be
   clicked open (pressed on one, released on the next) */
function redraw(el, m) {
  const fresh = bubble(m);
  const old = el.querySelector(":scope > details.think");
  const now = fresh.querySelector(":scope > details.think");
  if (!old || !now) return el.replaceWith(fresh);
  renderText(old.querySelector(".thinktext"), busy && cur && m === cur.messages.at(-1) ? mdStreaming(m.think) : m.think);
  now.remove();
  while (old.nextSibling) old.nextSibling.remove();
  while (old.previousSibling) old.previousSibling.remove();
  el.className = fresh.className;
  el.append(...fresh.childNodes);
}
function drawLog() {
  if (typeof ctxRing === "function") ctxRing();
  const log = $("#log");
  log.innerHTML = "";
  const ms = cur ? cur.messages : [];
  const sum = summaryNow();
  ms.forEach((m, k) => {
    if (sum && k === sum.upto) log.append(summaryLine());
    const box = bubble(m);
    /* a turn: the message's box and, under it, outside it, its line - the
       buttons and what is known of it (when, how fast) - the box as wide
       as the line at least */
    const turn = document.createElement("div");
    turn.className = "turn " + m.role;
    turn.append(box);
    const d = document.createElement("div");
    d.className = "msgfoot";
    /* each message's own actions: copy; a question changed and asked
       again, gone back to, or taken to a new chat; a reply read aloud,
       written again (the last one), its versions paged through */
    const act = (ic, title, run) => {
      const b = document.createElement("button");
      b.type = "button"; b.className = "msgico"; b.title = title;
      b.setAttribute("aria-label", title);
      b.innerHTML = icon(ic);
      b.onclick = run;
      return b;
    };
    const copy = (b) => {
      const done = () => { b.innerHTML = icon("check"); setTimeout(() => { b.innerHTML = icon("copy"); }, 1200); };
      /* the clipboard's API, or the old way where it is refused */
      const old = () => {
        const t = Object.assign(document.createElement("textarea"), {value: m.content || ""});
        t.style.position = "fixed"; t.style.opacity = "0"; document.body.append(t); t.select();
        const ok = document.execCommand("copy"); t.remove();
        if (ok) done();
      };
      if (navigator.clipboard) navigator.clipboard.writeText(m.content || "").then(done).catch(old);
      else old();
    };
    if (m.role === "user") {
      if (m.t) d.append(when(m.t));
      if (!busy) {
        const bar = document.createElement("div");
        bar.className = "msgacts";
        const c = act("copy", T("Copy this message"), () => copy(c));
        bar.append(c);
        if (!cur.archived) {
          bar.append(act("pencil", T("Change this message and ask again from it"), () => editMessage(k)));
          bar.append(act("restore", T("Go back to here: this message and what follows are taken away, its words put back in the field"), () => rewindTo(k)));
        }
        d.append(bar);
      }
    }
    if (m.role === "assistant" && m.content && !busy) {
      const bar = document.createElement("div");
      bar.className = "msgacts";
      const c = act("copy", T("Copy this reply"), () => copy(c));
      bar.append(c);
      if (!cur.archived) bar.append(act("branch", T("A new chat with the conversation up to this reply, to go on another way"), () => branchConv(cur, k)));
      if (!cur.archived && server.running && !(summaryNow() && k < cur.summary.upto))
        bar.append(act("fold", T("Summarize up to here: the model reads a summary in place of these messages, to make room"), () => summarizeTo(k)));
      if ("speechSynthesis" in window)
        bar.append(act("speakLoud", T("Read this reply aloud (again: stop)"), () => {
          if (speechSynthesis.speaking) { speechSynthesis.cancel(); return; }
          speakReply(m, true);
        }));
      d.append(bar);
    }
    if (m.role === "assistant" && k === ms.length - 1 && !busy && !cur.archived) {
      const bar = d.querySelector(".msgacts") || d.appendChild(Object.assign(document.createElement("div"), {className: "msgacts"}));
      if (m.variants && m.variants.length > 1) {
        const prev = document.createElement("button"), next = document.createElement("button");
        prev.className = next.className = "msgact";
        prev.textContent = "‹"; next.textContent = "›";
        prev.title = T("The earlier version of this reply"); next.title = T("The later version of this reply");
        prev.disabled = m.vi === 0; next.disabled = m.vi === m.variants.length - 1;
        prev.onclick = () => showVariant(m, m.vi - 1);
        next.onclick = () => showVariant(m, m.vi + 1);
        const n = document.createElement("span");
        n.textContent = `${m.vi + 1}/${m.variants.length}`;
        bar.append(prev, n, next);
      }
    }
    /* a reply's buttons first, then how fast it came and when */
    if (m.role === "assistant" && (m.speed || m.t)) {
      const info = document.createElement("span");
      info.className = "msginfo";
      if (m.speed) info.append(m.speed);
      if (m.speed && m.t) info.append(" · ");
      if (m.t) info.append(when(m.t));
      d.append(info);
    }
    if (d.childNodes.length) turn.append(d);
    log.append(turn);
  });
  if (sum && sum.upto === ms.length) log.append(summaryLine());
  const busyLine = compactingLine();
  if (busyLine) log.append(busyLine);
  if (followLog) log.scrollTop = log.scrollHeight;
}
/* how long ago, in words: now, 5 min ago, 3 h ago, 2 days ago (its title
   the date and time); the words kept up to date every half minute */
function agoText(t) {
  const s = Math.max(0, (Date.now() - t) / 1000);
  if (s < 45) return T("now");
  if (s < 3600) return T("{n} min ago", {n: num(Math.round(s / 60))});
  if (s < 86400) return T("{n} h ago", {n: num(Math.round(s / 3600))});
  return Tn(Math.round(s / 86400), "{n} day ago", "{n} days ago");
}
function when(t) {
  const e = document.createElement("span");
  e.className = "msgwhen";
  e.dataset.t = t;
  e.textContent = agoText(t);
  e.title = dateTime(t);
  return e;
}
setInterval(() => {
  for (const e of document.querySelectorAll(".msgwhen")) put(e, "textContent", agoText(+e.dataset.t));
}, 30000);
/* back to message k: it and what follows go, its words in the field */
async function rewindTo(k) {
  if (busy) return;
  const m = cur.messages[k];
  const after = cur.messages.length - k;
  if (!await yes(after === 1
      ? T("This message is taken away; its words go back in the field.")
      : Tn(after - 1, "This message and the one after it are taken away; its words go back in the field. A branch first keeps them, if you want them.",
           "This message and the {n} after it are taken away; its words go back in the field. A branch first keeps them, if you want them."),
    T("Go back to here?"), T("Go back"))) return;
  cur.messages = cur.messages.slice(0, k);
  await saveConv(cur);
  /* its artifacts' saved data as they were then */
  await fetch("/brebus/artifact-store/rewind", {method: "POST",
    body: JSON.stringify({chat: cur.id, upto: k})}).catch(() => {});
  drawLog();
  $("#ask").value = m.content || "";
  growAsk();
  $("#ask").focus();
}
/* while a reply is written, the chat follows it to its end only as long as
   the user stays there: scrolled up to read, it is left where it is */
let followLog = true;
$("#log").addEventListener("scroll", () => {
  const l = $("#log");
  followLog = l.scrollHeight - l.scrollTop - l.clientHeight < 48;
});
/* one button inside the field: an arrow to send, a square to stop while
   the reply comes (Esc stops it too) */
const ICON_SEND = '<svg viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"><path d="M12 19V5M5 12l7-7 7 7"/></svg>';
const ICON_STOP = '<svg viewBox="0 0 24 24"><rect x="6" y="6" width="12" height="12" rx="2" fill="currentColor"/></svg>';
let busy = null; /* the AbortController of the reply coming */
let rec = null; /* the voice being recorded (side.js, dictate) */
function sendButton() {
  const b = $("#send");
  /* the field empty: a microphone, to dictate */
  const mic = !busy && !$("#ask").value.trim();
  b.innerHTML = busy || rec ? ICON_STOP : mic ? icon("mic") : ICON_SEND;
  b.classList.toggle("rec", !!rec);
  b.title = busy ? T("Stop (Esc)") : rec ? T("Stop recording: what you said is written in the field")
    : mic ? T("Dictate: speak, then click again") : T("Send (Enter)");
  b.setAttribute("aria-label", busy ? T("Stop") : mic ? T("Dictate") : T("Send"));
  /* a model being loaded, with no reply under way: nothing to send to yet */
  const loading = !!modelLoading && !busy;
  const ask = $("#ask");
  if (!ask.dataset.hint) ask.dataset.hint = ask.placeholder;
  ask.disabled = loading;
  ask.placeholder = loading ? $("#loaded").textContent || T("Loading the model…") : ask.dataset.hint;
  b.disabled = loading;
}
function growAsk() {
  const t = $("#ask");
  t.style.height = "auto";
  t.style.height = t.scrollHeight + 2 + "px";
  sendButton();
}
function stopReply() { if (busy) busy.abort(); }
/* the tools of the workspace (janas-docs, janas-files), and those that
   only read */
let tools = {tools: [], read_only: []};
async function readTools() {
  try { tools = await ask("tools"); } catch (e) { tools = {tools: [], read_only: []}; }
  const has = (n) => tools.tools.some((t) => t.function && t.function.name === n);
  $("#usedocs").disabled = !has("docs_search");
  $("#usetools").disabled = !tools.tools.length;
  /* Python: where the cage has it; on Windows also where it can be
     installed on the user's word (pyinstall.c) */
  try { pyState = await ask("python"); } catch (e) { pyState = {needed: false}; }
  const canInstall = pyState.needed && !pyState.installed;
  $("#usecode").disabled = !has("python") && !canInstall;
  $("#usecode").parentElement.hidden = !has("python") && !canInstall;
  if (canInstall) $("#usecode").checked = false;
  /* the embedding model of janas-docs: words only without one */
  const em = tools.embedding_models || [];
  $("#wsemb").hidden = !ws.path;
  $("#embnote").textContent = em.length
    ? T("The documents are searched by their words, and by their meaning with an embedding model, which finds what is said in other words. It indexes them again when changed.")
    : T("The documents are searched by their words alone: get qwen3-embedding-0.6b in Find models to search them by their meaning too.");
  $("#embsel").hidden = !em.length;
  $("#embsel").innerHTML = em.map((n) => `<option value="${esc(n)}"${n === tools.embedding ? " selected" : ""}>${esc(n)}</option>`).join("") +
    `<option value="none"${tools.embedding ? "" : " selected"}>${T("words only")}</option>`;
}
const pref = (k, d) => { try { const v = localStorage.getItem(k); return v === null ? d : v === "1"; } catch (e) { return d; } };
$("#usedocs").checked = pref("brebus.usedocs", true);
$("#usetools").checked = pref("brebus.usetools", true);
$("#usecode").checked = pref("brebus.usecode", false);
$("#useart").checked = pref("brebus.useart", true);
for (const id of ["usedocs", "usetools", "usecode", "useart"])
  $("#" + id).onchange = () => { try { localStorage.setItem("brebus." + id, $("#" + id).checked ? "1" : "0"); } catch (e) {} };
/* Python on Windows: downloaded only once the user says so */
let pyState = {needed: false};
const mb = (n) => (n / 1e6).toFixed(0) + " MB";
$("#usecode").addEventListener("change", async (e) => {
  if (!e.target.checked || !pyState.needed || pyState.installed) return;
  e.target.checked = false;
  const d = await dialog({title: T("Install Python for Run code?"),
    text: T("To run the model's code Brebus needs Python, which Janas does not carry. It downloads Python {version} from python.org and numpy and matplotlib from PyPI ({size} in all), checks each file against the fingerprint written in Brebus, and installs them in your AppData folder, for Brebus alone. Nothing is downloaded unless you say so; you can remove it from Settings, Python for Run code.", {version: pyState.version, size: mb(pyState.total)}),
    buttons: [{label: T("Install"), value: "ok", primary: true}, {label: T("Cancel"), value: "no"}]});
  if (d.button !== "ok") return;
  await installPython();
  if (pyState.installed) { e.target.checked = true; try { localStorage.setItem("brebus.usecode", "1"); } catch (x) {} }
});
async function installPython() {
  await fetch("/brebus/python/install", {method: "POST", body: "{}"});
  for (;;) {
    pyState = await ask("python");
    $("#loaded").textContent = pyState.running
      ? T("Installing Python: {step} - {done} of {total}", {step: pyState.step, done: mb(pyState.done), total: mb(pyState.total)})
      : pyState.error ? T("Python not installed: {error}", {error: pyState.error}) : T("Python installed.");
    if (!pyState.running) break;
    await new Promise((r) => setTimeout(r, 1000));
  }
  if (pyState.error) say(T("Python was not installed: {error}", {error: pyState.error}));
  await readTools();
  status();
}

async function callTool(name, args) {
  const r = await fetch("/brebus/tools/call", {method: "POST",
    body: JSON.stringify({name, arguments: args})});
  const j = await r.json();
  return r.ok ? j : {result: j.error || "the tool did not answer", is_error: true};
}

/* attachments waiting for the next message */
let pending = [];
function drawChips() {
  $("#chips").innerHTML = pending.map((a, i) =>
    `<span>📎 ${esc(a.name)} <button data-i="${i}" title="${T("Remove")}">×</button></span>`).join("");
  for (const b of document.querySelectorAll("#chips button"))
    b.onclick = () => { pending.splice(+b.dataset.i, 1); drawChips(); };
}
const kb = (n) => n < 1e6 ? (n / 1024).toFixed(0) + " KB" : (n / 1048576).toFixed(1) + " MB";
/* files of the browser's computer sent to Brebus, kept in the
   workspace's sources/ and attached */
async function uploadFiles(files) {
  if (!ws.path) { wsShow(true); return; }
  for (const f of files) {
    $("#attach").textContent = "…";
    const r = await fetch("/brebus/upload?name=" + encodeURIComponent(f.name), {method: "POST", body: f});
    const j = await r.json().catch(() => ({}));
    $("#attach").textContent = "+";
    if (!r.ok) { say((j.error || T("not sent")) + ": " + f.name); continue; }
    pending.push(j); drawChips();
  }
}
$("#upfile").onchange = () => { const f = [...$("#upfile").files]; $("#upfile").value = ""; uploadFiles(f); };
/* a file dropped on the chat: sent and attached */
for (const el of [$("#log"), $("#form")]) {
  el.addEventListener("dragover", (e) => { if (e.dataTransfer?.types?.includes("Files")) e.preventDefault(); });
  el.addEventListener("drop", (e) => {
    if (!e.dataTransfer?.files?.length) return;
    e.preventDefault();
    uploadFiles([...e.dataTransfer.files]).catch((x) => say(x.message));
  });
}
async function attach() {
  if (!ws.path) { wsShow(true); return; }
  let src;
  if (!ws.window) {
    /* from a browser: a file of this computer is sent; one of the machine
       Brebus runs on is chosen there, or a web address given */
    const d = await dialog({title: T("Attach"), text: T("A file of this computer is sent to Brebus and kept in the workspace's sources/. Or one of the computer Brebus runs on, by its path or chosen there, or a web address."),
      input: "", buttons: [{label: T("Send a file…"), value: "up", primary: true}, {label: T("OK"), value: "ok"}, {label: T("Choose there…"), value: "browse", beside: true}, {label: T("Cancel"), value: "no"}]});
    if (d.button === "no") return;
    if (d.button === "up") { $("#upfile").click(); return; }
    src = d.button === "browse" ? await pick(true, T("Attach a file")) : d.value;
  } else if (ws.window) {
    const d = await dialog({title: T("Attach"), text: T("A file of this computer, by its full path, or a web address (downloaded into the workspace's sources/)."),
      input: "", buttons: [{label: T("OK"), value: "ok", primary: true}, {label: T("Browse…"), value: "browse", beside: true}, {label: T("Cancel"), value: "no"}]});
    if (d.button === "no") return;
    src = d.button === "browse" ? await pick(true, T("Attach a file")) : d.value;
  }
  src = (src || "").trim();
  if (!src) return;
  let mode = "copy";
  if (!/^https?:\/\//.test(src)) {
    const i = await (await fetch("/brebus/attach", {method: "POST",
      body: JSON.stringify({source: src, mode: "info"})})).json();
    if (i.error) { say(i.error); return; }
    if (!i.inside) {
      /* copied into the workspace, or read where it is: copying offered up
         to 100 MB, the choice remembered for files of that size if asked */
      const big = i.bytes > 100 * 1048576, key = "brebus.attach." + (big ? "big" : "small");
      let kept = null;
      try { kept = localStorage.getItem(key); } catch (e) {}
      if (kept === "copy" || kept === "place") mode = kept;
      else {
        const copy = {label: T("Copy into the workspace"), value: "copy", primary: !big};
        const place = {label: T("Read it where it is"), value: "place", primary: big};
        const d = await dialog({title: T("Attach {name}", {name: src.split("/").pop()}),
          text: T("{size}. A copy keeps the workspace whole and is read again as it is now; read where it is, it is added to the folders read only and follows its changes.", {size: kb(i.bytes)}),
          buttons: big ? [place, copy, {label: T("Cancel"), value: "no"}] : [copy, place, {label: T("Cancel"), value: "no"}],
          remember: big ? T("Do the same for files over 100 MB") : T("Do the same for files up to 100 MB")});
        if (d.button === "no") return;
        mode = d.button;
        if (d.remember) try { localStorage.setItem(key, mode); } catch (e) {}
      }
    }
  }
  $("#attach").textContent = "…";
  const r = await fetch("/brebus/attach", {method: "POST", body: JSON.stringify({source: src, mode})});
  const j = await r.json();
  $("#attach").textContent = "+";
  if (!r.ok) { say(j.error || T("not attached")); return; }
  pending.push(j); drawChips();
  if (mode === "place") readFolders();
}
$("#attach").onclick = () => attach().catch((e) => say(e.message));

const WHOLE = 24000; /* characters of a document put whole into a message */
/* what the model reads of a user's message: its text, the documents
   attached, the passages found */
function userContent(m) {
  let c = m.content;
  const sees = modelInfo[server.model]?.vision;
  for (const a of m.attached || []) {
    if (a.media === "image" && !sees)
      c += `\n\n[A picture was attached, ${a.name}; this model does not see pictures.]`;
    else if (a.media === "image")
      continue; /* sent as the picture itself (apiMessages) */
    else if (a.media === "audio" && a.transcript !== undefined)
      c += `\n\n<transcript of="${a.name}">\n${a.transcript}\n</transcript>`;
    else if (a.media === "audio")
      c += `\n\n[A recording was attached, ${a.name}, which could not be transcribed: ${a.unread || "no speech model"}.]`;
    else if (a.text !== undefined && a.text.length <= WHOLE && !a.cut)
      c += `\n\n<document name="${a.name}" path="${a.path}">\n${a.text}\n</document>`;
    else if (a.text !== undefined)
      c += `\n\n[Attached: ${a.path}, ${kb(a.bytes)}, too long to be put here whole: search it with docs_search, or read it with docs_read.]`;
    else
      c += `\n\n[Attached: ${a.path}, which could not be read: ${a.unread}.]`;
  }
  if (m.found)
    c += "\n\n[Passages found in the user's documents for this question, each with its document. Use them if they answer, and name the documents you use; say so if they do not answer.]\n" + m.found;
  return c;
}
