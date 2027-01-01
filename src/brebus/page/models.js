/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/* models.js - Brebus's page (app.html): the models' settings, Hugging Face, the downloads, the server. build.sh puts it into
   the page where app.html includes it. */
/* each model's settings, kept by Brebus, used when it is loaded */
let settings = {};
const CTX_OWN = 16384; /* janas-server's context when none is asked */
/* the contexts to choose from: 4,096 tokens and each double, up to the
   most the model was trained for, that one too (40,960...), 1,048,576 at
   most (Brebus's own bound); 262,144 when the model does not say */
function ctxSizes(max) {
  const top = max >= 512 ? Math.min(max, 1 << 20) : 262144, out = [];
  for (let n = 4096; n < top; n *= 2) out.push(n);
  out.push(top);
  return out;
}
/* "32,768 tokens (about 25,000 words)": a word of English is about 4/3 of
   a token, two figures of it */
function ctxText(n) {
  const w = n * 0.75, p = Math.pow(10, Math.max(0, Math.floor(Math.log10(w)) - 1));
  return T("{n} tokens (about {w} words)", {n: num(n), w: num(Math.round(w / p) * p)});
}
function setForm(x) {
  const v = settings[x.name] || {};
  const sizes = ctxSizes(x.context);
  const other = v.context && !sizes.includes(v.context);
  const most = sizes[sizes.length - 1];
  return `<form class="setf plain" data-m="${esc(x.name)}" onsubmit="return false">
    <label>${T("How much of the chat it keeps in mind")}
      <select name="context"><option value="">${T("{size}: Janas's own", {size: ctxText(Math.min(CTX_OWN, most))})}</option>
        ${sizes.map((n) => `<option value="${n}"${v.context === n ? " selected" : ""}>${
          n === x.context ? T("{size}: the most this model takes", {size: ctxText(n)}) : ctxText(n)}</option>`).join("")}
        ${other ? `<option value="${esc(String(v.context))}" selected>${esc(ctxText(v.context))}</option>` : ""}</select>
      <span class="note">${T("More is remembered with more, but it takes more memory and the first answer of a long chat comes later. When it fills up, the earlier messages are summarized to make room (the ring under the field shows how full it is).")}</span></label>
    <label${x.thinks === false || x.thinks === 0 ? " hidden" : ""}>${T("Think before answering")}
      <select name="think"><option value="">${T("no")}</option><option value="on"${v.think === true || (v.think === undefined && x.think_advised) ? " selected" : ""}>${T("yes")}</option></select>
      ${x.think_advised ? `<span class="note">${T("Turning reasoning off is not advised for this model: it answers better with it.")}</span>` : ""}
      <span class="note">${T("Some models can reason step by step before they answer: better on hard questions, slower on every one. The reasoning is shown, folded, above the answer. This is how a new chat starts; the brain under the chat's field turns it on or off for that chat, at any message. Other programs choose with each request.")}</span></label>
    <details><summary>${T("Sampling")}</summary>
      <p class="note">${T("How it chooses its words, for every chat and every program that does not say otherwise; a chat can still change them for itself.")}</p>
      ${samplingFields((v.sampling || {}), x.recommended || {}, {reset: "Reset to the model's recommendation", presets: true})}
    </details>
    <details class="cardbox" data-m="${esc(x.name)}"><summary>${T("About this model")}</summary><div class="mcard note">…</div></details>
    <details class="tmplbox" data-m="${esc(x.name)}"><summary>${T("Chat template")}</summary>
      <p class="note">${T("How a conversation is written for the model: the template its makers put in its file (Jinja), which Janas follows for every chat. Change it only if you know why: a wrong template makes the model answer badly.")}</p>
      <textarea name="template" rows="14" spellcheck="false" class="mono" data-orig="" placeholder="${T("Opening the model's template...")}">${esc(v.template || "")}</textarea>
      <button type="button" class="act quiet tmplreset">${T("Reset to the model's template")}</button>
      <label>${T("Template variables")}
        <textarea name="kwargs" rows="2" spellcheck="false" class="mono" placeholder='{"enable_thinking": false}'>${esc(v.kwargs ? JSON.stringify(v.kwargs) : "")}</textarea>
        <span class="note">${T("Given to the template with every request, as a JSON object: a variable its template reads, such as a reasoning effort.")}</span></label>
    </details>
    <details class="advbox" data-m="${esc(x.name)}"><summary>${T("Advanced")}</summary>
      <p class="calrow"><span class="note">${v.calibration === "manual"
        ? T("Set up by you: the devices below. Calibrating lets Janas measure what runs fastest here instead.")
        : T("Calibrated by Janas on this computer: it measures what runs fastest here, once, and keeps it.")}</span>
        <button type="button" class="act quiet calagain" data-m="${esc(x.name)}">${T("Calibrate again")}</button></p>
      <label class="tog"><input type="checkbox" name="eco"${v.eco ? " checked" : ""}> ${T("Save energy: leave the graphics card out")}
        <span class="note">${T("The processor does the work, with the NPU if there is one. It can be slower:")} <span class="ecocost"></span></span></label>
      ${[["prompt_on", T("Where it reads your message"), T("the message and the documents given with it, before it answers")],
         ["drafts_on", T("Where it checks its guesses"), T("words guessed ahead, checked a few at a time, to answer faster")],
         ["reply_on", T("Where it writes the reply"), T("one word at a time")]].map(([n, t, about]) => `
      <label>${t}
        <select name="${n}"><option value="">${T("chosen by Janas, measuring this computer")}</option>
          ${[["cpu", T("the processor")], ["gpu", T("the graphics card (GPU)")], ["npu", T("the NPU")], ["npu+gpu", T("the NPU and the GPU together")]]
            .map(([d, l]) => `<option value="${d}"${v[n] === d ? " selected" : ""}>${l}</option>`).join("")}</select>
        <span class="note">${about}</span></label>`).join("")}
      <p class="note">${T("Janas tries what this computer has and keeps the fastest; Info shows what it chose. Choose here only to try a device, or to leave one free. The processor always takes part.")}</p>
      <label>${T("How it reaches the graphics card")}
        <select name="gpu_api"><option value="">${T("chosen by Janas: Vulkan, or the card's maker's own where there is no Vulkan")}</option>
          ${[["vulkan", T("Vulkan (every maker)")], ["cuda", "CUDA (NVIDIA)"], ["hip", T("HIP (AMD, with ROCm or the HIP SDK)")]]
            .map(([d, l]) => `<option value="${d}"${v.gpu_api === d ? " selected" : ""}>${l}</option>`).join("")}</select>
        <span class="note">${T("Vulkan does the most on the card; CUDA and HIP are its makers' own ways, for the parts Janas has written for them.")}</span></label>
      <label>${T("How exactly it keeps the chat in mind")}
        <select name="kv"><option value="">${T("chosen by Janas: 8 bits, the values at 4 where memory is short, 16 for Gemma 4")}</option>
          ${[["8", T("8 bits")], ["16", T("16 bits: the most exact, twice the memory")],
             ["k8v4", T("keys at 8 bits, values at 4: less memory")],
             ["fp16", T("half floats (fp16), as llama.cpp keeps them")],
             ["bf16", T("bfloat16 (bf16), as the model's makers keep them")]]
            .map(([d, l]) => `<option value="${d}"${v.kv === d ? " selected" : ""}>${l}</option>`).join("")}</select>
        <span class="note">${T("What it has read of the chat is kept as numbers (the KV cache): fewer bits leave more memory to the model and to longer chats, more bits keep them closer to the model's own arithmetic.")}</span></label>
      <label>${T("Loops of a model that runs its middle layers more than once (Dory 2.0)")}
        <select name="loops"><option value="">${T("as the model's file says")}</option>
          ${["1", "2", "3", "4"].map(d => `<option value="${d}"${v.loops === d ? " selected" : ""}>${d}</option>`).join("")}</select>
        <span class="note">${T("More loops give better answers and slower ones. Only for models that loop: the others take no notice.")}</span></label>
      <label>${T("What a looping model keeps of the chat, loop by loop")}
        <select name="loop_cache"><option value="">${T("as the model's file says")}</option>
          ${[["per-loop", T("a memory for each loop")], ["last-loop", T("one memory for all the loops: less memory")]]
            .map(([d, l]) => `<option value="${d}"${v.loop_cache === d ? " selected" : ""}>${l}</option>`).join("")}</select></label>
      <label>${T("Chats answered at the same time")} <input name="parallel" type="number" min="1" max="8" placeholder="${T("from the memory")}" value="${esc(String(v.parallel || ""))}">
        <span class="note">${T("For other programs using the model through the server too: each one takes memory of its own.")}</span></label>
    </details>
    <span class="note">${T("These take effect the next time the model is loaded.")}</span></form>`;
}
async function saveSettings(f) {
  const v = {};
  const c = parseInt(f.context.value, 10), p = parseInt(f.parallel.value, 10);
  if (c >= 512) v.context = c;
  if (p >= 1 && p <= 8) v.parallel = p;
  if (f.think.value) v.think = f.think.value === "on";
  else if ((modelInfo[f.dataset.m] || {}).think_advised) v.think = false; /* a no that is not the model's own start */
  if (f.eco.checked) v.eco = true;
  for (const n of ["prompt_on", "drafts_on", "reply_on", "gpu_api", "kv", "loops", "loop_cache"]) if (f[n].value) v[n] = f[n].value;
  /* its sampling: what is filled (kept as it was when the breakers are
     not JSON, which is said) */
  const smp = samplingRead(f);
  const old = settings[f.dataset.m] || {};
  if (old.calibration) v.calibration = old.calibration; /* calibration.js's */
  /* a device chosen by hand: set up by the user from now on */
  if (["prompt_on", "drafts_on", "reply_on"].some((n) => v[n])) v.calibration = "manual";
  const keep = smp || old.sampling;
  if (keep && Object.keys(keep).length) v.sampling = keep;
  /* its template: the user's when it is not the model's (as it was when
     the model's was never opened here); its variables, a JSON object */
  const tp = f.template.value, orig = f.template.dataset.orig;
  if (orig ? tp.trim() && tp !== orig : old.template) v.template = orig ? tp : old.template;
  const kw = f.kwargs.value.trim();
  if (kw) {
    let o = null;
    try { o = JSON.parse(kw); } catch (e) {}
    if (o && typeof o === "object" && !Array.isArray(o)) v.kwargs = o;
    else { say(T("The template variables are not a JSON object: they are kept as they were.")); if (old.kwargs) v.kwargs = old.kwargs; }
  }
  settings[f.dataset.m] = v;
  await fetch("/brebus/settings", {method: "POST", body: JSON.stringify(settings)});
}

/* a file of Hugging Face: hf:owner/repo/file, or its page's address
   (huggingface.co/owner/repo/blob/main/file, or resolve/) */
function hfSpec(t) {
  t = t.trim();
  const m = t.match(/^https?:\/\/(?:www\.)?huggingface\.co\/([\w.-]+)\/([\w.-]+)\/(?:blob|resolve)\/[\w.-]+\/([^?#]+)/);
  if (m) return `hf:${m[1]}/${m[2]}/${decodeURIComponent(m[3])}`;
  return t.startsWith("hf:") ? t : "";
}
/* one field, Enter to go: an address gets that file, words search; its
   × (a search field's own, as every field's, no button beside them)
   clears it, and the results with it */
function clearHf() {
  $("#hfres").innerHTML = "";
  $("#hftab").hidden = true;
  put($("#hfcount"), "textContent", "");
  hfData = [];
}
const isAddress = (v) => /^(https?:\/\/|hf:)/i.test(v.trim());
$("#hfsearch").q.addEventListener("input", () => {
  if (!$("#hfsearch").q.value.trim()) clearHf();
});
function hfGet(v) {
  const spec = hfSpec(v);
  if (!/^hf:[\w.-]+\/[\w.-]+\/[\w.\/-]+\.(gguf|jns)$/.test(spec)) {
    say(T("A GGUF or JNS file of Hugging Face: its address, or hf:owner/repo/file.gguf"));
    return;
  }
  getModel(spec);
}

/* Hugging Face searched by words, through Brebus: its most downloaded
   100, a table sorted by a click on a column (by name at first) */
/* a count of the Hub, short: 1.2M, 35k (not i18n.js's num) */
const hfCount = (n) => n >= 1e6 ? (n / 1e6).toFixed(1) + "M" : n >= 1e3 ? (n / 1e3).toFixed(0) + "k" : String(n);
let hfData = [], hfSort = {k: "name", dir: 1};
function drawHf() {
  const key = {name: (m) => m.name.toLowerCase(), owner: (m) => m.owner.toLowerCase(),
    downloads: (m) => m.downloads, likes: (m) => m.likes, created: (m) => m.created || ""}[hfSort.k];
  const rows = [...hfData].sort((a, b) => {
    const u = key(a), v = key(b);
    const c = typeof u === "string" ? u.localeCompare(v, undefined, {numeric: true}) : u - v;
    return (c || a.id.localeCompare(b.id)) * hfSort.dir;
  });
  for (const th of document.querySelectorAll("#hftab th.sort")) {
    th.dataset.dir = th.dataset.k === hfSort.k ? (hfSort.dir > 0 ? "up" : "down") : "";
    th.classList.toggle("on", th.dataset.k === hfSort.k);
    th.title = T("Sort by this column; again for the other way");
  }
  const when = (m) => m.created ? new Date(m.created).toLocaleDateString(LOCALE, {year: "numeric", month: "short", day: "numeric"}) : "";
  $("#hfres").innerHTML = rows.map((m) =>
    `<tr class="hfm" data-r="${esc(m.id)}" tabindex="0" title="${T("Show its files: their sizes, whether they run here, Get")}">
       <td><span class="hfcell"><span class="hfarrow">›</span><b>${esc(m.name)}</b></span></td><td>${esc(m.owner)}</td>
       <td class="num">${hfCount(m.downloads)}</td><td class="num">${hfCount(m.likes)}</td><td class="num">${esc(when(m))}</td></tr>
     <tr class="hfx" data-r="${esc(m.id)}" hidden><td colspan="5"><div class="hffiles"></div></td></tr>`).join("");
  for (const r of document.querySelectorAll("#hfres tr.hfm")) {
    r.onclick = () => hfFiles(r.dataset.r);
    r.onkeydown = (e) => { if (e.key === "Enter" || e.key === " ") { e.preventDefault(); hfFiles(r.dataset.r); } };
  }
}
for (const th of document.querySelectorAll("#hftab th.sort"))
  th.onclick = () => {
    if (hfSort.k !== th.dataset.k) { hfSort.k = th.dataset.k; hfSort.dir = 1; }
    else hfSort.dir = -hfSort.dir;
    drawHf();
  };
$("#hfsearch").onsubmit = async () => {
  const q = $("#hfsearch").q.value.trim();
  if (!q) return false;
  if (isAddress(q)) { hfGet(q); return false; }
  put($("#hfcount"), "textContent", T("Searching…"));
  const j = await ask("hf/search?q=" + encodeURIComponent(q));
  if (j.error) { put($("#hfcount"), "textContent", j.error); return false; }
  hfData = j.models.map((m) => {
    const [owner, name] = m.id.includes("/") ? m.id.split("/") : ["", m.id];
    return {...m, owner, name};
  });
  put($("#hfcount"), "textContent", hfData.length ? Tn(hfData.length, "{n} model found", "{n} models found") : T("Nothing found with GGUF files."));
  $("#hftab").hidden = !hfData.length;
  drawHf();
  return false;
};
$("#hfsearch").q.addEventListener("search", () => { if (!$("#hfsearch").q.value.trim()) clearHf(); });
/* the files' columns as wide as their longest words in this language:
   the state, the widest of its seven; Check and Get, the wider of the
   two - measured once, off the screen, in the rows' own styles */
let hfWidths = null;
function fitHfCols(box) {
  if (!hfWidths) {
    const m = document.createElement("div");
    m.className = "hff";
    m.style.cssText = "position:absolute;visibility:hidden;left:-9999px;top:0;display:block";
    const states = [["Found", ""], ["Converted here", "fits"], ["Loaded here", "fits"], ["Likely to run", "fits"],
                    ["Not supported yet", "big"], ["Not available", "big"], ["Not known", ""]];
    m.innerHTML = states.map(([l, c]) => `<span class="hfst" style="display:inline-flex;width:max-content"><span class="badge ${c}">${esc(T(l))}</span></span>`).join("")
      + `<span class="hfact" style="display:block"><button class="act quiet" style="width:auto">${T("Check")}</button><button class="act quiet" style="width:auto">${T("Get")}</button></span>`;
    box.appendChild(m);
    const st = Math.max(...[...m.querySelectorAll(".hfst")].map((e) => e.getBoundingClientRect().width));
    const bt = Math.max(...[...m.querySelectorAll("button")].map((e) => e.getBoundingClientRect().width));
    m.remove();
    hfWidths = {st: Math.ceil(st) + 2, bt: Math.ceil(bt) + 2};
  }
  box.style.setProperty("--hfs", hfWidths.st + "px");
  box.style.setProperty("--hfb", Math.max(hfWidths.bt, 80) + "px");
}
async function hfFiles(repo) {
  const row = document.querySelector(`#hfres tr.hfm[data-r="${CSS.escape(repo)}"]`);
  const x = document.querySelector(`#hfres tr.hfx[data-r="${CSS.escape(repo)}"]`);
  const box = x.querySelector(".hffiles");
  if (!x.hidden) { x.hidden = true; row.classList.remove("open"); return; }
  x.hidden = false;
  row.classList.add("open");
  box.innerHTML = `<div class="note hff">${T("Reading…")}</div>`;
  const j = await ask("hf/files?repo=" + encodeURIComponent(repo));
  if (j.error) { box.innerHTML = `<div class="note hff">${esc(j.error)}</div>`; return; }
  box.innerHTML = j.files.map((f) => {
    const why = f.split ? T("split in parts: not taken yet") : f.mmproj ? T("a vision encoder, not a model") : "";
    const st = fileState(f.file);
    const gguf = /\.gguf$/i.test(f.file);
    return `<div class="hff" data-f="${esc(f.file)}"><span class="fname" title="${esc(f.file)}">${esc(f.file)}</span>
      <span class="fsize" title="${gguf ? T("Converting it here takes about twice its size free on the disk") : ""}">${gib(f.bytes)}${gguf ? ` · ${T("{size} to convert", {size: gib(f.bytes * 2)})}` : ""}</span>
      <span class="hfst" title="${esc(st.tip)}"><span class="badge ${st.cls}">${esc(st.label)}</span></span>
      <span class="hfact">${why ? `<span class="fwhy">${why}</span>` : `${!st.final && gguf ? `<button class="act quiet chk" title="${T("Read the file's first megabyte from Hugging Face: does this engine run its kind of model?")}">${T("Check")}</button>` : ""}${
        st.final ? `<button class="act quiet get" disabled title="${T("It is in My models already")}">${T("Get")}</button>`
                 : `<button class="act quiet get" data-s="hf:${esc(repo)}/${esc(f.file)}" data-b="${f.bytes || 0}" title="${T("Download it, convert it for Janas and check it")}">${T("Get")}</button>`}`}</span></div>`;
  }).join("") || `<div class="note hff">${T("No GGUF or JNS file.")}</div>`;
  fitHfCols(box);
  for (const b of box.querySelectorAll("button.get")) b.onclick = () => getModel(b.dataset.s, +b.dataset.b);
  /* a file looked at before its download: its header read for its kind,
     a spinner in the button's place meanwhile (its words went on two
     lines) */
  for (const b of box.querySelectorAll("button.chk"))
    b.onclick = async () => {
      const r = b.closest(".hff"), file = r.dataset.f;
      b.disabled = true;
      b.style.width = b.offsetWidth + "px";
      b.innerHTML = `<span class="spin" aria-label="${esc(T("Checking…"))}"></span>`;
      const c = await ask(`hf/check?repo=${encodeURIComponent(repo)}&file=${encodeURIComponent(file)}`).catch(() => ({state: "unknown"}));
      const st = {
        likely: {label: T("Likely to run"), cls: "fits", tip: T("Its kind of model ({arch}) is one this engine runs. Not yet proven: the conversion and the first load will tell.", {arch: c.arch})},
        unsupported: {label: T("Not supported yet"), cls: "big", tip: T("Its kind of model ({arch}) is not one this engine runs yet: the conversion would refuse it.", {arch: c.arch})},
        closed: {label: T("Not available"), cls: "big", tip: T("{why}. A gated model must be accepted on its page first, with a token.", {why: c.why || T("Hugging Face would not give it")})},
        unknown: {label: T("Not known"), cls: "", tip: T("Its header could not be read: only a conversion would tell.")},
      }[c.state] || {label: T("Not known"), cls: "", tip: ""};
      r.querySelector(".hfst").innerHTML = `<span class="badge ${st.cls}" title="${esc(st.tip)}">${esc(st.label)}</span>`;
      r.querySelector(".hfst").title = st.tip;
      b.remove(); /* Get keeps its place, the second of the two */
    };
}

/* how far a file of the Hub is from running here: found; converted
   (its JNS among the models); loaded now */
function fileState(file) {
  /* by their letters and digits alone: Qwen3-0.6B-Q4_K_M is the
     catalog's qwen3-0.6b-q4km */
  const key = (s) => s.replace(/^.*\//, "").replace(/\.(gguf|jns)$/i, "").toLowerCase().replace(/[^a-z0-9]/g, "");
  const name = Object.keys(modelInfo).find((n) => key(n) === key(file)) || "";
  if (name && isLoaded(name))
    return {label: T("Loaded here"), cls: "fits", final: true, tip: T("Converted, checked and running now.")};
  if (name)
    return {label: T("Converted here"), cls: "fits", final: true, tip: T("Converted and checked: it is in My models.")};
  return {label: T("Found"), cls: "", tip: T("Listed on Hugging Face: whether it runs here is not known yet. Check reads its header; Get downloads it, converts it and checks it.")};
}

/* downloads, by janas-get: several at once, followed every second while
   any goes on */
let getting = false, getTimer = 0;
/* the licence its repository on Hugging Face declares, shown before a
   download: agreed to, or the download is not started */
async function licenceAgreed(name) {
  let repo = "";
  const hf = /^hf:([\w.-]+\/[\w.-]+)\//.exec(name);
  if (hf) repo = hf[1];
  else if (catalog && catalog.models) repo = (catalog.models.find((x) => x.name === name) || {}).repo || "";
  if (!repo) return true; /* nothing to ask of: as before */
  const page = "https://huggingface.co/" + repo;
  const j = await fetch("/brebus/hf/files?repo=" + encodeURIComponent(repo)).then((r) => r.json()).catch(() => ({}));
  const lic = j.license_name || j.license;
  const link = j.license_link && /^https?:\/\//.test(j.license_link) ? j.license_link : page;
  const html = (lic
    ? T("Its makers give it under this licence: <b>{l}</b>.", {l: esc(lic)})
    : T("Its page on Hugging Face does not name a licence."))
    + ` <a href="${esc(link)}" target="_blank" rel="noopener">${T("Read it")}</a>`
    + (j.gated ? "<br>" + T("Its makers ask whoever downloads it to agree to their terms on its page first.") : "")
    + "<br><br>" + T("Downloading it, you accept its licence.");
  const d = await dialog({title: T("The licence of {name}", {name: hf ? repo : name}), html,
    buttons: [{label: T("Get"), value: "ok", primary: true}, {label: T("Cancel"), value: "no"}]});
  return d.button === "ok";
}
/* a GGUF of Hugging Face: kept as it is, or converted ("jns"); a JNS as
   it is; "" cancelled */
async function chooseHfForm(spec) {
  if (!/\.gguf$/i.test(spec)) return "jns";
  const d = await dialog({title: T("Keep it as it is, or convert it?"),
    html: T("Janas opens a GGUF as it is, with the same answers as converted. Converted, its experts are read in one piece and, where memory runs short, at fewer bits: faster where the model does not fit in memory, and the better one to run several models at once. As it is, it stays one file that other programs (llama.cpp and the like) read too."),
    buttons: [{label: T("Convert it"), value: "jns", primary: true}, {label: T("Keep it as it is"), value: "gguf"}, {label: T("Cancel"), value: ""}]});
  return d.button || "";
}
/* where the model fits whole in memory, which form to keep: the converted
   file or the GGUF as it is (discussion #89); "" cancelled */
async function chooseForm(name) {
  const e = catalog && catalog.models ? catalog.models.find((x) => x.name === name) : null;
  if (!e || !e.gguf_file) return "jns";
  const html = (e.gguf_fits
    ? T("{name} fits whole in this machine's memory, so it can be kept in either form, with the same answers from both.", {name: esc(name)})
    : T("{name} does not fit whole in this machine's memory: part of it is read from the disk while it answers, and there the converted file is faster. The answers are the same from both.", {name: esc(name)}))
    + "<br><br>" + (e.gguf_fits
      ? T("<b>Converted file</b> (.jns, {gb} GB): Janas's own. Its experts are read in one piece and, where memory runs short, at fewer bits: the better one to run several models at once, each with less memory.", {gb: e.jns_gb.toFixed(1)})
      : T("<b>Converted file</b> (.jns, {gb} GB), recommended here: its experts are read in one piece and, where memory runs short, at fewer bits.", {gb: e.jns_gb.toFixed(1)}))
    + "<br><br>" + (e.gguf_fits
      ? T("<b>Original GGUF</b> ({gb} GB): opened as it is, one file that other programs (llama.cpp and the like) read too.", {gb: e.gguf_gb.toFixed(1)})
      : T("<b>Original GGUF</b> ({gb} GB): opened as it is, one file that other programs (llama.cpp and the like) read too; slower here.", {gb: e.gguf_gb.toFixed(1)}));
  const d = await dialog({title: T("Which form of {name}?", {name}), html,
    buttons: [{label: T("Converted file"), value: "jns", primary: true}, {label: T("Original GGUF"), value: "gguf"}, {label: T("Cancel"), value: ""}]});
  return d.button || "";
}
async function getModel(name, bytes) {
  if (!await licenceAgreed(name)) return;
  const form = name.startsWith("hf:") ? await chooseHfForm(name) : await chooseForm(name);
  if (!form) return;
  /* got again: its ended boxes may show again */
  for (const k of [...dlClosed]) if (k.startsWith(name + "|")) { dlClosed.delete(k); dlFading.delete(k); }
  /* its buttons off at once, before the first status comes back */
  for (const b of document.querySelectorAll("button.get, button.vget"))
    if ((b.dataset.m || b.dataset.s) === name) { b.disabled = true; b.textContent = T("Getting…"); }
  await startGet(name, bytes, form);
}
/* a download asked of janas-get, in the form chosen ("" a file of Hugging
   Face's, as it is) */
async function startGet(name, bytes, form) {
  const r = await fetch("/brebus/get/start", {method: "POST", body: JSON.stringify({model: name, bytes: bytes || 0, form: form || ""})});
  const j = await r.json();
  if (!r.ok) { say(j.error || T("it did not start")); getStatus(); return; }
  getStatus();
}
/* the ended downloads' boxes closed (by their X, or by themselves after a
   while), by model and outcome; a new Get of that model shows it again */
const dlClosed = new Set(), dlFading = new Map();
let dlLast = "";
async function getStatus() {
  const all = (await ask("get")).downloads || [];
  const box = $("#dl");
  /* not a NUL between them: an attribute's NUL is read back as another
     character, and the box's X found no box to close */
  const key = (g) => g.model + "|" + g.code;
  const shown = all.filter((g) => g.running || !dlClosed.has(key(g)));
  box.hidden = !shown.length;
  const html = shown.map((g) => {
    if (g.running) {
      const bar = g.total_gb ? T("{done} of {total} GB ({p}%), {speed} MB/s", {done: g.done_gb.toFixed(2), total: g.total_gb.toFixed(2), p: g.percent, speed: g.mb_s}) : "";
      const step = g.step.startsWith(g.model + ": ") ? g.step.slice(g.model.length + 2) : g.step;
      /* the bar the whole width; under it the figures on the left, Stop on
         the right, its edge the bar's: the figures change, it stays */
      return `<div class="dlone"><div><b>${esc(g.model)}</b>: ${esc(step || T("starting"))}</div>
        <progress max="100" value="${g.percent}"></progress>
        <div class="dlrow"><span class="mono">${esc(bar)}</span><button class="act quiet dlstop" data-m="${esc(g.model)}" title="${T("Stop the download: Get again goes on from where it stopped")}">${T("Stop")}</button></div></div>`;
    }
    const k = key(g);
    return `<div class="dlone dlend${dlFading.get(k) === "fade" ? " fading" : ""}" data-k="${esc(k)}"><span>${g.code === 0 ? T("<b>{m}</b> is ready: load it in My models.", {m: esc(g.model)})
      : g.code === -2 ? T("<b>{m}</b>: stopped. Get it again to go on from where it was.", {m: esc(g.model)})
      : T("<b>{m}</b> did not download: {why}", {m: esc(g.model), why: esc(g.said || T("janas-get ended with {code}", {code: g.code}))})}</span>
      ${g.code !== 0 ? `<button class="act quiet dlgo" data-m="${esc(g.model)}" data-f="${esc(g.form || "")}" title="${T("Download it again from where it stopped")}">${T("Resume")}</button>
      <button class="act quiet dlrm" data-m="${esc(g.model)}" title="${T("Delete what was downloaded so far: a new Get starts from the beginning")}">${T("Delete the partial file")}</button>` : ""}
      <button class="act quiet dlx" title="${T("Close")}" aria-label="${T("Close")}">×</button></div>`;
  }).join("");
  /* drawn again only when something in it changed: a box redrawn under the
     pointer loses its tooltip (and its hover) every second */
  if (html !== dlLast) {
    dlLast = html;
    box.innerHTML = html;
    for (const b of box.querySelectorAll(".dlstop"))
      b.onclick = async () => { await fetch("/brebus/get/stop", {method: "POST", body: JSON.stringify({model: b.dataset.m})}); getStatus(); };
    for (const b of box.querySelectorAll(".dlx"))
      b.onclick = () => { dlClosed.add(b.closest(".dlend").dataset.k); getStatus(); };
    for (const b of box.querySelectorAll(".dlgo"))
      b.onclick = () => { dlClosed.add(b.closest(".dlend").dataset.k); startGet(b.dataset.m, 0, b.dataset.f); };
    for (const b of box.querySelectorAll(".dlrm"))
      b.onclick = async () => {
        const r = await fetch("/brebus/get/clean", {method: "POST", body: JSON.stringify({model: b.dataset.m})});
        const j = await r.json();
        if (!r.ok) { say(j.error || T("it was not deleted")); return; }
        dlClosed.add(b.closest(".dlend").dataset.k);
        say(j.removed ? T("The partial file of {m} is deleted.", {m: b.dataset.m}) : T("There was no partial file of {m}.", {m: b.dataset.m}));
        getStatus();
      };
  }
  /* one that ended well closes by itself: ten seconds, then a second's
     fading; one that failed stays, its reason with it, until closed */
  for (const g of shown)
    if (!g.running && g.code === 0 && !dlFading.has(key(g))) {
      const k = key(g);
      dlFading.set(k, "wait");
      setTimeout(() => {
        dlFading.set(k, "fade");
        const el = [...box.querySelectorAll(".dlend")].find((e) => e.dataset.k === k);
        if (el) el.classList.add("fading");
        setTimeout(() => { dlClosed.add(k); getStatus().catch(() => {}); }, 1000);
      }, 10000);
    }
  /* a Get whose download goes on: off, saying so (a second click would
     start it twice); on again when it ends */
  const busyNames = new Set(all.filter((g) => g.running).map((g) => g.model));
  for (const b of document.querySelectorAll("button.get, button.vget")) {
    const name = b.dataset.m || b.dataset.s;
    if (!name) continue; /* in My models already: off for good */
    const on = busyNames.has(name);
    put(b, "disabled", on);
    put(b, "textContent", on ? T("Getting…") : T("Get"));
  }
  const going = all.some((g) => g.running);
  clearTimeout(getTimer);
  if (going) { getting = true; getTimer = setTimeout(() => getStatus().catch(() => {}), 1000); return; }
  if (getting) { getting = false; await mine(); await status(); }
}
let server = {running: false, loaded: []};
/* a model among those loaded (several may be, each with its server) */
const isLoaded = (name) => (server.loaded || []).some((l) => l.model === name);
let ctxOf = {}; /* the context each model was loaded with, by its name */
async function status() {
  server = await ask("server");
  /* the context the model runs with, as Ollama's /api/ps tells it */
  if (server.running && !ctxOf[server.model])
    try {
      const ps = await (await fetch("/api/ps")).json();
      const m = (ps.models || [])[0];
      if (m && m.context_length) ctxOf[server.model] = m.context_length;
    } catch (e) {}
  server.context = server.running ? ctxOf[server.model] || 0 : 0;
  if (typeof ctxRing === "function") ctxRing();
  if (typeof readReasons === "function") readReasons();
  /* the model under the chat: the one running, or the one that will be */
  const next = nextModel(), known = Object.keys(modelInfo).length > 0;
  /* written only when it changes: rewriting what the pointer is over, even
     with the same words, hides its tooltip until the pointer leaves */
  put($("#modelbtn").firstChild, "textContent", server.running ? server.model
    : next || (known ? T("Choose a model") : "…"));
  $("#modelbtn").classList.toggle("off", !server.running);
  if (!modelLoading)
    put($("#loaded"), "textContent", server.running ? "" : next ? T("loads with your message") : "");
  $("#modelset").hidden = !(server.running || next);
  const base = (u) => u.replace(/\/v1$/, "");
  const srvHtml = server.running
    ? `<dt>${T("Model")}</dt><dd>${esc(server.model)}</dd>
       <dt>${T("Address for programs")}</dt><dd><code>${esc(server.url)}</code> <span class="note">${T("for those that speak OpenAI's language (most); <code>{base}</code> for those that speak Ollama's or Anthropic's", {base: esc(base(server.url))})}</span></dd>
       ${server.lan_url ? `<dt>${T("On the local network")}</dt><dd><code>${esc(server.lan_url)}</code>, <code>${esc(base(server.lan_url))}</code></dd>` : ""}
       ${server.https ? `<dt>${T("Certificate")}</dt><dd>${T("Brebus's own, its fingerprint (SHA-256): {fp}", {fp: `<code class="fp">${esc(server.fingerprint)}</code>`})}</dd>` : ""}
       <dt>${T("Key")}</dt><dd>${server.api_key ? "<code>" + esc(server.api_key) + "</code>" : T("none: no key")}</dd>
       <dt>${T("Engine monitor")}</dt><dd>${T("<a>open it</a>: the reply being written, the engine's memory and devices").replace("<a>", '<a href="/monitor" target="_blank" data-monitor>')}</dd>
       ${(server.loaded || []).length > 1 ? `<dt>${T("Loaded")}</dt><dd>${server.loaded.map((l) => `<div class="ldone"><span><b>${esc(l.model)}</b> <code>${esc(l.url)}</code>${l.lan_url ? ` <code>${esc(l.lan_url)}</code>` : ""}</span> <button class="act quiet unl" data-m="${esc(l.model)}" title="${T("Unload it, freeing its memory")}">${T("Unload")}</button></div>`).join("")}<span class="note">${T("The chat uses the one it names; each has its own address for programs.")}</span></dd>` : ""}`
    : `<dt>${T("State")}</dt><dd>${T("off")}${server.error ? " - " + esc(server.error) : ""}</dd>
       <dt>${T("To start it")}</dt><dd>${T("choose a model under the chat's field, or load one in My models")}</dd>`;
  if (put($("#srv"), "innerHTML", srvHtml))
    for (const b of $("#srv").querySelectorAll("button.unl"))
      b.onclick = () => unload(b.dataset.m);
    for (const a of $("#srv").querySelectorAll("a[data-monitor]")) a.onclick = openMonitor;
  for (const b of document.querySelectorAll("button.load"))
  {
    const cur = server.running && b.dataset.m === server.model, on = isLoaded(b.dataset.m);
    put(b, "textContent", cur ? T("In use") : on ? T("Use") : T("Load"));
    put(b, "disabled", cur); /* the one used now: nothing to load */
    put(b, "title", cur ? T("The model the chat uses now") : on ? T("Loaded already: use it now, at once")
      : T("Load it: the chat and other programs use it"));
  }
}
/* the server's own settings, under "_server" with the models' ones */
function srvForm() {
  const f = $("#srvset"), v = settings._server || {};
  f.lan.checked = !!v.lan;
  f.https.checked = !!v.https;
  f.api_key.value = v.api_key || "";
  f.origins.value = (v.origins || []).join("\n");
  f.ttl.value = v.ttl || "";
  f.max_loaded.value = v.max_loaded || "";
}
async function srvSave() {
  const f = $("#srvset");
  const origins = f.origins.value.split(/\s+/).filter((x) => /^https?:\/\/[^\s]+$/.test(x));
  const key = f.api_key.value.trim();
  if (key && !/^[\x21-\x7e]{8,199}$/.test(key)) { say(T("A key is 8 or more letters, digits or signs, no spaces.")); return; }
  if (f.lan.checked && !key && !await yes(T("Without a key anyone on this network can use the model."), T("No key"), T("Go on"))) return;
  const most = Math.min(4, Math.max(0, Math.round(+f.max_loaded.value || 0)));
  settings._server = {lan: f.lan.checked, https: f.https.checked, api_key: key, origins, ttl: +f.ttl.value || 0, max_loaded: most};
  await fetch("/brebus/settings", {method: "POST", body: JSON.stringify(settings)});
  if (server.running && await yes(T("Saved. Start the model's server again now, to use them?"), T("Settings"), T("Start again"))) {
    const name = server.model;
    await fetch("/brebus/server/stop", {method: "POST", body: "{}"}); /* all: they answer alike */
    const b = document.querySelector(`button.load[data-m="${CSS.escape(name)}"]`);
    if (b) await loadModel(name, b);
  }
  $("#srvnote").textContent = server.running ? "" : T("Saved: used at the next Load.");
}
$("#srvsave").onclick = srvSave;
$("#genkey").onclick = () => {
  const a = new Uint8Array(24); crypto.getRandomValues(a);
  $("#srvset").api_key.value = "jns-" + Array.from(a, (x) => x.toString(16).padStart(2, "0")).join("");
};

function loadModel(name, btn) {
  btn.disabled = true; btn.textContent = T("Loading…");
  return whileLoading(async () => {
    if (!isLoaded(name)) $("#loaded").textContent = T("Loading {m}…", {m: name});
    sendButton();
    const r = await fetch("/brebus/server/start", {method: "POST",
      body: JSON.stringify({model: name, ...(settings[name] || {})})});
    const j = await r.json().catch(() => ({}));
    btn.disabled = false;
    if (!r.ok) say(j.error || T("it did not start"));
    else remember(name);
    await status();
    if (r.ok) calCheck(name); /* not waited for: its own box */
  });
}
async function unload(name) {
  /* the one named, else all */
  await fetch("/brebus/server/stop", {method: "POST", body: name ? JSON.stringify({model: name}) : "{}"});
  await status();
}


/* a model's chat template, opened with its section: the model's own in the
   field when the user has none, kept to tell it from an edited one */
document.addEventListener("toggle", async (e) => {
  const box = e.target;
  if (!box.classList || !box.classList.contains("tmplbox") || !box.open) return;
  const ta = box.querySelector("textarea[name=template]");
  if (ta.dataset.orig) return;
  const r = await fetch("/brebus/models/template?name=" + encodeURIComponent(box.dataset.m));
  const j = await r.json().catch(() => ({}));
  if (!j.template) { ta.placeholder = T("The model's file has no chat template: Janas writes its chats in its own format for the model's family."); return; }
  ta.dataset.orig = j.template;
  if (!ta.value) ta.value = j.template;
}, true);
document.addEventListener("click", (e) => {
  const b = e.target.closest && e.target.closest(".tmplreset");
  if (!b) return;
  const ta = b.parentElement.querySelector("textarea[name=template]");
  if (ta.dataset.orig) ta.value = ta.dataset.orig;
});

/* a model's card, read from its file when its section opens */
document.addEventListener("toggle", async (e) => {
  const box = e.target;
  if (!box.classList || !box.classList.contains("cardbox") || !box.open || box.dataset.done) return;
  box.dataset.done = "1";
  const c = await fetch("/brebus/models/card?name=" + encodeURIComponent(box.dataset.m)).then((r) => r.json()).catch(() => ({}));
  const link = (u, t) => /^https?:\/\//.test(u || "") ? `<a href="${esc(u)}" target="_blank" rel="noopener">${esc(t || u)}</a>` : esc(t || u || "");
  const rows = [];
  if (c.name) rows.push([T("Name"), esc(c.name) + (c.size ? " · " + esc(c.size) : "") + (c.finetune ? " · " + esc(c.finetune) : "")]);
  if (c.license || c.license_name) rows.push([T("Licence"), link(c.license_link, c.license_name || c.license)]);
  for (const b of c.base || []) rows.push([T("Made from"), link(b.repo_url, [b.organization, b.name].filter(Boolean).join(" / "))]);
  if (c.quantized_by) rows.push([T("Quantized by"), esc(c.quantized_by)]);
  if (c.repo_url || c.url) rows.push([T("Its page"), link(c.repo_url || c.url)]);
  if (c.tags && c.tags.length) rows.push([T("Tags"), esc(c.tags.join(", "))]);
  if (c.description) rows.push([T("About"), esc(c.description)]);
  rows.push([T("File"), `<span class="mono">${esc(c.file || "")}</span>`]);
  box.querySelector(".mcard").innerHTML = c.error ? esc(c.error) : rows.length > 1
    ? `<dl class="cardl">${rows.map(([k, v]) => `<dt>${esc(k)}</dt><dd>${v}</dd>`).join("")}</dl>`
    : T("Its file says nothing of where it comes from.");
}, true);
