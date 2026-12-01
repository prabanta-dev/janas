/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/* live.js - a view kept up to date by itself: a button that updates it
   now, a switch, Auto update every, and how often; each time the view's own tool asked again with its
   arguments (App.callTool, where the host lets the view call its server's
   tools that only read), the answer handed to the view to draw without
   losing its zoom or its choice. How often is the view's to say, within
   what its source allows. Off by default; nothing asked while the view is
   out of sight. Needs app.js before it. */
const Live = (() => {
  const W = {
    live: {en: "Auto update every", it: "Auto aggiorna ogni", fr: "Mise à jour auto toutes les", es: "Autoactualizar cada", de: "Auto-Aktualisierung alle", pt: "Atualizar auto a cada"},
    now: {en: "Update now", it: "Aggiorna ora", fr: "Mettre à jour maintenant", es: "Actualizar ahora", de: "Jetzt aktualisieren", pt: "Atualizar agora"},
    sec: {en: "{n} s", it: "{n} s", fr: "{n} s", es: "{n} s", de: "{n} s", pt: "{n} s"},
    min: {en: "{n} min", it: "{n} min", fr: "{n} min", es: "{n} min", de: "{n} Min.", pt: "{n} min"},
    at: {en: "updated {h}", it: "aggiornato {h}", fr: "mis à jour {h}", es: "actualizado {h}", de: "aktualisiert {h}", pt: "atualizado {h}"},
    got: {en: "loaded {h}", it: "caricato {h}", fr: "chargé {h}", es: "cargado {h}", de: "geladen {h}", pt: "carregado {h}"},
    auto: {en: "as needed", it: "quando serve", fr: "au besoin", es: "cuando haga falta", de: "nach Bedarf", pt: "quando preciso"},
    qtitle: {en: "Requests to {net}", it: "Richieste a {net}", fr: "Requêtes à {net}", es: "Peticiones a {net}", de: "Anfragen an {net}", pt: "Pedidos a {net}"},
    qused: {en: "Used", it: "Usate", fr: "Utilisées", es: "Usadas", de: "Verbraucht", pt: "Usados"},
    qleft: {en: "Left", it: "Rimaste", fr: "Restantes", es: "Quedan", de: "Übrig", pt: "Restam"},
    qof: {en: "Allowed", it: "Disponibili", fr: "Permises", es: "Permitidas", de: "Erlaubt", pt: "Permitidos"},
    qday: {en: "{n} a day", it: "{n} al giorno", fr: "{n} par jour", es: "{n} al día", de: "{n} am Tag", pt: "{n} por dia"},
    qwin: {en: "{n} every {h} h", it: "{n} ogni {h} h", fr: "{n} toutes les {h} h", es: "{n} cada {h} h", de: "{n} alle {h} Std.", pt: "{n} a cada {h} h"},
    qmade: {en: "By this view", it: "Da questa vista", fr: "Par cette vue", es: "Desde esta vista", de: "Von dieser Ansicht", pt: "Desta vista"},
    qnone: {en: "The source does not say how many are left.", it: "La fonte non dice quante ne restano.", fr: "La source ne dit pas combien il en reste.", es: "La fuente no dice cuántas quedan.", de: "Die Quelle sagt nicht, wie viele übrig sind.", pt: "A fonte não diz quantos restam."},
    fail: {en: "not updated: {e}", it: "non aggiornato: {e}", fr: "pas mis à jour : {e}", es: "no actualizado: {e}", de: "nicht aktualisiert: {e}", pt: "não atualizado: {e}"},
  };
  const t = (k, v) => App.t(W[k]).replace(/\{(\w+)\}/g, (_, n) => v && v[n] !== undefined ? v[n] : "");
  const label = (s) => s === "auto" ? t("auto") : s < 60 ? t("sec", {n: s}) : t("min", {n: Math.round(s / 60)});
  /* when, with its day: 28/11/2026, 00:21:05 */
  const stamp = () => new Date().toLocaleString(App.ctx.locale, {day: "2-digit", month: "2-digit", year: "numeric", hour: "2-digit", minute: "2-digit", second: "2-digit"});
  /* the switch, put in where: o = {choices: [seconds..., or "auto": how
     often the view says, auto: () => seconds, asked anew each time], dflt, and
     either ask: async () => true when asked and drawn (throws on a
     failure), or args?: () => the arguments (else the tool's input) and
     onresult(r); onswitch?(on) } */
  function control(where, o) {
    /* when the data came, always: under the controls, or alone where
       the host lets the view ask nothing */
    const box = document.createElement("span");
    box.className = "live";
    if (!App.canCall() || !App.toolName()) {
      box.innerHTML = `<span class="note lwhen"></span>`;
      box.firstChild.textContent = t("got", {h: stamp()});
      where.prepend(box);
      return {on: () => false, quota: () => {}};
    }
    box.innerHTML = `<span class="lrow"><button type="button" class="xbtn lnow"><svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M21 12a9 9 0 1 1-9-9c2.52 0 4.93 1 6.74 2.74L21 8"/><path d="M21 3v5h-5"/></svg></button>` +
      `<label><input type="checkbox"> <span></span></label> <select></select>` +
      `<span class="lquota" tabindex="0" hidden><svg viewBox="0 0 24 24"><circle class="bg" cx="12" cy="12" r="8.5"/><circle class="fg" cx="12" cy="12" r="8.5"/></svg></span></span><span class="note lwhen"></span>`;
    const on = box.querySelector("input"), sel = box.querySelector("select"), note = box.querySelector(".lwhen"), now = box.querySelector(".lnow"), ring = box.querySelector(".lquota");
    box.querySelector("label span").textContent = t("live");
    now.title = t("now"); now.setAttribute("aria-label", t("now"));
    for (const s of o.choices) {
      const op = document.createElement("option");
      op.value = s; op.textContent = label(s);
      sel.appendChild(op);
    }
    sel.value = String(o.dflt || o.choices[0]);
    let timer = null, busy = false;
    const every = () => Math.max(1, sel.value === "auto" && o.auto ? o.auto() : +sel.value || +o.choices.find((c) => c !== "auto") || 60);
    const schedule = () => { clearTimeout(timer); timer = on.checked ? setTimeout(tick, every() * 1000) : null; };
    async function tick(asked) {
      if (busy || (!on.checked && !asked)) return;
      /* out of sight: asked when it comes back */
      if (document.hidden && !asked) { schedule(); return; }
      busy = true; now.classList.add("busy");
      try {
        /* the view asks by itself (o.ask: true when done, throws on a
           failure), or its tool asked again (o.args, else its input) */
        let done = false;
        if (o.ask) done = await o.ask();
        else {
          const r = await App.callTool(App.toolName(), o.args ? o.args() : App.input());
          if (!r || !r.structuredContent || r.isError) throw new Error((r && r.content && r.content[0] && r.content[0].text || "").slice(0, 80));
          o.onresult(r);
          done = true;
        }
        if (done) note.textContent = t("at", {h: stamp()});
      } catch (e) { note.textContent = t("fail", {e: e.message}); }
      busy = false; now.classList.remove("busy");
      schedule();
    }
    /* asked now, by its button: the next time by itself counted from here */
    now.onclick = () => tick(true);
    on.onchange = () => { box.classList.toggle("on", on.checked); if (o.onswitch) o.onswitch(on.checked); if (on.checked) tick(); else schedule(); };
    sel.onchange = schedule;
    document.addEventListener("visibilitychange", () => { if (!document.hidden && on.checked && !busy) tick(); });
    note.textContent = t("got", {h: stamp()});
    where.prepend(box);
    /* the source's requests, as the context's ring in Brebus: how much of
       them is used, the details in a card under the pointer (or a touch) */
    let qd = null, pop = null, leave = 0;
    const close = () => { if (pop) { pop.remove(); pop = null; } };
    const later = () => { clearTimeout(leave); leave = setTimeout(close, 250); };
    function open() {
      clearTimeout(leave);
      if (pop || !qd) return;
      const q = qd, known = q.limit > 0 && q.left >= 0, used = known ? Math.max(0, q.limit - q.left) : 0, f = known ? Math.min(1, used / q.limit) : 0;
      const n = (x) => new Intl.NumberFormat(App.ctx.locale).format(x);
      const per = !known ? "" : q.window_s === 86400 ? t("qday", {n: n(q.limit)}) : q.window_s > 0 ? t("qwin", {n: n(q.limit), h: n(Math.round(q.window_s / 3600))}) : n(q.limit);
      pop = document.createElement("div");
      pop.className = "lqpop";
      const row = (k, v) => `<dt>${k}</dt><dd>${v}</dd>`;
      pop.innerHTML = `<b></b>` + (known ? `<div class="bar${f >= 0.9 ? " full" : f >= 0.7 ? " warm" : ""}"><i style="width:${(f * 100).toFixed(1)}%"></i></div>` : "") +
        `<dl>${known ? row(t("qused"), n(used) + " (" + n(Math.round(f * 100)) + "%)") + row(t("qleft"), n(q.left)) + row(t("qof"), per) : ""}${row(t("qmade"), n(q.made || 0))}</dl><p></p>`;
      pop.querySelector("b").textContent = t("qtitle", {net: q.net || ""});
      pop.querySelector("p").textContent = (known ? "" : t("qnone") + " ") + (q.tip || "");
      document.body.append(pop);
      const r = ring.getBoundingClientRect();
      pop.style.left = Math.max(4, Math.min(r.left + r.width / 2 - 130, innerWidth - 264)) + "px";
      pop.style.top = (r.bottom + pop.offsetHeight + 8 < innerHeight ? r.bottom + 6 : Math.max(4, r.top - pop.offsetHeight - 6)) + "px";
      pop.addEventListener("mouseenter", () => clearTimeout(leave));
      pop.addEventListener("mouseleave", later);
    }
    ring.addEventListener("mouseenter", open);
    ring.addEventListener("focus", open);
    ring.addEventListener("click", () => { if (pop) close(); else open(); });
    ring.addEventListener("mouseleave", later);
    ring.addEventListener("blur", later);
    /* q = {net, left, limit, window_s (-1 where unknown), made, tip}, or null */
    const quota = (q) => {
      qd = q;
      ring.hidden = !q;
      if (!q) { close(); return; }
      const known = q.limit > 0 && q.left >= 0, f = known ? Math.min(1, Math.max(0, q.limit - q.left) / q.limit) : 0;
      ring.querySelector(".fg").style.strokeDashoffset = String(53.4 * (1 - f));
      ring.classList.toggle("warm", f >= 0.7 && f < 0.9);
      ring.classList.toggle("full", f >= 0.9);
      ring.setAttribute("aria-label", t("qtitle", {net: q.net || ""}) + (known ? ": " + t("qleft").toLowerCase() + " " + q.left + " / " + q.limit : ""));
      if (pop) { close(); open(); }
    };
    return {on: () => on.checked, quota};
  }
  return {control};
})();
