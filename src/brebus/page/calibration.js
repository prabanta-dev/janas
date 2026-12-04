/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/* calibration.js - Brebus's page (app.html): a model's calibration on this
   computer (janas-server's /janas/calibration). Once a model is loaded:
   never calibrated, the user chooses - automatic, the recommended one, or
   manual (the devices in its Advanced settings) - and the choice is kept in
   its settings; automatic, the calibration runs with its progress on
   screen; calibrated on other hardware (a GPU, a driver, the memory), a new
   calibration is offered. build.sh puts it into the page where app.html
   includes it. */
const CAL_KIND = {replies: "replies", drafts: "drafts", prompts: "prompts", "short turns": "short turns"};
let calShown = null; /* the progress box on screen, or null */
const calAsked = new Set(); /* models whose question this page has asked */

async function calState(how, sub) {
  const r = await fetch("/janas/calibration" + (sub ? "/" + sub : ""), {method: how || "GET"}).catch(() => null);
  if (!r || !r.ok) return null;
  return r.json().catch(() => null);
}
function calSaveChoice(name, choice) {
  settings[name] = Object.assign({}, settings[name], {calibration: choice});
  fetch("/brebus/settings", {method: "POST", body: JSON.stringify(settings)}).catch(() => {});
}
/* a calibration asked of the server (sub: "retune" to forget the saved
   choices first); false, said, when it could not be asked (an account
   that is not an administrator's, the model gone) */
async function calStart(sub) {
  const s = await calState("POST", sub);
  if (s) return true;
  say(T("The calibration could not start: only an administrator can calibrate a model, and the model must be loaded."));
  return false;
}
const calTime = (s) => `${Math.floor(s / 60)}:${String(Math.floor(s % 60)).padStart(2, "0")}`;

/* the progress, over the page, until it ends; Stop keeps what was tried */
async function calProgress(name) {
  if (calShown) return;
  const box = document.createElement("div");
  box.className = "dlg";
  box.innerHTML = `<div class="box" role="dialog" aria-live="polite">
    <h2>${T("Calibrating {m}", {m: esc(name)})}</h2>
    <p class="dtext">${T("Janas is measuring how this model runs fastest on this computer: which of the processor, the graphics card and the NPU does each part of the work, and with how many threads. It is done once; the choices are saved and used from then on. Chats wait until it ends.")}</p>
    <div class="calbar"><div class="calfill"></div></div>
    <p class="note calnow"></p>
    <p class="note calleft"></p>
    <p class="right"><button type="button" class="act quiet calstop">${T("Stop")}</button></p></div>`;
  document.body.append(box);
  calShown = box;
  box.querySelector(".calstop").onclick = async () => {
    await calState("POST", "stop");
  };
  let s = null;
  for (;;) {
    s = await calState();
    if (!s || !s.running) break;
    const pct = Math.min(99, Math.floor(100 * (s.fraction || 0)));
    box.querySelector(".calfill").style.width = pct + "%";
    box.querySelector(".calnow").textContent = s.loading
      ? T("Loading the model into memory first… {t}", {t: calTime(s.seconds || 0)})
      : s.kind && s.threads
        ? T("{p}% · {t} · now: {what} on {dev}, {n} threads",
            {p: pct, t: calTime(s.seconds || 0), what: T(CAL_KIND[s.kind] || s.kind), dev: s.devices, n: s.threads})
        : T("{p}% · {t}", {p: pct, t: calTime(s.seconds || 0)});
    /* what is left, from how fast it has gone so far: once a tenth is done */
    const f = s.fraction || 0, left = f >= 0.1 && s.seconds >= 20 ? Math.ceil(s.seconds * (1 - f) / f / 60) : 0;
    box.querySelector(".calleft").textContent = left
      ? Tn(left, "About {n} minute left", "About {n} minutes left") : "";
    await new Promise((r) => setTimeout(r, 1000));
  }
  box.remove();
  calShown = null;
  if (!s) return;
  if (s.error) say(Ts(s.error), T("The calibration did not finish"));
  else if (s.tuned === 2) say(T("{m} is calibrated: the choices are saved (Info shows them). After changing the hardware, calibrate again from My models: the model's settings, Advanced.", {m: name}), T("Calibrated"));
  else say(T("Stopped: what was measured is kept, and the calibration goes on from there the next time it is asked for."), T("Calibration stopped"));
  if (typeof status === "function") status();
}

/* after a model has loaded: what its calibration asks of the user - once
   a page, a model loaded again asking nothing more until the page is
   opened again */
async function calCheck(name) {
  const s = await calState();
  if (!s) return;
  if (s.running) return calProgress(name);
  if (calAsked.has(name)) return;
  calAsked.add(name);
  const choice = (settings[name] || {}).calibration;
  if (s.tuned === 2 && s.hardware === "changed") {
    const r = await dialog({title: T("The hardware changed"),
      text: T("This computer changed since {m} was calibrated:", {m: name}) + "\n\n" + s.changes.replace(/ -> /g, " → ") +
        "\n" + T("The saved choices may no longer be the fastest: calibrating again is recommended. It takes {how}.",
                 {how: s.long ? T("some tens of minutes") : T("a few minutes")}),
      fit: true,
      buttons: [{label: T("Calibrate again"), value: "yes", primary: true},
                {label: T("Keep the choices"), value: "keep"}]});
    if (r.button === "yes") { if (await calStart("retune")) calProgress(name); return; }
    await calState("POST", "keep");
    return;
  }
  if (s.tuned === 2 || choice === "manual") return;
  if (choice === "automatic") { /* chosen once: it goes on where it stopped */
    if (await calStart()) calProgress(name);
    return;
  }
  const r = await dialog({title: T("Calibrate {m} on this computer?", {m: name}),
    text: T("Janas can measure how this model runs fastest here: which of the processor, the graphics card and the NPU does each part of the work, and with how many threads. It takes {how}, once, and the choices are saved and used from then on. Recommended: without it the model runs as Janas guesses, or as you set it.",
            {how: s.long ? T("some tens of minutes") : T("a few minutes")}),
    fit: true,
    buttons: [{label: T("Calibrate now"), value: "auto", primary: true},
              {label: T("I will choose myself"), value: "manual"},
              {label: T("Not now"), value: "later"}]});
  if (r.button === "auto") {
    calSaveChoice(name, "automatic");
    if (await calStart()) calProgress(name);
    return;
  }
  if (r.button === "manual") {
    calSaveChoice(name, "manual");
    say(T("In My models, open {m}'s settings: Advanced has where each part of the work runs, and the energy saving. You can calibrate from there whenever you want.", {m: name}));
  }
}

/* My models, Advanced: calibrate again, by the user's choice */
async function calAgain(name) {
  if (!isLoaded(name)) { say(T("Load {m} first: it is calibrated while loaded.", {m: name})); return; }
  if (!await yes(T("Measure again how {m} runs fastest on this computer? Its saved choices are replaced; chats wait until it ends.", {m: name}), T("Calibrate again"), T("Calibrate"))) return;
  calSaveChoice(name, "automatic");
  if (await calStart("retune")) calProgress(name);
}
document.addEventListener("click", (e) => {
  const b = e.target.closest && e.target.closest(".calagain");
  if (b) calAgain(b.dataset.m);
});

/* what saving energy costs this model here, as measured, beside its switch */
async function calEcoNote(name, el) {
  if (!isLoaded(name)) { el.textContent = T("Load the model to see what it costs on this computer."); return; }
  const s = await calState();
  const c = s && s.eco_cost;
  if (!c || (c.prompt < 0 && c.reply < 0)) { el.textContent = T("Not measured yet: calibrate the model to know what it costs."); return; }
  const p = Math.max(0, Math.round(100 * c.prompt)), q = Math.max(0, Math.round(100 * c.reply));
  el.textContent = p <= 3 && q <= 3
    ? T("On this computer it costs nothing: as fast without the graphics card.")
    : T("On this computer: reading your message {p}% slower, the reply {q}% slower.", {p, q});
}
document.addEventListener("toggle", (e) => {
  const box = e.target;
  if (!box.classList || !box.classList.contains("advbox") || !box.open) return;
  const el = box.querySelector(".ecocost");
  if (el) calEcoNote(box.dataset.m, el);
}, true);

/* a model Brebus loaded by itself at its start, before the page: asked
   about once the page knows it */
setTimeout(() => { if (typeof server === "object" && server.running && server.model) calCheck(server.model); }, 2500);
