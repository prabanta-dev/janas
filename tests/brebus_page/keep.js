/* SPDX-License-Identifier: GPL-3.0-or-later
   Copyright (C) 2026 Maurizio Cammalleri */
/* keep.js - what Brebus's page does so that no message of a chat is lost
   (issue #103), run by tests/test_brebus_keep.c from the repository's
   root: the functions themselves, cut out of src/brebus/page/chats.js and
   turn.js and run with a workspace and a page made here.
   - saveConv: a save the workspace refuses, or that gets no answer, is
     tried three times, then said once; true only when the file was kept;
   - leaveChat: with a reply being written the user is asked; a no leaves
     the chat open and the reply going; a yes stops it and waits until it
     is kept;
   - runTurn: the reply is written to, and saved in, the chat the turn
     began in, even if another one becomes the open chat meanwhile. */
"use strict";
const fs = require("fs"), vm = require("vm"), assert = require("node:assert/strict");

/* the text of src from the line that starts with from up to the one that
   starts with to */
function cut(file, from, to) {
  const s = fs.readFileSync(file, "utf8");
  const a = s.indexOf("\n" + from), b = s.indexOf("\n" + to, a + 1);
  assert.ok(a >= 0 && b > a, file + ": " + from + " ... " + to + " not found");
  return s.slice(a + 1, b);
}

/* a page: the globals the functions use, a workspace that answers each
   POST of a chat with the next of answers (the last one from then on) */
function page(answers) {
  const p = {posts: [], said: [], asked: [], answerYes: true, drawn: 0};
  const el = {checked: false, disabled: false, focus() {}};
  const box = {
    cur: null, busy: null, CONV_NOW: new Set(["compacting"]),
    T: (t, v) => t.replace(/\{(\w+)\}/g, (m, k) => v && k in v ? v[k] : m),
    say: (text, title) => { p.said.push({text, title}); return Promise.resolve(); },
    yes: (text, title) => { p.asked.push(title); return Promise.resolve(p.answerYes); },
    refreshTree() {}, sendButton() {}, drawLog() { p.drawn++; }, speakReply() {},
    setInterval() {}, setTimeout: (f) => setImmediate(f),
    $: () => el, tools: {tools: [], read_only: [], servers: []},
    prepareMedia: async () => {}, artSave: async () => {}, picRefs: () => [],
    AbortController, Promise, JSON, Date, Set, console,
    fetch: async (url, o) => {
      const a = answers[Math.min(p.posts.length, answers.length - 1)];
      p.posts.push({url, body: o.body});
      if (a === "down") throw new Error("no answer");
      return {ok: a === 200, status: a, json: async () => a === 200 ? {} : {error: "disk full"}};
    },
  };
  vm.createContext(box);
  /* cur and busy as the page's own variables */
  vm.runInContext("var followLog = false;", box);
  vm.runInContext(cut("src/brebus/page/chats.js", "/* the chats whose last save", "async function readConvs"), box);
  vm.runInContext(cut("src/brebus/page/turn.js", "async function runTurn", "async function sendAsk"), box);
  p.box = box;
  p.run = (code) => vm.runInContext(code, box);
  return p;
}
const conv = (id) => ({id, title: id, messages: [], updated: 0});

async function main() {
  let p, c;

  /* a save kept at once */
  p = page([200]); c = conv("a");
  assert.equal(await p.box.saveConv(c), true);
  assert.equal(p.posts.length, 1);
  assert.equal(p.said.length, 0);

  /* refused twice, kept the third time: nothing said */
  p = page([400, 400, 200]); c = conv("a");
  assert.equal(await p.box.saveConv(c), true);
  assert.equal(p.posts.length, 3);
  assert.equal(p.said.length, 0);

  /* refused every time: false, said once with the reason, not again at
     the next failure, and the chat no longer unsaved once one is kept */
  p = page([400, 400, 400, 400, 400, 400, 200]); c = conv("a");
  assert.equal(await p.box.saveConv(c), false);
  assert.equal(p.posts.length, 3);
  assert.equal(p.said.length, 1);
  assert.match(p.said[0].text, /disk full/);
  assert.equal(p.run("unsaved.has('a')"), true);
  assert.equal(await p.box.saveConv(c), false);
  assert.equal(p.said.length, 1);
  assert.equal(await p.box.saveConv(c), true);
  assert.equal(p.run("unsaved.has('a')"), false);

  /* no answer at all (the server gone): false, said, nothing thrown */
  p = page(["down"]); c = conv("a");
  assert.equal(await p.box.saveConv(c), false);
  assert.equal(p.said.length, 1);
  assert.match(p.said[0].text, /no answer/);

  /* what a chat is doing now is not written */
  p = page([200]); c = conv("a"); c.compacting = "now";
  await p.box.saveConv(c);
  assert.equal("compacting" in JSON.parse(p.posts[0].body), false);

  /* leaving with nothing being written: no question */
  p = page([200]);
  assert.equal(await p.box.leaveChat(), true);
  assert.equal(p.asked.length, 0);

  /* leaving with a reply being written, the user says no: it goes on */
  p = page([200]);
  let stopped = 0;
  p.box.busy = {abort() { stopped++; }};
  p.run("turnEnd = new Promise((r) => { globalThis.overNow = r; });");
  p.answerYes = false;
  assert.equal(await p.box.leaveChat(), false);
  assert.equal(stopped, 0);
  assert.equal(p.asked.length, 1);

  /* the user says yes: stopped, and left only once the turn is over */
  p.answerYes = true;
  let left = false;
  const leaving = p.box.leaveChat().then((v) => { left = v; });
  await new Promise((r) => setImmediate(r));
  assert.equal(stopped, 1);
  assert.equal(left, false);
  p.box.overNow();
  await leaving;
  assert.equal(left, true);

  /* a turn's reply stays in its chat: another chat made the open one
     while the model writes gets nothing, and the turn's chat is the one
     saved */
  p = page([200]);
  const a = conv("a"), b = conv("b");
  const um = {role: "user", content: "hello"};
  a.messages.push(um);
  p.box.cur = a;
  p.box.streamTurn = async (reply) => { reply.content = "the answer"; p.box.cur = b; return []; };
  await p.box.runTurn(um);
  assert.equal(a.messages.length, 2);
  assert.equal(a.messages[1].content, "the answer");
  assert.equal(b.messages.length, 0);
  assert.equal(p.posts.length, 1);
  assert.equal(p.posts[0].url, "/brebus/chats/a");
  assert.equal(JSON.parse(p.posts[0].body).messages.length, 2);
  assert.equal(p.box.busy, null);
  await p.run("turnEnd"); /* over: who waits to leave goes on */

  /* a turn that fails is still kept, and still over */
  p = page([200]);
  const f = conv("f"); f.messages.push(um);
  p.box.cur = f;
  p.box.streamTurn = async () => { throw new Error("the server stopped"); };
  await p.box.runTurn(um);
  assert.equal(p.posts.length, 1);
  assert.equal(p.posts[0].url, "/brebus/chats/f");
  assert.match(f.messages[1].speed, /the server stopped/);
  await p.run("turnEnd");

  console.log("test_brebus_keep: ok (saves checked and retried, leaving asked, a turn kept in its chat)");
}
main().catch((e) => { console.log("test_brebus_keep: FAIL\n" + (e.stack || e)); process.exit(1); });
