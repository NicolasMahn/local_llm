"""Exercise the chat page's model picker without loading a model or starting a browser."""

import shutil
import subprocess
from pathlib import Path

import pytest


@pytest.mark.skipif(shutil.which("node") is None, reason="Chat picker check needs Node.js")
def test_refresh_never_redirects_an_owner_conversation_to_a_running_model():
    page = Path(__file__).with_name("chat.html").read_text()
    picker = page[page.index("  let runningChats"):page.index("  function addMessage")]
    harness = """
import assert from "node:assert/strict";
const localStorage = {setItem(k, v) { this[k] = v; }, getItem(k) { return this[k]; }};
const model = {replaceChildren(...options) { this.options = options; this.value = options[0].value; }, prepend() {}};
const prompt = {value: "unsent draft"}, send = {replaceChildren() {}};
const $ = id => ({model, prompt, send})[id];
class Option { constructor(text, value = text) { this.value = value; } }
const pending = [], streaming = null, icon = () => {}, showPicker = () => {}, updateRecord = () => {};
"""
    scenario = """
let available = [{name: "trial"}];
const checkOwner = async () => ({ok: true, json: async () => available});
await refreshPicker(["regular"]);
available = [];
await refreshPicker();
assert.deepEqual(model.options.map(o => o.value), ["regular"]);
// A selection from a menu that was already open can arrive after the poll.
updatePicker("trial");
assert.equal(model.value, "");
assert.equal(send.disabled, true);
assert.equal(canSend(), false);
assert.equal(prompt.value, "unsent draft");
available = [{name: "trial"}];
await refreshPicker();
assert.equal(model.value, "trial");
assert.equal(canSend(), true);
available = [];
await refreshPicker();
await refreshPicker(["regular"]);
assert.equal(model.value, "");
assert.equal(canSend(), false);
updatePicker("regular");
assert.equal(model.value, "regular");
assert.equal(canSend(), true);
"""
    subprocess.run(["node", "--input-type=module", "-e", harness + picker + scenario], check=True)


@pytest.mark.skipif(shutil.which("node") is None, reason="Chat scrolling check needs Node.js")
def test_opening_the_keyboard_keeps_the_latest_reply_in_view_but_not_an_older_one():
    page = Path(__file__).with_name("chat.html").read_text()
    scrolling = page[page.index("  function nearBottom"):page.index("  // Without a key that works")]
    harness = """
import assert from "node:assert/strict";
const scroller = {scrollHeight: 2000, clientHeight: 700, scrollTop: 1300}, messages = {hidden: false};
const $ = id => ({scroller, messages})[id];
let resized;
class ResizeObserver { constructor(callback) { resized = callback; } observe() {} }
"""
    scenario = """
const resize = height => { scroller.clientHeight = height; resized(); };
resize(400);
assert.equal(scroller.scrollTop, scroller.scrollHeight);
scroller.scrollTop = 1600;
resize(700);
scroller.scrollTop = 300;
resize(400);
assert.equal(scroller.scrollTop, 300);
// The key forms share the scroller; their focused field must not be scrolled away.
resize(700);
scroller.scrollTop = 1300;
messages.hidden = true;
resize(400);
assert.equal(scroller.scrollTop, 1300);
"""
    subprocess.run(["node", "--input-type=module", "-e", harness + scrolling + scenario], check=True)
