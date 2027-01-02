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
