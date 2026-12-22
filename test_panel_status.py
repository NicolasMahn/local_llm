"""Exercise the panel's real polling logic with stand-ins for desktop services."""

import json
from pathlib import Path
import re
import shutil
import subprocess

import pytest


@pytest.mark.skipif(shutil.which("node") is None, reason="Panel discovery check needs Node.js")
def test_panel_discovers_added_and_future_models_from_cli_without_an_allowlist():
    source = (Path(__file__).parent / "panel/extension.js").read_text()
    body = re.search(r"async _listModels\(\) \{(.*?)\n    \}\n\n    _addCopyRow", source, re.S).group(1)
    names = [["existing", "Medium"], ["granite-4.2-30b", "Medium"],
             ["nemotron-3.5-lightning-30b-a3b", "Medium"], ["olmo-3.1-32b-think", "Small"],
             ["future-model", "Other"]]
    program = """
const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
const list = new AsyncFunction('run', 'PopupMenu', BODY);
const names = NAMES;
let found = [];
const PopupMenu = {PopupSeparatorMenuItem: class { constructor(title) { this.title = title; } }};
const panel = {
  _llm: 'llm', _listed: '', _models: new Map([['removed-model', {}]]),
  _addModelRow(name) { found.push(name); this._models.set(name, {}); },
  _modelSection: {addMenuItem: item => found.push(`-- ${item.title}`), removeAll: () => { found = []; }},
};
const run = async () => JSON.stringify({models: names.map(([name, group]) => ({name, group}))});
await list.call(panel, run, PopupMenu);
const first = found;
await list.call(panel, run, PopupMenu); // unchanged, so an open menu is not rebuilt
const same = found === first;
names.unshift(['new-model', 'Dictation']); // added while the panel was running
await list.call(panel, run, PopupMenu);
console.log(JSON.stringify({first, same, found, known: [...panel._models.keys()].includes('removed-model')}));
""".replace("BODY", json.dumps(body)).replace("NAMES", json.dumps(names))
    result = subprocess.run([shutil.which("node"), "--input-type=module", "-e", program],
                            check=True, capture_output=True, text=True)
    first = ["-- Medium", "existing", "granite-4.2-30b", "nemotron-3.5-lightning-30b-a3b",
             "-- Small", "olmo-3.1-32b-think", "-- Other", "future-model"]
    assert json.loads(result.stdout) == {
        "first": first, "same": True, "found": ["-- Dictation", "new-model", *first], "known": False}


@pytest.mark.skipif(shutil.which("node") is None, reason="Panel polling check needs Node.js")
def test_off_model_storage_reason_is_visible_and_never_overrides_a_live_model():
    source = (Path(__file__).parent / "panel/extension.js").read_text()
    method = re.search(r"async _pollOnce\(\) \{(.*?)\n    \}\n\n    _showProblems", source, re.S).group(1)
    states = re.search(r"const State = (\{.*?\n\});", source, re.S).group(1)
    program = """
const AsyncFunction = Object.getPrototypeOf(async function () {}).constructor;
const poll = new AsyncFunction('readStats', 'State', 'logError', BODY);
const State = STATES;
const model = {toggle: {state: false}, error: null, refused: null};
const shown = [];
let relisted = 0;
const panel = {
  _monitored: null, _listModels: async () => { relisted += 1; },
  _models: new Map([['example', model]]), _starting: new Set(), _stopping: new Set(),
  _containers: async () => new Map(), _showMeasurements: () => {},
  _show: (entry, state, detail) => shown.push({state, detail}),
};
for (const stats of [
  {models: {example: {up: false}}, model_states: {example: {state: 'off', reason: 'Required archive is not mounted'}}},
  {models: {example: {up: true}}, model_states: {example: {state: 'off', reason: 'stale blocker'}}},
  {models: {example: {up: false}}, model_states: {example: {state: 'off'}}},
]) {
  await poll.call(panel, () => stats, State);
  shown.at(-1).on = model.toggle.state;
}
const whileUnchanged = relisted;
await poll.call(panel, () => null, State); // the monitor restarts to learn a new model
await poll.call(panel, () => ({models: {example: {up: true}, added: {up: true}}}), State);
console.log(JSON.stringify({shown: shown.slice(0, 3), whileUnchanged, relisted}));
""".replace("BODY", json.dumps(method)).replace("STATES", states)
    result = subprocess.run([shutil.which("node"), "--input-type=module", "-e", program],
                            check=True, capture_output=True, text=True)
    result = json.loads(result.stdout)
    assert (result["whileUnchanged"], result["relisted"]) == (0, 1)
    assert result["shown"] == [
        {"state": "failed", "detail": "Required archive is not mounted", "on": False},
        {"state": "live", "detail": "ready", "on": True},
        {"state": "off", "detail": "off", "on": False},
    ]
