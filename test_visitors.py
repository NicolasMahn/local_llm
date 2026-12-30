"""What someone without a key gets to see. Run like test_gateway.py."""

import json
import re
import time
from datetime import datetime, timezone
from pathlib import Path

import pytest

from model_catalog import ABOUT, MODELS
from visitors import Visitors
from test_gateway import backend, control, keys, web  # noqa: F401  (fixtures)

import gateway

SECRET = "synthetic-secret"


def snapshot(**changes):
    """As monitor.py writes it, with SECRET wherever something private can be."""
    now = time.time()
    samples = 3
    history = {name: [value] * samples for name, value in {
        "power_w": 83.4, "gpu_w": 51.2, "cpu_w": 18.7, "rest_w": 13.5, "mem_gpu_gb": 31.3, "mem_other_gb": 40.2,
        "gpu_busy": 47, "tokens_per_second": 12.4, "requests": 1}.items()}
    return {
        "updated": datetime.now(timezone.utc).isoformat(), "boot_id": SECRET, "power_source": SECRET,
        "power_parts_w": {"gpu": 51.2, "cpu": 18.7, "rest": 13.5},
        "all_memory": {"total_gb": 125.4, "gpu_gb": 31.3, "other_gb": 40.2},
        "model_usage": {"models": {SECRET: {}}}, "problems": [{"severity": "error", "message": SECRET}],
        "model_states": {
            "gemma-4-26b": {"state": "live", "started": SECRET},
            "minicpm5-2b": {"state": "starting", "started": SECRET},
            "granite-4.2-3b": {"state": "failed", "reason": SECRET},
            "qwen3.8-27b": {"state": "off"},
            "olmo-3.1-32b-think": {"state": "off", "reason": SECRET},
        },
        "history": {"time": [now - 4, now - 2, now]} | history,
    } | changes


@pytest.fixture
def measured(monkeypatch, tmp_path):
    path = tmp_path / "stats.json"
    path.write_text(json.dumps(snapshot()))
    monkeypatch.setattr(gateway, "visitors", Visitors(path))
    return path


def test_a_visitor_sees_the_models_and_a_coarse_load_and_nothing_else(web, measured):
    response = web.get("/public")
    assert response.json() == {
        "models": [
            {"name": "qwen3.8-27b", "about": ABOUT["qwen3.8-27b"], "state": "off"},
            {"name": "gemma-4-26b", "about": ABOUT["gemma-4-26b"], "state": "live"},
            {"name": "granite-4.2-3b", "about": ABOUT["granite-4.2-3b"], "state": "off"},
            {"name": "minicpm5-2b", "about": ABOUT["minicpm5-2b"], "state": "starting"},
        ],
        "load": {"gpu_percent": 50, "gpu_w": 50, "cpu_w": 20, "power_w": 80,
                 "memory_gb": 70, "memory_total_gb": 125, "tokens_per_second": 12},
    }
    assert SECRET not in response.text


def test_only_the_last_ten_minutes_count(web, measured):
    stats = snapshot()
    stats["history"]["time"][0] -= 3600
    stats["history"]["power_w"][0] = 9000
    measured.write_text(json.dumps(stats))
    assert web.get("/public").json()["load"]["power_w"] == 80


def test_many_visitors_cost_one_look_at_the_snapshot(web, measured):
    first = web.get("/public").json()
    measured.unlink()
    assert web.get("/public").json() == first


@pytest.mark.parametrize("content", [
    "", "{}", json.dumps(snapshot(updated="2026-01-01T00:00:00+00:00"))])
def test_without_a_fresh_snapshot_it_says_so(web, measured, content):
    measured.write_text(content)
    assert web.get("/public").status_code == 503


def test_every_model_has_words_for_visitors():
    script = Path(__file__).with_name("llm").read_text()
    in_script = re.findall(r'^  "([\w.-]+)\|\d+\|', script, re.M)
    assert in_script and set(ABOUT) == set(in_script) | set(MODELS)
