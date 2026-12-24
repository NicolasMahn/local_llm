"""What the speech server accepts and answers, without its model. Run in its image:

    podman run --rm -v .:/app:ro -w /app --security-opt label=disable \\
        localhost/local-llm-speech:transformers-5.27.1 python3 -m pytest -q -p no:cacheprovider test_speech_server.py
"""

import io

import pytest

pytest.importorskip("soxr", reason="runs in the speech image")
import numpy  # noqa: E402
import soundfile  # noqa: E402
from fastapi.testclient import TestClient  # noqa: E402
from jinja2 import TemplateError  # noqa: E402

from monitor import server_metric  # noqa: E402
from speech_server import create_app  # noqa: E402

PATH = "/v1/audio/transcriptions"


class Listener:
    """A stand-in for the model that records what it was given."""

    pending = tokens = completed = 0

    def __init__(self):
        self.heard = []

    def transcribe(self, audio, language, mode):
        if language == "xx":
            raise TemplateError("Unsupported language: 'xx'")  # as the checkpoint's template does
        self.heard.append((audio, language, mode))
        self.completed += 1
        return "Hallo there."


@pytest.fixture
def listener():
    return Listener()


@pytest.fixture
def web(listener):
    return TestClient(create_app(listener, "speech", max_seconds=2))


def recording(seconds=1.0, rate=16_000, channels=1):
    buffer = io.BytesIO()
    soundfile.write(buffer, numpy.full((int(seconds * rate), channels), 0.25), rate, format="WAV")
    return {"file": ("speech.wav", buffer.getvalue(), "audio/wav")}


def test_a_dictation_is_transcribed_clean_with_its_language_detected(web, listener):
    # As whisper-local sends it, with a prompt the model has no use for.
    response = web.post(PATH, files=recording(), data={"model": "speech", "prompt": "Qwen", "response_format": "json"})
    assert response.json() == {"text": "Hallo there."}
    audio, language, mode = listener.heard[0]
    assert (audio.shape, language, mode) == ((16_000,), None, "clean")
    assert server_metric(web.get("/metrics").text, "vllm:request_success_total") == 1


def test_other_formats_reach_the_model_as_16_khz_mono(web, listener):
    web.post(PATH, files=recording(rate=48_000, channels=2), data={"language": "de", "transcript_mode": "verbatim"})
    audio, language, mode = listener.heard[0]
    assert (audio.shape, language, mode) == ((16_000,), "de", "verbatim")


@pytest.mark.parametrize("files, data, status", [
    ({"file": b"not audio"}, {}, 400),
    (recording(seconds=0), {}, 400),
    (recording(), {"language": "xx"}, 400),
    (recording(seconds=2.1), {}, 413),
])
def test_what_it_cannot_transcribe_is_refused_with_a_reason(web, listener, files, data, status):
    response = web.post(PATH, files=files, data=data)
    assert response.status_code == status and response.json()["error"]["message"]
    assert not listener.heard
