"""Serves one speech-to-text model over OpenAI's /v1/audio/transcriptions.

For speech models the vLLM build here cannot run; Containerfile.speech is its
image and ./llm starts it. Only the gateway talks to it, so it checks no key.

    POST /v1/audio/transcriptions   multipart: file, and optionally
        language         a code the model knows; left out, it is detected, which
                         also handles speech that switches between languages
        transcript_mode  "clean" (default) leaves out fillers and repetitions,
                         "verbatim" keeps them
        response_format  "json" (default) or "text"

Other OpenAI fields, such as prompt, are accepted and ignored: the model
takes no text besides these.
"""

import argparse
import io
import logging
import os
import threading
import time
from typing import Literal

import numpy
import soundfile
import soxr
import torch
import uvicorn
from fastapi import FastAPI, File, Form, UploadFile
from fastapi.responses import JSONResponse, PlainTextResponse
from jinja2 import TemplateError
from transformers import AutoModelForSpeechSeq2Seq, AutoProcessor

log = logging.getLogger("uvicorn.error")
SAMPLE_RATE = 16_000
CHUNK_TOKENS = 445  # what the decoder can write for one chunk of up to 35 s


class Transcriber:
    """The model, and the numbers monitor.py reads. It hears one recording at a time."""

    def __init__(self, checkpoint: str):
        self.processor = AutoProcessor.from_pretrained(checkpoint)
        self.model = AutoModelForSpeechSeq2Seq.from_pretrained(
            checkpoint, dtype=torch.bfloat16, device_map="cuda", use_kernels=False).eval()
        # Otherwise every request logs that max_new_tokens overrides it.
        self.model.generation_config.max_length = None
        self.busy = threading.Lock()
        self.counting = threading.Lock()
        self.pending = self.completed = self.tokens = 0

    def transcribe(self, audio: numpy.ndarray, language: str | None, mode: str) -> str:
        with self.counting:
            self.pending += 1
        try:
            with self.busy, torch.inference_mode():
                request = self.processor.apply_transcription_request(
                    audio, language=language, transcript_mode=mode,
                ).to(self.model.device, dtype=self.model.dtype)
                written = self.model.generate(**request, max_new_tokens=CHUNK_TOKENS)
                text = self.processor.decode(
                    written, skip_special_tokens=True, audio_chunk_index=request["audio_chunk_index"])[0]
            with self.counting:
                self.completed += 1
                self.tokens += int((written != self.model.config.pad_token_id).sum())
            return text.strip()
        finally:
            with self.counting:
                self.pending -= 1


def read_audio(data: bytes) -> numpy.ndarray:
    audio, rate = soundfile.read(io.BytesIO(data), dtype="float32", always_2d=True)
    audio = audio.mean(axis=1)
    return audio if rate == SAMPLE_RATE else soxr.resample(audio, rate, SAMPLE_RATE)


def error(status: int, message: str) -> JSONResponse:
    return JSONResponse({"error": {"message": message}}, status_code=status)


def create_app(transcriber, name: str, max_seconds: int) -> FastAPI:
    app = FastAPI(docs_url=None, redoc_url=None, openapi_url=None)
    started = time.time()

    @app.get("/health")
    def health():
        return {"status": "ok"}

    @app.get("/v1/models")
    def models():
        return {"object": "list", "data": [
            {"id": name, "object": "model", "created": int(started), "owned_by": "local-llm"}]}

    @app.get("/metrics")
    def metrics():
        # Under vLLM's names, which monitor.py already reads.
        pending = transcriber.pending
        running = min(pending, 1)
        return PlainTextResponse("".join(f"{metric} {value}\n" for metric, value in {
            "process_start_time_seconds": started,
            "vllm:num_requests_running": running,
            "vllm:num_requests_waiting": pending - running,
            "vllm:request_success_total": transcriber.completed,
            "vllm:generation_tokens_total": transcriber.tokens,
            "vllm:prompt_tokens_total": 0,
        }.items()))

    # Not async: FastAPI then runs it on a worker thread, and /health and
    # /metrics keep answering while the model works.
    @app.post("/v1/audio/transcriptions")
    def transcriptions(
        file: UploadFile = File(),
        language: str = Form(""),
        transcript_mode: Literal["clean", "verbatim"] = Form("clean"),
        response_format: Literal["json", "text"] = Form("json"),
    ):
        try:
            audio = read_audio(file.file.read())
        except (soundfile.LibsndfileError, ValueError) as exc:
            return error(400, f"The file is not audio this server can read: {exc}")
        if not audio.size:
            return error(400, "The recording is empty.")
        if audio.size > max_seconds * SAMPLE_RATE:
            return error(413, f"Recordings can be up to {max_seconds} s long; "
                              f"this one has {audio.size / SAMPLE_RATE:.0f} s.")
        try:
            text = transcriber.transcribe(audio, language or None, transcript_mode)
        except TemplateError as exc:  # how the model's template refuses a language it does not know
            return error(400, str(exc))
        except torch.AcceleratorError:
            # The GPU context does not recover from these: every later request
            # would fail too. A new process gets a new one (./llm restarts it).
            log.exception("The GPU failed")
            os._exit(1)
        return PlainTextResponse(text) if response_format == "text" else {"text": text}

    return app


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint")
    parser.add_argument("--served-model-name", required=True)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--max-seconds", type=int, required=True)
    options = parser.parse_args()
    transcriber = Transcriber(options.checkpoint)
    # The first request compiles GPU code, so it runs before /health answers.
    transcriber.transcribe(numpy.zeros(SAMPLE_RATE, dtype="float32"), None, "clean")
    transcriber.completed = transcriber.tokens = 0
    app = create_app(transcriber, options.served_model_name, options.max_seconds)
    # monitor.py asks every 2 s, which would bury the reason for a crash.
    uvicorn.run(app, host=options.host, port=options.port, access_log=False)


if __name__ == "__main__":
    main()
