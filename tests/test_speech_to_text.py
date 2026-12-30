"""Local transcription adapter and HTTP boundary tests."""

from __future__ import annotations

from io import BytesIO
from types import SimpleNamespace
from typing import BinaryIO

import pytest
from fastapi.testclient import TestClient

from backend.app.main import create_app
from backend.app.perception.speech_to_text import (
    AudioTooLongError,
    FasterWhisperTranscriber,
    GroqWhisperTranscriber,
    NoSpeechDetectedError,
    TranscriberRateLimitedError,
    TranscriberUnavailableError,
    TranscriptionResult,
    UnsupportedLanguageError,
    create_transcriber,
)
from backend.app.service import InterviewService


class FakeModel:
    def __init__(
        self,
        segment_texts: list[str],
        *,
        language: str = "en",
        language_probability: float = 0.93,
    ) -> None:
        self.segment_texts = segment_texts
        self.language = language
        self.language_probability = language_probability
        self.calls: list[tuple[object, dict]] = []

    def transcribe(self, samples: object, **kwargs: object):
        self.calls.append((samples, kwargs))
        segments = (SimpleNamespace(text=text) for text in self.segment_texts)
        info = SimpleNamespace(
            language=self.language,
            language_probability=self.language_probability,
        )
        return segments, info


class CapturingTranscriber:
    def __init__(self) -> None:
        self.payload: bytes | None = None
        self.language: str | None = None

    def transcribe(
        self, audio: BinaryIO, language: str | None = None
    ) -> TranscriptionResult:
        self.payload = audio.read()
        self.language = language
        return TranscriptionResult(
            text="I built a classifier.",
            language="en",
            language_probability=0.95,
            audio_duration_ms=1_200,
            processing_duration_ms=320,
            model="fake-base.en",
        )


class UnavailableTranscriber:
    def transcribe(
        self, audio: BinaryIO, language: str | None = None
    ) -> TranscriptionResult:
        raise TranscriberUnavailableError("private runtime details")


class RateLimitedTranscriber:
    def transcribe(
        self, audio: BinaryIO, language: str | None = None
    ) -> TranscriptionResult:
        raise TranscriberRateLimitedError("private organization details")


def test_faster_whisper_adapter_consumes_segments_and_reuses_model() -> None:
    model = FakeModel([" I built a classifier. ", " It reached 84%. "])
    factory_calls: list[tuple[str, dict]] = []

    def model_factory(model_name: str, **kwargs: object) -> FakeModel:
        factory_calls.append((model_name, kwargs))
        return model

    transcriber = FasterWhisperTranscriber(
        model_factory=model_factory,
        audio_decoder=lambda audio, sampling_rate: range(sampling_rate * 2),
    )

    first = transcriber.transcribe(BytesIO(b"first"))
    second = transcriber.transcribe(BytesIO(b"second"))

    assert first.text == "I built a classifier. It reached 84%."
    assert first.language == "en"
    assert first.language_probability == 0.93
    assert first.audio_duration_ms == 2_000
    assert first.processing_duration_ms >= 0
    assert second.text == first.text
    assert factory_calls == [
        ("small", {"device": "cpu", "compute_type": "int8"})
    ]
    assert len(model.calls) == 2
    assert model.calls[0][1] == {
        "language": None,
        "beam_size": 1,
        "vad_filter": True,
        "condition_on_previous_text": False,
    }


def test_auto_detection_returns_indonesian_language_metadata() -> None:
    model = FakeModel(
        [" Saya membangun model klasifikasi. "],
        language="id",
        language_probability=0.91,
    )
    transcriber = FasterWhisperTranscriber(
        model_factory=lambda *args, **kwargs: model,
        audio_decoder=lambda audio, sampling_rate: range(sampling_rate),
    )

    result = transcriber.transcribe(BytesIO(b"indonesian"))

    assert result.text == "Saya membangun model klasifikasi."
    assert result.language == "id"
    assert result.language_probability == 0.91
    assert model.calls[0][1]["language"] is None


@pytest.mark.parametrize("language", ["english", "fr"])
def test_unsupported_language_configuration_is_rejected(language: str) -> None:
    with pytest.raises(ValueError, match="auto, en, or id"):
        FasterWhisperTranscriber(language=language)


def test_english_only_model_requires_pinned_english() -> None:
    with pytest.raises(ValueError, match="require language=en"):
        FasterWhisperTranscriber(model_name="base.en")

    FasterWhisperTranscriber(model_name="base.en", language="en")


def test_duration_limit_is_checked_before_model_loading() -> None:
    model_loaded = False

    def model_factory(model_name: str, **kwargs: object) -> FakeModel:
        nonlocal model_loaded
        model_loaded = True
        return FakeModel([])

    transcriber = FasterWhisperTranscriber(
        max_audio_seconds=1,
        model_factory=model_factory,
        audio_decoder=lambda audio, sampling_rate: range(sampling_rate + 1),
    )

    with pytest.raises(AudioTooLongError):
        transcriber.transcribe(BytesIO(b"long"))
    assert model_loaded is False


def test_empty_transcription_is_reported_as_no_speech() -> None:
    transcriber = FasterWhisperTranscriber(
        model_factory=lambda *args, **kwargs: FakeModel(["   "]),
        audio_decoder=lambda audio, sampling_rate: range(sampling_rate),
    )

    with pytest.raises(NoSpeechDetectedError):
        transcriber.transcribe(BytesIO(b"silence"))


def test_audio_endpoint_streams_bytes_to_injected_transcriber() -> None:
    transcriber = CapturingTranscriber()
    with TestClient(
        create_app(InterviewService(), audio_transcriber=transcriber)
    ) as client:
        response = client.post(
            "/v1/audio/transcriptions",
            content=b"fake-webm-audio",
            headers={"Content-Type": "audio/webm;codecs=opus"},
        )

    assert response.status_code == 200
    assert transcriber.payload == b"fake-webm-audio"
    assert response.json() == {
        "text": "I built a classifier.",
        "language": "en",
        "language_probability": 0.95,
        "audio_duration_ms": 1_200,
        "processing_duration_ms": 320,
        "model": "fake-base.en",
    }


@pytest.mark.parametrize(
    ("headers", "content", "status_code", "error_code"),
    [
        (
            {"Content-Type": "text/plain"},
            b"not-audio",
            415,
            "unsupported_audio_type",
        ),
        (
            {"Content-Type": "audio/webm"},
            b"",
            422,
            "empty_audio",
        ),
        (
            {
                "Content-Type": "audio/webm",
                "Content-Length": str(10 * 1024 * 1024 + 1),
            },
            b"x",
            413,
            "audio_too_large",
        ),
    ],
)
def test_audio_endpoint_rejects_invalid_transport_input(
    headers: dict[str, str],
    content: bytes,
    status_code: int,
    error_code: str,
) -> None:
    with TestClient(
        create_app(InterviewService(), audio_transcriber=CapturingTranscriber())
    ) as client:
        response = client.post(
            "/v1/audio/transcriptions",
            content=content,
            headers=headers,
        )

    assert response.status_code == status_code
    assert response.json()["detail"]["code"] == error_code


def test_audio_endpoint_hides_transcriber_failure_details() -> None:
    with TestClient(
        create_app(InterviewService(), audio_transcriber=UnavailableTranscriber())
    ) as client:
        response = client.post(
            "/v1/audio/transcriptions",
            content=b"audio",
            headers={"Content-Type": "audio/webm"},
        )

    assert response.status_code == 503
    assert response.json()["detail"] == {
        "code": "transcriber_unavailable",
        "message": "Transcription is unavailable.",
    }
    assert "private runtime details" not in response.text


def test_audio_endpoint_reports_rate_limit_without_provider_details() -> None:
    with TestClient(
        create_app(InterviewService(), audio_transcriber=RateLimitedTranscriber())
    ) as client:
        response = client.post(
            "/v1/audio/transcriptions",
            content=b"audio",
            headers={"Content-Type": "audio/webm"},
        )

    assert response.status_code == 429
    assert response.json()["detail"]["code"] == "transcriber_rate_limited"
    assert "private organization details" not in response.text


@pytest.mark.parametrize(
    ("query", "expected"),
    [("", None), ("?language=auto", "auto"), ("?language=en", "en"), ("?language=id", "id")],
)
def test_audio_endpoint_forwards_the_requested_language(
    query: str, expected: str | None
) -> None:
    transcriber = CapturingTranscriber()
    with TestClient(
        create_app(InterviewService(), audio_transcriber=transcriber)
    ) as client:
        response = client.post(
            f"/v1/audio/transcriptions{query}",
            content=b"audio",
            headers={"Content-Type": "audio/webm"},
        )

    assert response.status_code == 200
    assert transcriber.language == expected


def test_audio_endpoint_rejects_an_unknown_language() -> None:
    transcriber = CapturingTranscriber()
    with TestClient(
        create_app(InterviewService(), audio_transcriber=transcriber)
    ) as client:
        response = client.post(
            "/v1/audio/transcriptions?language=fr",
            content=b"audio",
            headers={"Content-Type": "audio/webm"},
        )

    assert response.status_code == 422
    assert transcriber.payload is None


def _local_transcriber(model: FakeModel, **kwargs: object) -> FasterWhisperTranscriber:
    return FasterWhisperTranscriber(
        model_factory=lambda *_args, **_kwargs: model,
        audio_decoder=lambda *_args, **_kwargs: [0.0] * 16_000,
        **kwargs,
    )


@pytest.mark.parametrize(
    ("configured", "requested", "expected"),
    [
        ("id", None, "id"),
        ("id", "en", "en"),
        ("id", "auto", None),
        (None, "id", "id"),
    ],
)
def test_local_request_language_overrides_configuration(
    configured: str | None, requested: str | None, expected: str | None
) -> None:
    model = FakeModel(["hello"])
    _local_transcriber(model, language=configured).transcribe(
        BytesIO(b"audio"), requested
    )

    assert model.calls[0][1]["language"] == expected


def test_english_only_model_rejects_an_indonesian_request() -> None:
    model = FakeModel(["hello"])
    transcriber = _local_transcriber(model, model_name="base.en", language="en")

    with pytest.raises(UnsupportedLanguageError):
        transcriber.transcribe(BytesIO(b"audio"), "id")
    transcriber.transcribe(BytesIO(b"audio"), "auto")

    assert [call[1]["language"] for call in model.calls] == ["en"]


# --- Groq Whisper STT provider tests ---


class FakeGroqAudioTranscriptions:
    """Fake groq audio.transcriptions namespace."""

    def __init__(self, response: SimpleNamespace) -> None:
        self.response = response
        self.calls: list[dict] = []

    def create(self, **kwargs):
        self.calls.append(kwargs)
        return self.response


class FakeGroqClient:
    """Fake groq.Groq client."""

    def __init__(self, response: SimpleNamespace) -> None:
        self.audio = SimpleNamespace(transcriptions=FakeGroqAudioTranscriptions(response))


def test_groq_whisper_transcribes_audio() -> None:
    response = SimpleNamespace(
        text=" I built a classifier. ",
        language="en",
        language_probability=0.98,
        duration=3.5,
    )
    transcriber = GroqWhisperTranscriber(
        api_key="test-key",
        model="whisper-large-v3-turbo",
        client=FakeGroqClient(response),
    )
    result = transcriber.transcribe(BytesIO(b"fake-audio-bytes"))

    assert result.text == "I built a classifier."
    assert result.language == "en"
    assert result.language_probability == 0.98
    assert result.audio_duration_ms == 3_500
    assert result.model == "groq/whisper-large-v3-turbo"
    assert result.processing_duration_ms >= 0


@pytest.mark.parametrize(
    ("configured", "requested", "sent"),
    [
        ("id", None, "id"),
        ("id", "en", "en"),
        ("id", "auto", None),
        (None, "id", "id"),
    ],
)
def test_groq_request_language_overrides_configuration(
    configured: str | None, requested: str | None, sent: str | None
) -> None:
    client = FakeGroqClient(SimpleNamespace(text="halo", language="Indonesian"))
    GroqWhisperTranscriber(
        api_key="test-key", language=configured, client=client
    ).transcribe(BytesIO(b"audio"), requested)

    assert client.audio.transcriptions.calls[0].get("language") == sent


@pytest.mark.parametrize(
    ("reported", "expected"),
    [("English", "en"), ("Indonesian", "id"), ("Malay", "malay")],
)
def test_groq_language_names_become_codes(reported: str, expected: str) -> None:
    result = GroqWhisperTranscriber(
        api_key="test-key",
        client=FakeGroqClient(SimpleNamespace(text="halo", language=reported)),
    ).transcribe(BytesIO(b"audio"))

    assert result.language == expected


def test_groq_whisper_maps_http_429_to_rate_limited() -> None:
    class RateLimitError(Exception):
        status_code = 429

    class LimitedTranscriptions:
        def create(self, **kwargs):
            raise RateLimitError("limit reached for organization org_private")

    client = SimpleNamespace(audio=SimpleNamespace(transcriptions=LimitedTranscriptions()))
    transcriber = GroqWhisperTranscriber(api_key="test-key", client=client)

    with pytest.raises(TranscriberRateLimitedError) as caught:
        transcriber.transcribe(BytesIO(b"audio"))
    assert "org_private" not in str(caught.value)


def test_groq_whisper_rejects_empty_audio() -> None:
    transcriber = GroqWhisperTranscriber(
        api_key="test-key",
        client=FakeGroqClient(SimpleNamespace(text="")),
    )
    with pytest.raises(NoSpeechDetectedError, match="empty"):
        transcriber.transcribe(BytesIO(b""))


def test_groq_whisper_detects_no_speech() -> None:
    response = SimpleNamespace(
        text="",
        language="en",
        language_probability=0.5,
        duration=2.0,
    )
    transcriber = GroqWhisperTranscriber(
        api_key="test-key",
        client=FakeGroqClient(response),
    )
    with pytest.raises(NoSpeechDetectedError, match="no speech"):
        transcriber.transcribe(BytesIO(b"audio"))


def test_groq_whisper_maps_request_failure_to_unavailable() -> None:
    class FailingTranscriptions:
        def create(self, **kwargs):
            raise RuntimeError("connection refused")

    class FailingClient:
        def __init__(self):
            self.audio = SimpleNamespace(transcriptions=FailingTranscriptions())

    transcriber = GroqWhisperTranscriber(
        api_key="test-key",
        client=FailingClient(),
    )
    with pytest.raises(TranscriberUnavailableError, match="Groq STT request failed"):
        transcriber.transcribe(BytesIO(b"audio"))


def test_groq_whisper_requires_api_key() -> None:
    with pytest.raises(ValueError, match="non-empty"):
        GroqWhisperTranscriber(api_key="")


def test_groq_whisper_rejects_unsupported_model() -> None:
    with pytest.raises(ValueError, match="model must be one of"):
        GroqWhisperTranscriber(api_key="test-key", model="whisper-tiny")


def test_create_transcriber_defaults_to_local() -> None:
    transcriber = create_transcriber({"STT_PROVIDER": "local"})
    assert isinstance(transcriber, FasterWhisperTranscriber)


def test_create_transcriber_selects_groq_with_key() -> None:
    transcriber = create_transcriber({
        "STT_PROVIDER": "groq",
        "GROQ_API_KEY": "test-key",
    })
    assert isinstance(transcriber, GroqWhisperTranscriber)


def test_create_transcriber_falls_back_without_key() -> None:
    import warnings
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        transcriber = create_transcriber({"STT_PROVIDER": "groq"})
        assert isinstance(transcriber, FasterWhisperTranscriber)
        assert len(caught) == 1
        assert "GROQ_API_KEY is empty" in str(caught[0].message)
