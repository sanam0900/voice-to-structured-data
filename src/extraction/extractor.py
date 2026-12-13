from __future__ import annotations

import json
import os
from typing import Union

from google import genai
from google.genai import types

from .schemas import (
    AudioType,
    MeetingOutput,
    LectureOutput,
    InterviewOutput,
    VoiceNoteOutput,
    ExtractionResult,
)

_SCHEMA_MAP = {
    AudioType.meeting: MeetingOutput,
    AudioType.lecture: LectureOutput,
    AudioType.interview: InterviewOutput,
    AudioType.voice_note: VoiceNoteOutput,
}

_SYSTEM_PROMPTS = {
    AudioType.meeting: (
        "You are an expert meeting analyst. Extract structured information "
        "from the transcript of a meeting. Be concise and factual — do not "
        "invent information that is not in the transcript."
    ),
    AudioType.lecture: (
        "You are an expert academic assistant. Extract structured information "
        "from the transcript of a lecture or class recording. Focus on "
        "educational content and learning objectives."
    ),
    AudioType.interview: (
        "You are an expert interview analyst. Extract structured information "
        "from the transcript of an interview. Preserve the interviewee's voice "
        "in notable quotes."
    ),
    AudioType.voice_note: (
        "You are a personal assistant. Extract structured information from a "
        "voice note or memo. Be brief and capture the speaker's intent."
    ),
}


class Extractor:
    """Google Gemini-based structured extraction for each audio type."""

    def __init__(self, model: str = "gemini-3.5-flash-lite", api_key: str | None = None):
        self.model_name = model
        self._client = genai.Client(api_key=api_key or os.environ["GOOGLE_API_KEY"])

    def extract(self, transcript: str, audio_type: AudioType) -> ExtractionResult:
        schema_cls = _SCHEMA_MAP[audio_type]
        schema_json = json.dumps(schema_cls.model_json_schema(), indent=2)

        prompt = (
            f"{_SYSTEM_PROMPTS[audio_type]}\n\n"
            f"Here is the transcript:\n\n{transcript}\n\n"
            f"Extract the structured data and return ONLY valid JSON matching this schema:\n"
            f"{schema_json}\n\n"
            f"Return only the JSON object, no markdown, no explanation."
        )

        response = self._client.models.generate_content(
            model=self.model_name,
            contents=prompt,
            config=types.GenerateContentConfig(temperature=0),
        )

        raw = response.text.strip()
        if raw.startswith("```"):
            raw = raw.split("```")[1]
            if raw.startswith("json"):
                raw = raw[4:]
        raw = raw.strip()

        output = schema_cls.model_validate_json(raw)

        return ExtractionResult(
            audio_type=audio_type,
            output=output,
            model_name=self.model_name,
        )
