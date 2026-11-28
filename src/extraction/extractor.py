from __future__ import annotations

import os
from typing import Union

from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import PydanticOutputParser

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
    """LangChain-based structured extraction for each audio type."""

    def __init__(self, model: str = "gpt-4o-mini", api_key: str | None = None):
        self.model_name = model
        self._llm = ChatOpenAI(
            model=model,
            temperature=0,
            api_key=api_key or os.environ["OPENAI_API_KEY"],
        )

    def extract(self, transcript: str, audio_type: AudioType) -> ExtractionResult:
        schema_cls = _SCHEMA_MAP[audio_type]
        parser = PydanticOutputParser(pydantic_object=schema_cls)

        prompt = ChatPromptTemplate.from_messages(
            [
                ("system", _SYSTEM_PROMPTS[audio_type]),
                (
                    "human",
                    "Here is the transcript:\n\n{transcript}\n\n"
                    "Extract the structured data.\n\n{format_instructions}",
                ),
            ]
        ).partial(format_instructions=parser.get_format_instructions())

        chain = prompt | self._llm | parser
        output = chain.invoke({"transcript": transcript})

        return ExtractionResult(
            audio_type=audio_type,
            output=output,
            model_name=self.model_name,
        )
