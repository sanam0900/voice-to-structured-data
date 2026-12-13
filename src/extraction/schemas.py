from __future__ import annotations

from enum import Enum
from typing import List, Optional, Union

from pydantic import BaseModel, Field


class AudioType(str, Enum):
    meeting = "meeting"
    lecture = "lecture"
    interview = "interview"
    voice_note = "voice_note"


class SpeakerSegment(BaseModel):
    speaker: str = Field(description="Speaker name or 'Speaker A/B/C' if unknown")
    text: str = Field(description="What this speaker said in this segment")


class MeetingOutput(BaseModel):
    summary: str = Field(description="2-4 sentence summary of the meeting")
    action_items: List[str] = Field(
        description="Concrete tasks assigned or agreed upon, each as one sentence"
    )
    decisions: List[str] = Field(
        description="Decisions that were made during the meeting"
    )
    key_topics: List[str] = Field(
        description="Main topics discussed"
    )
    participants: List[str] = Field(
        default_factory=list,
        description="Names or roles of participants if mentioned",
    )
    speaker_segments: List[SpeakerSegment] = Field(
        default_factory=list,
        description="Transcript broken into speaker turns. Identify speakers by name if mentioned, otherwise use Speaker A, Speaker B etc. Group consecutive sentences by the same speaker into one segment.",
    )


class LectureOutput(BaseModel):
    summary: str = Field(description="2-4 sentence summary of the lecture")
    key_concepts: List[str] = Field(
        description="Core concepts, terms, or ideas introduced"
    )
    takeaways: List[str] = Field(
        description="Key takeaways or conclusions the student should remember"
    )
    questions_raised: List[str] = Field(
        default_factory=list,
        description="Open questions or topics mentioned as homework/further study",
    )


class InterviewOutput(BaseModel):
    summary: str = Field(description="2-4 sentence summary of the interview")
    main_themes: List[str] = Field(
        description="Central themes or subjects of the interview"
    )
    notable_quotes: List[str] = Field(
        default_factory=list,
        description="Verbatim or near-verbatim notable quotes from the interviewee",
    )
    follow_ups: List[str] = Field(
        default_factory=list,
        description="Topics the interviewer flagged for follow-up",
    )


class VoiceNoteOutput(BaseModel):
    summary: str = Field(description="1-3 sentence summary of the voice note")
    key_points: List[str] = Field(
        description="Main points or ideas captured"
    )
    todos: List[str] = Field(
        default_factory=list,
        description="Any tasks or reminders mentioned",
    )


ExtractionOutput = Union[MeetingOutput, LectureOutput, InterviewOutput, VoiceNoteOutput]


class ExtractionResult(BaseModel):
    model_config = {"protected_namespaces": ()}

    audio_type: AudioType
    output: ExtractionOutput
    model_name: str
