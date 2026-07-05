"""Pydantic schema for Apolo structured skill extraction (dataset + model output contract).

Bump SCHEMA_VERSION whenever a field is added, removed, or its meaning changes.
Regenerate schema.json (see __main__ below) any time this file changes.
"""
from __future__ import annotations

from enum import Enum
from typing import Literal, Union

from pydantic import BaseModel, ConfigDict, Field

SCHEMA_VERSION = "0.1.0"


class DocumentType(str, Enum):
    JOB_POSTING = "job_posting"
    ACADEMIC_PROFILE = "academic_profile"
    CV = "cv"
    UNKNOWN = "unknown"


class Language(str, Enum):
    ES = "es"
    EN = "en"
    MIXED = "mixed"
    UNKNOWN = "unknown"


class SeniorityLevel(str, Enum):
    INTERN = "intern"
    JUNIOR = "junior"
    SEMI_SENIOR = "semi_senior"
    SENIOR = "senior"
    LEAD = "lead"
    UNKNOWN = "unknown"


class SkillCategory(str, Enum):
    TECHNICAL = "technical"
    SOFT = "soft"
    TOOL = "tool"
    LANGUAGE = "language"
    DOMAIN = "domain"
    METHODOLOGY = "methodology"
    CERTIFICATION = "certification"
    OTHER = "other"


class SkillLevel(str, Enum):
    BASIC = "basic"
    INTERMEDIATE = "intermediate"
    ADVANCED = "advanced"
    EXPERT = "expert"
    UNKNOWN = "unknown"


class Skill(BaseModel):
    model_config = ConfigDict(extra="forbid")

    name: str = Field(min_length=1)
    normalized_name: str = Field(min_length=1)
    category: SkillCategory = SkillCategory.OTHER
    level: SkillLevel = SkillLevel.UNKNOWN
    evidence: str = Field(min_length=1)
    confidence: float = Field(ge=0.0, le=1.0)


class EducationRequirement(BaseModel):
    model_config = ConfigDict(extra="forbid")

    degree: str = Field(min_length=1)
    required: bool
    evidence: str = Field(min_length=1)


# Known warning codes are typed for tooling/analysis, but free-text warnings
# remain valid so labelers/models are never blocked by an incomplete enum.
WarningCode = Literal[
    "missing_dates",
    "ambiguous_skill",
    "low_information_input",
    "ambiguous_education_requirement",
    "mixed_language_input",
    "truncated_input",
    "possible_pii",
    "schema_uncertain",
]


class ApoloExtraction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: str = SCHEMA_VERSION
    document_type: DocumentType
    language: Language
    skills: list[Skill] = Field(default_factory=list)
    education_requirements: list[EducationRequirement] = Field(default_factory=list)
    seniority: SeniorityLevel = SeniorityLevel.UNKNOWN
    warnings: list[Union[WarningCode, str]] = Field(default_factory=list)


if __name__ == "__main__":
    import json
    import sys
    from pathlib import Path

    if len(sys.argv) != 2:
        raise SystemExit("usage: python -m schemas.apolo_skill_extraction <output_path.json>")

    Path(sys.argv[1]).write_text(json.dumps(ApoloExtraction.model_json_schema(), indent=2) + "\n")
