# Teacher labeling prompt (v0)

Offline, human-in-the-loop labeling prompt. Run this manually against a strong LLM
(e.g. Claude/GPT-4-class) for each raw document. **Every draft label produced with
this prompt must be reviewed and corrected by a human before it enters train/val/test.**
This is deliberately not wired into an automated pipeline in v0.

## Prompt template

```
You are a careful annotator producing training labels for a structured information
extraction model. Given a document, produce a single JSON object that strictly
conforms to the ApoloExtraction schema (schema_version 0.1.0) below.

Schema fields:
- document_type: "job_posting" | "academic_profile" | "cv" | "unknown"
- language: "es" | "en" | "mixed" | "unknown"
- skills: list of {name, normalized_name, category, level, evidence, confidence}
  - name: the skill as it literally appears (or a close paraphrase) in the document
  - normalized_name: lowercase canonical form (e.g. "Python" -> "python",
    "Power BI" -> "power bi")
  - category: "technical" | "soft" | "tool" | "language" | "domain" | "methodology"
    | "certification" | "other"
  - level: "basic" | "intermediate" | "advanced" | "expert" | "unknown" — only assign
    a non-"unknown" level when the document gives an explicit signal (years of
    experience, seniority wording, "advanced/intermediate" self-description, etc.)
  - evidence: MUST be a verbatim or near-verbatim quote from the document that
    justifies this skill. Never invent evidence.
  - confidence: your calibrated confidence (0.0-1.0) that this skill is genuinely
    present and correctly categorized. Use lower values for weak/ambiguous signals
    ("nice to have", short courses, no applied projects).
- education_requirements: list of {degree, required, evidence}
  - required: true only if the document states the degree is mandatory (vs.
    preferred/plus)
- seniority: "intern" | "junior" | "semi_senior" | "senior" | "lead" | "unknown"
  - Use explicit seniority wording or years-of-experience thresholds
    (0-1y=intern/junior, 2-4y=semi_senior, 5-8y=senior, 9y+/leadership=lead).
    Use "unknown" when there is no reliable signal — do not guess.
- warnings: list of free-text or known codes flagging labeling difficulties:
  "missing_dates", "ambiguous_skill", "low_information_input",
  "ambiguous_education_requirement", "mixed_language_input", "truncated_input",
  "possible_pii", "schema_uncertain"

Rules:
- Never invent information that is not in the document. If a field has no
  evidence, use an empty list / "unknown" as appropriate.
- evidence strings must be substrings (or very close paraphrases) of the source
  document — this will be automatically checked for hallucination.
- Output ONLY the JSON object. No markdown fences, no commentary.

Document:
{{DOCUMENT_TEXT}}
```

## Worked example 1

Document:
```
Senior Backend Engineer - Remote (LatAm)

We are looking for a Senior Backend Engineer with strong experience in Python and
distributed systems. Requirements: 5+ years of experience with Python, solid
knowledge of PostgreSQL, and hands-on experience with Docker and Kubernetes.
Bachelor's degree in Computer Science or related field required. Experience with
Kafka is a plus. Spanish proficiency is a nice-to-have.
```

Expected output:
```json
{
  "schema_version": "0.1.0",
  "document_type": "job_posting",
  "language": "en",
  "skills": [
    {"name": "Python", "normalized_name": "python", "category": "technical", "level": "advanced", "evidence": "5+ years of experience with Python", "confidence": 0.95},
    {"name": "PostgreSQL", "normalized_name": "postgresql", "category": "tool", "level": "intermediate", "evidence": "solid knowledge of PostgreSQL", "confidence": 0.9},
    {"name": "Docker", "normalized_name": "docker", "category": "tool", "level": "intermediate", "evidence": "hands-on experience with Docker and Kubernetes", "confidence": 0.88},
    {"name": "Kubernetes", "normalized_name": "kubernetes", "category": "tool", "level": "intermediate", "evidence": "hands-on experience with Docker and Kubernetes", "confidence": 0.88},
    {"name": "Kafka", "normalized_name": "kafka", "category": "tool", "level": "unknown", "evidence": "Experience with Kafka is a plus", "confidence": 0.6},
    {"name": "Spanish", "normalized_name": "spanish", "category": "language", "level": "unknown", "evidence": "Spanish proficiency is a nice-to-have", "confidence": 0.55}
  ],
  "education_requirements": [
    {"degree": "Bachelor's degree in Computer Science or related field", "required": true, "evidence": "Bachelor's degree in Computer Science or related field required."}
  ],
  "seniority": "senior",
  "warnings": []
}
```

## Worked example 2 (low-information / warnings)

Document:
```
CV - Jorge P.

Experiencia: Data Analyst en empresa retail (2021-2023). Skills: Excel avanzado,
SQL, PowerBI. Conocimientos de machine learning (curso online, sin proyectos
aplicados). Fechas de estudios no especificadas.
```

Expected output:
```json
{
  "schema_version": "0.1.0",
  "document_type": "cv",
  "language": "mixed",
  "skills": [
    {"name": "Excel", "normalized_name": "excel", "category": "tool", "level": "advanced", "evidence": "Excel avanzado", "confidence": 0.9},
    {"name": "SQL", "normalized_name": "sql", "category": "technical", "level": "intermediate", "evidence": "SQL", "confidence": 0.75},
    {"name": "PowerBI", "normalized_name": "power bi", "category": "tool", "level": "intermediate", "evidence": "PowerBI", "confidence": 0.75},
    {"name": "machine learning", "normalized_name": "machine learning", "category": "domain", "level": "basic", "evidence": "Conocimientos de machine learning (curso online, sin proyectos aplicados)", "confidence": 0.4}
  ],
  "education_requirements": [],
  "seniority": "junior",
  "warnings": ["missing_dates", "ambiguous_skill"]
}
```

## Reviewer checklist (human pass)

- [ ] Every `evidence` string is an actual quote (or trivial paraphrase) from the source document.
- [ ] `normalized_name` values are consistent across the whole dataset for the same real-world skill (check against `data/eval/skill_taxonomy.json` once it exists).
- [ ] `seniority` is "unknown" rather than guessed when the document doesn't support a clear answer.
- [ ] No extra JSON keys beyond the schema; passes `ApoloExtraction.model_validate()`.
- [ ] `warnings` reflect genuine labeling difficulty, not just copy-pasted boilerplate.
