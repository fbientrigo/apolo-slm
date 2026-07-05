"""Deterministic synthetic dataset builder for apolo_extractor_v0.

Run from the `apolo_slm/` directory:

    python -m data.datasets.apolo_extractor_v0.build_dataset

Generates train.jsonl / val.jsonl / test.jsonl, manifest.json (with sha256
checksums), and regenerates schema.json. All documents are synthetic
(no scraped or real personal data) and every example is validated against
ApoloExtraction before being written, so the dataset can never drift out of
sync with the schema. Text and labels are generated from the same source
data structures, so every `evidence` string is guaranteed to be a literal
substring of its document (self-consistency / anti-hallucination by
construction) -- this is checked explicitly below as well.

Re-running this script is deterministic (fixed seed) and reproduces the
same files byte-for-byte, aside from the `created_at` timestamp in
manifest.json.
"""
from __future__ import annotations

import hashlib
import json
import random
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from schemas.apolo_skill_extraction import ApoloExtraction  # noqa: E402

SEED = 3407
SCHEMA_VERSION = "0.1.0"

DATASET_DIR = Path(__file__).resolve().parent

SYSTEM_PROMPT = (Path(__file__).resolve().parents[3] / "prompts" / "inference_prompt_v0.md").read_text().strip()

# --------------------------------------------------------------------------
# Catalogs
# --------------------------------------------------------------------------

SKILLS = [
    {"name": "Python", "normalized_name": "python", "category": "technical"},
    {"name": "SQL", "normalized_name": "sql", "category": "technical"},
    {"name": "Java", "normalized_name": "java", "category": "technical"},
    {"name": "JavaScript", "normalized_name": "javascript", "category": "technical"},
    {"name": "R", "normalized_name": "r", "category": "technical"},
    {"name": "PostgreSQL", "normalized_name": "postgresql", "category": "tool"},
    {"name": "Docker", "normalized_name": "docker", "category": "tool"},
    {"name": "Kubernetes", "normalized_name": "kubernetes", "category": "tool"},
    {"name": "Kafka", "normalized_name": "kafka", "category": "tool"},
    {"name": "AWS", "normalized_name": "aws", "category": "tool"},
    {"name": "Excel", "normalized_name": "excel", "category": "tool"},
    {"name": "PowerBI", "normalized_name": "power bi", "category": "tool"},
    {"name": "Git", "normalized_name": "git", "category": "tool"},
    {"name": "Linux", "normalized_name": "linux", "category": "tool"},
    {"name": "machine learning", "normalized_name": "machine learning", "category": "domain"},
    {"name": "data analysis", "normalized_name": "data analysis", "category": "domain"},
    {"name": "gestion de proyectos", "normalized_name": "project management", "category": "domain",
     "name_es": "gestión de proyectos"},
    {"name": "Scrum", "normalized_name": "scrum", "category": "methodology"},
    {"name": "PMP", "normalized_name": "pmp certification", "category": "certification"},
    {"name": "communication", "normalized_name": "communication", "category": "soft",
     "name_es": "comunicación efectiva"},
    {"name": "teamwork", "normalized_name": "teamwork", "category": "soft",
     "name_es": "trabajo en equipo"},
    {"name": "English", "normalized_name": "english", "category": "language"},
    {"name": "Spanish", "normalized_name": "spanish", "category": "language", "name_es": "español"},
]

DEGREES = [
    {"en": "Bachelor's degree in Computer Science or related field",
     "es": "título de Ingeniería Civil Informática o carrera afín"},
    {"en": "Bachelor's degree in Business Administration",
     "es": "título de Ingeniería Comercial o carrera afín"},
    {"en": "Degree in Industrial Engineering",
     "es": "título de Ingeniería Civil Industrial"},
    {"en": "Degree in Data Science or Statistics",
     "es": "título de Ingeniería en Estadística o Ciencia de Datos"},
    {"en": "Degree in Information Systems",
     "es": "título de Ingeniería en Informática"},
]

INSTITUTIONS = ["Universidad de Chile", "Pontificia Universidad Catolica",
                "Universidad de Santiago", "Universidad Tecnica Federico Santa Maria"]

FIRST_NAMES = ["Maria", "Jorge", "Camila", "Diego", "Valentina", "Andres",
               "Francisca", "Matias", "Antonia", "Sebastian", "Javiera", "Tomas"]

COMPANIES = ["empresa retail", "una startup fintech", "una consultora de datos",
             "an e-commerce company", "a logistics startup", "a healthtech company"]

ROLES = ["Backend Engineer", "Data Analyst", "Data Scientist", "DevOps Engineer",
         "Business Analyst", "Software Engineer", "QA Engineer"]

LOCATIONS = ["Remote (LatAm)", "Hybrid (Santiago)", "On-site (Santiago)", "Remote (Global)"]

SENIORITY_TITLE = {
    "en": {"intern": "Intern", "junior": "Junior", "semi_senior": "Mid-level (Semi-Senior)",
           "senior": "Senior", "lead": "Lead"},
    "es": {"intern": "Practicante", "junior": "Junior", "semi_senior": "Semi Senior",
           "senior": "Senior", "lead": "Lider / Lead"},
}

LEVEL_TEMPLATES = {
    "en": {
        "advanced": "{years}+ years of hands-on experience with {skill}.",
        "intermediate": "Solid working knowledge of {skill}.",
        "basic": "Basic exposure to {skill} through coursework, no applied projects yet.",
        "unknown": "Experience with {skill} is a plus.",
    },
    "es": {
        "advanced": "{years}+ anos de experiencia practica con {skill}.",
        "intermediate": "Conocimiento solido de {skill}.",
        "basic": "Conocimientos basicos de {skill} adquiridos en un curso online, sin proyectos aplicados.",
        "unknown": "Se valora experiencia con {skill}.",
    },
}

LEVEL_CONFIDENCE = {"advanced": 0.92, "intermediate": 0.78, "basic": 0.48, "unknown": 0.58}

YEARS_ADVANCED = [3, 4, 5, 6, 7, 8]

CV_YEARS_TO_SENIORITY = [
    (1, "intern"), (2, "junior"), (4, "semi_senior"), (8, "senior"), (99, "lead"),
]


def years_to_seniority(years: int) -> str:
    for threshold, level in CV_YEARS_TO_SENIORITY:
        if years <= threshold:
            return level
    return "lead"


def skill_display_name(skill: dict, lang: str) -> str:
    if lang == "es" and "name_es" in skill:
        return skill["name_es"]
    return skill["name"]


def render_skill(skill: dict, level: str, lang: str, rng: random.Random) -> tuple[str, dict]:
    display = skill_display_name(skill, lang)
    template = LEVEL_TEMPLATES[lang][level]
    years = rng.choice(YEARS_ADVANCED) if level == "advanced" else None
    sentence = template.format(skill=display, years=years) if years else template.format(skill=display)
    skill_obj = {
        "name": skill["name"],
        "normalized_name": skill["normalized_name"],
        "category": skill["category"],
        "level": level,
        "evidence": sentence,
        "confidence": LEVEL_CONFIDENCE[level],
    }
    return sentence, skill_obj


def build_job_posting(rng: random.Random, lang: str, idx: int) -> dict:
    render_lang = "es" if lang in ("es", "mixed") else "en"
    seniority = rng.choice(["intern", "junior", "semi_senior", "senior", "lead"])
    role = rng.choice(ROLES)
    location = rng.choice(LOCATIONS)
    title_word = SENIORITY_TITLE[render_lang][seniority]

    n_skills = rng.randint(3, 6)
    chosen_skills = rng.sample(SKILLS, n_skills)
    levels = [rng.choice(["advanced", "intermediate", "basic", "unknown"]) for _ in chosen_skills]

    sentences = []
    skill_objs = []
    for skill, level in zip(chosen_skills, levels):
        sentence, skill_obj = render_skill(skill, level, render_lang, rng)
        sentences.append(sentence)
        skill_objs.append(skill_obj)

    has_degree = rng.random() < 0.7
    education_reqs = []
    edu_sentence = ""
    if has_degree:
        degree = rng.choice(DEGREES)
        required = rng.random() < 0.6
        if render_lang == "en":
            edu_sentence = f"{degree['en']} {'required' if required else 'preferred'}."
        else:
            edu_sentence = (f"Se requiere {degree['es']}." if required
                             else f"Se valora {degree['es']} (no excluyente).")
        education_reqs.append({
            "degree": degree["en"] if render_lang == "en" else degree["es"],
            "required": required,
            "evidence": edu_sentence,
        })

    if render_lang == "en":
        title_line = f"{title_word} {role} - {location}"
        intro = f"We are looking for a {title_word} {role} with strong experience in {chosen_skills[0]['name']}."
        body = " ".join(sentences)
        doc = f"{title_line}\n\n{intro}\n\nRequirements: {body}"
        if edu_sentence:
            doc += f" {edu_sentence}"
    else:
        title_line = f"{title_word} {role} - {location}"
        intro = (f"Buscamos un(a) {title_word} {role} con solida experiencia en "
                  f"{skill_display_name(chosen_skills[0], 'es')}.")
        body = " ".join(sentences)
        doc = f"{title_line}\n\n{intro}\n\nRequisitos: {body}"
        if edu_sentence:
            doc += f" {edu_sentence}"

    warnings = []
    if any(s["level"] == "basic" and s["confidence"] < 0.5 for s in skill_objs):
        warnings.append("ambiguous_skill")
    if lang == "mixed" and rng.random() < 0.5:
        warnings.append("mixed_language_input")

    label = {
        "schema_version": SCHEMA_VERSION,
        "document_type": "job_posting",
        "language": lang,
        "skills": skill_objs,
        "education_requirements": education_reqs,
        "seniority": seniority,
        "warnings": warnings,
    }
    return {"document_text": doc, "label": label}


def build_academic_profile(rng: random.Random, lang: str, idx: int) -> dict:
    render_lang = "es" if lang in ("es", "mixed") else "en"
    name = rng.choice(FIRST_NAMES)
    degree = rng.choice(DEGREES)
    institution = rng.choice(INSTITUTIONS)
    start = rng.randint(2016, 2022)
    end = start + rng.choice([4, 5, 6])

    n_skills = rng.randint(2, 4)
    chosen_skills = rng.sample(SKILLS, n_skills)
    levels = [rng.choice(["intermediate", "basic", "basic"]) for _ in chosen_skills]

    sentences = []
    skill_objs = []
    for skill, level in zip(chosen_skills, levels):
        sentence, skill_obj = render_skill(skill, level, render_lang, rng)
        sentences.append(sentence)
        skill_objs.append(skill_obj)

    if render_lang == "en":
        intro = f"Academic Profile\n\n{name} is a student of {degree['en']} at {institution} ({start}-{end})."
        doc = f"{intro} " + " ".join(sentences)
        edu_evidence = f"{name} is a student of {degree['en']} at {institution} ({start}-{end})."
        degree_text = degree["en"]
    else:
        intro = (f"Perfil academico\n\n{name} es estudiante de {degree['es']} en "
                  f"{institution} ({start}-{end}).")
        doc = f"{intro} " + " ".join(sentences)
        edu_evidence = (f"estudiante de {degree['es']} en {institution} ({start}-{end})")
        degree_text = degree["es"]

    warnings = []
    if any(s["level"] == "basic" and s["confidence"] < 0.5 for s in skill_objs):
        warnings.append("ambiguous_skill")
    if lang == "mixed" and rng.random() < 0.5:
        warnings.append("mixed_language_input")

    label = {
        "schema_version": SCHEMA_VERSION,
        "document_type": "academic_profile",
        "language": lang,
        "skills": skill_objs,
        "education_requirements": [{
            "degree": degree_text,
            "required": True,
            "evidence": edu_evidence,
        }],
        "seniority": "unknown",
        "warnings": warnings,
    }
    return {"document_text": doc, "label": label}


def build_cv(rng: random.Random, lang: str, idx: int) -> dict:
    render_lang = "es" if lang in ("es", "mixed") else "en"
    name = rng.choice(FIRST_NAMES)
    role = rng.choice(ROLES)
    company = rng.choice(COMPANIES)

    include_dates = rng.random() < 0.7
    if include_dates:
        start = rng.randint(2016, 2022)
        end = start + rng.randint(1, 6)
        years = end - start
        seniority = years_to_seniority(years)
    else:
        seniority = "unknown"

    n_skills = rng.randint(2, 5)
    chosen_skills = rng.sample(SKILLS, n_skills)
    levels = [rng.choice(["advanced", "intermediate", "basic", "unknown"]) for _ in chosen_skills]

    skill_objs = []
    skill_mentions_evidence = []
    for skill, level in zip(chosen_skills, levels):
        display = skill_display_name(skill, render_lang)
        # For CVs, the "evidence" for a bare skill-list mention is just the
        # display name itself as it appears in the comma-separated list.
        if level in ("advanced", "unknown"):
            sentence, skill_obj = render_skill(skill, level, render_lang, rng)
            extra_sentence = sentence
        else:
            skill_obj = {
                "name": skill["name"],
                "normalized_name": skill["normalized_name"],
                "category": skill["category"],
                "level": level,
                "evidence": display,
                "confidence": LEVEL_CONFIDENCE[level],
            }
            extra_sentence = None
        skill_objs.append(skill_obj)
        skill_mentions_evidence.append((display, extra_sentence))

    skill_list_str = ", ".join(m[0] for m in skill_mentions_evidence)
    extra_sentences = [m[1] for m in skill_mentions_evidence if m[1]]

    if render_lang == "en":
        header = f"CV - {name}"
        exp_line = (f"Experience: {role} at {company} ({start}-{end})."
                    if include_dates else f"Experience: {role} at {company}.")
        skills_line = f"Skills: {skill_list_str}."
        doc = f"{header}\n\n{exp_line} {skills_line}"
        if extra_sentences:
            doc += " " + " ".join(extra_sentences)
        if not include_dates:
            doc += " Dates of employment not specified."
    else:
        header = f"CV - {name}"
        exp_line = (f"Experiencia: {role} en {company} ({start}-{end})."
                    if include_dates else f"Experiencia: {role} en {company}.")
        skills_line = f"Skills: {skill_list_str}."
        doc = f"{header}\n\n{exp_line} {skills_line}"
        if extra_sentences:
            doc += " " + " ".join(extra_sentences)
        if not include_dates:
            doc += " Fechas de estudios no especificadas."

    warnings = []
    if not include_dates:
        warnings.append("missing_dates")
    if any(s["level"] == "basic" and s["confidence"] < 0.5 for s in skill_objs):
        warnings.append("ambiguous_skill")
    if lang == "mixed" and rng.random() < 0.6:
        warnings.append("mixed_language_input")

    label = {
        "schema_version": SCHEMA_VERSION,
        "document_type": "cv",
        "language": lang,
        "skills": skill_objs,
        "education_requirements": [],
        "seniority": seniority,
        "warnings": warnings,
    }
    return {"document_text": doc, "label": label}


def build_low_information(rng: random.Random, lang: str, idx: int) -> dict:
    """A handful of deliberately sparse documents to exercise low_information_input."""
    render_lang = "es" if lang in ("es", "mixed") else "en"
    skill = rng.choice(SKILLS)
    display = skill_display_name(skill, render_lang)
    if render_lang == "en":
        doc = f"Short listing. Looking for someone who knows {display}."
    else:
        doc = f"Aviso breve. Se busca alguien con conocimientos de {display}."
    skill_obj = {
        "name": skill["name"],
        "normalized_name": skill["normalized_name"],
        "category": skill["category"],
        "level": "unknown",
        "evidence": display,
        "confidence": 0.45,
    }
    label = {
        "schema_version": SCHEMA_VERSION,
        "document_type": "unknown",
        "language": lang,
        "skills": [skill_obj],
        "education_requirements": [],
        "seniority": "unknown",
        "warnings": ["low_information_input"],
    }
    return {"document_text": doc, "label": label}


BUILDERS = {
    "job_posting": build_job_posting,
    "academic_profile": build_academic_profile,
    "cv": build_cv,
    "low_information": build_low_information,
}


def make_messages(document_text: str, label: dict) -> dict:
    user_content = f"Extract structured skills, education requirements, and seniority information from the following document:\n\n{document_text}"
    assistant_content = json.dumps(label, ensure_ascii=False)
    return {
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_content},
        ]
    }


def check_evidence_faithfulness(document_text: str, label: dict) -> list[str]:
    problems = []
    for skill in label["skills"]:
        if skill["evidence"] not in document_text:
            problems.append(f"skill evidence not found verbatim: {skill['evidence']!r}")
    for edu in label["education_requirements"]:
        if edu["evidence"] not in document_text:
            problems.append(f"education evidence not found verbatim: {edu['evidence']!r}")
    return problems


def generate_examples(n_total: int, seed: int) -> list[dict]:
    rng = random.Random(seed)
    doc_types = (["job_posting"] * 3 + ["academic_profile"] * 3 + ["cv"] * 3 + ["low_information"] * 1)
    languages = ["es", "en", "en", "mixed"]

    examples = []
    for i in range(n_total):
        doc_type = doc_types[i % len(doc_types)]
        lang = languages[(i * 3 + 1) % len(languages)]
        builder = BUILDERS[doc_type]
        built = builder(rng, lang, i)
        problems = check_evidence_faithfulness(built["document_text"], built["label"])
        if problems:
            raise ValueError(f"example {i} failed faithfulness self-check: {problems}")
        ApoloExtraction.model_validate(built["label"])  # raises if invalid
        examples.append(built)
    rng.shuffle(examples)
    return examples


def main() -> None:
    n_train, n_val, n_test = 40, 10, 18
    total = n_train + n_val + n_test
    examples = generate_examples(total, SEED)

    splits = {
        "train": examples[:n_train],
        "val": examples[n_train:n_train + n_val],
        "test": examples[n_train + n_val:],
    }

    checksums = {}
    counts = {}
    lang_counts: dict[str, int] = {}
    doctype_counts: dict[str, int] = {}
    source_counts = {"synthetic": 0}

    for split_name, items in splits.items():
        lines = []
        for i, item in enumerate(items):
            row = make_messages(item["document_text"], item["label"])
            row["meta"] = {
                "id": f"apolo_v0_{split_name}_{i:04d}",
                "source": "synthetic",
                "document_type": item["label"]["document_type"],
                "language": item["label"]["language"],
                "split": split_name,
            }
            lines.append(json.dumps(row, ensure_ascii=False))
            lang_counts[item["label"]["language"]] = lang_counts.get(item["label"]["language"], 0) + 1
            doctype_counts[item["label"]["document_type"]] = doctype_counts.get(item["label"]["document_type"], 0) + 1
            source_counts["synthetic"] += 1

        content = "\n".join(lines) + "\n"
        path = DATASET_DIR / f"{split_name}.jsonl"
        path.write_text(content)
        checksums[split_name] = hashlib.sha256(content.encode("utf-8")).hexdigest()
        counts[split_name] = len(items)

    manifest = {
        "schema_version": SCHEMA_VERSION,
        "dataset_name": "apolo_extractor_v0",
        "created_at": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "generator": {
            "script": "data/datasets/apolo_extractor_v0/build_dataset.py",
            "seed": SEED,
        },
        "source_summary": source_counts,
        "splits": {
            name: {"count": counts[name], "sha256": checksums[name]}
            for name in splits
        },
        "total_examples": sum(counts.values()),
        "language_distribution": lang_counts,
        "document_type_distribution": doctype_counts,
        "teacher_model": "n/a (v0 is fully synthetic + template-generated; no LLM teacher-labeling pass was needed since gold labels are constructed directly from the same data used to render the document text)",
        "review_status": "self-consistent by construction; evidence-substring faithfulness verified programmatically for every example (see build_dataset.py:check_evidence_faithfulness)",
        "notes": "All documents are synthetic and template-generated. No scraped or real personal data (e.g. LinkedIn) was used anywhere in this dataset.",
    }
    (DATASET_DIR / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n")

    print("Wrote:", {k: counts[k] for k in splits})
    print("Manifest:", DATASET_DIR / "manifest.json")


if __name__ == "__main__":
    main()
