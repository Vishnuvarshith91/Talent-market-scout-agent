"""Deterministic skill normalization and per-posting unique frequency counting."""

from __future__ import annotations

import re
from collections import defaultdict

from src.analysis.demand import confidence_for_count
from src.models.schemas import JobPosting, SkillCount, SkillsAnalysis

# Canonical skill -> regex patterns / aliases
SKILL_ALIASES: dict[str, tuple[str, ...]] = {
    "Python": (r"\bpython\b", r"\bpy\b"),
    "SQL": (r"\bsql\b",),
    "PostgreSQL": (r"\bpostgresql\b", r"\bpostgres\b"),
    "MySQL": (r"\bmysql\b",),
    "JavaScript": (r"\bjavascript\b", r"\bjs\b"),
    "TypeScript": (r"\btypescript\b", r"\bts\b"),
    "React": (r"\breact(?:\.js|js)?\b",),
    "Next.js": (r"\bnext(?:\.js|js)\b",),
    "Node.js": (r"\bnode(?:\.js|js)\b",),
    "Java": (r"\bjava\b",),
    "Spring Boot": (r"\bspring\s*boot\b",),
    "Go": (r"\bgolang\b", r"\bgo\s+(?:developer|engineer|programming|services|backend)\b"),
    "Rust": (r"\brust\b",),
    "C++": (r"(?<!\w)c\+\+(?!\w)", r"\bcpp\b"),
    "C#": (r"(?<!\w)c#(?![\w])",),
    "R": (r"\br\s+(?:programming|studio|language|python)\b", r"\brstudio\b"),
    "AWS": (r"\baws\b", r"\bamazon web services\b"),
    "Azure": (r"\bazure\b",),
    "Google Cloud": (r"\bgcp\b", r"\bgoogle cloud\b"),
    "Docker": (r"\bdocker\b",),
    "Kubernetes": (r"\bkubernetes\b", r"\bk8s\b"),
    "Terraform": (r"\bterraform\b",),
    "Linux": (r"\blinux\b",),
    "CI/CD": (r"\bci/cd\b", r"\bcicd\b"),
    "Git": (r"\bgit\b",),
    "GitHub": (r"\bgithub\b",),
    "FastAPI": (r"\bfastapi\b",),
    "Django": (r"\bdjango\b",),
    "Flask": (r"\bflask\b",),
    "LangChain": (r"\blangchain\b",),
    "LangGraph": (r"\blanggraph\b",),
    "LLM": (r"\bllms?\b", r"\blarge language models?\b"),
    "RAG": (r"\brag\b", r"\bretrieval[- ]augmented generation\b"),
    "PyTorch": (r"\bpytorch\b",),
    "TensorFlow": (r"\btensorflow\b",),
    "Machine Learning": (r"\bmachine learning\b", r"\bml\b"),
    "Pandas": (r"\bpandas\b",),
    "NumPy": (r"\bnumpy\b",),
    "Spark": (r"\b(?:apache )?spark\b", r"\bpyspark\b"),
    "Snowflake": (r"\bsnowflake\b",),
    "BigQuery": (r"\bbigquery\b",),
    "dbt": (r"\bdbt\b",),
    "Databricks": (r"\bdatabricks\b",),
    "Looker": (r"\blooker\b",),
    "ETL": (r"\betl\b", r"\belt\b"),
    "Tableau": (r"\btableau\b",),
    "Power BI": (r"\bpower\s*bi\b",),
    "Excel": (r"\bexcel\b",),
    "Airflow": (r"\bairflow\b",),
    "Kafka": (r"\bkafka\b",),
    "Redis": (r"\bredis\b",),
    "REST APIs": (r"\brest(?:ful)?\s*apis?\b",),
    "GraphQL": (r"\bgraphql\b",),
    "Agile": (r"\bagile\b",),
    "Scrum": (r"\bscrum\b",),
    "Jira": (r"\bjira\b",),
    "Figma": (r"\bfigma\b",),
}

ALIAS_NORMALIZATION: dict[str, str] = {
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "py": "Python",
    "python": "Python",
    "js": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "aws": "AWS",
    "amazon web services": "AWS",
    "gcp": "Google Cloud",
    "google cloud": "Google Cloud",
    "power bi": "Power BI",
    "powerbi": "Power BI",
    "cicd": "CI/CD",
    "ci/cd": "CI/CD",
    "ml": "Machine Learning",
    "machine learning": "Machine Learning",
    "golang": "Go",
    "cpp": "C++",
    "c++": "C++",
    "nodejs": "Node.js",
    "node.js": "Node.js",
    "nextjs": "Next.js",
    "next.js": "Next.js",
    "reactjs": "React",
    "react.js": "React",
    "react": "React",
    "pyspark": "Spark",
    "llms": "LLM",
    "large language model": "LLM",
    "large language models": "LLM",
    "retrieval augmented generation": "RAG",
    "retrieval-augmented generation": "RAG",
    "elt": "ETL",
}


def normalize_skill_name(raw_skill: str) -> str:
    cleaned = raw_skill.strip()
    if not cleaned:
        return ""
    lower = cleaned.lower()
    if lower in ALIAS_NORMALIZATION:
        return ALIAS_NORMALIZATION[lower]
    for canonical in SKILL_ALIASES:
        if lower == canonical.lower():
            return canonical
    return cleaned


def extract_skills_deterministic(text: str) -> dict[str, set[str]]:
    """Return canonical_skill -> matched surface variants for a single posting."""
    found: dict[str, set[str]] = defaultdict(set)
    lowered = text.lower()
    for canonical, patterns in SKILL_ALIASES.items():
        for pattern in patterns:
            match = re.search(pattern, lowered)
            if match:
                found[canonical].add(match.group(0))
    return found


def aggregate_skills(
    postings: list[JobPosting],
    extra_per_posting: list[list[str]] | None = None,
    top_n: int = 15,
) -> SkillsAnalysis:
    """Count each normalized skill at most once per posting across the corpus."""
    total = len(postings)
    if total == 0:
        return SkillsAnalysis(
            status="ok",
            analysed_postings=0,
            confidence="Low",
            summary="No postings available for skills analysis.",
        )

    counts: dict[str, int] = defaultdict(int)
    variants: dict[str, set[str]] = defaultdict(set)

    for idx, posting in enumerate(postings):
        per_post: dict[str, set[str]] = extract_skills_deterministic(
            f"{posting.title}\n{posting.description}"
        )
        if extra_per_posting and idx < len(extra_per_posting):
            for raw in extra_per_posting[idx]:
                canon = normalize_skill_name(raw)
                if canon:
                    per_post.setdefault(canon, set()).add(raw.strip())

        for canon, seen_set in per_post.items():
            counts[canon] += 1
            variants[canon].update(seen_set)

    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))[:top_n]
    top_skills = [
        SkillCount(
            skill=name,
            count=cnt,
            percentage=round((cnt / total) * 100.0, 1),
            variants_seen=sorted(variants[name]),
        )
        for name, cnt in ranked
    ]

    conf = confidence_for_count(total)
    if top_skills:
        lead = ", ".join(f"{s.skill} ({s.count}/{total})" for s in top_skills[:5])
        summary = f"Top requested skills across {total} postings: {lead}."
    else:
        summary = f"No standard skills matched across {total} posting snippets."

    return SkillsAnalysis(
        status="ok",
        analysed_postings=total,
        top_skills=top_skills,
        confidence=conf,
        summary=summary,
    )
