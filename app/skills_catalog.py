"""Canonical skill taxonomy, alias resolution, and boundary-safe extraction."""

from __future__ import annotations

import re

# Canonical skill -> list of case-insensitive aliases / abbreviations.
# Multi-word and symbol-containing skills (C++, C#, .NET, Node.js) use custom boundaries.
SKILL_ALIASES: dict[str, list[str]] = {
    # Programming languages
    "Python": ["python", "python3", "py"],
    "JavaScript": ["javascript", "js", "ecmascript", "es6"],
    "TypeScript": ["typescript", "ts"],
    "Java": ["java"],
    "C++": ["c++", "cpp"],
    "C#": ["c#", "csharp"],
    "Go": ["golang", "go language", "go-lang"],
    "Rust": ["rust", "rustlang"],
    "SQL": ["sql", "t-sql", "pl/sql"],
    "R": ["r programming", "rstudio", "tidyverse", "ggplot2"],
    "Kotlin": ["kotlin"],
    "Swift": ["swift", "swiftui"],
    "Bash": ["bash", "shell scripting", "shell script", "sh"],
    "PHP": ["php"],
    "Ruby": ["ruby", "rails", "ruby on rails"],
    "Scala": ["scala"],
    "HTML": ["html", "html5"],
    "CSS": ["css", "css3", "tailwind", "tailwindcss", "sass"],
    # Backend & Web Frameworks
    "FastAPI": ["fastapi", "fast api"],
    "Flask": ["flask"],
    "Django": ["django", "drf", "django rest framework"],
    "Node.js": ["node.js", "nodejs", "node js"],
    "Express.js": ["express.js", "expressjs", "express"],
    "Spring Boot": ["spring boot", "springboot"],
    "ASP.NET": ["asp.net", ".net", "dotnet"],
    "REST APIs": ["rest api", "rest apis", "restful", "restful api", "restful apis", "rest"],
    "GraphQL": ["graphql", "apollo graphql"],
    "gRPC": ["grpc"],
    "WebSockets": ["websocket", "websockets"],
    # Frontend
    "React": ["react", "react.js", "reactjs"],
    "Next.js": ["next.js", "nextjs"],
    "Vue.js": ["vue", "vue.js", "vuejs"],
    "Angular": ["angular", "angularjs"],
    "Redux": ["redux", "zustand"],
    "Streamlit": ["streamlit"],
    # Databases & Caching
    "PostgreSQL": ["postgresql", "postgres", "psql"],
    "MySQL": ["mysql", "mariadb"],
    "MongoDB": ["mongodb", "mongo"],
    "Redis": ["redis"],
    "SQLite": ["sqlite", "sqlite3"],
    "Elasticsearch": ["elasticsearch", "opensearch"],
    "Cassandra": ["cassandra"],
    "DynamoDB": ["dynamodb", "dynamo db"],
    "ChromaDB": ["chroma", "chromadb"],
    "Pinecone": ["pinecone"],
    "FAISS": ["faiss"],
    "Vector Databases": ["vector database", "vector databases", "vector db", "vector store"],
    # Data, ML & AI
    "Machine Learning": ["machine learning", "ml"],
    "Deep Learning": ["deep learning", "neural network", "neural networks"],
    "NLP": ["nlp", "natural language processing"],
    "LLMs": ["llm", "llms", "large language model", "large language models", "generative ai", "genai"],
    "RAG": [
        "rag",
        "retrieval-augmented generation",
        "retrieval augmented generation",
        "retrieval-augmented",
        "retrieval augmented",
    ],
    "LangChain": ["langchain"],
    "LangGraph": ["langgraph"],
    "PyTorch": ["pytorch", "torch"],
    "TensorFlow": ["tensorflow", "keras"],
    "Scikit-learn": ["scikit-learn", "sklearn", "scikit learn"],
    "XGBoost": ["xgboost", "lightgbm"],
    "Pandas": ["pandas"],
    "NumPy": ["numpy"],
    "Matplotlib": ["matplotlib", "seaborn", "plotly"],
    "SQLAlchemy": ["sqlalchemy"],
    "Apache Spark": ["spark", "pyspark", "apache spark"],
    "Apache Kafka": ["kafka", "apache kafka"],
    "Airflow": ["airflow", "apache airflow"],
    "dbt": ["dbt", "data build tool"],
    "ETL": ["etl", "elt", "data pipeline", "data pipelines"],
    "Data Visualization": ["data visualization", "tableau", "power bi", "looker"],
    "Excel": ["excel", "microsoft excel", "pivot tables"],
    "Statistics": ["statistics", "statistical modeling", "a/b testing", "hypothesis testing"],
    "Computer Vision": ["computer vision", "opencv", "yolo"],
    "Hugging Face": ["hugging face", "huggingface", "transformers"],
    # Cloud, DevOps & Infrastructure
    "Docker": ["docker", "dockerfile", "docker compose", "docker-compose", "containers", "containerization"],
    "Kubernetes": ["kubernetes", "k8s", "helm"],
    "AWS": ["aws", "amazon web services", "ec2", "s3", "lambda", "ecs", "eks", "rds"],
    "GCP": ["gcp", "google cloud", "google cloud platform", "bigquery", "cloud run", "gke"],
    "Azure": ["azure", "microsoft azure", "aks"],
    "Terraform": ["terraform", "iac", "infrastructure as code"],
    "CI/CD": ["ci/cd", "cicd", "github actions", "gitlab ci", "jenkins", "circleci"],
    "Git": ["git", "github", "gitlab", "version control"],
    "Linux": ["linux", "ubuntu", "unix"],
    "Nginx": ["nginx", "reverse proxy"],
    "Prometheus": ["prometheus", "grafana", "observability"],
    "Ansible": ["ansible"],
    # Testing & Quality
    "pytest": ["pytest", "unit testing", "unit tests", "automated testing"],
    "Jest": ["jest", "vitest"],
    "Cypress": ["cypress", "playwright", "selenium"],
    "TDD": ["tdd", "test-driven development", "test driven development"],
    # Security & Embedded & Mobile
    "Cybersecurity": ["cybersecurity", "owasp", "penetration testing", "appsec", "siem", "wireshark"],
    "OAuth": ["oauth", "oauth2", "jwt", "authentication", "rbac"],
    "React Native": ["react native"],
    "Flutter": ["flutter", "dart"],
    "Android": ["android", "jetpack compose"],
    "iOS": ["ios", "xcode"],
    "Embedded Systems": ["embedded", "microcontroller", "arduino", "stm32", "rtos", "firmware"],
    "GitOps": ["gitops", "argocd"],
    # Engineering Practices
    "Agile": ["agile", "scrum", "kanban"],
    "System Design": ["system design", "microservices", "distributed systems"],
    "Pydantic": ["pydantic"],
    "Alembic": ["alembic"],
}

# Pre-build alias -> canonical lookup (longest first for greedy disambiguation).
_ALIAS_TO_CANONICAL: dict[str, str] = {}
for _canonical, _aliases in SKILL_ALIASES.items():
    _ALIAS_TO_CANONICAL[_canonical.lower()] = _canonical
    for _alias in _aliases:
        _ALIAS_TO_CANONICAL[_alias.lower()] = _canonical

# Short ambiguous tokens that should ONLY match with strict standalone rules
_STRICT_CASE_SENSITIVE_ALIASES = {"Go"}


def _compile_alias_pattern(alias: str) -> re.Pattern[str]:
    """Build a boundary-safe regex for an alias, supporting symbols like +, #, ."""
    escaped = re.escape(alias)
    # Require non-alphanumeric (or string start/end) around the alias.
    # Also forbid trailing 'script' after 'java' so Java != JavaScript.
    if alias.lower() == "java":
        return re.compile(r"(?<![A-Za-z0-9_])java(?![A-Za-z0-9_]|script)", re.IGNORECASE)
    if alias.lower() == "go":
        return re.compile(r"(?<![A-Za-z0-9_])Go(?![A-Za-z0-9_])")
    if alias.lower() == "py":
        return re.compile(r"(?<![A-Za-z0-9_.])py(?![A-Za-z0-9_])", re.IGNORECASE)
    if alias.lower() == "js":
        return re.compile(r"(?<![A-Za-z0-9_])js(?![A-Za-z0-9_])", re.IGNORECASE)
    if alias.lower() == "ts":
        return re.compile(r"(?<![A-Za-z0-9_])ts(?![A-Za-z0-9_])", re.IGNORECASE)
    if alias.lower() == "r":
        return re.compile(r"(?<![A-Za-z0-9_])R(?![A-Za-z0-9_])")
    if alias.lower() == "c++":
        return re.compile(r"(?<![A-Za-z0-9_])c\+\+(?![A-Za-z0-9_])", re.IGNORECASE)
    if alias.lower() == "c#":
        return re.compile(r"(?<![A-Za-z0-9_])c#(?![A-Za-z0-9_])", re.IGNORECASE)
    return re.compile(rf"(?<![A-Za-z0-9_]){escaped}(?![A-Za-z0-9_])", re.IGNORECASE)


# Compile all alias patterns once at import time.
_COMPILED_PATTERNS: list[tuple[str, str, re.Pattern[str]]] = []
for _canonical, _aliases in SKILL_ALIASES.items():
    for _alias in sorted(set([_canonical, *_aliases]), key=len, reverse=True):
        _COMPILED_PATTERNS.append((_canonical, _alias, _compile_alias_pattern(_alias)))

# Sort longest aliases first so "React Native" is seen before "React", "FastAPI" before "API".
_COMPILED_PATTERNS.sort(key=lambda item: len(item[1]), reverse=True)

# Additional semantic affinity clusters used only for partial-credit fallback when
# exact/alias evidence is absent. Kept conservative to avoid false positives.
RELATED_SKILL_CLUSTERS: list[set[str]] = [
    {"PostgreSQL", "MySQL", "SQLite", "SQL"},
    {"FastAPI", "Flask", "Django", "REST APIs"},
    {"AWS", "GCP", "Azure"},
    {"Docker", "Kubernetes"},
    {"PyTorch", "TensorFlow", "Scikit-learn", "Machine Learning", "Deep Learning"},
    {"LangChain", "LangGraph", "RAG", "LLMs"},
    {"ChromaDB", "Pinecone", "FAISS", "Vector Databases"},
    {"React", "Next.js", "Vue.js", "Angular"},
    {"TypeScript", "JavaScript"},
    {"Jest", "Cypress", "pytest"},
    {"Prometheus", "CI/CD"},
    {"Apache Spark", "Airflow", "dbt", "ETL"},
    {"Pandas", "NumPy", "Statistics"},
]


def canonicalize_skill(raw_skill: str) -> str:
    """Normalize a raw skill string to its canonical catalog name when known."""
    cleaned = re.sub(r"\s+", " ", raw_skill).strip().strip(".,;:•-*")
    if not cleaned:
        return ""
    lower = cleaned.lower()
    if lower in _ALIAS_TO_CANONICAL:
        return _ALIAS_TO_CANONICAL[lower]
    # Try matching inside longer phrases like "experience with PostgreSQL"
    for canonical, alias, pattern in _COMPILED_PATTERNS:
        if len(alias) >= 2 and pattern.search(cleaned):
            # Only collapse if the string is short (a skill label, not a full sentence)
            if len(cleaned.split()) <= 4:
                return canonical
    return cleaned


def extract_skills_from_text(text: str) -> list[str]:
    """Extract canonical skills present in text using boundary-safe alias patterns."""
    if not text:
        return []
    found: list[str] = []
    seen: set[str] = set()
    # Mask already-matched spans to prevent e.g. "React Native" also triggering "React"
    # only if we want exclusivity? Actually someone with React Native might still match
    # React, so we keep canonical dedup while guarding Java vs JavaScript in regex.
    for canonical, alias, pattern in _COMPILED_PATTERNS:
        if canonical in seen:
            continue
        if pattern.search(text):
            # Guard standalone "Go" capitalized in normal prose starts of sentences
            if canonical == "Go" and alias == "Go":
                continue
            # Guard "py" appearing as file extension (.py handled in pattern) or noise
            if alias.lower() == "py" and not re.search(r"\bPython\b", text, re.IGNORECASE):
                continue
            found.append(canonical)
            seen.add(canonical)
    # Handle explicit "Go" language mentions safely (in skill lists or alongside tech tokens)
    if "Go" not in seen:
        if re.search(
            r"(?:(?:languages?|skills?|experience\s+(?:in|with)|proficient\s+in|using)\s*[:\-]?\s*(?:[A-Za-z0-9+#./,\s]{0,40}))\bGo\b"
            r"|\bGo\s*/\s*(?:Python|Java|Rust|C\+\+|Node|gRPC)"
            r"|\b(?:Python|Java|Rust|C\+\+|TypeScript|SQL|Prometheus|gRPC|Docker|Linux|AWS)\s*,\s*Go\b"
            r"|\bGo\s*,\s*(?:Python|Java|Rust|C\+\+|TypeScript|SQL|Prometheus|gRPC|Docker|Linux|AWS)\b"
            r"|^\s*[-*•]?\s*Go\s*$",
            text,
            re.MULTILINE,
        ):
            found.append("Go")
            seen.add("Go")
    # Handle explicit "React" vs "React Native" cleanly (if only "React Native" exists)
    if "React Native" in seen and "React" in seen:
        # Keep React only if standalone React (not followed by Native) appears
        if not re.search(r"(?<![A-Za-z0-9_])react(?:\.js|js)?(?!\s+native)(?![A-Za-z0-9_])", text, re.IGNORECASE):
            found = [s for s in found if s != "React"]
    return found


def find_skill_match_in_line(skill: str, line: str) -> str | None:
    """Return 'exact', 'alias', or None if the skill appears directly in a line."""
    canonical = canonicalize_skill(skill)
    if not canonical or not line:
        return None

    # Direct canonical name check
    canon_pat = _compile_alias_pattern(canonical)
    if canon_pat.search(line):
        return "exact"

    # Known aliases check
    aliases = SKILL_ALIASES.get(canonical, [])
    for alias in aliases:
        if alias.lower() == canonical.lower():
            continue
        pat = _compile_alias_pattern(alias)
        if pat.search(line):
            return "alias"

    # Unknown custom skill fallback (exact phrase match)
    if canonical not in SKILL_ALIASES and len(canonical) >= 2:
        if _compile_alias_pattern(skill.strip()).search(line):
            return "exact"
    return None


def are_skills_related(skill_a: str, skill_b: str) -> bool:
    """Return True if two distinct skills belong to the same conservative cluster."""
    ca = canonicalize_skill(skill_a)
    cb = canonicalize_skill(skill_b)
    if not ca or not cb or ca == cb:
        return False
    return any(ca in cluster and cb in cluster for cluster in RELATED_SKILL_CLUSTERS)


def get_related_skills(skill: str) -> set[str]:
    """Return set of related canonical skills (excluding the skill itself)."""
    canon = canonicalize_skill(skill)
    related: set[str] = set()
    for cluster in RELATED_SKILL_CLUSTERS:
        if canon in cluster:
            related.update(cluster - {canon})
    return related


def get_all_known_aliases(skill: str) -> list[str]:
    """Return canonical + aliases for RAG query enrichment."""
    canon = canonicalize_skill(skill)
    aliases = SKILL_ALIASES.get(canon, [])
    return list(dict.fromkeys([canon, *aliases]))
