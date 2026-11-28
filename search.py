"""Semantic ranking over the Space's checked-in course catalogue."""

import csv
from dataclasses import dataclass
from pathlib import Path
import re
from urllib.parse import urlsplit

import numpy as np


MODEL_NAME = "BAAI/bge-small-en-v1.5"
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "
LEVELS = ("Beginner", "Intermediate", "Advanced")
ALL_LEVELS = "Any level"
MIN_QUERY_LENGTH = 3
MAX_QUERY_LENGTH = 300
MAX_RESULTS = 10
ALL_PROVIDERS = "Any provider"
ALL_ACCESS = "Any access"
ACCESS_LABELS = {
    "free": "Free",
    "paid": "Paid",
    "audit": "Audit available",
    "unknown": "Access unverified",
}
PROVIDER_ROUTES = {
    "Analytics Vidhya": ("courses.analyticsvidhya.com", ("/courses/",)),
    "Coursera": ("www.coursera.org", ("/learn/",)),
    "edX": ("www.edx.org", ("/learn/",)),
    "Great Learning Academy": (
        "www.mygreatlearning.com", ("/academy/learn-for-free/courses/", "/academy/premium/")
    ),
    "NPTEL": ("nptel.ac.in", ("/courses/",)),
    "Simplilearn SkillUp": ("www.simplilearn.com", ("/",)),
}


@dataclass(frozen=True)
class Course:
    name: str
    description: str
    url: str
    level: str
    rating: float | None
    lessons: str
    provider: str = "Analytics Vidhya"
    access: str = "unknown"
    price: str = ""
    category: str = ""
    institution: str = ""
    duration: str = ""


@dataclass(frozen=True)
class Match:
    course: Course
    similarity: float


def clean(value: str | None) -> str:
    return " ".join((value or "").split())


def parse_rating(value: str | None) -> float | None:
    match = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(?:/\s*5)?", clean(value))
    if match is None:
        return None
    rating = float(match.group(1))
    return rating if 0 < rating <= 5 else None


def is_course_url(value: str, provider: str) -> bool:
    if provider not in PROVIDER_ROUTES:
        return False
    host, prefixes = PROVIDER_ROUTES[provider]
    try:
        parsed = urlsplit(value)
    except ValueError:
        return False
    return (
        parsed.scheme == "https"
        and parsed.netloc.lower() == host
        and any(parsed.path.startswith(prefix) and parsed.path[len(prefix):].strip("/") for prefix in prefixes)
    )


def load_catalog(path: Path) -> list[Course]:
    courses = []
    seen_urls = set()
    with path.open(encoding="utf-8-sig", newline="") as file:
        rows = csv.DictReader(file)
        required = {"course_name", "course_url", "price", "description"}
        if not required.issubset(rows.fieldnames or []):
            raise ValueError("Course catalogue is missing required columns.")
        for row in rows:
            name = clean(row["course_name"])
            url = clean(row["course_url"])
            provider = clean(row.get("provider")) or "Analytics Vidhya"
            price = clean(row["price"])
            access = clean(row.get("access_type")).casefold()
            if not access:
                access = "free" if price.casefold() == "free" else "unknown"
            if not name or not is_course_url(url, provider) or url in seen_urls:
                continue
            seen_urls.add(url)
            level = clean(row.get("difficulty_level")).capitalize()
            level = {"Introductory": "Beginner", "Expert": "Advanced"}.get(level, level)
            lessons = clean(row.get("lesson_count"))
            if lessons.isdecimal():
                lessons += " lesson" if lessons == "1" else " lessons"
            duration = clean(row.get("duration_label"))
            hours = clean(row.get("duration_hours"))
            if not duration and re.fullmatch(r"\d+(?:\.\d+)?", hours):
                duration = f"{hours} hours"
            courses.append(
                Course(
                    name=name,
                    description=clean(row["description"]),
                    url=url,
                    level=level if level in LEVELS else "Level not listed",
                    rating=parse_rating(row.get("rating")),
                    lessons=lessons if re.fullmatch(r"\d+ lessons?", lessons, re.I) else "",
                    provider=provider,
                    access=access if access in ACCESS_LABELS else "unknown",
                    price=price,
                    category=clean(row.get("category")),
                    institution=clean(row.get("institution")),
                    duration=duration,
                )
            )
    if not courses:
        raise ValueError("Course catalogue contains no valid courses.")
    return courses


class CourseSearch:
    def __init__(self, courses: list[Course], encoder=None):
        if not courses:
            raise ValueError("At least one course is required to build the index.")
        if encoder is None:
            from sentence_transformers import SentenceTransformer

            encoder = SentenceTransformer(MODEL_NAME, device="cpu")
        self.encoder = encoder
        self.courses = tuple(courses)
        texts = [
            ". ".join(part for part in (course.name, course.category, course.description) if part)
            for course in courses
        ]
        vectors = self.encode(texts)
        import faiss

        self.index = faiss.IndexFlatIP(vectors.shape[1])
        self.index.add(vectors)

    def encode(self, texts: list[str]) -> np.ndarray:
        return np.ascontiguousarray(
            self.encoder.encode(texts, normalize_embeddings=True), dtype=np.float32
        )

    def search(
        self,
        query: str,
        level: str = ALL_LEVELS,
        min_rating: float = 0,
        limit: int = 5,
        provider: str = ALL_PROVIDERS,
        access: str = ALL_ACCESS,
    ) -> tuple[list[Match], int]:
        query = clean(query)
        if not MIN_QUERY_LENGTH <= len(query) <= MAX_QUERY_LENGTH:
            raise ValueError(f"Enter a query between {MIN_QUERY_LENGTH} and {MAX_QUERY_LENGTH} characters.")
        if level not in (ALL_LEVELS, *LEVELS) or not 0 <= min_rating <= 5:
            raise ValueError("Choose a valid level and rating filter.")
        if provider not in (ALL_PROVIDERS, *PROVIDER_ROUTES) or access not in (ALL_ACCESS, *ACCESS_LABELS):
            raise ValueError("Choose a valid provider and access filter.")
        limit = max(1, min(int(limit), MAX_RESULTS))
        eligible = {
            i
            for i, course in enumerate(self.courses)
            if (level == ALL_LEVELS or course.level == level)
            and (min_rating == 0 or (course.rating is not None and course.rating >= min_rating))
            and (provider == ALL_PROVIDERS or course.provider == provider)
            and (access == ALL_ACCESS or course.access == access)
        }
        if not eligible:
            return [], 0

        # This catalogue is small. Rank all vectors so filters cannot hide an
        # eligible result below the requested top-k cutoff.
        scores, ids = self.index.search(self.encode([QUERY_PREFIX + query]), self.index.ntotal)
        matches = [
            Match(self.courses[i], float(score))
            for i, score in zip(ids[0], scores[0])
            if i in eligible
        ]
        return matches[:limit], len(eligible)
