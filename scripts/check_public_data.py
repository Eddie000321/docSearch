#!/usr/bin/env python3
"""Fail when tracked fixtures contain direct identifiers or runtime retrieval data."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pdfplumber
from docx import Document


ROOT = Path(__file__).resolve().parents[1]
TEXT_SUFFIXES = {
    ".cfg",
    ".csv",
    ".ini",
    ".json",
    ".jsonl",
    ".md",
    ".py",
    ".toml",
    ".txt",
    ".xml",
    ".yaml",
    ".yml",
}
DIRECT_IDENTIFIER_PATTERNS = {
    "email address": re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.I),
    "North American phone number": re.compile(
        r"(?<!\d)(?:\+?1[ .-]?)?(?:\(?\d{3}\)?[ .-]?)\d{3}[ .-]?\d{4}(?!\d)"
    ),
}


def tracked_files() -> list[Path]:
    result = subprocess.run(
        ["git", "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        cwd=ROOT,
        check=True,
        capture_output=True,
    )
    return [
        ROOT / path.decode()
        for path in result.stdout.split(b"\0")
        if path and (ROOT / path.decode()).is_file()
    ]


def main() -> int:
    violations: list[str] = []
    files = tracked_files()

    for path in files:
        relative = path.relative_to(ROOT).as_posix()
        if relative == "data/meta.jsonl" or relative.startswith("tmp/"):
            violations.append(f"runtime retrieval data is tracked: {relative}")
        if relative.startswith("data/index/") and path.suffix == ".index":
            violations.append(f"generated vector index is tracked: {relative}")

        searchable_text = ""
        if path.suffix.lower() in TEXT_SUFFIXES:
            searchable_text = path.read_text(encoding="utf-8", errors="ignore")
        elif path.suffix.lower() == ".pdf":
            with pdfplumber.open(path) as document:
                searchable_text = "\n".join(
                    page.extract_text() or "" for page in document.pages
                )
            if (
                relative.startswith("tests/data/")
                and "SYNTHETIC TEST FIXTURE" not in searchable_text
            ):
                violations.append(f"PDF fixture is not marked synthetic: {relative}")
        elif path.suffix.lower() == ".docx":
            document = Document(path)
            searchable_text = "\n".join(paragraph.text for paragraph in document.paragraphs)

        for label, pattern in DIRECT_IDENTIFIER_PATTERNS.items():
            if searchable_text and pattern.search(searchable_text):
                violations.append(f"possible {label} in tracked file: {relative}")

    if violations:
        print("Public-data policy failed:")
        for violation in sorted(set(violations)):
            print(f"- {violation}")
        return 1

    print(f"Public-data policy passed for {len(files)} tracked files")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
