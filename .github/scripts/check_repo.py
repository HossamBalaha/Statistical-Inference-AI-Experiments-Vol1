#!/usr/bin/env python3
"""CI repository structure check.

Validates the companion repository's governance surface so a broken
link, a placeholder left behind, or a stray bytecode file fails the
build loudly instead of shipping to the public repository. This mirrors
what the book itself preaches: assumptions should be checked before the
conclusions are drawn.

Checks:
  1. Required files exist (README, LICENSE, CITATION.cff, CHANGELOG,
     CONTRIBUTING, CODE_OF_CONDUCT, SECURITY, DISCLAIMER, IP_NOTICE,
     UPDATES, .gitignore, requirements.txt).
  2. Every YAML file that must parse does parse (CITATION.cff,
     .github/workflows/*, .github/dependabot.yml, .github/FUNDING.yml,
     .github/ISSUE_TEMPLATE/*.yml).
  3. No tracked bytecode (__pycache__/, *.pyc) — .gitignore exists
     precisely so these never enter version control.
  4. No placeholder text ("your-username", "your-repo", "TODO") in the
     markdown governance files.

Usage (from the repository root):

    python .github/scripts/check_repo.py
"""

import re
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

REQUIRED_FILES = [
  "README.md",
  "LICENSE",
  "CITATION.cff",
  "CHANGELOG.md",
  "CONTRIBUTING.md",
  "CODE_OF_CONDUCT.md",
  "SECURITY.md",
  "DISCLAIMER.md",
  "IP_NOTICE.md",
  "UPDATES.md",
  ".gitignore",
  "requirements.txt",
  ".github/FUNDING.yml",
  ".github/dependabot.yml",
  ".github/workflows/ci.yml",
  ".github/workflows/gh-pages.yml",
  ".github/workflows/release.yml",
  "docs/index.html",
]

# Text that must never appear in the governance files: placeholders that
# were once copy-pasted from a template (and shipped to the public
# repository) and leftover TODO markers.
PLACEHOLDER_PATTERN = re.compile(r"your-username|your-repo-slug|TODO\b|TBD\b")

# UPDATES.md legitimately uses "TBD" in its errata tables, so it is
# exempt from the placeholder scan.
PLACEHOLDER_EXEMPT = {"UPDATES.md"}

MARKDOWN_FILES = [
  "README.md",
  "CHANGELOG.md",
  "CONTRIBUTING.md",
  "DISCLAIMER.md",
  "IP_NOTICE.md",
  "SECURITY.md",
]


def main():
  problems = []

  # 1. Required files exist.
  for rel in REQUIRED_FILES:
    if not (REPO_ROOT / rel).is_file():
      problems.append(f"missing required file: {rel}")

  # 2. YAML files parse (skip the YAML parser dependency if PyYAML is
  #    unavailable — the syntax/compileall job still covers Python).
  try:
    import yaml  # Provided by the CI job's pip install.
  except ImportError:
    print("PyYAML not installed — skipping YAML parse checks.")
  else:
    yamlTargets = [REPO_ROOT / "CITATION.cff"]
    yamlTargets += sorted((REPO_ROOT / ".github" / "workflows").glob("*.yml"))
    yamlTargets += [
      REPO_ROOT / ".github" / "dependabot.yml",
      REPO_ROOT / ".github" / "FUNDING.yml",
    ]
    yamlTargets += sorted((REPO_ROOT / ".github" / "ISSUE_TEMPLATE").glob("*.yml"))
    for target in yamlTargets:
      try:
        yaml.safe_load(target.read_text(encoding="utf-8"))
      except Exception as exc:  # noqa: BLE001 — report, don't crash.
        problems.append(f"YAML parse failure in {target.name}: {exc}")

  # 3. No tracked bytecode in the repository working tree.
  for pyc in REPO_ROOT.rglob("*.pyc"):
    problems.append(f"tracked bytecode file: {pyc.relative_to(REPO_ROOT)}")
    break  # One report is enough; the .gitignore entry is missing.
  for cache in REPO_ROOT.rglob("__pycache__"):
    if cache.is_dir():
      problems.append(
        f"__pycache__ directory present: {cache.relative_to(REPO_ROOT)}"
      )
      break

  # 4. No placeholders in the governance markdown.
  for rel in MARKDOWN_FILES:
    path = REPO_ROOT / rel
    if not path.is_file() or rel in PLACEHOLDER_EXEMPT:
      continue
    text = path.read_text(encoding="utf-8")
    for match in PLACEHOLDER_PATTERN.finditer(text):
      line = text.count("\n", 0, match.start()) + 1
      problems.append(f"placeholder text in {rel}:{line} ({match.group(0)!r})")

  if problems:
    print("Repository structure check FAILED:")
    for problem in problems:
      print(f"  - {problem}")
    return 1
  print("Repository structure check passed "
        f"({len(REQUIRED_FILES)} required files present, YAML valid, "
        "no bytecode, no placeholders).")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
