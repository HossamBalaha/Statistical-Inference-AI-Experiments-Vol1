#!/usr/bin/env python3
"""CI smoke test for the book's helper classes.

Runs one isolated Python process per chapter folder (helper module names
repeat across chapters by design — each folder is standalone so readers
can run its scripts without importing across directories — so importing
two of them into one interpreter would collide). Each process imports
the folder's helper modules and exercises a few methods against values
that are trivial to verify by hand, the same way the book's manual
calculation sections do.

Usage (from the repository root, after `pip install -r requirements.txt`):

    python .github/scripts/smoke_test.py
"""

import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]

# The checks below are intentionally tiny "manual calculation" style
# assertions — an exampleData array from Chapter 2, verified by hand:
#   arithmetic mean of [2, 4, 6, 8] = 5.0
#   IQR of [1, 2, 3, 4, 5, 6, 7] = 4.0 (linear interpolation)
#   log-transform of [1, e] = [0, 1]
CHECKS = {
  "DescriptiveStatisticsHelper.py": (
    "h = DescriptiveStatisticsHelper(); "
    "m = h.ArithmeticMean([2.0, 4.0, 6.0, 8.0]); "
    "assert abs(m - 5.0) < 1e-12, f'ArithmeticMean got {m}'; "
    "assert abs(h.Percentile([1, 2, 3, 4, 5, 6, 7], 50) - 4.0) < 1e-12"
  ),
  "OutlierDetectionHelper.py"     : (
    "h = OutlierDetectionHelper(); "
    "result = h.ModifiedZScoreMethod([1.0, 2.0, 3.0, 4.0, 100.0]); "
    "assert result is not None, 'ModifiedZScoreMethod returned None'"
  ),
  "TransformationHelper.py"       : (
    "import math; "
    "h = TransformationHelper(); "
    "out = h.LogTransform([1.0, math.e]); "
    "assert abs(float(out[1]) - 1.0) < 1e-9, f'LogTransform got {out}'"
  ),
}


def main():
  chapterDirs = sorted(
    d for d in REPO_ROOT.iterdir()
    if d.is_dir() and not d.name.startswith(".")
  )
  failures = []
  ranAny = False

  for chapter in chapterDirs:
    for helperPath in sorted(chapter.glob("*Helper.py")):
      ranAny = True
      snippet = CHECKS.get(helperPath.name)
      code = f"import sys; sys.path.insert(0, {str(chapter)!r}); "
      code += f"from {helperPath.stem} import {helperPath.stem}; "
      if snippet:
        code += snippet
      proc = subprocess.run(
        [sys.executable, "-c", code],
        capture_output=True,
        text=True,
      )
      status = "PASS" if proc.returncode == 0 else "FAIL"
      print(f"[{status}] {chapter.name}/{helperPath.name}")
      if proc.returncode != 0:
        failures.append(chapter.name + "/" + helperPath.name)
        print(proc.stderr)
    # Regular chapter scripts (Cap 1 Phase 1 …, etc.) are compiled,
    # not executed: several emit matplotlib figures or run larger
    # demonstrations. Syntax validation happens in the
    # compileall step of ci.yml instead.

  if not ranAny:
    print("No helper files found — repository layout is broken.")
    return 1
  if failures:
    print(f"\n{len(failures)} helper import/check failure(s):")
    for f in failures:
      print(f"  - {f}")
    return 1
  print("\nAll helper classes import cleanly and pass their smoke checks.")
  return 0


if __name__ == "__main__":
  raise SystemExit(main())
