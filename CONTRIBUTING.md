# Contributing to Statistical Inference for AI Experiments

Thank you for your interest in contributing to the companion repository for **"Statistical Inference for Artificial
Intelligence Experiments: Volume 1"**. Your feedback, bug reports, and code improvements help maintain the rigor and
reproducibility of this work.

## How to Contribute

### 1. Reporting Typos and Errata

If you find a typo in the book or an error in the code, please check the [`UPDATES.md`](UPDATES.md) file first to see if
it has already been addressed. If not,
please [open a GitHub Issue](https://github.com/HossamBalaha/Statistical-Inference-AI-Experiments-Vol1/issues)
— the repository's issue forms (*Book errata report* and *Companion code issue*) walk you through the details we need:

- The chapter, section, or script name where the issue occurs.
- A clear description of the error.
- A suggested correction (if applicable).

### 2. Suggesting Code Improvements

If you have optimized a script, found a more robust way to handle edge cases, or want to add a helpful utility function:

1. Fork the repository.
2. Create a new branch (`git checkout -b feature/improvement-name`).
3. Ensure your code follows the repository's style guidelines (e.g., clear variable names, comprehensive docstrings, and
   adherence to PEP 8).
4. Submit a Pull Request (PR) with a clear description of the changes and the problem they solve.

### 3. Proposing New Examples or Case Studies

If you have a compelling, real-world ML scenario that demonstrates a statistical concept covered in the book, we welcome
PRs extending the relevant chapter folder (for example, `Descriptive Statistics/` or
`Transformations to Meet Statistical Assumptions/`) or the `Capstone Case Studies/` directory. Please ensure:

- The dataset is small, self-contained, or easily downloadable via script.
- The code is heavily commented and aligns with the book's pedagogical structure.
- Any new helper methods follow the existing unified-interface pattern (one class, one responsibility, defensive
  `NaN`-returning behavior instead of crashes).

## Code Style Guidelines

- Use descriptive variable and function names (e.g., `CalculateModifiedZScoresManually`).
- Include type hints and comprehensive docstrings for all functions and classes.
- Add inline comments explaining the *statistical rationale* behind complex operations, not just the code mechanics.
- Ensure all new code is tested and does not break existing functionality.

## Questions?

If you have questions about contributing, feel free to reach out via [h3ossam@gmail.com](mailto:h3ossam@gmail.com) or
open a discussion in the repository. Security reports follow [`SECURITY.md`](SECURITY.md) and must not be opened as
public issues.

Thank you for helping to elevate the standards of statistical rigor in Machine Learning!
