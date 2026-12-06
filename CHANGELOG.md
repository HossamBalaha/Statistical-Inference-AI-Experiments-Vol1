# Changelog

All notable changes to the **companion repository** of *Statistical Inference for
Artificial Intelligence Experiments, Volume 1: Foundations of Data and Assumption
Checking* will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com), and this repository
adheres to [Semantic Versioning](https://semver.org).

> **This file vs. [`UPDATES.md`](UPDATES.md):** `CHANGELOG.md` tracks the *repository* —
> new files, workflows, tooling, and structural changes to the code distribution.
> `UPDATES.md` remains the single canonical **errata tracker for the book and the
> statistical code** (typos, script fixes, methodology corrections), maintained under the
> single-writer policy described there. Statistical-logic fixes appear in `UPDATES.md`
> and are never automated by bots.

## [1.0.0] - 2026-12-06

### Added

- **Companion Website & GitHub Pages**: A self-contained, responsive landing page under `docs/` featuring a hero section
  with Amazon purchase links, "What's Inside", the six-chapter guide, the three-volume series roadmap, the author
  profile, featured projects promotion, a citation block, and a support section. The `gh-pages.yml` workflow publishes
  this automatically on every push to `master` that touches `docs/` via official GitHub Pages actions.
- **First Edition Companion Codebase**: The complete Volume 1 codebase, including the `DescriptiveStatisticsHelper`,
  `OutlierDetectionHelper`, and `TransformationHelper` classes, all chapter scripts (descriptive statistics,
  distributional diagnostics, preprocessing/outlier detection, and variance-stabilizing transformations), and three
  end-to-end capstone case studies (bounded classification metrics, mixed-sign RL rewards, and LLM perplexity).
- **CI Pipeline (`.github/workflows/ci.yml`)**: Three parallel jobs — a syntax job byte-compiling all 80+ chapter
  scripts across a Python 3.10/3.12/3.14 matrix, a smoke job installing `requirements.txt` and exercising the three
  helper classes with manual-calculation-style assertions, and a governance job validating required files, YAML
  integrity, and the absence of bytecode or placeholders.
- **Release Pipeline (`.github/workflows/release.yml`)**: Tag-triggered (`v*`) GitHub releases that generate a versioned
  ZIP of the companion code with SHA-256 checksums, including a gate that refuses a tag if its version disagrees with
  `CITATION.cff`.
- **Dependency Management (`.github/dependabot.yml`)**: Weekly updates for the `github-actions` ecosystem (workflow
  pins), with PRs routed to the maintainer. The `pip` ecosystem is deliberately not watched — `requirements.txt` is an
  unversioned package list, so there are no version constraints to bump. Bots are restricted from touching statistical
  logic, preserving the human errata process.
- **Sponsorship Surface (`.github/FUNDING.yml`)**: A "Sponsor this project" button linking to the
  author's [Buy Me A Coffee](https://www.buymeacoffee.com/hossammbalaha) page. Sponsoring is entirely optional and never
  gates any content.
- **Issue Templates (`.github/ISSUE_TEMPLATE/`)**: A *Book errata report* form and a *Companion code issue* form,
  matching the intake paths described in `UPDATES.md`. Blank issues are disabled, and security reports are automatically
  redirected to `SECURITY.md`.
- **Dependencies (`requirements.txt`)**: A single unversioned manifest listing the book's Quick Start dependencies,
  serving readers and CI alike. Readers install the current scientific stack; projects needing exact pins can pin in
  their own environments.
- **Governance & Legal Surface**:
    - `README.md`: Comprehensive repository orientation and guide.
    - `LICENSE`: Dual licensing (MIT for code + all-rights-reserved for book content).
    - `CODE_OF_CONDUCT.md`: Community standards and expectations.
    - `CONTRIBUTING.md`: Accurate contribution paths referencing real chapter folders and the correct repository issue
      tracker.
    - `SECURITY.md`: Security policy and reporting guidelines.
    - `DISCLAIMER.md`: Educational-purpose, no-warranty, statistical-judgment, synthetic data, and third-party library
      disclaimers.
    - `IP_NOTICE.md`: A two-layer plain-language boundary defining the MIT code layer versus the all-rights-reserved
      book content layer, including covered/not-covered lists and the permissions contact path.
- **Citation & Metadata (`CITATION.cff`)**: Configured with the correct paperback (`B0HV22VYJ1`) and hardcover
  (`B0HV21BQGX`) Amazon URLs, an explicit `type`, `url`, and a `preferred-citation` block citing the printed book with
  its ISBNs.
- **Errata Tracking (`UPDATES.md`)**: Established as the single canonical errata tracker for the book and statistical
  code.
- **Environment (`.gitignore`)**: Configured to exclude Python bytecode, virtual environments, notebook checkpoints,
  generated figures, local datasets, and OS junk from the repository.
