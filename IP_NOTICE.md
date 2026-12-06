# Intellectual Property & Ideas Protection Notice

**Project:** *Statistical Inference for Artificial Intelligence Experiments — Volume 1: Foundations of Data and
Assumption Checking* — the official companion repository **Author & rights holder:** Hossam Magdy Balaha
(<h3ossam@gmail.com>)
**Effective:** 2026 (applies to every release, tag and distribution from the first commit forward)

---

## 1. Plain-language summary

This repository is **open code, not open content**.

The **Python code** — the chapter listings, the helper classes (`DescriptiveStatisticsHelper`, `OutlierDetectionHelper`,
`TransformationHelper`) and the capstone pipeline scripts — is published under the **MIT License** ([
`LICENSE`](LICENSE), Part 1). You may run it, study it, modify it, teach with it, embed it in your own projects, and
redistribute it, commercially or not, with the copyright notice kept.

The **book itself** — the prose, the mathematical derivations, the worked manual calculations, the figures, the tables,
the appendices of critical values, and the pedagogical structure that binds them — is **not** in the open layer. It is ©
2026 Hossam Magdy Balaha, **all rights reserved**, and may not be reproduced in any form without written permission ([
`LICENSE`](LICENSE), Part 2).

Stated plainly, because it is the most misunderstood point about a companion repository: **buying the book licenses the
reading; it does not license the reproduction.** And the repository publishing the listings does not publish the
chapters around them — the code is the donation; the book is the product it sells.

If you want to reuse anything from the reserved layer — an excerpt for teaching, a figure for a talk, a translation, a
course pack — see §6; permission is often granted, but it must be asked for.

## 2. The two layers, precisely

| Layer             | What it is                                                                                                                                                        | Status                                                                                             |
|-------------------|-------------------------------------------------------------------------------------------------------------------------------------------------------------------|----------------------------------------------------------------------------------------------------|
| **Code layer**    | Every `.py` file in this repository: chapter scripts, the three helper classes, capstone pipelines, and this repository's CI scripts under `.github/`             | **MIT** — use, study, modify, redistribute (with the notice) for any purpose, including commercial |
| **Content layer** | The book's text, structure, derivations, figures, tables, appendices, ISBN-identified edition — and this repository's README/site *descriptions of that pedagogy* | **© All rights reserved** — no reproduction, adaptation, or distribution without permission        |

The code layer is intentionally *self-contained*: each chapter folder carries its own copies of the helper classes so a
reader can run any listing standalone. That duplication is a **use grant**, not a waiver — the helper classes'
implementations are MIT; the *explanations of them in the book* are not.

## 3. What the MIT grant covers — and what it does not

**Covered (no permission needed):**

- Running, modifying, and extending the scripts and helper classes in your own research, teaching material, or product.
- Forking this repository and adapting the code, provided the MIT notice and the LICENSE file travel with your
  distribution.
- Using the helper classes inside your ML evaluation pipelines — including commercial ones.
- Quoting short code fragments with attribution, as normal scholarly practice and fair use/fair dealing already allow.

**Not covered (written permission required):**

- Reproducing, translating, or excerpting the book's chapters, figures, derivations, worked examples, or appendix tables
  in any medium (print, PDF, slides, video, web, course pack, LMS).
- Re-publishing the book's content — or this repository's prose — as your own article, tutorial, video series, notebook
  collection, or "free summary", with or without paraphrase.
- Systematically scraping, mirroring or bulk-republishing this repository's documentation, README, or companion website
  with the code stripped out — the repository exists to accompany the book, not to replace it.
- Presenting the book's pedagogical framework — its 8-part chapter architecture, its 5-Phase Statistical Validation
  Pipeline (Characterize → Diagnose → Clean → Transform → Re-verify), its unified reporting templates — as your own
  methodological contribution in a paper, thesis, or product without citation; originality of pedagogical structure is
  claimed and reserved.

## 4. The repository's ancillary surfaces

The ancillary files of this repository — `README.md`, `UPDATES.md`, `CHANGELOG.md`, `CONTRIBUTING.md`,
`CODE_OF_CONDUCT.md`, `SECURITY.md`, `DISCLAIMER.md`, the GitHub Pages site under `docs/`, and this notice — exist to
operate the project. They may be quoted briefly with attribution and linked freely. They follow the content layer's
copyright (© 2026 Hossam Magdy Balaha) except where a specific file declares a different license (the MIT part of
`LICENSE`).

Repository metadata — `CITATION.cff`, issue templates, workflow definitions, `.gitignore`, `requirements.txt` — is part
of the code layer's operating surface and may be adapted for your own projects with attribution.

## 5. Citing, not copying

If this work helped your research or teaching, cite it. The machine-readable entry is [`CITATION.cff`](CITATION.cff)
(GitHub's "Cite this repository" dialog renders it). Suggested attribution in prose: *"the companion code of Balaha (
2026), Statistical Inference for Artificial Intelligence Experiments, Volume 1."*

Citation is not a substitute for permission where §3 requires permission.

## 6. Permissions and licensing

For permission requests — excerpts, figures, translations, course adoption, bulk purchase, or commercial licensing of
any reserved-layer content — contact the author:

- **Email:** [h3ossam@gmail.com](mailto:h3ossam@gmail.com)
- **Website / CV:** [https://hossambalaha.github.io/](https://hossambalaha.github.io/)
- **Retail (the book
  itself):** [Amazon paperback](https://www.amazon.com/dp/B0HV22VYJ1) · [Amazon hardcover](https://www.amazon.com/dp/B0HV21BQGX)

## 7. Trademarks and names

"Statistical Inference for Artificial Intelligence Experiments", the volume titles, and the author's name are used here
to identify this work. Nothing in this repository grants any right to use the author's name, the book's title, or any
trade dress in a way that implies endorsement, affiliation, or authorship of a derivative work. Third-party names that
appear (Python, NumPy, SciPy, pandas, statsmodels, scikit-learn, matplotlib, seaborn, Amazon, NeurIPS, ICML, JMLR)
belong to their owners; their use here is factual reference, not endorsement.

## 8. Enforcement and good faith

This notice is written in good faith to keep the book's content sustainable while keeping the code genuinely open. If
you are unsure which side of the boundary your intended use falls on, ask — ambiguity resolves toward conversation, not
litigation. Conversely, willful stripping of attributions, or republishing the reserved layer after being asked to stop,
forfeits the good-faith arrangement and will be handled through the usual copyright channels.

---

*This notice is part of the repository's legal surface, alongside [`LICENSE`](LICENSE), [
`DISCLAIMER.md`](DISCLAIMER.md), and [`SECURITY.md`](SECURITY.md). It limits liability and states boundaries; it does
not narrow the MIT grant or expand it.*
