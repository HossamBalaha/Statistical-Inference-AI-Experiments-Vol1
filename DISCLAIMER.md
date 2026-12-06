# Disclaimer

**Last updated: 2026 · Applies to *Statistical Inference for Artificial Intelligence Experiments, Volume 1: Foundations
of Data and Assumption Checking*, its companion repository, code examples, datasets and the companion website.**

## 1. Educational purpose

This book and its companion repository are provided for **educational and informational purposes only**. They teach
statistical methodology for machine-learning experimentation — descriptive statistics, distributional diagnostics,
outlier handling, and variance-stabilizing transformations. They are not a substitute for formal coursework,
professional statistical consultation, or peer review, and they do not provide legal, medical, financial, or
safety-critical guidance.

## 2. No warranty

The code listings, helper classes, and example datasets are provided **"as is", without warranty of any kind**, express
or implied, including but not limited to the warranties of merchantability, fitness for a particular purpose and
noninfringement. In no event shall the author or copyright holders be liable for any claim, damages or other liability,
whether in an action of contract, tort or otherwise, arising from, out of or in connection with the software, the book,
or their use. The MIT license terms for the code (see [`LICENSE`](LICENSE), Part 1) govern; this disclaimer restates
them in plain language.

## 3. Statistical judgment remains yours

Every worked example in this book — including the capstone pipelines — uses **synthetic or publicly reproducible data**
chosen for pedagogy, not real experimental claims. Statistical choices in your own work (test selection, alpha levels,
outlier policy, transformation decisions) must be justified against *your* data, your domain, and your research
questions. Neither the book nor the repository endorses any single method as universally correct; the "assumption-aware,
not black-box" approach it teaches exists precisely so readers diagnose before they decide.

## 4. Example code is not production-hardened

The Python scripts are deliberately written for clarity and step-by-step derivability. They favor explicit, manual
computation over speed, and they return `NaN` or raise early rather than silently guessing. They are **not** hardened
for adversarial inputs, missing dependencies, concurrent execution, or production deployment. Validate and adapt them
before relying on them in any pipeline that matters.

## 5. Third-party results and benchmarks

Performance claims, library behaviors, and API descriptions refer to the versions current at the time of writing (see [
`requirements.txt`](requirements.txt) and the known-issues table in [`UPDATES.md`](UPDATES.md)). Libraries evolve; the
canonical behavior is always that of the installed version's own documentation, not this book. Errata are tracked in [
`UPDATES.md`](UPDATES.md).

## 6. Results and interpretations

The example datasets are **synthetic and representative**: they model realistic ML trial outputs (bounded classification
metrics, mixed-sign RL rewards, LLM perplexity), but they are not measurements from real systems. Any resemblance of the
numbers, models, or outcomes in the examples to actual research results — the author's or anyone else's — is
coincidental. Synthetic results must never be cited as empirical findings.

## 7. Third-party libraries

The companion code builds on open-source work — NumPy, SciPy, pandas, statsmodels, scikit-learn, matplotlib and
seaborn — each under its own permissive license. This disclaimer covers only this repository's listings and the book's
text; those libraries' licenses and terms apply to them.

## 8. External links

Links to Amazon, documentation sites, and other external resources are provided for convenience. The author is not
responsible for the content, availability, or policies of external sites; prices, editions, and page availability on
retail sites can change at any time.

## 9. Intellectual property

The code layer is open source (MIT); the book's text, figures and pedagogical structure are **all rights reserved**.
This disclaimer limits liability; it does not widen the license. The full plain-language boundary — what is open, what
is reserved, and what requires written permission — lives in [`IP_NOTICE.md`](IP_NOTICE.md).

## 10. Community conduct

The repository's community channels (issues, pull requests, discussions) are governed by the [
`CODE_OF_CONDUCT.md`](CODE_OF_CONDUCT.md). Reports about security issues follow [`SECURITY.md`](SECURITY.md) and must
not be opened as public issues.

---

Questions or concerns? Open an issue at
<https://github.com/HossamBalaha/Statistical-Inference-AI-Experiments-Vol1/issues>
or contact the author via <https://hossambalaha.github.io/>.
