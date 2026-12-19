# GroundCheck — LLM Groundedness Evaluator

GroundCheck is a small, deterministic command-line tool for checking whether
factual claims in an AI-generated answer are supported by a supplied reference
document.

## Project Overview & Problem Statement

AI-generated answers can mix accurate details with unsupported statements or
hallucinations. GroundCheck breaks an answer into individual factual claims,
compares each claim with the reference text, and reports whether it is
`SUPPORTED`, `CONTRADICTED`, or `UNSUPPORTED`.

The report includes the evidence sentence selected from the reference, an
explanation for each verdict, counts by verdict, and an overall groundedness
score.

## Repository Structure

```text
GroundCheck/
├── .gitignore
├── evaluator.py
├── examples.json
├── main.py
├── README.md
├── requirements.txt
└── tests/
    └── test_evaluator.py
```

## Installation & Setup

GroundCheck requires Python 3.11 or newer. From the project directory, create
and activate a virtual environment, then install the test dependency:

```shell
python -m venv .venv
```

Activate it on Windows PowerShell:

```powershell
.\.venv\Scripts\Activate.ps1
```

Or on macOS/Linux:

```shell
source .venv/bin/activate
```

Install pytest:

```shell
pip install -r requirements.txt
```

The evaluator and CLI use the Python standard library. `pytest` is used for
testing.

## Usage & One-Command Execution

Run all bundled examples:

```shell
python main.py --demo
```

Evaluate custom UTF-8 text files:

```shell
python main.py --reference reference.txt --answer answer.txt
```

Print JSON instead of the readable text report:

```shell
python main.py --demo --json
```

Run the test suite:

```shell
python -m pytest -q
```

The demo file is loaded relative to `main.py`, so demo mode works regardless
of the current working directory. For custom evaluation, both `--reference`
and `--answer` are required. Missing or unreadable files produce an error on
standard error and a nonzero exit code.

## Example Input & Output

Example reference:

```text
Standard projects retain audit records for 30 days.
Premium workspaces retain audit records for 90 days.
```

Example answer:

```text
Standard projects retain audit records for 30 days.
Premium workspaces retain audit records for 30 days.
Premium workspaces include unlimited custom dashboards.
```

Illustrative text report:

```text
Overall verdict: PARTIALLY_SUPPORTED
Groundedness score: 33.3%
Claims: 3 (supported: 1, unsupported: 1, contradicted: 1)

1. [SUPPORTED] Standard projects retain audit records for 30 days.
   Evidence: Standard projects retain audit records for 30 days.
   Explanation: The claim is supported by matching details in the reference.

2. [CONTRADICTED] Premium workspaces retain audit records for 30 days.
   Evidence: Premium workspaces retain audit records for 90 days.
   Explanation: The claim's numeric value conflicts with the value stated in the reference.

3. [UNSUPPORTED] Premium workspaces include unlimited custom dashboards.
   Evidence: None
   Explanation: No sufficiently relevant reference evidence was found.
```

## 6-Stage Evaluation Workflow

1. **Input Validation** — Check that the reference and answer are strings, then
   trim surrounding whitespace.
2. **Text Preprocessing** — Normalize typographic quotes, dashes, and repeated
   whitespace while preserving content such as numbers and negation.
3. **Claim Extraction** — Split the answer into sentence-level claims, filter
   common conversational filler, and conservatively split independent clauses.
4. **Evidence Retrieval** — Rank reference sentences using content-token and
   adjacent-token overlap, then select the best candidate for each claim.
5. **Verdict Classification** — Apply deterministic overlap thresholds and
   check for conflicts such as differing numeric values, negation, or
   qualified tier/entity labels.
6. **Evaluation Report** — Return per-claim verdicts and evidence, aggregate
   the verdict counts, and calculate the overall verdict and score.

## Technical Decisions & Trade-offs

GroundCheck uses deterministic rules and lexical heuristics rather than an
LLM-as-a-judge. This avoids API cost and network latency, supports offline
execution, makes repeated runs on the same inputs reproducible, and provides
auditable evidence and explanations.

The `groundedness_score` is the fraction of extracted claims classified as
`SUPPORTED` against the supplied reference text. It measures deterministic
lexical/rule support; it is **not** model confidence, a calibrated probability,
or a guarantee of universal factual truth. Results depend on the quality and
scope of the provided reference and the evaluator's heuristics.

## Known Limitations

- Deep semantic paraphrases may have too little lexical overlap to retrieve
  their supporting evidence.
- The evaluator retrieves one reference sentence per claim and does not
  reliably perform multi-hop reasoning across multiple sentences.
- Pronouns are not resolved across clauses or sentences, so claims that depend
  on antecedents may be missed or mismatched.
- Complex relational shifts can cause false positives or false negatives.
  High keyword overlap does not always mean that the same entity, condition, or
  relationship is being described.

## Future Improvements

- Add lightweight local embedding-based candidate retrieval, followed by
  natural-language-inference cross-encoder verification for stronger semantic
  matching.
- Add pronoun/coreference resolution to connect references across clauses and
  sentences.
- Store inputs, reports, and evaluator versions in an evaluation ledger to
  support review, comparison, and audit history.
