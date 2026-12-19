"""Core deterministic groundedness evaluation engine for GroundCheck."""

from dataclasses import asdict, dataclass
from decimal import Decimal
from enum import Enum
import re

__all__ = [
    "ClaimVerdict",
    "OverallVerdict",
    "ClaimResult",
    "EvaluationReport",
    "validate_inputs",
    "preprocess_text",
    "split_sentences",
    "extract_claims",
    "retrieve_best_evidence",
    "classify_claim",
    "evaluate_groundedness",
]

_MIN_EVIDENCE_SCORE = 0.4
_MIN_SUPPORT_SCORE = 0.55


class ClaimVerdict(str, Enum):
    """Classification verdict for an individual factual claim."""

    SUPPORTED = "SUPPORTED"
    UNSUPPORTED = "UNSUPPORTED"
    CONTRADICTED = "CONTRADICTED"


class OverallVerdict(str, Enum):
    """Aggregate verdict across all extracted claims in an answer."""

    SUPPORTED = "SUPPORTED"
    PARTIALLY_SUPPORTED = "PARTIALLY_SUPPORTED"
    UNSUPPORTED = "UNSUPPORTED"
    NO_CLAIMS = "NO_CLAIMS"


@dataclass(frozen=True)
class ClaimResult:
    """Evaluation outcome for a single extracted claim."""

    claim: str
    verdict: ClaimVerdict
    evidence: str | None
    explanation: str

    def to_dict(self) -> dict[str, str | None]:
        """Serialize the claim result into plain JSON-compatible primitives."""
        return {
            "claim": self.claim,
            "verdict": self.verdict.value,
            "evidence": self.evidence,
            "explanation": self.explanation,
        }


@dataclass(frozen=True)
class EvaluationReport:
    """Complete structured groundedness report for an LLM response."""

    overall_verdict: OverallVerdict
    groundedness_score: float
    total_claims: int
    supported_count: int
    unsupported_count: int
    contradicted_count: int
    claims: list[ClaimResult]

    def to_dict(self) -> dict[str, object]:
        """Serialize the full evaluation report into plain primitives."""
        data = asdict(self)
        data["overall_verdict"] = self.overall_verdict.value
        data["claims"] = [c.to_dict() for c in self.claims]
        return data


_ABBREVIATIONS = (
    "mr", "mrs", "ms", "dr", "prof", "sr", "jr",
    "inc", "ltd", "corp", "co", "vs", "etc", "e.g", "i.e",
)

_CLAUSE_VERBS = {
    "is", "are", "was", "were", "has", "have", "had",
    "includes", "include", "offers", "offer", "provides", "provide",
    "supports", "support", "requires", "require", "allows", "allow",
    "costs", "cost", "takes", "take", "lasts", "last", "starts", "start",
    "ends", "end", "applies", "apply", "can", "cannot", "will", "must",
}

_FILLER_PREFIXES = (
    "here is", "here are", "sure,", "certainly,", "of course,",
    "thank you", "thanks", "hope this helps", "let me know",
)

_STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "else", "when",
    "at", "by", "for", "with", "about", "against", "between", "into",
    "through", "during", "before", "after", "above", "below", "to", "from",
    "up", "down", "in", "out", "on", "off", "over", "under", "again",
    "further", "once", "here", "there", "where", "why", "how", "all",
    "any", "both", "each", "few", "more", "most", "other", "some", "such",
    "only", "own", "same", "so", "than", "too", "very", "s", "t", "just",
    "of", "is", "are", "was", "were", "be", "been", "being", "have", "has",
    "had", "do", "does", "did", "will", "would", "shall", "should", "may",
    "might", "must", "can", "could", "it", "its", "this", "that", "these",
    "those", "they", "them", "their", "we", "our", "you", "your",
}

_NEGATION_TOKENS = {
    "not", "no", "never", "none", "neither", "nor", "cannot", "cant",
    "wont", "dont", "doesnt", "didnt", "isnt", "arent", "wasnt", "werent",
    "without", "exclude", "excludes", "excluded", "excluding", "prohibited",
    "prohibit", "prohibits", "ban", "bans", "forbid", "forbids",
    "unavailable", "ineligible",
}

_QUALIFIED_ENTITY_PATTERN = re.compile(
    r"\b(?:(?:the|a|an)\s+)?([A-Z][A-Za-z0-9&-]*)\s+"
    r"(?:tiers?|plans?|packages?|editions?|accounts?|workspaces?|"
    r"teams?|tenants?|regions?|countries)\b"
)


def validate_inputs(reference: str, answer: str) -> tuple[str, str]:
    """Stage 1: Ensure inputs are valid strings and trim outer whitespace."""
    if not isinstance(reference, str):
        raise TypeError(f"Expected 'reference' to be str, got {type(reference).__name__}.")
    if not isinstance(answer, str):
        raise TypeError(f"Expected 'answer' to be str, got {type(answer).__name__}.")
    return reference.strip(), answer.strip()


def preprocess_text(text: str) -> str:
    """Stage 2: Normalize quotes, dashes, and spacing while keeping numbers & negations."""
    normalized = (
        text.replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u2018", "'")
        .replace("\u2019", "'")
        .replace("\u2013", "-")
        .replace("\u2014", "-")
        .replace("\u2212", "-")
    )
    normalized = re.sub(r"\s+", " ", normalized).strip()
    return normalized


def split_sentences(text: str) -> list[str]:
    """Split text into sentences without breaking decimals or common abbreviations."""
    if not text:
        return []

    protected = text
    protected = re.sub(r"(?<=\d)\.(?=\d)", "<DOT>", protected)

    for abbr in _ABBREVIATIONS:
        pattern = re.compile(rf"\b({re.escape(abbr)})\.", re.IGNORECASE)
        protected = pattern.sub(r"\1<DOT>", protected)

    raw_sentences = re.split(r"(?<=[.!?])\s+", protected)
    return [s.replace("<DOT>", ".").strip() for s in raw_sentences if s.strip()]


def _has_factual_signal(clause: str) -> bool:
    """Check if a clause contains a verb or number indicating an independent fact."""
    tokens = re.findall(r"[a-z0-9%$]+", clause.lower())
    if len(tokens) < 3:
        return False
    has_number = any(re.search(r"\d", tok) for tok in tokens)
    has_verb = any(tok in _CLAUSE_VERBS for tok in tokens)
    return has_number or has_verb


def _split_compound_sentence(sentence: str) -> list[str]:
    """Split a sentence on '; ', ', and ', or ', but ' only when both parts stand alone."""
    parts = re.split(r";\s+|,\s+(?:and|but|or)\s+", sentence, flags=re.IGNORECASE)
    if len(parts) <= 1:
        return [sentence]

    cleaned_parts = [p.strip().rstrip(".") for p in parts if p.strip()]
    if all(_has_factual_signal(part) for part in cleaned_parts):
        return [f"{part}." for part in cleaned_parts]
    return [sentence]


def extract_claims(answer: str) -> list[str]:
    """Stage 3: Extract standalone, verifiable factual claims from an AI answer."""
    cleaned = preprocess_text(answer)
    if not cleaned:
        return []

    sentences = split_sentences(cleaned)
    claims: list[str] = []

    for sentence in sentences:
        lower_sent = sentence.lower().strip()
        if any(lower_sent.startswith(prefix) for prefix in _FILLER_PREFIXES):
            continue

        words = re.findall(r"[a-z0-9]+", lower_sent)
        if len(words) < 3:
            continue

        for sub_claim in _split_compound_sentence(sentence):
            claims.append(sub_claim.strip())

    return claims


def _normalize_token(token: str) -> str:
    """Apply lightweight deterministic stemming for basic plural/tense matching."""
    if len(token) <= 3 or any(ch.isdigit() for ch in token):
        return token
    if token.endswith("ies") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("ied") and len(token) > 4:
        return token[:-3] + "y"
    if token.endswith("ing") and len(token) > 5:
        return token[:-3]
    if token.endswith("ed") and len(token) > 4:
        return token[:-2]
    if token.endswith("s") and not token.endswith("ss") and len(token) > 3:
        return token[:-1]
    return token


def _extract_content_tokens(text: str) -> list[str]:
    """Extract normalized non-stopword, non-negation content tokens."""
    # Expand common contractions before tokenizing
    lowered = re.sub(r"n['’]t\b", " not", text.lower())
    raw_tokens = re.findall(r"[a-z0-9]+(?:\.[0-9]+)?", lowered)
    tokens: list[str] = []
    for tok in raw_tokens:
        if tok in _STOPWORDS or tok in _NEGATION_TOKENS:
            continue
        tokens.append(_normalize_token(tok))
    return tokens


def _extract_numbers(text: str) -> set[str]:
    """Extract normalized numeric values (integers, decimals, currency/percent digits)."""
    matches = re.findall(r"\d+(?:\.\d+)?", text)
    return {format(Decimal(match).normalize(), "f") for match in matches}


def _has_negation(text: str) -> bool:
    """Detect whether a statement contains explicit negation markers."""
    lowered = re.sub(r"n['’]t\b", " not", text.lower())
    tokens = set(re.findall(r"[a-z]+", lowered))
    return bool(tokens & _NEGATION_TOKENS)


def _extract_qualified_entities(text: str) -> set[str]:
    """Extract capitalized labels attached to common product and account types."""
    return {match.lower() for match in _QUALIFIED_ENTITY_PATTERN.findall(text)}


def _get_bigrams(tokens: list[str]) -> set[tuple[str, str]]:
    """Build adjacent token pairs for phrase-level overlap checks."""
    return {(tokens[i], tokens[i + 1]) for i in range(len(tokens) - 1)}


@dataclass(frozen=True)
class _EvidenceMatch:
    """Internal match score between a claim and a candidate reference sentence."""

    sentence: str | None
    token_recall: float
    bigram_recall: float
    combined_score: float


def retrieve_best_evidence(claim: str, reference_sentences: list[str]) -> _EvidenceMatch:
    """Stage 4: Find the single most relevant reference sentence for a claim."""
    if not reference_sentences:
        return _EvidenceMatch(
            sentence=None,
            token_recall=0.0,
            bigram_recall=0.0,
            combined_score=0.0,
        )

    claim_tokens = _extract_content_tokens(claim)
    if not claim_tokens:
        return _EvidenceMatch(
            sentence=None,
            token_recall=0.0,
            bigram_recall=0.0,
            combined_score=0.0,
        )

    claim_token_set = set(claim_tokens)
    claim_bigrams = _get_bigrams(claim_tokens)
    best_match = _EvidenceMatch(
        sentence=None,
        token_recall=0.0,
        bigram_recall=0.0,
        combined_score=0.0,
    )

    for ref_sent in reference_sentences:
        ref_tokens = _extract_content_tokens(ref_sent)
        if not ref_tokens:
            continue

        ref_token_set = set(ref_tokens)
        overlap = claim_token_set & ref_token_set
        token_recall = len(overlap) / len(claim_token_set)

        ref_bigrams = _get_bigrams(ref_tokens)
        bigram_recall = (
            len(claim_bigrams & ref_bigrams) / len(claim_bigrams)
            if claim_bigrams
            else token_recall
        )

        combined_score = 0.7 * token_recall + 0.3 * bigram_recall
        if best_match.sentence is None or combined_score > best_match.combined_score:
            best_match = _EvidenceMatch(
                sentence=ref_sent,
                token_recall=token_recall,
                bigram_recall=bigram_recall,
                combined_score=combined_score,
            )

    return best_match


def classify_claim(claim: str, match: _EvidenceMatch) -> ClaimResult:
    """Stage 5: Classify a claim using its best reference evidence match."""
    evidence = match.sentence
    if (
        evidence is None
        or match.token_recall < _MIN_EVIDENCE_SCORE
        or match.combined_score < _MIN_EVIDENCE_SCORE
    ):
        return ClaimResult(
            claim=claim,
            verdict=ClaimVerdict.UNSUPPORTED,
            evidence=None,
            explanation="No sufficiently relevant reference evidence was found.",
        )

    claim_entities = _extract_qualified_entities(claim)
    evidence_entities = _extract_qualified_entities(evidence)
    if claim_entities and not claim_entities.issubset(evidence_entities):
        return ClaimResult(
            claim=claim,
            verdict=ClaimVerdict.UNSUPPORTED,
            evidence=evidence,
            explanation=(
                "The reference does not support the tier, plan, or entity named "
                "in the claim."
            ),
        )

    claim_numbers = _extract_numbers(claim)
    evidence_numbers = _extract_numbers(evidence)
    if _has_negation(claim) != _has_negation(evidence):
        return ClaimResult(
            claim=claim,
            verdict=ClaimVerdict.CONTRADICTED,
            evidence=evidence,
            explanation="The claim and reference disagree about whether this is true.",
        )

    if claim_numbers and evidence_numbers:
        if claim_numbers.isdisjoint(evidence_numbers):
            return ClaimResult(
                claim=claim,
                verdict=ClaimVerdict.CONTRADICTED,
                evidence=evidence,
                explanation=(
                    "The claim's numeric value conflicts with the value stated in "
                    "the reference."
                ),
            )
        if not claim_numbers.issubset(evidence_numbers):
            return ClaimResult(
                claim=claim,
                verdict=ClaimVerdict.UNSUPPORTED,
                evidence=evidence,
                explanation=(
                    "The reference supports some details but does not support all "
                    "numeric values in the claim."
                ),
            )

    if claim_numbers and not evidence_numbers:
        return ClaimResult(
            claim=claim,
            verdict=ClaimVerdict.UNSUPPORTED,
            evidence=evidence,
            explanation=(
                "The reference discusses related content but does not support the "
                "claim's numeric value."
            ),
        )

    if (
        match.token_recall >= _MIN_SUPPORT_SCORE
        and match.combined_score >= _MIN_SUPPORT_SCORE
    ):
        return ClaimResult(
            claim=claim,
            verdict=ClaimVerdict.SUPPORTED,
            evidence=evidence,
            explanation="The claim is supported by matching details in the reference.",
        )

    return ClaimResult(
        claim=claim,
        verdict=ClaimVerdict.UNSUPPORTED,
        evidence=evidence,
        explanation=(
            "The reference contains related details, but not enough matching "
            "information to support the claim."
        ),
    )


def evaluate_groundedness(reference: str, answer: str) -> EvaluationReport:
    """Run the deterministic groundedness pipeline and summarize its results."""
    clean_reference, clean_answer = validate_inputs(reference, answer)
    normalized_reference = preprocess_text(clean_reference)
    claims = extract_claims(clean_answer)
    reference_sentences = split_sentences(normalized_reference)

    claim_results = [
        classify_claim(
            claim,
            retrieve_best_evidence(claim, reference_sentences),
        )
        for claim in claims
    ]
    supported_count = sum(
        result.verdict is ClaimVerdict.SUPPORTED for result in claim_results
    )
    unsupported_count = sum(
        result.verdict is ClaimVerdict.UNSUPPORTED for result in claim_results
    )
    contradicted_count = sum(
        result.verdict is ClaimVerdict.CONTRADICTED for result in claim_results
    )
    total_claims = len(claim_results)

    if total_claims == 0:
        overall_verdict = OverallVerdict.NO_CLAIMS
        groundedness_score = 0.0
    else:
        groundedness_score = supported_count / total_claims
        if supported_count == total_claims:
            overall_verdict = OverallVerdict.SUPPORTED
        elif supported_count == 0:
            overall_verdict = OverallVerdict.UNSUPPORTED
        else:
            overall_verdict = OverallVerdict.PARTIALLY_SUPPORTED

    return EvaluationReport(
        overall_verdict=overall_verdict,
        groundedness_score=groundedness_score,
        total_claims=total_claims,
        supported_count=supported_count,
        unsupported_count=unsupported_count,
        contradicted_count=contradicted_count,
        claims=claim_results,
    )

