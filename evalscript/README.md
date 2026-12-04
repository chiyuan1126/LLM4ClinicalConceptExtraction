# Unified Span-Level Evaluator (`context_only_eval.py`)

This directory contains the unified, complete-gold span-level evaluation scripts used across all entity-extraction experiments in the revised manuscript (replacing the legacy positional `conver_BIO.py` conversion script).

## Files

- `context_only_eval.py`: Primary span-level evaluator (`v2`) supporting both inline-XML LLM outputs and WordPiece/CoNLL BIO baseline outputs against the same fixed, complete BIO gold reference.
- `fixed_gold_span_eval.py`: Shared BIO file reader, whitespace-normalized span builder, and SHA-256 record-alignment utilities.
- `test_context_only_eval.py`: Regression unit test suite (14 test cases) verifying missing trailing entities, boundary/type mismatches, nested/unclosed/malformed tags, WordPiece/punctuation differences, and unique `>= 16`-character context mapping.

## Evaluation Rules

1. **Fixed Complete Gold Denominator**: All models within a dataset are evaluated against the exact same independent 2-column BIO test reference (`i2b2 2010`: 27,625 records / 31,161 spans; `i2b2 2012`: 5,665 records / 13,552 spans; `CLEF 2013`: 7,403 records / 5,617 contiguous BIO spans). Gold annotations are never truncated to prediction length.
2. **Normalized-Text Character-Offset Matching**: Predictions are matched by record identity, entity type, and exact start/end character offsets on whitespace-normalized source text (after restoring WordPiece `##` continuations for the BIO baseline).
3. **Conservative Context-Block Alignment**: If a generative output alters the source text, a predicted span is eligible for matching only if it falls wholly inside a unique shared substring of at least `16` characters occurring once in both source and prediction (no bare entity-string relocation).
4. **Denominator Integrity**: Malformed, unclosed, nested, or unlocatable tag predictions remain in the prediction denominator as false positives (`FP`), and all unmatched or omitted gold spans remain false negatives (`FN`). Corpus-level micro-averaged precision, recall, and F1 are computed without intermediate rounding.

## Quick Verification & Usage

Run the 14 regression unit tests:

```bash
python3 -m unittest test_context_only_eval.py -v
```

Evaluate an LLM JSONL/TXT prediction file against a 2-column BIO gold file:

```bash
python3 context_only_eval.py --gold path/to/test.bio.txt --pred-llm path/to/predictions.jsonl
```

Evaluate a Baseline CoNLL/BIO prediction file against the same 2-column BIO gold file:

```bash
python3 context_only_eval.py --gold path/to/test.bio.txt --pred-bio path/to/bio_predictions.conll
```
