"""Unified complete-gold span-level evaluator (v2) for LLM inline-XML and BIO predictions.

Key properties:
1. Evaluates all systems against the exact same independent, complete BIO gold reference.
2. Matches spans by record identity, entity type, and exact start/end character offsets on
   whitespace-normalized text (after restoring WordPiece '##' continuations for BIO baselines).
3. When a generative output alters source text, a predicted span is eligible for matching only
   if it lies wholly inside a unique shared context block of >= 16 characters (no bare entity-string
   relocation fallback).
4. Keeps malformed, nested, unclosed, or unlocatable predictions in the prediction denominator (FP)
   and retains all unmatched or omitted gold spans as false negatives (FN).
"""
import argparse
import importlib.util
import json
from difflib import SequenceMatcher
from pathlib import Path

HERE = Path(__file__).resolve().parent
spec = importlib.util.spec_from_file_location('frozen_v1', HERE / 'fixed_gold_span_eval.py')
v1 = importlib.util.module_from_spec(spec)
spec.loader.exec_module(v1)


def occurs_once(text, chunk):
    start = text.find(chunk)
    return start >= 0 and text.find(chunk, start + 1) < 0


def parse_prediction(raw):
    """Parse inline XML tags (<Type>span</Type>); mismatched closes invalidate active tags."""
    if raw.startswith('<think></think>'):
        raw = raw[len('<think></think>'):]
    text = ''; stack = []; spans = []; count = 0; malformed = 0; pos = 0
    for match in v1.TAG.finditer(raw):
        text += v1.compact(raw[pos:match.start()]); pos = match.end()
        closing, kind = match.groups()
        if not closing:
            count += 1
            if stack:
                malformed += 1
                stack = [(a, k, True) for a, k, bad in stack]
            stack.append((len(text), kind, bool(stack)))
        elif stack and stack[-1][1] == kind:
            start, kind, bad = stack.pop()
            if not bad and start < len(text):
                spans.append((start, len(text), kind))
            else:
                malformed += 1
        else:
            malformed += 1
            stack = [(a, k, True) for a, k, bad in stack]
    text += v1.compact(raw[pos:])
    malformed += len(stack)
    return text, spans, count, malformed


def evaluate(gold, predicted):
    source, entities = gold
    text, spans, count, malformed = predicted
    if source == text:
        blocks = [(0, 0, len(text))]
    else:
        blocks = [
            (a, b, n)
            for a, b, n in SequenceMatcher(None, text, source, autojunk=False).get_matching_blocks()
            if n >= 16 and occurs_once(text, text[a:a + n]) and occurs_once(source, text[a:a + n])
        ]
    gold_set = set(entities)
    used = set()
    mapped = 0
    unsupported = 0
    for start, end, kind in spans:
        matches = [(b + start - a, b + end - a, kind) for a, b, n in blocks if a <= start and end <= a + n]
        if len(matches) != 1:
            unsupported += 1
            continue
        mapped += 1
        if matches[0] in gold_set:
            used.add(matches[0])
    tp = len(used)
    return {
        'gold': len(entities),
        'predicted': count,
        'tp': tp,
        'fp': count - tp,
        'fn': len(entities) - tp,
        'mapped_valid_entities': mapped,
        'unsupported_valid_entities': unsupported,
        'malformed_events': malformed,
        'text_exact': int(source == text),
    }


def score_corpus_llm(gold_bio_path: Path, pred_jsonl_path: Path):
    """Evaluate a complete JSONL/TXT LLM prediction file against an independent 2-column BIO gold file."""
    gold_rows, _ = v1.read_bio(gold_bio_path, columns=2)
    gold = [v1.bio_sentence(r, column=1, wordpiece=False) for r in gold_rows]
    records = v1.raw_records(pred_jsonl_path)
    if len(records) != len(gold):
        raise ValueError(f'Record count mismatch: gold has {len(gold)} records, prediction file has {len(records)}')
    totals = {'gold': 0, 'predicted': 0, 'tp': 0, 'fp': 0, 'fn': 0}
    for g, rec in zip(gold, records):
        sc = evaluate(g, parse_prediction(rec.get('predict', '')))
        for k in totals:
            totals[k] += sc[k]
    p = totals['tp'] / totals['predicted'] if totals['predicted'] else 0.0
    r = totals['tp'] / totals['gold'] if totals['gold'] else 0.0
    f1 = 2.0 * totals['tp'] / (totals['predicted'] + totals['gold']) if (totals['predicted'] + totals['gold']) else 0.0
    return {**totals, 'records': len(gold), 'precision': p, 'recall': r, 'f1': f1}


def score_corpus_bio(gold_bio_path: Path, pred_conll_path: Path, pred_columns: int = 3, pred_col: int = 2, wordpiece: bool = True):
    """Evaluate a CoNLL/BIO baseline prediction file against an independent 2-column BIO gold file."""
    gold_rows, _ = v1.read_bio(gold_bio_path, columns=2)
    gold = [v1.bio_sentence(r, column=1, wordpiece=False) for r in gold_rows]
    pred_rows, _ = v1.read_bio(pred_conll_path, columns=pred_columns)
    if len(pred_rows) != len(gold):
        raise ValueError(f'Record count mismatch: gold has {len(gold)} records, BIO prediction has {len(pred_rows)}')
    totals = {'gold': 0, 'predicted': 0, 'tp': 0, 'fp': 0, 'fn': 0}
    for g, pr in zip(gold, pred_rows):
        ptext, pspans = v1.bio_sentence(pr, column=pred_col, wordpiece=wordpiece)
        sc = evaluate(g, (ptext, pspans, len(pspans), 0))
        for k in totals:
            totals[k] += sc[k]
    p = totals['tp'] / totals['predicted'] if totals['predicted'] else 0.0
    r = totals['tp'] / totals['gold'] if totals['gold'] else 0.0
    f1 = 2.0 * totals['tp'] / (totals['predicted'] + totals['gold']) if (totals['predicted'] + totals['gold']) else 0.0
    return {**totals, 'records': len(gold), 'precision': p, 'recall': r, 'f1': f1}


def main():
    parser = argparse.ArgumentParser(description='Unified complete-gold span-level evaluator (context_only_eval.py)')
    parser.add_argument('--gold', required=True, type=Path, help='Path to independent 2-column BIO test gold file')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--pred-llm', type=Path, help='Path to JSONL/TXT LLM prediction file (each line JSON with "predict")')
    group.add_argument('--pred-bio', type=Path, help='Path to CoNLL/BIO baseline prediction file')
    parser.add_argument('--bio-columns', type=int, default=3, help='Total whitespace-separated columns in --pred-bio (default: 3)')
    parser.add_argument('--bio-pred-col', type=int, default=2, help='0-based predicted tag column index in --pred-bio (default: 2)')
    args = parser.parse_args()

    if args.pred_llm:
        res = score_corpus_llm(args.gold, args.pred_llm)
    else:
        res = score_corpus_bio(args.gold, args.pred_bio, pred_columns=args.bio_columns, pred_col=args.bio_pred_col)
    print(json.dumps(res, indent=2))


if __name__ == '__main__':
    main()
