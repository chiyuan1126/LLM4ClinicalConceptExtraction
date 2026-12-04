"""Shared BIO reader, whitespace-normalized span builder, and record alignment utilities."""
import hashlib
import json
import re
from difflib import SequenceMatcher
from pathlib import Path

TAG = re.compile(r'<(/?)([A-Za-z][\w-]*)>')


def compact(s: str) -> str:
    return re.sub(r'\s+', '', s)


def digest(s: str) -> str:
    return hashlib.sha256(s.encode('utf-8')).hexdigest()


def bio_sentence(rows, column: int = 1, wordpiece: bool = False):
    """Decode a single sentence's BIO rows into (whitespace_free_text, [(start, end, entity_type), ...])."""
    text = ''
    spans = []
    active = None
    for row in rows:
        token = row[0][2:] if wordpiece and row[0].startswith('##') else row[0]
        label = row[column]
        prefix, _, kind = label.partition('-')
        if active and (prefix != 'I' or active[2] != kind):
            spans.append((active[0], len(text), active[2]))
            active = None
        if prefix in ('B', 'I') and active is None:
            active = (len(text), 0, kind)
        text += compact(token)
    if active:
        spans.append((active[0], len(text), active[2]))
    if any(a == b for a, b, _ in spans):
        raise ValueError('Empty BIO entity')
    return text, spans


def read_bio(path: Path, columns: int = 2):
    """Read a CoNLL/BIO file separated by blank lines into a list of token-row sentences."""
    path = Path(path)
    sentences = []
    rows = []
    whitespace_o = 0
    for line in path.read_text(encoding='utf-8-sig').splitlines():
        if not line.strip():
            if rows:
                sentences.append(rows)
                rows = []
            continue
        fields = line.split()
        if columns == 2 and fields == ['O'] and line[:1].isspace():
            whitespace_o += 1
            rows.append(['', 'O'])
            continue
        if len(fields) != columns:
            raise ValueError(f'Invalid BIO row in {path}: expected {columns} columns, got {len(fields)}')
        rows.append(fields)
    if rows:
        sentences.append(rows)
    return sentences, whitespace_o


def raw_records(path: Path):
    """Load JSON-lines prediction records ({'answer': ..., 'predict': ...})."""
    path = Path(path)
    return [json.loads(x) for x in path.read_text(encoding='utf-8-sig').splitlines() if x.strip()]


def record_map(canonical_digests, records):
    """Verify monotonic correspondence between canonical test records and observed records."""
    observed = [digest(r['answer']) for r in records]
    if canonical_digests == observed:
        return {i: i for i in range(len(canonical_digests))}
    result = {}
    for op, a, b, c, d in SequenceMatcher(None, canonical_digests, observed, autojunk=False).get_opcodes():
        if op == 'equal':
            result.update({a + i: c + i for i in range(b - a)})
        elif op not in ('delete',):
            raise ValueError('Unverified record correspondence; refuse scoring')
    return result
