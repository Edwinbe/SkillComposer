"""Memoize immutable document work without changing the evidence selector."""
import functools
import threading

import re


def terms(s):return set(re.findall(r'[a-z][a-z0-9_.+-]{2,}|[\u4e00-\u9fff]',s.lower()))


class EvidenceMemoizer:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer
        # Fast tokenizers can mutate padding/truncation state even on encode.
        # Serialize only tokenization; document selection remains outside CUDA.
        self.tokenizer_lock = threading.Lock()

    @functools.lru_cache(maxsize=32768)
    def length(self, text):
        with self.tokenizer_lock:
            return len(self.tokenizer.encode(text, add_special_tokens=False))

    @functools.lru_cache(maxsize=9000)
    def windows(self, doc):
        return tuple((i, min(i + 1200, len(doc)), doc[i:min(i + 1200, len(doc))].lower())
                     for i in range(0, len(doc), 1100))

    def __call__(self, doc, query, tokenizer):
        assert tokenizer is self.tokenizer
        if self.length(doc) <= 2200:
            return doc, [{'start': 0, 'end': len(doc)}], False
        qt = terms(query)
        ranked = sorted(self.windows(doc),
                        key=lambda ab: (-sum(min(3, ab[2].count(w)) for w in qt), ab[0]))
        chosen = [(0, min(1400, len(doc)))]
        for a, b, _ in ranked:
            if any(a < d and b > c for c, d in chosen):
                continue
            proposal = sorted(chosen + [(a, b)])
            text = '\n\n'.join(doc[c:d] for c, d in proposal)
            if self.length(text) <= 2200:
                chosen = proposal
            if len(chosen) >= 5:
                break
        return ('\n\n'.join(doc[a:b] for a, b in sorted(chosen)),
                [{'start': a, 'end': b} for a, b in sorted(chosen)], True)
