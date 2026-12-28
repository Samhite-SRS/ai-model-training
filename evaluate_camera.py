"""Replay test photos through the same quality checks as the camera."""
from collections import Counter
from camera import Analyzer, decode
from eyewear import records

if __name__ == '__main__':
    app = Analyzer()
    counts = Counter()
    reasons = Counter()
    for path, target, split in records():
        if split != 'test':
            continue
        result = app.analyze(decode(path.read_bytes()))
        key = (target, result['label'])
        counts[key] += 1
        if counts[key] == 1:
            print(key, path.name)
        if result['label'] == 'review':
            reasons[result['reason']] += 1
    print(counts, reasons)
