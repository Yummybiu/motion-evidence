"""Compute paired diagnostics from two saved multiple-choice runs."""
import numpy as np


def require_same_frames(reference, candidate):
    """Check the model inputs after sampling, decoding and preprocessing.

    Each mapping contains arrays named pixels, source_indices and timestamps.
    The same frame count alone cannot rule out a shift in sampling.
    """
    for name in ("source_indices", "timestamps", "pixels"):
        a, b = np.asarray(reference[name]), np.asarray(candidate[name])
        if a.dtype != b.dtype or a.size == 0 or not np.array_equal(a, b):
            raise ValueError(f"Unmatched video input: {name}")


def _index(rows):
    out = {}
    for row in rows:
        key = row["key"]
        if key in out:
            raise ValueError("Duplicate predictions for a question")
        opts = tuple(row["options"])
        p = np.asarray(row["option_probabilities"], dtype=float)
        if len(set(opts)) != len(opts) or len(opts) < 2 or p.shape != (len(opts),):
            raise ValueError("Provide one probability per distinct option")
        if not ((p >= 0) & (p <= 1)).all() or abs(p.sum() - 1) > 1e-5:
            raise ValueError("Expected probabilities normalized over the options")
        out[key] = (opts, p)
    return out


def compare_options(real, control, gold):
    """Pair by question key and score top-1 responses with stable option order.

    Positive net_correct means that real pose gave more correct answers.
    All inputs must already be restricted to the same evaluation group.
    """
    a, b = _index(real), _index(control)
    if not gold or a.keys() != b.keys() or a.keys() != gold.keys():
        raise ValueError("Expected identical nonempty question sets")
    flips = improved = harmed = real_hits = other_hits = 0
    tv = []
    for key, answer in gold.items():
        opts, p = a[key]
        other, q = b[key]
        if opts != other or answer not in opts:
            raise ValueError("Mismatched option order or missing correct option")
        rp, rq = opts[p.argmax()], opts[q.argmax()]
        flips += int(rp != rq)
        real_hits += int(rp == answer)
        other_hits += int(rq == answer)
        improved += int(rp == answer and rq != answer)
        harmed += int(rp != answer and rq == answer)
        tv.append(float(np.abs(p - q).sum() / 2))
    return dict(n=len(tv), real_correct=real_hits, control_correct=other_hits,
                improved=improved, harmed=harmed, net_correct=improved - harmed,
                flips=flips, mean_tv=float(np.mean(tv)), tv=tv)
