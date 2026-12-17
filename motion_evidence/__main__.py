from .audit import report
from .evidence import Frame, raised_wrist_candidates


def demo():
    print("\nSynthetic example | both wrists above the shoulders")
    for source in ("observed", "predicted"):
        frames = [
            Frame(0.0, (80, 80), (125, 132), (210, 212), "observed"),
            Frame(0.4, (80, 79), (50, 48), (210, 212), source),
            Frame(0.8, (78, 80), (120, 129), (210, 212), "observed"),
        ]
        hits = raised_wrist_candidates(frames)
        outcome = f"review frame at {hits[0]:.1f} s" if hits else "insufficient visual support"
        print(f"  Peak {source:<10} {outcome}")


if __name__ == "__main__":
    report()
    demo()
