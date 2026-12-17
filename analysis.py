"""Recompute paired image-level outcomes and GenEval 2 scores (Python 3.10+)."""
import csv
from collections import defaultdict
from math import comb, exp, log
from pathlib import Path
from statistics import mean

DATA = Path(__file__).parent / "data"


def read_csv(name):
    with (DATA / name).open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def outcomes(label, rows):
    counts = {(i, j): 0 for i in "01" for j in "01"}
    for row in rows:
        counts[row["baseline"], row["final"]] += 1
    fixed, lost = counts["0", "1"], counts["1", "0"]
    before = counts["1", "1"] + lost
    after = before + fixed - lost
    n = len(rows)
    changed = fixed + lost
    tail = sum(comb(changed, i) for i in range(min(fixed, lost) + 1))
    p = min(1, 2 * tail / (2 ** changed))
    print(f"{label}: n={n}, pass={before}/{after}, "
          f"fix={fixed}/{n-before} ({fixed/(n-before):.1%}), "
          f"loss={lost}/{before} ({lost/before:.1%}), "
          f"delta={100*(after-before)/n:.1f} pp, McNemar p={p:.4f}")


def geometric(scores):
    return 0 if 0 in scores else exp(mean(map(log, scores)))


def by_outcome(rows, questions):
    """Additional analysis: pool questions within each image, then prompts within each group."""
    groups = defaultdict(list)
    for row in rows:
        if row["mode"] != "automatic" or row["group"] != "geneval2":
            continue
        scores = questions[row["mode"], row["id"]]
        outcome = row["baseline"], row["final"]
        groups[outcome].append(tuple(geometric(arm) for arm in zip(*scores)))
    assert sum(map(len, groups.values())) == 100
    for outcome, values in sorted(groups.items()):
        before, after = (100 * mean(arm) for arm in zip(*values))
        print(f"GenEval 2 {outcome}: n={len(values)}, GM={before:.2f}/{after:.2f}")


def main():
    pairs = read_csv("pairs.csv")
    questions = defaultdict(list)
    for row in read_csv("questions.csv"):
        key = row["mode"], row["id"]
        assert int(row["question"]) == len(questions[key]) + 1
        scores = float(row["baseline"]), float(row["final"])
        # The evaluator occasionally returns 1 + floating-point roundoff.
        assert all(0 <= x <= 1.00001 for x in scores)
        questions[key].append(scores)
    assert len({(r["mode"], r["id"]) for r in pairs}) == len(pairs) == 300
    assert set(questions) == {(r["mode"], r["id"]) for r in pairs if r["group"] == "geneval2"}
    for mode, group, size, total in [("interactive", "mixed", 50, 477),
                                     ("automatic", "general", 100, 937)]:
        subset = [r for r in pairs if r["mode"] == mode]
        for name in (group, "geneval2"):
            rows = [r for r in subset if r["group"] == name]
            assert len(rows) == size
            outcomes(mode + "/" + name, rows)
        outcomes(mode + "/all", subset)
        batches = [v for k, v in questions.items() if k[0] == mode]
        assert sum(map(len, batches)) == total
        for arm, index in [("baseline", 0), ("final", 1)]:
            # First pool questions within a prompt, then weight all prompts equally.
            scores = [[pair[index] for pair in batch] for batch in batches]
            gm = 100 * mean(map(geometric, scores))
            am = 100 * mean(map(mean, scores))
            print(f"{mode}/{arm}: {total} questions, GM={gm:.2f}, AM={am:.2f}")
    by_outcome(pairs, questions)


if __name__ == "__main__":
    main()
