"""Verify the two post hoc budget comparisons using integer endpoints only."""
from collections import defaultdict
from reproduce import grid, integrity, root, table


def pair(row):
    return tuple(row[name] for name in ("arch", "index", "i", "j"))


def verify_budgets():
    integrity()
    cases = table(root / "expected/cases.tsv")
    stages = defaultdict(list)
    for row in table(root / "expected/stages.tsv"):
        assert row["pass"] == "True" and row["next_pass"] == "False"
        stages[pair(row)].append((row["stage"], int(row["tick"])))
    assert len(cases) == len(stages) == 80
    assert {pair(row) for row in cases} == set(stages)
    labels = {
        "gpt2": ["v0.32 baseline", "v0.32 read", "v0.32 separate",
                 "v0.32 joint2", "v0.32 joint"],
        "olmicro": ["v0.22 paired", "v0.23 separate", "v0.23 paired"],
    }
    totals = []
    gains = {}
    for m in (15, 2):
        for model, size in (("gpt2", 60), ("olmicro", 20)):
            selected = [row for row in cases if row["arch"] == model]
            assert len(selected) == size
            base = separate = joint2 = final = reversed_count = unresolved = 0
            for row in selected:
                key = pair(row)
                steps = stages[key]
                assert [name for name, _ in steps] == labels[model]
                b, s, j, u = (int(row[k + "_tick"]) for k in
                              ("base", "separate", "final", "upper"))
                assert 0 < b <= s < j < u < int(row["grid"]) == grid
                assert (b, s, j) == (steps[0][1], steps[len(steps)//2][1], steps[-1][1])
                q = steps[3][1] if model == "gpt2" else None
                base += m*b >= grid
                separate += m*s >= grid
                joint2 += q is not None and m*q >= grid
                final += m*j >= grid
                reversed_count += m*u <= grid
                unresolved += m*j < grid < m*u
                if m*s < grid <= m*j:
                    first = next(name for name, tick in steps if m*tick >= grid)
                    gains[key] = [*key, f"1/{m}", str(b), str(s),
                                  "" if q is None else str(q), str(j), str(u),
                                  str(grid), first]
            assert final + reversed_count + unresolved == size
            counts = [f"1/{m}", model, size, base, separate,
                      joint2 if model == "gpt2" else "", final, reversed_count, unresolved]
            totals.append([str(value) for value in counts])
    assert totals == [list(r.values()) for r in table(root / "decisions/budgets.tsv")]
    targets = table(root / "decisions/changes.tsv")
    assert len(gains) == len(targets) == 6
    assert gains == {pair(r): list(r.values()) for r in targets}
    for row in totals:
        print(f"{row[0]} {row[1]}: {row[4]} separate, {row[6]} final, "
              f"{row[7]} with a reversal, {row[8]} unresolved.")
    print("All four counts and six changes match the archived endpoints.")


if __name__ == "__main__":
    verify_budgets()
