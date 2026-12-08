from scripts.regrade_nli import aliases, find_flips
from src.schema import Row


def _row(i, ans, golds, correct):
    return Row(id=str(i), dataset="triviaqa", question="Q?", gold_answers=golds, split="test",
               greedy_answer=ans, correct=correct)


def test_aliases_dedupe_and_cap():
    assert aliases(["The Herd", "the herd", "Herd", "A herd of pigs"], 2) == ["Herd", "A herd of pigs"]   # "The Herd" normalizes to "herd"


def test_only_wrong_rows_and_both_directions():
    rows = [
        _row(0, "Lord Melbourne", ["Viscount Melbourne"], 0),   # both directions entail -> flip
        _row(1, "Lyon", ["Paris"], 0),                            # one direction only -> keep
        _row(2, "Paris", ["Paris"], 1),                           # already right -> never sent
        _row(3, "", ["Paris"], 0),                                # empty answer -> skip
    ]

    def fake(pairs):
        out = []
        for p, h in pairs:
            if "Melbourne" in p and "Melbourne" in h:
                out.append(True)
            elif p.endswith("Lyon") and h.endswith("Paris"):
                out.append(True)
            else:
                out.append(False)
        return out

    assert find_flips(rows, fake, batch=3) == {0}
