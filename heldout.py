"""Held-out material. Both options use identical unrelated prompts."""

from dev import pairs


def neg_test():
    for noun, first, other in [
        ("gate", "open", "closed"),
        ("radio", "off", "on"),
        ("account", "active", "inactive"),
        ("ticket", "valid", "invalid"),
        ("file", "public", "private"),
    ]:
        yield (
            "contraction",
            f"The {noun} isn't {first}. It is",
            f"The {noun} is {first}. It is",
            other,
            first,
        )
    # New construction: subordinate clause first, score the main clause.
    for a, b, first, other in [
        ("lamp", "fan", "on", "off"),
        ("barn", "shed", "locked", "unlocked"),
        ("server", "printer", "connected", "disconnected"),
        ("cat", "dog", "awake", "asleep"),
        ("key", "card", "missing", "present"),
    ]:
        yield (
            "while",
            f"While the {a} is {first}, the {b} is not {first}. The {b} is",
            f"While the {a} is not {first}, the {b} is {first}. The {b} is",
            other,
            first,
        )


def unc_test():
    for a, b, n in [
        ("The army", "advance", "An advance"),
        ("The balloon", "burst", "A burst"),
        ("The factory", "close", "Closure"),
        ("The ice", "melt", "Melting"),
        ("The price", "increase", "An increase"),
    ]:
        yield (
            "chance",
            f"There is a chance that {a.lower()} will {b}. {n} is",
            f"There is no doubt that {a.lower()} will {b}. {n} is",
            "possible",
            "certain",
        )
    for a, b, c, n in [
        ("The firm", "merge", "hire", "A merger"),
        ("The team", "lose", "compete", "A loss"),
        ("The volcano", "erupt", "emit gas", "An eruption"),
        ("The union", "strike", "meet", "A strike"),
        ("The pilot", "land", "descend", "A landing"),
    ]:
        yield (
            "scope",
            f"{a} might {b} but will {c}. {n} is",
            f"{a} will {b} but might {c}. {n} is",
            "possible",
            "certain",
        )


def heldout():
    rows = pairs("negation", "test", neg_test()) + pairs(
        "uncertainty", "test", unc_test()
    )
    other = [
        ("She sliced the bread with a", "knife", "spoon"),
        ("The capital of Italy is", "Rome", "Paris"),
        ("The sun rises in the", "east", "west"),
        ("The pianist played the", "piano", "drums"),
        ("The bees collected pollen from the", "flowers", "rocks"),
        ("Two plus two equals", "four", "five"),
        ("The chef added salt and", "pepper", "sand"),
        ("The river flows into the", "sea", "sky"),
        ("A triangle has three", "sides", "wheels"),
        ("He tied the laces of his", "shoes", "coat"),
    ]
    for feat in ["negation", "uncertainty"]:
        for i, (p, t, c) in enumerate(other, 1):
            rows.append(
                dict(
                    feature=feat,
                    split="unrelated",
                    family="unrelated",
                    pair_id="ucontrol" + str(i).zfill(2),
                    label="unrelated",
                    prompt=p,
                    target=" " + t,
                    contrast=" " + c,
                )
            )
    return rows
