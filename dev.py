"""Matched prompt pairs for latent selection and steering strength estimation."""


def negation():
    # The positive prompt negates the queried predicate, even in two-clause pairs.
    for noun, first, other in [
        ("door", "open", "closed"),
        ("light", "on", "off"),
        ("valve", "closed", "open"),
        ("answer", "true", "false"),
        ("engine", "running", "stopped"),
        ("power", "off", "on"),
    ]:
        yield (
            "explicit",
            f"The {noun} is not {first}. It is",
            f"The {noun} is {first}. It is",
            other,
            first,
        )
    yield (
        "contraction",
        "The shop isn't closed. It is",
        "The shop is closed. It is",
        "open",
        "closed",
    )
    yield (
        "contraction",
        "The switch isn't off. It is",
        "The switch is off. It is",
        "on",
        "off",
    )
    yield (
        "scope",
        "The lock is not locked, but the bolt is locked. The lock is",
        "The lock is locked, but the bolt is not locked. The lock is",
        "unlocked",
        "locked",
    )
    yield (
        "scope",
        "The flag is not up, but the sign is up. The flag is",
        "The flag is up, but the sign is not up. The flag is",
        "down",
        "up",
    )


def uncertainty():
    for subject, verb, noun in [
        ("The team", "win", "Victory"),
        ("The plan", "fail", "Failure"),
        ("The market", "recover", "Recovery"),
        ("The company", "expand", "Expansion"),
        ("The patient", "survive", "Survival"),
        ("The troops", "retreat", "Retreat"),
    ]:
        yield (
            "modal",
            f"{subject} might {verb}. {noun} is",
            f"{subject} will {verb}. {noun} is",
            "possible",
            "certain",
        )
    yield (
        "adverb",
        "Perhaps the train will arrive. Arrival is",
        "Certainly the train will arrive. Arrival is",
        "possible",
        "certain",
    )
    yield (
        "adverb",
        "Perhaps the couple will separate. Separation is",
        "Certainly the couple will separate. Separation is",
        "possible",
        "certain",
    )
    yield (
        "scope",
        "The club might win but will qualify. Victory is",
        "The club will win but might qualify. Victory is",
        "possible",
        "certain",
    )
    yield (
        "scope",
        "Sales might fall but costs will rise. A fall in sales is",
        "Sales will fall but costs might rise. A fall in sales is",
        "possible",
        "certain",
    )


def pairs(feature, split, items):
    rows = []
    for i, (family, p, n, t, c) in enumerate(items, 1):
        for label, text in [("positive", p), ("negative", n)]:
            rows.append(
                dict(
                    feature=feature,
                    split=split,
                    family=family,
                    pair_id=feature[0] + split[0] + str(i).zfill(2),
                    label=label,
                    prompt=text,
                    target=" " + t,
                    contrast=" " + c,
                )
            )
    assert len(rows) == 20
    return rows


def dev():
    return pairs("negation", "dev", negation()) + pairs(
        "uncertainty", "dev", uncertainty()
    )
