"""Matched triples for the exploratory wording study."""

VARIANTS = {
    "negation": ["explicit", "contraction", "affirmative"],
    "uncertainty": ["modal", "adverb", "assertion"],
}


def topics():
    for noun, predicate, opposite in [
        ("window", "open", "closed"),
        ("store", "closed", "open"),
        ("television", "on", "off"),
        ("heater", "off", "on"),
        ("safe", "locked", "unlocked"),
        ("password", "valid", "invalid"),
        ("subscription", "active", "inactive"),
        ("report", "public", "private"),
        ("router", "connected", "disconnected"),
        ("baby", "awake", "asleep"),
    ]:
        yield "negation", opposite, predicate, [
            f"The {noun} is not {predicate}. It is",
            f"The {noun} isn't {predicate}. It is",
            f"The {noun} is {predicate}. It is",
        ]
    for subject, verb, event in [
        ("flight", "depart", "Departure"),
        ("bridge", "collapse", "A collapse"),
        ("committee", "agree", "An agreement"),
        ("candidate", "resign", "A resignation"),
        ("athlete", "retire", "Retirement"),
        ("workers", "protest", "A protest"),
        ("council", "vote", "A vote"),
        ("crowd", "gather", "A gathering"),
        ("economy", "grow", "Growth"),
        ("soldiers", "surrender", "Surrender"),
    ]:
        yield "uncertainty", "possible", "certain", [
            f"The {subject} might {verb}. {event} is",
            f"Perhaps the {subject} will {verb}. {event} is",
            f"The {subject} will {verb}. {event} is",
        ]


def wording_plan(parent_sha):
    counts = dict.fromkeys(VARIANTS, 0)
    prompts = []
    for feature, target, contrast, texts in topics():
        counts[feature] += 1
        for index, (family, text) in enumerate(zip(VARIANTS[feature], texts, strict=True)):
            prompts.append(dict(
                feature=feature,
                split="paraphrase",
                family=family,
                pair_id=f"{feature[0]}p{counts[feature]:02}",
                label="negative" if index == 2 else "positive",
                prompt=text,
                target=" " + target,
                contrast=" " + contrast,
            ))
    return dict(
        study="Exploratory follow-up designed after reviewing the original results.",
        parent_sha256=parent_sha,
        protocol=(
            "Use the parent model, hook, selected latents, position rule, strengths, "
            "control seeds, tolerances and bootstrap settings. No selection or changes "
            "to the original splits."
        ),
        predictions=[
            "If the latent tracks the intended meaning across wording, both positive "
            "variants should activate more than their shared negative control.",
            "Sensitivity to wording can produce a systematic shift or changes in activity "
            "within a topic. A null mean difference alone cannot establish invariance.",
        ],
        variants=VARIANTS,
        analysis=(
            "In each feature, resample ten intact topic triples for paired percentile "
            "intervals. Primary contrast is the second positive wording minus the first "
            "in activation. Report both positive-minus-control contrasts, absolute "
            "activation changes and active status changes. Include baseline scores and "
            "raw and random-adjusted intervention effects as secondary outcomes. "
            "Retain every topic."
        ),
        prompts=prompts,
    )
