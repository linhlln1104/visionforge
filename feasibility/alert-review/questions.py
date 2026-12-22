"""Round 2: neutral questions about what is visible, and the code that turns answers into a
decision. The model is never told that there is an alert, nor what it claims. No model needed here.
"""

from __future__ import annotations

LETTERS = "ABCDEFGH"
ORDERS = ("given", "reversed")
STYLES = ("direct", "describe")
# the pictures of one input variant, in the order the model gets them
PICTURES = {
    "full": ("full",),
    "late": ("late",),
    "crop": ("crop",),
    "both": ("full", "crop"),
    "frames": ("seq0", "seq1", "seq2", "seq3"),
}
# questions asked only about some kinds of alert
ONLY = {"late": ("fall",)}
INTRO = {
    "full": "The image is one frame of a camera. A thin cyan box marks {subject}.",
    "late": "The image is one frame of a camera. A thin cyan box marks {subject}.",
    "crop": "The image is an enlarged part of a camera frame. {Subject} is in the middle.",
    "both": "The first image is one frame of a camera; a thin cyan box marks {subject}. The second "
            "image is an enlarged view of the marked place.",
    "frames": "The four images show the same place at four successive moments. In the third image "
              "a thin cyan box marks {subject}.",
}
SUBJECT = {"hard_hat": "one person", "vest": "one person", "helmet": "one vehicle with its rider",
           "fall": "one person", "object": "one spot"}
DESCRIBE = {
    "hard_hat": "Describe in one short sentence what the marked person has on the head.",
    "vest": "Describe in one short sentence what the marked person wears on the upper body, with "
            "the colours. Ignore other people.",
    "helmet": "Describe in one short sentence the marked vehicle and what each of its riders has "
              "on the head.",
    "fall": "Describe in one short sentence the posture of the marked person and what the person "
            "is on.",
    "object": "Describe in one short sentence what is at the marked spot and whether a person is "
              "there.",
}
QUESTION = {
    "hard_hat": "What does the marked person have on the head?",
    "vest": "What does the marked person wear on the upper body?",
    "helmet": "Which statement fits the marked vehicle?",
    "fall": "What is the posture of the marked person{when}?",
    "object": "What is at the marked spot{when}?",
}
# kind -> (option text, does this answer contradict the alert?)
OPTIONS: dict[str, tuple[tuple[str, bool], ...]] = {
    "hard_hat": (
        ("a hard hat (hard plastic safety helmet)", True),
        ("a cap, hood or other soft headwear", False),
        ("nothing, the hair or bare head is visible", False),
        ("the head cannot be seen well enough", False),
    ),
    "vest": (
        ("a high-visibility safety vest (bright yellow, lime or orange)", True),
        ("a jacket, suit, shirt or overalls, without a high-visibility vest", False),
        ("the upper body cannot be seen well enough", False),
    ),
    "helmet": (
        ("a motorbike or scooter, and every rider wears a helmet", True),
        ("a motorbike or scooter, and a rider has a bare head or only a cap", False),
        ("not a motorbike or scooter with a rider", True),
        ("the heads of the riders cannot be seen well enough", False),
    ),
    "fall": (
        ("lying on the floor or ground", False),
        ("sitting or kneeling on the floor or ground", False),
        ("lying on a bed or sofa", True),
        ("sitting on a chair, sofa or bed", True),
        ("bending over or crouching, on the feet", True),
        ("standing or walking upright", True),
        ("nobody is at the marked place", True),
        ("the person cannot be seen well enough", False),
    ),
    "object": (
        ("a bag, box, suitcase or other item, with nobody touching it", False),
        ("an item that a person is holding, wearing or using", True),
        ("a person or a part of a person, no separate item", True),
        ("only empty floor, wall, furniture or light and shadow", True),
        ("it cannot be seen well enough", False),
    ),
}


def options(kind: str, order: str) -> list[tuple[str, bool]]:
    """The options of ``kind`` as shown: as written above, or in the opposite order."""
    found = list(OPTIONS[kind])
    return found[::-1] if order == "reversed" else found


def intro(kind: str, variant: str) -> str:
    subject = SUBJECT[kind]
    return INTRO[variant].format(subject=subject, Subject=subject.capitalize())


def question(kind: str, variant: str, order: str) -> str:
    """The multiple-choice question; ``frames`` asks about the third picture."""
    when = " in the third image" if variant == "frames" else ""
    lines = [f"{LETTERS[i]}. {text}" for i, (text, _) in enumerate(options(kind, order))]
    return (QUESTION[kind].format(when=when) + "\n" + "\n".join(lines)
            + "\nAnswer with the letter of the best option only.")


def contradicted(kind: str, order: str, probabilities: list[float]) -> tuple[bool, float]:
    """Whether the likeliest option contradicts the alert, and the total probability of the
    options that do."""
    shown = options(kind, order)
    best = max(range(len(shown)), key=probabilities.__getitem__)
    return shown[best][1], sum(p for p, (_, no) in zip(probabilities, shown, strict=True) if no)


def dismiss(answers: list[tuple[bool, float]], least: float) -> bool:
    """Dismiss only if every option order gives a contradicting answer and the mean probability
    of a contradiction is at least ``least``. Everything else keeps the alarm."""
    return (all(no for no, _ in answers)
            and sum(p for _, p in answers) / len(answers) >= least)
