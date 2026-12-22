"""What the second look asks and how the answers decide. No model and no video here.

The vision-language model is never told that there is an alert, nor what it claims: it answers a
neutral multiple-choice question about what is visible. The code then knows which answers clear
the alert (contradict it). An alert is set aside only when **every** answer clears it; any other
answer, a doubt or a failure keeps it.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

FALL, HARD_HAT, VEST = "fall", "hard_hat", "vest"
KINDS = (FALL, HARD_HAT, VEST)
KEPT, SET_ASIDE = "kept", "set aside"
LETTERS = "ABCDEFGH"
ORDERS = ("given", "reversed")

# The pictures ("views") an alert can be shown in.
NOW, LATER, ALONE = "now", "later", "alone"

INTRO = "The image is one frame of a camera. A thin cyan box marks one person."
QUESTION = {
    HARD_HAT: "What does the marked person have on the head?",
    VEST: "What does the marked person wear on the upper body?",
    FALL: "What is the posture of the marked person?",
}
KIND_TEXT = {FALL: "fall", HARD_HAT: "no hard hat", VEST: "no safety vest"}


@dataclass(frozen=True)
class Option:
    """One answer: the text the model sees, a short form for people, and whether seeing this
    means the alert is not true."""

    text: str
    short: str
    clears: bool


OPTIONS: dict[str, tuple[Option, ...]] = {
    HARD_HAT: (
        Option("a hard hat (hard plastic safety helmet)", "hard hat", True),
        Option("a cap, hood or other soft headwear", "soft headwear", False),
        Option("nothing, the hair or bare head is visible", "bare head", False),
        Option("the head cannot be seen well enough", "head not clear", False),
    ),
    VEST: (
        Option("a high-visibility safety vest (bright yellow, lime or orange)", "hi-vis vest",
               True),
        Option("a jacket, suit, shirt or overalls, without a high-visibility vest",
               "clothes without vest", False),
        Option("the upper body cannot be seen well enough", "body not clear", False),
    ),
    FALL: (
        Option("lying on the floor or ground", "lying on the floor", False),
        Option("sitting or kneeling on the floor or ground", "sitting on the floor", False),
        # Collapsing onto a bed is a fall too, and a picture does not tell it from going to bed.
        Option("lying on a bed or sofa", "lying on a bed", False),
        Option("sitting on a chair, sofa or bed", "sitting on a seat", True),
        Option("bending over or crouching, on the feet", "bending, on the feet", True),
        Option("standing or walking upright", "standing", True),
        Option("nobody is at the marked place", "nobody there", True),
        Option("the person cannot be seen well enough", "person not clear", False),
    ),
}


def options(kind: str, order: str) -> list[Option]:
    """The options as shown to the model: as written above, or in the opposite order."""
    shown = list(OPTIONS[kind])
    return shown[::-1] if order == "reversed" else shown


def question(kind: str, order: str) -> str:
    """The whole text that goes with one picture."""
    lines = [f"{LETTERS[i]}. {option.text}" for i, option in enumerate(options(kind, order))]
    return "\n".join([f"{INTRO}\n", QUESTION[kind], *lines,
                      "Answer with the letter of the best option only."])


@dataclass(frozen=True)
class Limits:
    """How sure an answer must be to count against an alert."""

    min_certainty: float = 0.9
    min_letter_mass: float = 0.5


@dataclass(frozen=True)
class Answer:
    """What the model saw in one view for one order of the options."""

    view: str
    order: str
    option: Option
    probability: float
    """Of the chosen option, among the options."""
    cleared: float
    """Of all the options that clear the alert together: "bending" and "standing" may share it,
    the person has not fallen either way."""
    letter_mass: float
    """How much of the model's next-word probability went to the option letters at all."""

    def clears(self, limits: Limits) -> bool:
        return (self.option.clears and self.cleared >= limits.min_certainty
                and self.letter_mass >= limits.min_letter_mass)


def read_answer(kind: str, view: str, order: str, probabilities: list[float],
                letter_mass: float) -> Answer:
    shown = options(kind, order)
    if len(probabilities) != len(shown):
        raise ValueError(f"{len(probabilities)} probabilities for {len(shown)} options")
    best = max(range(len(shown)), key=probabilities.__getitem__)
    cleared = sum(p for p, option in zip(probabilities, shown, strict=True) if option.clears)
    return Answer(view, order, shown[best], float(probabilities[best]), float(cleared),
                  float(letter_mass))


@dataclass(frozen=True)
class Verdict:
    decision: str
    reason: str
    reviewed: bool = True
    """False when the alert was kept without a usable answer (an error, no time, two people in
    the box)."""

    @property
    def kept(self) -> bool:
        return self.decision == KEPT


@dataclass
class Case:
    """One alert under review: which views it still needs and what has been answered."""

    number: int
    kind: str
    frame: int
    box: tuple[float, float, float, float]
    due: int | None = None
    """Frame of the later view; ``None`` when this kind of alert needs none."""
    answers: list[Answer] = field(default_factory=list)
    verdict: Verdict | None = None
    decided_frame: int | None = None

    def add(self, answers: list[Answer], *, final: bool, limits: Limits) -> None:
        """Take in the answers for one round of views. One answer that does not clear the alert
        keeps it at once; when nothing is left to look at (``final``) it is set aside."""
        self.answers += answers
        for answer in answers:
            if not answer.clears(limits):
                unsure = "not sure: " if answer.option.clears else ""
                self.verdict = Verdict(KEPT, unsure + answer.option.short)
                return
        if final:
            if not self.answers:
                self.verdict = Verdict(KEPT, "no answer", reviewed=False)
                return
            seen = list(dict.fromkeys(a.option.short for a in self.answers))
            self.verdict = Verdict(SET_ASIDE, ", then ".join(seen))

    def give_up(self, reason: str) -> None:
        """Whatever goes wrong, the alert stays."""
        self.verdict = Verdict(KEPT, reason, reviewed=False)


# --------------------------------------------------------------------------- whose vest is it?


@dataclass(frozen=True)
class Neighbours:
    share: float
    """Part of the alert's box covered by other people."""
    own_iou: float
    """How well the best-matching person fits the box."""
    others: np.ndarray | None
    """Mask of the other people (not of the marked one)."""


def box_iou(a: np.ndarray, b: np.ndarray) -> float:
    w, h = min(a[2], b[2]) - max(a[0], b[0]), min(a[3], b[3]) - max(a[1], b[1])
    inter = max(0.0, float(w)) * max(0.0, float(h))
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / float(union) if union > 0 else 0.0


def neighbours(box: tuple[float, float, float, float], boxes: np.ndarray,
               masks: np.ndarray | None) -> Neighbours:
    """Who else is in ``box``, given every person found in the frame."""
    if masks is None or len(boxes) == 0:
        return Neighbours(0.0, 0.0, None)
    ious = [box_iou(np.asarray(box, float), other) for other in boxes]
    own = int(np.argmax(ious))
    others = np.zeros(masks.shape[1:], dtype=bool)
    for row in range(len(masks)):
        if row != own:
            others |= masks[row]
    others &= ~masks[own]
    height, width = others.shape
    x0, y0 = max(0, int(box[0])), max(0, int(box[1]))
    x1, y1 = min(width, int(box[2])), min(height, int(box[3]))
    if x1 <= x0 or y1 <= y0:
        return Neighbours(0.0, ious[own], others)
    return Neighbours(float(others[y0:y1, x0:x1].mean()), ious[own], others)
