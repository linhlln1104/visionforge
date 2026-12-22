"""The questions put to the model, and the reading of its answers. No model needed here."""

from __future__ import annotations

import re

VERDICTS = ("real", "false", "unsure")
# the pictures of one input variant, in the order the model gets them
PICTURES = {
    "full": ("full",),
    "crop": ("full", "crop"),
    "frames": ("seq0", "seq1", "seq2", "seq3"),
    "overlay": ("overlay",),
}
INTRO = {
    "full": "The image is one camera frame. The thin cyan box marks the subject of the alert.",
    "crop": "The first image is one camera frame; the thin cyan box marks the subject of the "
            "alert. The second image is an enlarged crop of that subject.",
    "frames": "The four images are crops of the same camera view at successive moments; the "
              "third one is the moment of the alert, with the subject in a thin cyan box.",
    "overlay": "The image is the alert's snapshot from the camera system. The red box marks the "
               "subject of the alert.",
}
# wording name -> template; {intro} and {claim} are filled in
TEMPLATES = {
    "base": (
        "{intro}\n\nA camera system raised this alert: \"{claim}\"\n"
        "Check the alert against what you can see. Start your answer with exactly one of these: "
        "real, false alarm, unsure. Then give one short reason.\n"
        "- real: the alert's statement is true\n"
        "- false alarm: you can see the statement is not true\n"
        "- unsure: the picture does not show enough to tell"
    ),
    "swapped": (
        "{intro}\n\nA camera system raised this alert: \"{claim}\"\n"
        "Check the alert against what you can see. Start your answer with exactly one of these: "
        "false alarm, unsure, real. Then give one short reason.\n"
        "- false alarm: you can see the statement is not true\n"
        "- unsure: the picture does not show enough to tell\n"
        "- real: the alert's statement is true"
    ),
    "reworded": (
        "{intro}\n\nYou review alerts before they reach a security guard. The statement to "
        "verify is: \"{claim}\"\n"
        "Look carefully at the marked subject. If the statement holds, answer real. If it is "
        "clearly wrong, answer false alarm. If you cannot tell, answer unsure. "
        "Put that answer first, followed by a one-sentence reason."
    ),
}


def question(variant: str, wording: str, claim: str) -> str:
    """The text that goes with the pictures of ``variant``."""
    if variant == "overlay":
        claim = (claim.replace("the marked motorbike", "the motorbike in the red box")
                 .replace("the marked box", "the red box"))
    return TEMPLATES[wording].format(intro=INTRO[variant], claim=claim)


def parse(answer: str) -> str:
    """``real``, ``false``, ``unsure`` or ``unparsed``: the verdict the answer starts with."""
    text = re.sub(r"^[\s\*\"'#>\-]*(verdict|answer)?[\s:\*\"']*", "", answer.strip().lower())
    for verdict, pattern in (("false", r"false([ _-]alarm)?\b"), ("real", r"real\b"),
                             ("unsure", r"unsure\b")):
        if re.match(pattern, text):
            return verdict
    return "unparsed"
