"""What the written steps of a move ask for where the drawing of its family does something else.  The move's own line is put on the
context before the move is drawn (Tpl.pose), and the shared helpers look at it: how far apart the feet stand and how far the toes turn
out, how far the elbows point away from the body in a push-up, how far the trunk leans, how far apart the hands hold the bar.
stance: (distance of the feet in squat stances = shoulder width, toes out in degrees or None); trunk: pitch of the pelvis in a row."""

SHOULDER, WIDER, WIDE = 1.0, 1.25, 1.6

SAID = {
    # feet
    "wide-stance-barbell-squat": dict(stance=(1.65, 34)),
    "goblet-squat": dict(stance=(WIDER, 22)),
    "deep-squat-hold": dict(stance=(WIDER, 24)),
    "landmine-squat": dict(stance=(WIDER, 20)),
    "landmine-squat-to-press": dict(stance=(WIDER, 20)),
    "zercher-squat": dict(stance=(WIDER, 22)),
    "single-arm-overhead-kettlebell-squat": dict(stance=(WIDER, 22)),
    "cable-pull-through": dict(stance=(WIDER, None)),
    "cable-wood-chop": dict(stance=(1.3, None)),
    "cable-wood-chop-low-to-high": dict(stance=(1.3, None)),
    "landmine-rotation": dict(stance=(1.3, None)),
    "kettlebell-sumo-deadlift": dict(stance=(WIDE, 32)),
    "sumo-deadlift": dict(stance=(1.85, 38)),
    "kettlebell-swing": dict(stance=(WIDER, 22)),
    "kettlebell-swing-american": dict(stance=(WIDER, 22)),
    "one-arm-kettlebell-swing": dict(stance=(WIDER, 22)),
    "standing-hip-circles": dict(stance=(WIDER, None)),
    "arm-circles": dict(stance=(SHOULDER, None)),
    "band-good-morning": dict(stance=(SHOULDER, None)),
    "dowel-helicopter": dict(stance=(SHOULDER, None)),
    "dumbbell-side-bend": dict(stance=(SHOULDER, None)),
    "dynamic-chest-stretch": dict(stance=(SHOULDER, None)),
    "standing-overhead-barbell-triceps-extension": dict(stance=(SHOULDER, None)),
    "triceps-stretch": dict(stance=(SHOULDER, None)),
    "wrist-roller": dict(stance=(SHOULDER, None)),
    "squat-side-kick": dict(stance=(SHOULDER, None)),
    # the trunk in a row: "hinge to about 45 degrees" (or a little lower)
    "band-bent-over-row": dict(trunk=46),
    "reverse-grip-barbell-bent-over-row": dict(trunk=46),
    "kettlebell-alternating-row": dict(trunk=46),
    "dumbbell-bent-over-row": dict(trunk=47),
    "smith-machine-bent-over-row": dict(trunk=50),
    "barbell-row": dict(trunk=51),
    "t-bar-row": dict(trunk=44),
    "decline-overhead-weighted-sit-up": dict(rise=99),
    # elbows about 45 degrees from the body
    "push-up": dict(flare=1),
    "knee-push-up": dict(flare=1.5),
    "incline-push-up": dict(flare=2.4),
    "diamond-push-up": dict(flare=-0.2),
}


def of(row):
    return SAID.get((row or {}).get("key") or "", {})
