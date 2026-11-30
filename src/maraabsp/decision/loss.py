"""Statuses Y = {A, D, I}, actions D = {A, D, H}, loss matrix L[y][d]."""
Y = ("A", "D", "I")
ACTIONS = ("A", "D", "H")
CORRECT = {"A": "A", "D": "D", "I": "H"}


def loss_matrix(c_UA, c_IR, c_UD, c_UE):
    return {"A": {"A": 0, "D": c_IR, "H": c_UE},
            "D": {"A": c_UA, "D": 0, "H": c_UE},
            "I": {"A": c_UA, "D": c_UD, "H": 0}}


def risks(p, L):
    return {d: sum(p[y] * L[y][d] for y in Y) for d in ACTIONS}


def decide(p, L):
    """Action with the lowest expected loss. Ties go to the safer action: H, then D, then A."""
    r = risks(p, L)
    return min(("H", "D", "A"), key=lambda d: r[d])


def decide_argmax(p):
    """Most likely status, mapped to an action. Ignores the loss matrix."""
    return CORRECT[max(Y, key=lambda y: p[y])]
