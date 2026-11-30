"""Statuses Y = {A, D, I}, actions D = {A, D, H}, loss matrix L[y][d]."""
Y = ("A", "D", "I")
ACTIONS = ("A", "D", "H")
CORRECT = {"A": "A", "D": "D", "I": "H"}


def loss_matrix(c_IR, c_UD, c_UA=None, c_UE=None, c_UA_D=None, c_UA_I=None, c_UE_A=None, c_UE_D=None):
    """c_UA and c_UE are shorthand for c^D_UA = c^I_UA and c^A_UE = c^D_UE."""
    def pick(specific, shared):
        v = shared if specific is None else specific
        if v is None:
            raise ValueError("missing loss cost")
        return v
    return {"A": {"A": 0, "D": c_IR, "H": pick(c_UE_A, c_UE)},
            "D": {"A": pick(c_UA_D, c_UA), "D": 0, "H": pick(c_UE_D, c_UE)},
            "I": {"A": pick(c_UA_I, c_UA), "D": c_UD, "H": 0}}


def approval_threshold(L):
    """Proposition 1: approval minimises the risk only if p(A) is at least this."""
    return 1 - max(L["A"]["H"], L["D"]["H"]) / min(L["D"]["A"], L["I"]["A"])


def risks(p, L):
    return {d: sum(p[y] * L[y][d] for y in Y) for d in ACTIONS}


def decide(p, L):
    """Action with the lowest expected loss. Ties go to the safer action: H, then D, then A."""
    r = risks(p, L)
    return min(("H", "D", "A"), key=lambda d: r[d])


def decide_argmax(p):
    """Most likely status, mapped to an action. Ignores the loss matrix."""
    return CORRECT[max(Y, key=lambda y: p[y])]
