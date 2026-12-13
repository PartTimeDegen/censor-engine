from enum import IntEnum


class PartState(IntEnum):
    UNPROTECTED = 1
    REVEALED = 2
    PROTECTED = 3


class MergeMethod(IntEnum):
    NONE = 1  # None of the parts
    GROUPS = 2  # Groups (sets)
    PARTS = 3  # By label (eg. Breasts)
    CATEGORIES = 5  # By rough label (eg. Breasts_exposed and Breasts_covered)
    FULL = 6  # Everything? (Honestly forgot lol)
    ALL = 7  # Ditto
