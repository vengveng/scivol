from enum import Enum, auto, unique


@unique
class Role(Enum):
    MEAN = auto()
    VOLATILITY = auto()
    DENSITY = auto()


CANONICAL_ORDER = [Role.MEAN, Role.VOLATILITY, Role.DENSITY]
