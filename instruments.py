from dataclasses import dataclass

@dataclass(frozen=True)
class EuropeanOption:
    strike: float
    expiry: float
    option_type: str



