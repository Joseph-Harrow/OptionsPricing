from dataclasses import dataclass

@dataclass(frozen=True)
class MarketData:
    spot: float
    rate: float
    volatility: float
    dividend_yield: float

    def __post_init__(self):
            if self.spot<=0:
                raise ValueError("Spot Price must be greater than zero.")
            if self.volatility<0:
                raise ValueError("Volatility must not be below zero.")