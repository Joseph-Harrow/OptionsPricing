from dataclasses import dataclass

@dataclass(frozen=True)
class MarketData:
    spot: float
    rate: float
    volatility: float
    dividend_yield: float