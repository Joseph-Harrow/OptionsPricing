from dataclasses import dataclass

@dataclass(frozen=True)
class MarketData:
    """This class describes the current market data for an option, including spot, risk-free rate, volatility and dividend yield."""
    spot: float
    rate: float
    volatility: float
    dividend_yield: float = 0

    def __post_init__(self):
            if self.spot<=0:
                raise ValueError("Spot Price must be greater than zero.")
            if self.volatility<0:
                raise ValueError("Volatility must not be below zero.")