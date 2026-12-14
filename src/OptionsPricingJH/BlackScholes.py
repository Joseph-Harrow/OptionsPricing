import numpy as np
from scipy import stats

from .instruments import EuropeanOption
from .markets import MarketData

class BlackScholesOption:
    """This class combines a EuropeanOption instance and MarketData instance, calculating d1 and d2 parameters if possible."""
    def __init__(self,option,market):
        self.S = market.spot
        self.K = option.strike
        self.T = option.expiry
        self.r = market.rate
        self.sigma = market.volatility
        self.q = market.dividend_yield
        self.option_type = option.option_type

        if self.T > 0 and self.sigma > 0:
            self.d1 = (np.log(self.S/self.K)  + (self.r - self.q + (self.sigma**2)/2)*self.T)/(self.sigma*np.sqrt(self.T))
            self.d2 = self.d1 - self.sigma*np.sqrt(self.T)

def getCall(bsoption: BlackScholesOption) -> float:
    """This function gives the call price for a BlackScholesOption instance input."""
    if bsoption.T <= 0:
        return max(bsoption.S - bsoption.K, 0)
    elif bsoption.sigma <= 0:
        return max(bsoption.S*np.exp(-bsoption.q*bsoption.T)-bsoption.K*np.exp(-bsoption.r*bsoption.T),0)
    else:
        Nd1 = stats.norm.cdf(bsoption.d1)
        Nd2 = stats.norm.cdf(bsoption.d2)
        Call = bsoption.S*np.exp(-bsoption.q*bsoption.T) * Nd1 - bsoption.K*np.exp(-bsoption.r*bsoption.T)*Nd2
        return Call


def getPut(bsoption: BlackScholesOption) -> float:
    """This function gives the put price for a BlackScholesOption instance input."""
    if bsoption.T <= 0:
        return max(bsoption.K - bsoption.S, 0)
    elif bsoption.sigma <= 0:
        return max(bsoption.K*np.exp(-bsoption.r*bsoption.T)-bsoption.S*np.exp(-bsoption.q*bsoption.T),0)
    else:
        mNd1 = stats.norm.cdf(-bsoption.d1)
        mNd2 = stats.norm.cdf(-bsoption.d2)
        Put = bsoption.K * np.exp(-bsoption.r*bsoption.T)*mNd2-bsoption.S*np.exp(-bsoption.q*bsoption.T)*mNd1
        return Put

def PutCallParityCheck(option: EuropeanOption,market: MarketData) -> bool:
    """This function checks the put-call parity for inputs of a EuropeanOption instance and MarketData instance."""
    bsoption = BlackScholesOption(option,market)
    parity = round(bsoption.S*np.exp(-bsoption.q*bsoption.T) - bsoption.K*np.exp(-bsoption.r*bsoption.T),7)
    return parity==round(getCall(bsoption)-getPut(bsoption),7)

def price(option: EuropeanOption,market: MarketData) -> float:
    """This function gives the call or put price for inputs of a EuropeanOption instance and MarketData instance."""
    bsoption = BlackScholesOption(option,market)
    type = option.option_type
    if type=="call":
        return getCall(bsoption)
    elif type=="put":
        return getPut(bsoption)
