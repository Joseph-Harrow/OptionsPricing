import numpy as np

from collections.abc import Callable
from .instruments import EuropeanOption
from .markets import MarketData
from .BlackScholes import BlackScholesOption
from scipy import stats
from dataclasses import dataclass, replace

@dataclass(frozen=True)
class Greeks:
    """This class describes the 'Greeks' derivatives terms of European option."""
    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float

#ValueError raised for T=0 or sigma=0 (limiting cases can be taken for some but are unrealistic/meaningless anyway)
def validityCheck(name, bsoption):
    """This function ensures a BlackScholesOption instance input has valid expiry and volatility to calculate Greeks values."""
    if bsoption.T == 0:
        raise ValueError(f"Expiry must be above zero when calculating {name}.")
    if bsoption.sigma == 0:
        raise ValueError(f"Volatility must be above zero when calculating {name}.")

def analyticDelta(bsoption: BlackScholesOption) -> float:
    """This function gives the 'Greeks' delta for a BlackScholesOption instance input."""
    validityCheck("delta",bsoption)
    if bsoption.T == 0:
        raise ValueError("Expiry must be above zero.")
    if bsoption.sigma == 0:
        raise ValueError("Volatility must be above zero.")
    if bsoption.option_type == "call":
        Nd1 = stats.norm.cdf(bsoption.d1)
        return np.exp(-bsoption.q*bsoption.T) * Nd1
    elif bsoption.option_type == "put":
        mNd1 = stats.norm.cdf(-bsoption.d1)
        return -np.exp(-bsoption.q*bsoption.T)*mNd1

def analyticGamma(bsoption: BlackScholesOption) -> float:
    """This function gives the 'Greeks' gamma for a BlackScholesOption instance input."""
    validityCheck("gamma",bsoption)
    phid1 = stats.norm.pdf(bsoption.d1)
    return np.exp(-bsoption.q*bsoption.T) * phid1/(bsoption.S*bsoption.sigma*np.sqrt(bsoption.T))

def analyticVega(bsoption: BlackScholesOption) -> float:
    """This function gives the 'Greeks' vega for a BlackScholesOption instance input."""
    validityCheck("vega",bsoption)
    phid1 = stats.norm.pdf(bsoption.d1)
    return bsoption.S*np.exp(-bsoption.q*bsoption.T)* phid1 * np.sqrt(bsoption.T)

def analyticTheta(bsoption: BlackScholesOption) -> float:
    """This function gives the 'Greeks' theta for a BlackScholesOption instance input."""
    validityCheck("theta",bsoption)
    phid1 = stats.norm.pdf(bsoption.d1)
    if bsoption.option_type == "call":
        Nd1 = stats.norm.cdf(bsoption.d1)
        Nd2 = stats.norm.cdf(bsoption.d2)
        return -bsoption.S*np.exp(-bsoption.q*bsoption.T)* phid1 * bsoption.sigma /(2*np.sqrt(bsoption.T)) -bsoption.r * bsoption.K*np.exp(-bsoption.r*bsoption.T)*Nd2 + bsoption.q*bsoption.S*np.exp(-bsoption.q*bsoption.T)*Nd1
    elif bsoption.option_type == "put":
        mNd1 = stats.norm.cdf(-bsoption.d1)
        mNd2 = stats.norm.cdf(-bsoption.d2)
        return -bsoption.S*np.exp(-bsoption.q*bsoption.T)* phid1 * bsoption.sigma /(2*np.sqrt(bsoption.T)) +bsoption.r * bsoption.K*np.exp(-bsoption.r*bsoption.T)*mNd2 - bsoption.q*bsoption.S*np.exp(-bsoption.q*bsoption.T)*mNd1

def analyticRho(bsoption: BlackScholesOption) -> float:
    """This function gives the 'Greeks' rho for a BlackScholesOption instance input."""
    validityCheck("rho",bsoption)
    if bsoption.option_type == "call":
        Nd2 = stats.norm.cdf(bsoption.d2)
        return bsoption.K*bsoption.T*np.exp(-bsoption.r*bsoption.T)*Nd2
    elif bsoption.option_type == "put":
        mNd2 = stats.norm.cdf(-bsoption.d2)
        return -bsoption.K*bsoption.T*np.exp(-bsoption.r*bsoption.T)*mNd2


def getAnalyticGreeks(option: EuropeanOption,market: MarketData,scaled: bool=False) -> Greeks:
    """This function returns a Greeks object for EuropeanOption instance and MarketData instance inputs. An optional scaling input sets vega and rho to per percentage point (/100), and theta to per calendar day (/365)."""
    bsoption = BlackScholesOption(option,market)
    if scaled==False:
        return Greeks(analyticDelta(bsoption),analyticGamma(bsoption),analyticVega(bsoption),analyticTheta(bsoption),analyticRho(bsoption))
    else:
        return  Greeks(analyticDelta(bsoption),analyticGamma(bsoption),analyticVega(bsoption)/100,analyticTheta(bsoption)/365,analyticRho(bsoption)/100)

def numericalDelta(price: Callable,option: EuropeanOption,market: MarketData, h: float = None)-> float:
    """This function finds the 'Greeks' delta numerically using a price function with EuropeanOption instance and MarketData instance inputs."""
    if h is None:
        h=market.spot*10**(-6)
    plushMarket = replace(market, spot=market.spot + h)
    minushMarket = replace(market, spot=market.spot - h)
    plushPrice = price(option,plushMarket)
    minushPrice = price(option,minushMarket)
    return (plushPrice-minushPrice)/(2*h)

def numericalGamma(price: Callable,option: EuropeanOption,market: MarketData, h: float = None)-> float:
    """This function finds the 'Greeks' Gamma numerically using a price function with EuropeanOption instance and MarketData instance inputs."""
    if h is None:
        h = market.spot*10**(-4)
    plushMarket = replace(market, spot=market.spot + h)
    minushMarket = replace(market, spot=market.spot - h)
    plushPrice = price(option,plushMarket)
    basePrice = price(option,market)
    minushPrice = price(option,minushMarket)
    return (plushPrice-2*basePrice+minushPrice)/(h**2)

def numericalVega(price: Callable,option: EuropeanOption,market: MarketData, h: float = None)-> float:
    """This function finds the 'Greeks' Vega numerically using a price function with EuropeanOption instance and MarketData instance inputs."""
    if h is None:
        #Ensures no bump to negative volatility
        h = min(10**(-5),market.volatility/2)
    plushMarket = replace(market, volatility=market.volatility + h)
    minushMarket = replace(market, volatility=market.volatility - h)
    plushPrice = price(option,plushMarket)
    minushPrice = price(option,minushMarket)
    return (plushPrice-minushPrice)/(2*h)

def numericalRho(price: Callable,option: EuropeanOption,market: MarketData, h: float = None)-> float:
    """This function finds the 'Greeks' Rho numerically using a price function with EuropeanOption instance and MarketData instance inputs."""
    if h is None:
        h = 10**(-5)
    plushMarket = replace(market, rate=market.rate + h)
    minushMarket = replace(market, rate=market.rate - h)
    plushPrice = price(option,plushMarket)
    minushPrice = price(option,minushMarket)
    return (plushPrice-minushPrice)/(2*h)

def numericalTheta(price: Callable,option: EuropeanOption,market: MarketData, h: float = None)-> float:
    """This function finds the 'Greeks' Theta numerically using a price function with EuropeanOption instance and MarketData instance inputs."""
    if h is None:
        h = option.expiry*10**(-5)
    plushOption = replace(option, expiry=option.expiry + h)
    minushOption = replace(option, expiry=option.expiry - h)
    plushPrice = price(plushOption,market)
    minushPrice = price(minushOption,market)
    return -(plushPrice-minushPrice)/(2*h)

def getNumericalGreeks(price:Callable,option: EuropeanOption,market: MarketData,scaled: bool=False) -> Greeks:
    """This function returns a Greeks object with values found numerically by price function for EuropeanOption instance and MarketData instance inputs. An optional scaling input sets vega and rho to per percentage point (/100), and theta to per calendar day (/365)."""
    if scaled==False:
        return Greeks(numericalDelta(price, option, market),numericalGamma(price, option, market),numericalVega(price, option, market),numericalTheta(price, option, market),numericalRho(price, option, market))
    else:
        return Greeks(numericalDelta(price, option, market),numericalGamma(price, option, market),numericalVega(price, option, market)/100,numericalTheta(price, option, market)/365,numericalRho(price, option, market)/100)