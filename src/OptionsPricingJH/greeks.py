import numpy as np

from .instruments import EuropeanOption
from .markets import MarketData
from .BlackScholes import BlackScholesOption
from scipy import stats
from dataclasses import dataclass

@dataclass(frozen=True)
class Greeks:
    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float

def analyticDelta(bsoption):
    if bsoption.option_type == "call":
        Nd1 = stats.norm.cdf(bsoption.d1)
        return np.exp(-bsoption.q*bsoption.T) * Nd1
    elif bsoption.option_type == "put":
        mNd1 = stats.norm.cdf(-bsoption.d1)
        mNd2 = stats.norm.cdf(-bsoption.d2)
        return -np.exp(-bsoption.q*bsoption.T)*mNd1

def analyticGamma(bsoption):
    phid1 = stats.norm.pdf(bsoption.d1)
    return np.exp(-bsoption.q*bsoption.T) * phid1/(bsoption.S*bsoption.sigma*np.sqrt(bsoption.T))

def analyticVega(bsoption):
    phid1 = stats.norm.pdf(bsoption.d1)
    return bsoption.S*np.exp(-bsoption.q*bsoption.T)* phid1 * np.sqrt(bsoption.T)

def analyticTheta(bsoption):
    phid1 = stats.norm.pdf(bsoption.d1)
    if bsoption.option_type == "call":
        Nd1 = stats.norm.cdf(bsoption.d1)
        Nd2 = stats.norm.cdf(bsoption.d2)
        return -bsoption.S*np.exp(-bsoption.q*bsoption.T)* phid1 * bsoption.sigma /(2*np.sqrt(bsoption.T)) -bsoption.r * bsoption.K*np.exp(-bsoption.r*bsoption.T)*Nd2 + bsoption.q*bsoption.S*np.exp(-bsoption.q*bsoption.T)*Nd1
    elif bsoption.option_type == "put":
        mNd1 = stats.norm.cdf(-bsoption.d1)
        mNd2 = stats.norm.cdf(-bsoption.d2)
        return -bsoption.S*np.exp(-bsoption.q*bsoption.T)* phid1 * bsoption.sigma /(2*np.sqrt(bsoption.T)) +bsoption.r * bsoption.K*np.exp(-bsoption.r*bsoption.T)*mNd2 - bsoption.q*bsoption.S*np.exp(-bsoption.q*bsoption.T)*mNd1

def analyticRho(bsoption):
    if bsoption.option_type == "call":
        Nd2 = stats.norm.cdf(bsoption.d2)
        return bsoption.K*bsoption.T*np.exp(-bsoption.r*bsoption.T)*Nd2
    elif bsoption.option_type == "put":
        mNd2 = stats.norm.cdf(-bsoption.d2)
        return -bsoption.K*bsoption.T*np.exp(-bsoption.r*bsoption.T)*mNd2


def getGreeks(option,market):
    bsoption = BlackScholesOption(option,market)
    return Greeks(analyticDelta(bsoption),analyticGamma(bsoption),analyticVega(bsoption),analyticTheta(bsoption),analyticRho(bsoption))