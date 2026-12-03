import math
import numpy as np
from scipy import special

from .instruments import EuropeanOption
from .markets import MarketData

class BlackScholesOption:
    def __init__(self,option,market):
        self.S = market.spot
        self.K = option.strike
        self.T = option.expiry
        self.r = market.rate
        self.sigma = market.volatility
        self.q = market.dividend_yield
        self.option_type = option.option_type

        self.d1 = (np.log(self.S/self.K)  + (self.r - self.q + (self.sigma**2)/2)*self.T)/(self.sigma*np.sqrt(self.T))
        self.d2 = self.d1 - self.sigma*np.sqrt(self.T)

def getCall(bsoption):
    if bsoption.T <= 0:
        return max(bsoption.S - bsoption.K, 0)
    elif bsoption.sigma <= 0:
        return max(bsoption.S-bsoption.K*np.exp(-bsoption.r*bsoption.T),0)
    else:
        Nd1 = 0.5 * (1 + special.erf(bsoption.d1/np.sqrt(2))) 
        Nd2 = 0.5 * (1 + special.erf(bsoption.d2/np.sqrt(2)))
        Call = bsoption.S*np.exp(-bsoption.q*bsoption.T) * Nd1 - bsoption.K*np.exp(-bsoption.r*bsoption.T)*Nd2
        return Call


def getPut(bsoption):
    if bsoption.T <= 0:
        return max(bsoption.K - bsoption.S, 0)
    elif bsoption.sigma <= 0:
        return max(bsoption.K*np.exp(-bsoption.r*bsoption.T)-bsoption.S,0)
    else:
        mNd1 = 0.5 * (1 + special.erf(-bsoption.d1/np.sqrt(2))) 
        mNd2 = 0.5 * (1 + special.erf(-bsoption.d2/np.sqrt(2)))
        Put = bsoption.K * np.exp(-bsoption.r*bsoption.T)*mNd2-bsoption.S*np.exp(-bsoption.q*bsoption.T)*mNd1
        return Put

def PutCallParityCheck(option,market):
    bsoption = BlackScholesOption(option,market)
    parity = round(bsoption.S*np.exp(-bsoption.q*bsoption.T) - bsoption.K*np.exp(-bsoption.r*bsoption.T),7)
    return parity==round(getCall(bsoption)-getPut(bsoption),7)

def price(option, market):
    bsoption = BlackScholesOption(option,market)
    type = option.option_type
    if type=="call":
        return getCall(bsoption)
    elif type=="put":
        return getPut(bsoption)
