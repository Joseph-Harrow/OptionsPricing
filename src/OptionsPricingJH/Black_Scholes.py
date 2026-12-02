import math
import numpy as np
from scipy import special

from .instruments import EuropeanOption
from .markets import MarketData

def retrieveKT(option):
    return option.strike, option.expiry

def retrieveSrSigma(market):
    return market.spot, market.rate, market.volatility

def getd1(option, market):
    S, r, sigma = retrieveSrSigma(market)
    K, T = retrieveKT(option)
    d1 = np.log(S/K)  + (r + (sigma**2)/2)/(sigma*np.sqrt(T))
    return d1

def getd2(option, market):
    d1 = getd1(option,market)
    sigma = market.volatility
    T = option.expiry
    d2 = d1 - sigma*np.sqrt(T)
    return d2

def getCall(option, market):
    K, T = retrieveKT(option)
    S, r, sigma = retrieveSrSigma(market)
    if T <= 0:
        return max(S - K, 0)
    elif sigma <= 0:
        return max(S-K*np.exp(-r*T),0)
    else:
        d1 = getd1(option,market)
        d2 = getd2(option,market)
        Nd1 = 0.5 * (1 + special.erf(d1/np.sqrt(2))) 
        Nd2 = 0.5 * (1 + special.erf(d2/np.sqrt(2)))
        Call = S * Nd1 - K*np.exp(-r*T)*Nd2
        return Call


def getPut(option, market):
    S, r, sigma = retrieveSrSigma(market)
    K, T = retrieveKT(option)
    if T <= 0:
        return max(K - S, 0)
    elif sigma <= 0:
        return max(K*np.exp(-r*T)-S,0)
    else:
        d1 = getd1(option,market)
        d2 = getd2(option,market)
        mNd1 = 0.5 * (1 + special.erf(-d1/np.sqrt(2))) 
        mNd2 = 0.5 * (1 + special.erf(-d2/np.sqrt(2)))
        Put = K * np.exp(-r*T)*mNd2-S*mNd1
        return Put

def PutCallParityCheck(option, market):
    S, r, sigma = retrieveSrSigma(market)
    K, T = retrieveKT(option)
    parity = S - K*np.exp(-r*T)
    return parity==getCall(option, market)-getPut(option, market)

def price(option, market):
    type = option.option_type
    if type=="call":
        return getCall(option,market)
    elif type=="put":
        return getPut(option,market)

# test_european_put = EuropeanOption(100,1,"put")
# test_european_call = EuropeanOption(100,1,"call")
# test_market = MarketData(100,0.05,0.2,1)
# #print(getd1(test_european,test_market))
# #print(getd2(test_european,test_market))
# print(price(test_european_put,test_market))
# print(price(test_european_call,test_market))
# print(PutCallParityCheck(test_european_put,test_market))