from OptionsPricingJH import instruments, markets, BlackScholes, greeks
import unittest
import math
import numpy as np
EuropeanOption = instruments.EuropeanOption
BlackScholesOption = BlackScholes.BlackScholesOption
MarketData = markets.MarketData
Greeks = greeks.Greeks


#Function to get the floor value to account for noise in computer calculation
def NoiseFloor(greek,inputs):
    strike,expiry,type,spot,rate,vol,q = inputs
    eps = np.finfo(float).eps
    hValues = {'delta':spot*10**(-6) , "gamma" : spot*10**(-4), "vega": min(10**(-5),vol/2), "theta": expiry*10**(-5), "rho":10**(-5)}
   
    if greek == "gamma":
        Vprice = BlackScholes.price(EuropeanOption(strike,expiry,type),MarketData(spot,rate,vol,q))
        Vplus = BlackScholes.price(EuropeanOption(strike,expiry,type),MarketData(spot+hValues[greek],rate,vol,q))
        Vminus = BlackScholes.price(EuropeanOption(strike,expiry,type),MarketData(spot-hValues[greek],rate,vol,q))
        #Noise comes from all three V evaluations, and at a point where the centre price is tiny, a neighbouring one might not be.
        #The other terms are included as price may be the difference of two large terms, where error may arise in either
        mag = max(abs(Vminus), abs(Vprice), abs(Vplus), spot * np.exp(-q * expiry), strike * np.exp(-rate * expiry))
        # 50 is a safety factor for several ulps of price error
        return  50 * eps *  mag / hValues[greek]**2  
    elif greek == "delta":
        Vplus = BlackScholes.price(EuropeanOption(strike,expiry,type),MarketData(spot+hValues[greek],rate,vol,q))
        Vminus = BlackScholes.price(EuropeanOption(strike,expiry,type),MarketData(spot-hValues[greek],rate,vol,q))
    elif greek == "vega":  
        Vplus = BlackScholes.price(EuropeanOption(strike,expiry,type),MarketData(spot,rate,vol+hValues[greek],q))
        Vminus = BlackScholes.price(EuropeanOption(strike,expiry,type),MarketData(spot,rate,vol-hValues[greek],q))
    elif greek == "rho":
        Vplus = BlackScholes.price(EuropeanOption(strike,expiry,type),MarketData(spot,rate+hValues[greek],vol,q))
        Vminus = BlackScholes.price(EuropeanOption(strike,expiry,type),MarketData(spot,rate-hValues[greek],vol,q))
    elif greek == "theta":
        Vplus = BlackScholes.price(EuropeanOption(strike,expiry+hValues[greek],type),MarketData(spot,rate,vol,q))
        Vminus = BlackScholes.price(EuropeanOption(strike,expiry-hValues[greek],type),MarketData(spot,rate,vol,q))
    #Noise comes from both V evaluations, and at a point where the centre price is tiny, a neighbouring one might not be.
    #The other terms are included as price may be the difference of two large terms, where error may arise in either
    mag = max(abs(Vminus), abs(Vplus), spot * np.exp(-q * expiry), strike * np.exp(-rate * expiry))
    # 50 is a safety factor for several ulps of price error
    return  50 * eps *  mag / (2*hValues[greek]) 


class GreeksTests(unittest.TestCase):
    def __init__(self, methodName = "runTest"):
        super().__init__(methodName)
        self.test_european_puts = [EuropeanOption(100,1,"put"),EuropeanOption(40,0.5,"put")]
        self.test_european_calls = [EuropeanOption(100,1,"call"),EuropeanOption(40,0.5,"call")]
        self.test_markets = [MarketData(100,0.05,0.2),MarketData(42,0.1,0.2)]

    #Test hard-coded examples for Call
    def testStaticCaseCall(self):
         expected_values = [[0.6368,0.7791],[0.0188,0.0500],[37.5240,8.8134],[-6.4140,-4.5591],[53.2325,13.9820]]
         for i in range(len(self.test_european_calls)):
            with self.subTest():
                testgreeks = greeks.getAnalyticGreeks(self.test_european_calls[i],self.test_markets[i])
                self.assertAlmostEqual(round(testgreeks.delta,4), expected_values[0][i])
                self.assertAlmostEqual(round(testgreeks.gamma,4), expected_values[1][i])
                self.assertAlmostEqual(round(testgreeks.vega,4), expected_values[2][i])
                self.assertAlmostEqual(round(testgreeks.theta,4), expected_values[3][i])
                self.assertAlmostEqual(round(testgreeks.rho,4), expected_values[4][i])

    #Test hard-coded examples for Put
    def testStaticCasePut(self):
         expected_values = [[-0.3632,-0.2209],[0.0188,0.0500],[37.5240,8.8134],[-1.6579,-0.7542],[-41.8905,-5.0425]]
         for i in range(len(self.test_european_puts)):
            with self.subTest():
                testgreeks = greeks.getAnalyticGreeks(self.test_european_puts[i],self.test_markets[i])
                self.assertAlmostEqual(round(testgreeks.delta,4), expected_values[0][i])
                self.assertAlmostEqual(round(testgreeks.gamma,4), expected_values[1][i])
                self.assertAlmostEqual(round(testgreeks.vega,4), expected_values[2][i])
                self.assertAlmostEqual(round(testgreeks.theta,4), expected_values[3][i])
                self.assertAlmostEqual(round(testgreeks.rho,4), expected_values[4][i])

    #Test delta parity for a wide range of inputs
    def testDeltaParity(self):
        for strike in range(10,101,25):
            for spot in range(10,101,25):
                for e in range(5,46,10):
                    expiry = e/10
                    for r in range(5,36,10):
                        rate = r/100
                        for v in range(10,31,10):
                            vol = v/100
                            for div in range(0,3):
                                q=div/100
                                with self.subTest():
                                    calldelta = greeks.analyticDelta(BlackScholesOption(EuropeanOption(strike,expiry,"call"),MarketData(spot,rate,vol,q)))
                                    putdelta = greeks.analyticDelta(BlackScholesOption(EuropeanOption(strike,expiry,"put"),MarketData(spot,rate,vol,q)))
                                    self.assertAlmostEqual(calldelta-putdelta,np.exp(-q*expiry))

    #Test rho parity for a wide range of inputs
    def testRhoParity(self):
        for strike in range(10,101,25):
            for spot in range(10,101,25):
                for e in range(5,46,10):
                    expiry = e/10
                    for r in range(5,36,10):
                        rate = r/100
                        for v in range(10,31,10):
                            vol = v/100
                            for div in range(0,3):
                                q=div/100
                                with self.subTest():
                                    callrho = greeks.analyticRho(BlackScholesOption(EuropeanOption(strike,expiry,"call"),MarketData(spot,rate,vol,q)))
                                    putrho = greeks.analyticRho(BlackScholesOption(EuropeanOption(strike,expiry,"put"),MarketData(spot,rate,vol,q)))
                                    self.assertAlmostEqual(callrho-putrho,strike*expiry*np.exp(-rate*expiry))

    #Test theta parity for a wide range of inputs
    def testThetaParity(self):
        for strike in range(10,101,25):
            for spot in range(10,101,25):
                for e in range(5,46,10):
                    expiry = e/10
                    for r in range(5,36,10):
                        rate = r/100
                        for v in range(10,31,10):
                            vol = v/100
                            for div in range(0,3):
                                q=div/100
                                with self.subTest():
                                    calltheta = greeks.analyticTheta(BlackScholesOption(EuropeanOption(strike,expiry,"call"),MarketData(spot,rate,vol,q)))
                                    puttheta = greeks.analyticTheta(BlackScholesOption(EuropeanOption(strike,expiry,"put"),MarketData(spot,rate,vol,q)))
                                    self.assertAlmostEqual(calltheta-puttheta,q*spot*np.exp(-q*expiry)-rate*strike*np.exp(-rate*expiry))

    #Test the Black-Scholes PDE holds for the various calculated partial derivatives
    def testBlackScholesPDE(self):
         for strike in range(10,101,25):
            for spot in range(10,101,25):
                for e in range(5,46,10):
                    expiry = e/10
                    for r in range(5,36,10):
                        rate = r/100
                        for v in range(10,31,10):
                            vol = v/100
                            for div in range(0,3):
                                q=div/100
                                with self.subTest():
                                    testgreeks = greeks.getAnalyticGreeks(EuropeanOption(strike,expiry,"call"),MarketData(spot,rate,vol,q))
                                    price = BlackScholes.price(EuropeanOption(strike,expiry,"call"),MarketData(spot,rate,vol,q))
                                    self.assertAlmostEqual(testgreeks.theta+(rate-q)*spot*testgreeks.delta+(vol**2)/2*spot**2*testgreeks.gamma-rate*price,0)

    #Test the analytic Greeks against those found numerically for the BlackScholes price function
    def testNumericalGreeks(self):
        for strike in range(50,101,25):
            for spot in range(50,101,25):
                for e in range(5,46,10):
                    expiry = e/10
                    for r in range(5,36,10):
                        rate = r/100
                        for v in range(10,31,10):
                            vol = v/100
                            for div in range(0,3):
                                q=div/100
                                with self.subTest():
                                    analyticgreeks = greeks.getAnalyticGreeks(EuropeanOption(strike,expiry,"call"),MarketData(spot,rate,vol,q))
                                    numericalgreeks = greeks.getNumericalGreeks(BlackScholes.price,EuropeanOption(strike,expiry,"call"),MarketData(spot,rate,vol,q))
                                    self.assertAlmostEqual(analyticgreeks.delta,numericalgreeks.delta,delta=10**-7)
                                    self.assertAlmostEqual(analyticgreeks.gamma,numericalgreeks.gamma,delta=10**-7)
                                    self.assertAlmostEqual(analyticgreeks.vega,numericalgreeks.vega,delta=5*10**-5)
                                    self.assertAlmostEqual(analyticgreeks.theta,numericalgreeks.theta,delta=5*10**-6)
                                    self.assertAlmostEqual(analyticgreeks.rho,numericalgreeks.rho,delta=10**-4)

    def testToleranceRange(self):
        for strike in range(10,261,50):
            for spot in range(10,261,50):
                for e in range(5,46,10):
                    expiry = e/10
                    for r in range(5,56,10):
                        rate = r/100
                        for v in range(5,76,10):
                            vol = v/100
                            for div in range(0,5):
                                q=div/100
                                scales = {'delta':	1 , "gamma" : 1/spot, "vega": spot*np.sqrt(expiry)*np.exp(-q*expiry), "theta": max(spot*vol/(2*np.sqrt(expiry))*np.exp(-q*expiry), strike*rate*np.exp(-rate*expiry)), "rho":strike*expiry*np.exp(-rate*expiry)}
                                reltolerance = {'delta': 10**-8, "gamma" : 5*10**-5, "vega": 5*10**-6, "theta": 10**-7, "rho": 5*10**-6}
                                analyticgreeks = greeks.getAnalyticGreeks(EuropeanOption(strike,expiry,"call"),MarketData(spot,rate,vol,q))
                                numericalgreeks = greeks.getNumericalGreeks(BlackScholes.price,EuropeanOption(strike,expiry,"call"),MarketData(spot,rate,vol,q))
                                for g in ("delta", "gamma", "vega", "theta", "rho"):
                                    abstolerance = 10**-10 * scales[g] + NoiseFloor(g, [strike,expiry,"call",spot,rate,vol,q])
                                    with self.subTest():
                                        self.assertTrue(math.isclose(getattr(analyticgreeks, g), getattr(numericalgreeks, g), rel_tol=reltolerance[g], abs_tol=abstolerance))

unittest.main() 