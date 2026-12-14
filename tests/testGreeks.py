from OptionsPricingJH import instruments, markets, BlackScholes, greeks
import unittest
import math
import numpy as np
EuropeanOption = instruments.EuropeanOption
BlackScholesOption = BlackScholes.BlackScholesOption
MarketData = markets.MarketData
Greeks = greeks.Greeks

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
                testgreeks = greeks.getGreeks(self.test_european_calls[i],self.test_markets[i])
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
                testgreeks = greeks.getGreeks(self.test_european_puts[i],self.test_markets[i])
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
                                    testgreeks = greeks.getGreeks(EuropeanOption(strike,expiry,"call"),MarketData(spot,rate,vol,q))
                                    price = BlackScholes.price(EuropeanOption(strike,expiry,"call"),MarketData(spot,rate,vol,q))
                                    self.assertAlmostEqual(testgreeks.theta+(rate-q)*spot*testgreeks.delta+(vol**2)/2*spot**2*testgreeks.gamma-rate*price,0)


unittest.main()     