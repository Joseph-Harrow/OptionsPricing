from OptionsPricingJH import instruments, markets, BlackScholes, greeks
import unittest
import math
import numpy as np
EuropeanOption = instruments.EuropeanOption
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

unittest.main()  