from OptionsPricingJH import instruments, markets, BlackScholes
import unittest
import math
import numpy as np
EuropeanOption = instruments.EuropeanOption
MarketData = markets.MarketData

#Function to test boundary conditions for a given EuropeanOption and MarketData, returning boolean on if boundary tests are passed
def BoundsTest(option: instruments.EuropeanOption,market: markets.MarketData) -> bool:
    c = BlackScholes.price(option,market) 
    F = market.spot * math.exp(-market.dividend_yield * option.expiry)
    D = option.strike * math.exp(-market.rate * option.expiry)
    if option.option_type == "call":
        if max(F - D, 0)- 1e-10 <= c and c <= F + 1e-10:
            return True
        else:
            return False
    elif option.option_type == "put":
        if max(D-F, 0)- 1e-10 <= c and c <= D + 1e-10:
            return True
        else:
            return False

class BlackScholesTests(unittest.TestCase):
    def __init__(self, methodName = "runTest"):
        super().__init__(methodName)
        self.test_european_puts = [EuropeanOption(100,1,"put"),EuropeanOption(40,0.5,"put")]
        self.test_european_calls = [EuropeanOption(100,1,"call"),EuropeanOption(40,0.5,"call")]
        self.test_markets = [MarketData(100,0.05,0.2),MarketData(42,0.1,0.2)]

    #Test hard-coded examples for Call
    def testStaticCaseCall(self):
         expected_calls = [10.4506,4.7594]
         for i in range(len(self.test_european_calls)):
             with self.subTest():
                 self.assertAlmostEqual(round(BlackScholes.price(self.test_european_calls[i],self.test_markets[i]),4), expected_calls[i])

    #Test hard-coded examples for Put
    def testStaticCasePut(self):
        expected_puts = [5.5735,0.8086]
        for i in range(len(self.test_european_puts)):
            with self.subTest():
                self.assertAlmostEqual(round(BlackScholes.price(self.test_european_puts[i],self.test_markets[i]),4), expected_puts[i])

    # Test put-call parity for a large number of generated input values
    def testStaticCaseParity(self):
        for strike in range(10,101,10):
            for spot in range(10,101,10):
                for e in range(5,41,5):
                    expiry = e/10
                    for r in range(5,31,5):
                        rate = r/100
                        for v in range(10,31,5):
                            vol = v/100
                            with self.subTest():
                                self.assertTrue(BlackScholes.PutCallParityCheck(EuropeanOption(strike,expiry,"put"),MarketData(spot,rate,vol,0)))
    
    # Test bounds from no-arbitrage arguments for a large number of generated input values
    def testBounds(self):
        cases = ["call","put"]
        for case in cases:
            for strike in range(10,101,10):
                for spot in range(10,101,10):
                    for e in range(5,41,5):
                        expiry = e/10
                        for r in range(5,31,5):
                            rate = r/100
                            for v in range(10,31,5):
                                vol = v/100
                                for div in range(1,6):
                                    q=div/100
                                    with self.subTest():
                                        self.assertTrue(BoundsTest(EuropeanOption(strike,expiry,case),MarketData(spot,rate,vol,q)))


    # A number of tests for monotonicity of call and put for spot, strike, volatility and rate imputs
    def testSpotMonotonicityCall(self):
        prices=[]
        for spot in range(10,101,10):
            prices.append(BlackScholes.price(EuropeanOption(100,1,"call"),MarketData(spot,0.05,0.2,0.02)))
        assert all(a < b for a, b in zip(prices, prices[1:]))

    def testSpotMonotonicityPut(self):
        prices=[]
        for spot in range(10,101,10):
            prices.append(BlackScholes.price(EuropeanOption(100,1,"put"),MarketData(spot,0.05,0.2,0.02)))
        assert all(a > b for a, b in zip(prices, prices[1:]))

    def testStrikeMonotonicityCall(self):
        prices=[]
        for strike in range(10,101,10):
            prices.append(BlackScholes.price(EuropeanOption(strike,1,"call"),MarketData(100,0.05,0.2,0.02)))
        assert all(a > b for a, b in zip(prices, prices[1:]))

    def testStrikeMonotonicityPut(self):
        prices=[]
        for strike in range(10,101,10):
            prices.append(BlackScholes.price(EuropeanOption(strike,1,"put"),MarketData(100,0.05,0.2,0.02)))
        assert all(a < b for a, b in zip(prices, prices[1:]))

    def testVolMonotonicityCall(self):
        prices=[]
        for v in range(10,31,5):
            vol = v/100
            prices.append(BlackScholes.price(EuropeanOption(100,1,"call"),MarketData(100,0.05,vol,0.02)))
        assert all(a < b for a, b in zip(prices, prices[1:]))

    def testVolMonotonicityPut(self):
        prices=[]
        for v in range(10,31,5):
            vol = v/100
            prices.append(BlackScholes.price(EuropeanOption(100,1,"put"),MarketData(100,0.05,vol,0.02)))
        assert all(a < b for a, b in zip(prices, prices[1:]))

    def testRateMonotonicityCall(self):
        prices=[]
        for r in range(5,31,5):
            rate = r/100
            prices.append(BlackScholes.price(EuropeanOption(100,1,"call"),MarketData(100,rate,0.2,0.02)))
        assert all(a < b for a, b in zip(prices, prices[1:]))

    def testRateMonotonicityPut(self):
        prices=[]
        for r in range(5,31,5):
            rate = r/100
            prices.append(BlackScholes.price(EuropeanOption(100,1,"put"),MarketData(100,rate,0.2,0.02)))
        assert all(a > b for a, b in zip(prices, prices[1:]))

    #Test convexity of call with strike
    def testStrikeConvexity(self):
        prices=[]
        for strike in range(10,101,5):
            prices.append(BlackScholes.price(EuropeanOption(strike,1,"call"),MarketData(100,0.05,0.2,0.02)))
        midpoints=[(prices[i]+prices[i+2])/2 for i in range(0,len(prices)-3)]
        assert all(a >= b for a, b in zip(midpoints, prices[1:]))

    #Test the T=0 case
    def testExpiryCase(self):
        cases = ["call","put"]
        for case in cases:
            for spot in range(90,111,10):
                with self.subTest():
                    price = BlackScholes.price(EuropeanOption(100,0,case),MarketData(spot,0.05,0.2,0)) 
                    if case == "call":
                        self.assertAlmostEqual(price, max(0,spot-100))
                    else:
                        self.assertAlmostEqual(price, max(0,100-spot))
                    self.assertTrue(BoundsTest(EuropeanOption(100,0,case),MarketData(spot,0.05,0.2,0)))

    #Test small values of T for call and put, and check they approach the T=0 value
    def testApproachingExpiry(self):
        cases = ["call","put"]
        for case in cases:
            for spot in range(90,111,10):
                differences = []
                for Texp in range(4,9):
                    price = BlackScholes.price(EuropeanOption(100,10**(-Texp),case),MarketData(spot,0.05,0.2,0)) 
                    if case == "call":
                        differences.append(abs(price-max(0,spot-100)))
                    else:
                        differences.append(abs(price-max(0,100-spot)))
                with self.subTest():
                    self.assertTrue(all(a >= b for a, b in zip(differences, differences[1:])))

    #Test the sigma=0 case where stock grows deterministically
    def testZeroVolatility(self):
        cases = ["call","put"]
        for case in cases:
            for strike in range(10,101,10):
                for spot in range(10,101,10):
                    for e in range(5,41,5):
                        expiry = e/10
                        for r in range(5,31,5):
                            rate = r/100
                            for div in range(1,6):
                                q=div/100
                                with self.subTest():
                                    price = BlackScholes.price(EuropeanOption(strike,expiry,case),MarketData(spot,rate,0,q))
                                    if case == "call":
                                        expected_price = max((spot*np.exp(-q*expiry) - strike*np.exp(-rate*expiry)),0)
                                    else:
                                        expected_price = max((-spot*np.exp(-q*expiry) + strike*np.exp(-rate*expiry)),0)
                                    self.assertAlmostEqual(price,expected_price)
                                    self.assertTrue(BoundsTest(EuropeanOption(strike,expiry,case),MarketData(spot,rate,0,q)))

    #Test small values of volatility for call and put, and check they approach the sigma=0 value
    def testApproachingZeroVolatility(self):
        cases = ["call","put"]
        for case in cases:
            differences = []
            for Sexp in range(4,9):
                price = BlackScholes.price(EuropeanOption(100,1,case),MarketData(40,0.05,10**(-Sexp),0.03)) 
                if case == "call":
                    differences.append(abs(price-max((40*np.exp(-0.03) - 100*np.exp(-0.05)),0)))
                else:
                    differences.append(abs(price- max(-40*np.exp(-0.03) + 100*np.exp(-0.05),0)))
            with self.subTest():
                self.assertTrue(all(a >= b for a, b in zip(differences, differences[1:])))

    #Test extreme volatility parameter
    def testExtremeVolatility(self):
        differences = []
        for v in range(40,61,5):
            vol=v/10
            price = BlackScholes.price(EuropeanOption(100,1,"call"),MarketData(40,0.05,vol,0.03)) 
            differences.append(40*np.exp(-0.03)-price)
            with self.subTest():
                self.assertTrue(BoundsTest(EuropeanOption(100,1,"call"),MarketData(40,0.05,vol,0.03)))
        assert all(a>=0 and a >= b for a, b in zip(differences, differences[1:]))

    #Test very low spot or very high strike calls for a range of other inputs
    def testDeepOTM(self):
        for e in range(5,41,5):
            expiry = e/10
            for r in range(5,31,5):
                rate = r/100
                for v in range(10,31,5):
                    vol = v/100
                    for div in range(1,6):
                        q=div/100
                        for s in range(1,10):
                            spot = s/10
                            c = BlackScholes.price(EuropeanOption(100,expiry,"call"),MarketData(spot,rate,vol,q)) 
                            with self.subTest():
                                self.assertTrue(c>=0 and round(c,7)==0)
                                self.assertTrue(BoundsTest(EuropeanOption(100,expiry,"call"),MarketData(spot,rate,vol,q)))
                        for strike in range(500,550,10):
                            c = BlackScholes.price(EuropeanOption(strike,expiry,"call"),MarketData(10,rate,vol,q)) 
                            with self.subTest():
                                self.assertTrue(c>=0 and round(c,4)==0)
                                self.assertTrue(BoundsTest(EuropeanOption(strike,expiry,"call"),MarketData(10,rate,vol,q)))

    #Test very high spot value
    def testHighSpot(self):
        cases = ["call","put"]
        for case in cases:
            for s in range(1000,1101,10):
                price = BlackScholes.price(EuropeanOption(40,1,case),MarketData(s,0.05,0.2,0.02))     
                if case == "call":
                    expected_price = (s*np.exp(-0.02) - 40*np.exp(-0.05))
                else:
                    expected_price = 0
                with self.subTest():
                    self.assertAlmostEqual(price,expected_price)
                    self.assertTrue(BoundsTest(EuropeanOption(40,1,case),MarketData(s,0.05,0.2,0.02)))

    #Test At-The-Money case where call should equal put
    def testAtTheMoney(self):
          for e in range(5,41,5):
            expiry = e/10
            for v in range(10,31,5):
                vol = v/100
                for div in range(1,6):
                    q=div/100
                    for s in range(1,10):
                        spot = s/10
                        call = BlackScholes.price(EuropeanOption(spot,expiry,"call"),MarketData(spot,q,vol,q)) 
                        put = BlackScholes.price(EuropeanOption(spot,expiry,"put"),MarketData(spot,q,vol,q)) 
                        with self.subTest():
                            self.assertAlmostEqual(call,put)
                            self.assertTrue(BoundsTest(EuropeanOption(spot,expiry,"call"),MarketData(spot,q,vol,q)))
                            self.assertTrue(BoundsTest(EuropeanOption(spot,expiry,"put"),MarketData(spot,q,vol,q)))
                            
    #Test prices given for large T by checking bounds
    def testLargeT(self):
        cases = ["call","put"]
        for case in cases:
            for expiry in range (50,76,5):
                    with self.subTest():
                        self.assertTrue(BoundsTest(EuropeanOption(100,expiry,case),MarketData(40,0.05,0.2,0.03)))
                          

    #Test invalid inputs
    def testBadInputs(self):
        self.assertRaises(ValueError,MarketData,-40,0.05,0.2,0.03)
        self.assertRaises(ValueError,MarketData,40,0.05,-0.2,0.03)
        self.assertRaises(ValueError,MarketData,0,0.05,0.2,0.03)
        self.assertRaises(ValueError,EuropeanOption,-100,1,"call")
        self.assertRaises(ValueError,EuropeanOption,0,1,"call")
        self.assertRaises(ValueError,EuropeanOption,100,-1,"call")
     
unittest.main()