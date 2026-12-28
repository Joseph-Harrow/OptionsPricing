from OptionsPricingJH import instruments, markets, BlackScholes, greeks
import unittest
import math
import numpy as np
EuropeanOption = instruments.EuropeanOption
BlackScholesOption = BlackScholes.BlackScholesOption
MarketData = markets.MarketData
Greeks = greeks.Greeks

#Function to check the various bounds for all Greeks except theta
def boundsTest(name, type, value, q=0, T=0):
    if name == "delta":
        if type =="call" and 0 <= value and value <= np.exp(-q*T):
            return True
        elif type == "put" and 0 >= value and value >= -np.exp(-q*T):
            return True
    elif name == "gamma" or name == "vega":
        if value >= 0:
            return True
    elif name == "rho":
        if type == "call" and value >= 0:
            return True
        elif type == "put" and value <= 0:
            return True
    return False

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

#Initial Analytic Greeks Tests
#Usual assertAlmostEqual tolerances of 10^-7 sufficient, especially as values will mostly be of much higher magnitude 
    
    #Test hard-coded examples for Call
    def testStaticCaseCall(self):
         expected_values = [[0.6368,0.7791],[0.0188,0.0500],[37.5240,8.8134],[-6.4140,-4.5591],[53.2325,13.9820]]
         for i in range(len(self.test_european_calls)):
            with self.subTest():
                testgreeks = greeks.getAnalyticGreeks(self.test_european_calls[i],self.test_markets[i])
                #Rounding used as textbook values given to 4 d.p.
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
                #Rounding used as textbook values given to 4 d.p.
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

    #Test gamma parity for a wide range of inputs
        def testGammaParity(self):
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
                                        callgamma = greeks.analyticGamma(BlackScholesOption(EuropeanOption(strike,expiry,"call"),MarketData(spot,rate,vol,q)))
                                        putgamma = greeks.analyticGamma(BlackScholesOption(EuropeanOption(strike,expiry,"put"),MarketData(spot,rate,vol,q)))
                                        self.assertAlmostEqual(callgamma,putgamma)

    #Test vega parity for a wide range of inputs
        def testVegaParity(self):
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
                                        callvega = greeks.analyticVega(BlackScholesOption(EuropeanOption(strike,expiry,"call"),MarketData(spot,rate,vol,q)))
                                        putvega = greeks.analyticVega(BlackScholesOption(EuropeanOption(strike,expiry,"put"),MarketData(spot,rate,vol,q)))
                                        self.assertAlmostEqual(callvega,putvega)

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
    
    #Test bounds and signs for Greeks (except theta, where none exist)
    def testBounds(self):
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
                                testgreekscall = greeks.getAnalyticGreeks(EuropeanOption(strike,expiry,"call"),MarketData(spot,rate,vol,q))
                                testgreeksput = greeks.getAnalyticGreeks(EuropeanOption(strike,expiry,"put"),MarketData(spot,rate,vol,q))
                                with self.subTest():
                                    for g in ("delta", "gamma", "vega", "rho"):
                                        self.assertTrue(boundsTest(g,"call",getattr(testgreekscall, g),q,expiry))
                                        self.assertTrue(boundsTest(g,"put",getattr(testgreeksput, g),q,expiry))

#Edge cases and more stressed regimes 

    #Test delta, gamma, vega very low spot or very high strike calls for a range of other inputs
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
                            testgreekscall = greeks.getAnalyticGreeks(EuropeanOption(100,expiry,"call"),MarketData(spot,rate,vol,q))
                            testgreeksput = greeks.getAnalyticGreeks(EuropeanOption(100,expiry,"put"),MarketData(spot,rate,vol,q))
                            with self.subTest():
                                #Slightly loosened tolerance to prevent having to use even deeper OTM values
                                self.assertAlmostEqual(testgreekscall.delta,0,places=6)
                                self.assertAlmostEqual(testgreekscall.gamma,0,places=6)
                                self.assertAlmostEqual(testgreekscall.vega,0,places=6)
                                self.assertAlmostEqual(testgreeksput.gamma,0,places=6)
                                self.assertAlmostEqual(testgreeksput.vega,0,places=6)
                        for strike in range(5000,5500,10):
                            testgreekscall = greeks.getAnalyticGreeks(EuropeanOption(strike,expiry,"call"),MarketData(spot,rate,vol,q))
                            testgreeksput = greeks.getAnalyticGreeks(EuropeanOption(strike,expiry,"put"),MarketData(spot,rate,vol,q))
                            with self.subTest():
                                self.assertAlmostEqual(testgreekscall.delta,0,places=6)
                                self.assertAlmostEqual(testgreekscall.gamma,0,places=6)
                                self.assertAlmostEqual(testgreekscall.vega,0,places=6)
                                self.assertAlmostEqual(testgreeksput.gamma,0,places=6)
                                self.assertAlmostEqual(testgreeksput.vega,0,places=6)

    #Test delta very low strike or very high spot calls for a range of other inputs
    def testDeltaITM(self):
        for e in range(5,41,5):
            expiry = e/10
            for r in range(5,31,5):
                rate = r/100
                for v in range(10,31,5):
                    vol = v/100
                    for div in range(1,6):
                        q=div/100
                        for spot in range(5000,5500,10):
                            delta = greeks.analyticDelta(BlackScholes.BlackScholesOption(EuropeanOption(10,expiry,"call"),MarketData(spot,rate,vol,q)))
                            with self.subTest():
                                self.assertAlmostEqual(delta,np.exp(-q*expiry))
                        for s in range(1,10):
                            strike = s/10
                            delta = greeks.analyticDelta(BlackScholes.BlackScholesOption(EuropeanOption(strike,expiry,"call"),MarketData(100,rate,vol,q)))
                            with self.subTest():
                                self.assertAlmostEqual(delta,np.exp(-q*expiry))

    #Test gamma and vega tend towards zero for T tending to zero and S!=K
    def testLowTMonotonicity(self):
            gammas=[]
            vegas=[]
            for e in range(0,8):
                expiry = 10**-e
                gammas.append(greeks.analyticGamma(BlackScholes.BlackScholesOption(EuropeanOption(40,expiry,"call"),MarketData(60,0.05,0.2,0.02))))
                vegas.append(greeks.analyticVega(BlackScholes.BlackScholesOption(EuropeanOption(40,expiry,"call"),MarketData(60,0.05,0.2,0.02))))
            assert all(a >= b for a, b in zip(gammas, gammas[1:]))
            assert all(a >= b for a, b in zip(vegas, vegas[1:]))

    #Test delta tends to step function (exp(−q*T) or 0 for calls, depending on whether S > K, and 0.5 at S=K)
    def testLowTDelta(self):
        for e in range(5,8):
            expiry = 10**-e
            deltaLowS = greeks.analyticDelta(BlackScholes.BlackScholesOption(EuropeanOption(80,expiry,"call"),MarketData(60,0.05,0.2,0.02)))
            deltaHighS = greeks.analyticDelta(BlackScholes.BlackScholesOption(EuropeanOption(40,expiry,"call"),MarketData(60,0.05,0.2,0.02)))
            deltaATM = greeks.analyticDelta(BlackScholes.BlackScholesOption(EuropeanOption(60,expiry,"call"),MarketData(60,0.05,0.2,0.02)))
            with self.subTest():
                self.assertAlmostEqual(deltaLowS,0)
                self.assertAlmostEqual(deltaHighS,np.exp(-0.02*expiry))
                #This case requires less d.p due to the form of the d1 making T need to be much smaller to approach 0.5 as closely
                self.assertAlmostEqual(deltaATM,0.5,places=3)

    #Test gamma and vega are largest near the money and decay deep ITM and OTM
    def testMaxATM(self):
        for e in range(5,41,5):
            expiry = e/10
            for r in range(5,31,5):
                rate = r/100
                for v in range(10,31,5):
                    vol = v/100
                    for div in range(1,6):
                        q=div/100
                        gammaLowS = greeks.analyticGamma(BlackScholes.BlackScholesOption(EuropeanOption(1000,expiry,"call"),MarketData(60,rate,vol,q)))
                        gammaHighS = greeks.analyticGamma(BlackScholes.BlackScholesOption(EuropeanOption(1,expiry,"call"),MarketData(60,rate,vol,q)))
                        gammaATM = greeks.analyticGamma(BlackScholes.BlackScholesOption(EuropeanOption(60,expiry,"call"),MarketData(60,rate,vol,q)))
                        assert gammaATM > gammaHighS and gammaATM > gammaLowS
                        vegaLowS = greeks.analyticVega(BlackScholes.BlackScholesOption(EuropeanOption(1000,expiry,"call"),MarketData(60,rate,vol,q)))
                        vegaHighS = greeks.analyticVega(BlackScholes.BlackScholesOption(EuropeanOption(1,expiry,"call"),MarketData(60,rate,vol,q)))
                        vegaATM = greeks.analyticVega(BlackScholes.BlackScholesOption(EuropeanOption(60,expiry,"call"),MarketData(60,rate,vol,q)))
                        assert vegaATM > vegaHighS and vegaATM > vegaLowS

    #Test deep ITM and OTM Greeks are finite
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
                            OTMtestgreekscall = greeks.getAnalyticGreeks(EuropeanOption(10000,expiry,"call"),MarketData(spot,rate,vol,q))
                            OTMtestgreeksput = greeks.getAnalyticGreeks(EuropeanOption(10000,expiry,"put"),MarketData(spot,rate,vol,q))
                            ITMtestgreekscall = greeks.getAnalyticGreeks(EuropeanOption(spot,expiry,"call"),MarketData(10000,rate,vol,q))
                            ITMtestgreeksput = greeks.getAnalyticGreeks(EuropeanOption(spot,expiry,"put"),MarketData(10000,rate,vol,q))
                            for g in ("delta", "gamma", "vega", "theta", "rho"):
                                with self.subTest():
                                    self.assertTrue(math.isfinite(getattr(OTMtestgreekscall, g)))
                                    self.assertTrue(math.isfinite(getattr(OTMtestgreeksput, g)))

     #Test negative rate values
    def testNegativeRate(self):
        for e in range(5,41,5):
            expiry = e/10
            for r in range(5,31,5):
                rate = -r/100
                for v in range(10,31,5):
                    vol = v/100
                    for div in range(1,6):
                        q=div/100
                        for s in range(1,10):
                            spot = s/10
                            analyticcall = greeks.getAnalyticGreeks(EuropeanOption(10000,expiry,"call"),MarketData(spot,rate,vol,q))
                            analyticput = greeks.getAnalyticGreeks(EuropeanOption(10000,expiry,"put"),MarketData(spot,rate,vol,q))
                            numericalcall = greeks.getNumericalGreeks(BlackScholes.price,EuropeanOption(spot,expiry,"call"),MarketData(10000,rate,vol,q))
                            numericalput = greeks.getNumericalGreeks(BlackScholes.price,EuropeanOption(spot,expiry,"put"),MarketData(10000,rate,vol,q))
                            for g in ["delta", "gamma", "vega", "theta", "rho"]:
                                with self.subTest():
                                    self.assertTrue(math.isfinite(getattr(analyticcall, g)))
                                    self.assertTrue(math.isfinite(getattr(analyticput, g)))
                                    self.assertTrue(math.isfinite(getattr(numericalcall, g)))
                                    self.assertTrue(math.isfinite(getattr(numericalput, g)))
                                    if g != "theta":
                                        self.assertTrue(boundsTest(g,"call",getattr(analyticcall, g),q,expiry))
                                        self.assertTrue(boundsTest(g,"put",getattr(analyticput, g),q,expiry))

 #Numerical Greeks test across a large (but still less stressed) regime 

    #Test the analytic Greeks against those found numerically for the BlackScholes price function, 
    #with relative and absolute tolerances as decided in "NumericalGreeksErrorAnalysis.ipynb"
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

#Misc tests
    #Test invalid inputs
    def testBadInputs(self):
        zeroExpiry = BlackScholes.BlackScholesOption(EuropeanOption(100,0,"call"),MarketData(10,0.05,0.2,0.02))
        self.assertRaises(ValueError,greeks.analyticDelta,zeroExpiry)
        self.assertRaises(ValueError,greeks.analyticGamma,zeroExpiry)
        self.assertRaises(ValueError,greeks.analyticVega,zeroExpiry)
        self.assertRaises(ValueError,greeks.analyticTheta,zeroExpiry)
        self.assertRaises(ValueError,greeks.analyticRho,zeroExpiry)
        self.assertRaises(ValueError,greeks.getAnalyticGreeks,EuropeanOption(100,0,"call"),MarketData(10,0.05,0.2,0.02))

        zeroVolatility = BlackScholes.BlackScholesOption(EuropeanOption(100,1,"call"),MarketData(10,0.05,0,0.02))
        self.assertRaises(ValueError,greeks.analyticDelta,zeroVolatility)
        self.assertRaises(ValueError,greeks.analyticGamma,zeroVolatility)
        self.assertRaises(ValueError,greeks.analyticVega,zeroVolatility)
        self.assertRaises(ValueError,greeks.analyticTheta,zeroVolatility)
        self.assertRaises(ValueError,greeks.analyticRho,zeroVolatility)
        self.assertRaises(ValueError,greeks.getAnalyticGreeks,EuropeanOption(100,1,"call"),MarketData(10,0.05,0,0.02))

    #Test scaled versions
    def testScaled(self):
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
                                unscaledAnalytic= greeks.getAnalyticGreeks(EuropeanOption(strike,expiry,"call"),MarketData(spot,rate,vol,q))
                                scaledAnalytic = greeks.getAnalyticGreeks(EuropeanOption(strike,expiry,"call"),MarketData(spot,rate,vol,q),scaled=True) 
                                with self.subTest():
                                    self.assertAlmostEqual(unscaledAnalytic.vega,scaledAnalytic.vega*100)
                                    self.assertAlmostEqual(unscaledAnalytic.rho,scaledAnalytic.rho*100)
                                    self.assertAlmostEqual(unscaledAnalytic.theta,scaledAnalytic.theta*365)
                                unscaledNumerical= greeks.getNumericalGreeks(BlackScholes.price,EuropeanOption(strike,expiry,"call"),MarketData(spot,rate,vol,q))
                                scaledNumerical = greeks.getNumericalGreeks(BlackScholes.price,EuropeanOption(strike,expiry,"call"),MarketData(spot,rate,vol,q),scaled=True) 
                                with self.subTest():
                                    self.assertAlmostEqual(unscaledNumerical.vega,scaledNumerical.vega*100)
                                    self.assertAlmostEqual(unscaledNumerical.rho,scaledNumerical.rho*100)
                                    self.assertAlmostEqual(unscaledNumerical.theta,scaledNumerical.theta*365)


unittest.main()                 