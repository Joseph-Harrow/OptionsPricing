from OptionsPricingJH import instruments, markets, BlackScholes, greeks
import numpy as np
EuropeanOption = instruments.EuropeanOption
BlackScholesOption = BlackScholes.BlackScholesOption
MarketData = markets.MarketData
Greeks = greeks.Greeks

#Function to get the Noise-Normalized Error for a calculated greek
def normalized_error(greek,numerical, analytic, scale, inputs):
    #(10**-10 * scale) fixed term ensures denominator is always positive and small enough to only catch edge cases
    return abs(numerical - analytic) / (abs(analytic) + 10**-10 * scale + NoiseFloor(greek, inputs))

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

#Function to get the worst differences between the numerical and analytic greeks values for the range of inputs tested in the unit tests, with the input parameters
def GreeksWorstDifferences(type,regime=False):
    worstnnparameters = {'delta':"" , "gamma" : "", "vega": "", "theta": "", "rho":""}
    worstnnagreek = {'delta':"" , "gamma" : "", "vega": "", "theta": "", "rho":""}
    worstnnngreek = {'delta':"" , "gamma" : "", "vega": "", "theta": "", "rho":""}
    noisenormaliseddifferences = {'delta':0 , "gamma" : 0, "vega": 0, "theta": 0, "rho":0}
    worstabsparameters = {'delta':"" , "gamma" : "", "vega": "", "theta": "", "rho":""}
    worstabsdifferences = {'delta':0 , "gamma" : 0, "vega": 0, "theta": 0, "rho":0}
    worstreldifferences = {'delta':0 , "gamma" : 0, "vega": 0, "theta": 0, "rho":0}
    worstrelparameters = {'delta':"" , "gamma" : "", "vega": "", "theta": "", "rho":""}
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
                            analyticgreeks = greeks.getAnalyticGreeks(EuropeanOption(strike,expiry,type),MarketData(spot,rate,vol,q))
                            numericalgreeks = greeks.getNumericalGreeks(BlackScholes.price,EuropeanOption(strike,expiry,type),MarketData(spot,rate,vol,q))
                            scales = {'delta':	1 , "gamma" : 1/spot, "vega": spot*np.sqrt(expiry)*np.exp(-q*expiry), "theta": max(spot*vol/(2*np.sqrt(expiry))*np.exp(-q*expiry), strike*rate*np.exp(-rate*expiry)), "rho":strike*expiry*np.exp(-rate*expiry)}

                            for g in ("delta", "gamma", "vega", "theta", "rho"):
                                #if regime and abs(getattr(analyticgreeks, g)) <= 10*(10**-10 * scales[g] + NoiseFloor(g, [strike,expiry,type,spot,rate,vol,q])):
                                if regime and abs(getattr(analyticgreeks, g))==0:
                                    continue
                                nnerror = normalized_error(g,getattr(numericalgreeks, g), getattr(analyticgreeks, g), scales[g], [strike,expiry,type,spot,rate,vol,q])
                                if nnerror > noisenormaliseddifferences[g]:
                                    noisenormaliseddifferences[g] = nnerror
                                    worstnnparameters[g] = [strike,expiry,spot,rate,vol,q]
                                    worstnnagreek[g]=getattr(analyticgreeks, g)
                                    worstnnngreek[g]=getattr(numericalgreeks, g)
                                abserror = abs(getattr(numericalgreeks, g)-getattr(analyticgreeks, g))
                                if abserror > worstabsdifferences[g]:
                                    worstabsdifferences[g] = abserror
                                    worstabsparameters[g] = [strike,expiry,spot,rate,vol,q]
                                if regime:
                                    relerror = max(abs(getattr(numericalgreeks, g)-getattr(analyticgreeks, g))-(10**-10 * scales[g] + NoiseFloor(g, [strike,expiry,type,spot,rate,vol,q])),0)/abs(getattr(analyticgreeks, g))
                                    if relerror > worstreldifferences[g]:
                                        worstreldifferences[g] = relerror
                                        worstrelparameters[g] = [strike,expiry,spot,rate,vol,q]
    if regime:
         return [worstabsdifferences, worstabsparameters, noisenormaliseddifferences, worstnnparameters,worstnnagreek,worstnnngreek, worstreldifferences, worstrelparameters]
    return [worstabsdifferences, worstabsparameters, noisenormaliseddifferences, worstrelparameters,worstnnagreek,worstnnngreek]


def get_values(type,greek):
    numsubnormal = 0
    numzero = 0
    abserrors = np.array([])
    relerrors = np.array([])
    absoverfloors = np.array([])
    ratios = np.array([])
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
                            analyticgreeks = greeks.getAnalyticGreeks(EuropeanOption(strike,expiry,type),MarketData(spot,rate,vol,q))
                            numericalgreeks = greeks.getNumericalGreeks(BlackScholes.price,EuropeanOption(strike,expiry,type),MarketData(spot,rate,vol,q))
                            ana = getattr(analyticgreeks, greek)
                            if ana==0:
                                numzero += 1
                                continue
                            abserror = abs(ana-getattr(numericalgreeks, greek))
                            abserrors = np.append(abserrors,abserror)
                            floor = 10**-10 * scales[greek] + NoiseFloor(greek, [strike,expiry,type,spot,rate,vol,q])
                            ratios = np.append(ratios,abs(ana)/floor)
                            absoverfloors = np.append(absoverfloors,abserror/floor)
                            if abs(ana)/floor  > 1:
                                relerrors=np.append(relerrors,abserror/abs(ana))
                            else:
                                relerrors=np.append(relerrors,np.nan)
                            if abs(ana) < np.finfo(float).tiny:
                                numsubnormal += 1
    return [ratios,relerrors,abserrors,absoverfloors, numzero, numsubnormal]

def binned_values(values,edges=(1, 10, 100, 1e3, 1e4, 1e5, np.inf)):   
    ratios,relerrors,abserrors,absoverfloors, numzero, numsubnormal = values
    #Test for noise-regime values
    low = ratios < 1
    assert np.all(np.isfinite(abserrors)), "non-finite error somewhere"
    assert (absoverfloors[low]).max() <= 1, "error above the noise floor where signal is negligible"
                               
    bins = [(0, edges[0])] + list(zip(edges[:-1], edges[1:]))
    rows = []
    for lo, hi in bins:
        m = (ratios >= lo) & (ratios < hi)
        n = int(m.sum())
        if lo!=0:
            rows.append({
                "abs(analytic)/floor": f"[{lo:g}, {hi:g})",
                "Number of terms": n,
                "Worst Relative Error": np.nanmax(relerrors[m]) if n else np.nan,
                "Median Relative Error": np.nanmedian(relerrors[m]) if n else np.nan,
                "Worst abs(analytic-numerical)/floor": (absoverfloors[m]).max() if n else np.nan,
            })
        else:
            rows.append({
                "abs(analytic)/floor": f"[{lo:g}, {hi:g})",
                "Number of terms": n,
                "Worst Relative Error": np.nan,
                "Median Relative Error": np.nan,
                "Worst abs(analytic-numerical)/floor": (absoverfloors[m]).max() if n else np.nan,
            })
    return numzero, numsubnormal, rows