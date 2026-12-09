import SwiftSIMDMath

// MARK: - Public Inverse-CDF Quantile Primitives (SIMD2 / SIMD4 / SIMD8)

extension SIMDDistributions {
    /// Gamma(shape, rate = 1) inverse CDF.
    @inline(__always)
    public static func gammaInvCDF(u: Double, shape: Double) -> Double {
        QuantileKernel.gammaInvCDF(u: u, shape: shape)
    }

    /// Gamma(shape, rate = 1) inverse CDF across 2 lanes.
    public static func gammaInvCDF(u: SIMD2<Double>, shape: SIMD2<Double>) -> SIMD2<Double> {
        SIMD2<Double>(
            QuantileKernel.gammaInvCDF(u: u[0], shape: shape[0]),
            QuantileKernel.gammaInvCDF(u: u[1], shape: shape[1])
        )
    }

    /// Gamma(shape, rate = 1) inverse CDF across 4 lanes.
    public static func gammaInvCDF(u: SIMD4<Double>, shape: SIMD4<Double>) -> SIMD4<Double> {
        var out = SIMD4<Double>.zero
        for lane in 0..<4 { out[lane] = QuantileKernel.gammaInvCDF(u: u[lane], shape: shape[lane]) }
        return out
    }

    /// Gamma(shape, rate = 1) inverse CDF across 8 lanes.
    public static func gammaInvCDF(u: SIMD8<Double>, shape: SIMD8<Double>) -> SIMD8<Double> {
        var out = SIMD8<Double>.zero
        for lane in 0..<8 { out[lane] = QuantileKernel.gammaInvCDF(u: u[lane], shape: shape[lane]) }
        return out
    }

    /// Beta(alpha, beta) inverse CDF.
    @inline(__always)
    public static func betaInvCDF(u: Double, alpha: Double, beta: Double) -> Double {
        QuantileKernel.betaInvCDF(u: u, alpha: alpha, beta: beta)
    }

    /// Beta(alpha, beta) inverse CDF across 2 lanes.
    public static func betaInvCDF(
        u: SIMD2<Double>,
        alpha: SIMD2<Double>,
        beta: SIMD2<Double>
    ) -> SIMD2<Double> {
        SIMD2<Double>(
            QuantileKernel.betaInvCDF(u: u[0], alpha: alpha[0], beta: beta[0]),
            QuantileKernel.betaInvCDF(u: u[1], alpha: alpha[1], beta: beta[1])
        )
    }

    /// Beta(alpha, beta) inverse CDF across 4 lanes.
    public static func betaInvCDF(
        u: SIMD4<Double>,
        alpha: SIMD4<Double>,
        beta: SIMD4<Double>
    ) -> SIMD4<Double> {
        var out = SIMD4<Double>.zero
        for lane in 0..<4 {
            out[lane] = QuantileKernel.betaInvCDF(u: u[lane], alpha: alpha[lane], beta: beta[lane])
        }
        return out
    }

    /// Beta(alpha, beta) inverse CDF across 8 lanes.
    public static func betaInvCDF(
        u: SIMD8<Double>,
        alpha: SIMD8<Double>,
        beta: SIMD8<Double>
    ) -> SIMD8<Double> {
        var out = SIMD8<Double>.zero
        for lane in 0..<8 {
            out[lane] = QuantileKernel.betaInvCDF(u: u[lane], alpha: alpha[lane], beta: beta[lane])
        }
        return out
    }

    /// Poisson(rate) inverse CDF.
    @inline(__always)
    public static func poissonInvCDF(u: Double, rate: Double) -> Double {
        QuantileKernel.poissonInvCDF(u: u, rate: rate)
    }

    /// Poisson(rate) inverse CDF across 2 lanes.
    public static func poissonInvCDF(u: SIMD2<Double>, rate: SIMD2<Double>) -> SIMD2<Double> {
        SIMD2<Double>(
            QuantileKernel.poissonInvCDF(u: u[0], rate: rate[0]),
            QuantileKernel.poissonInvCDF(u: u[1], rate: rate[1])
        )
    }

    /// Poisson(rate) inverse CDF across 4 lanes.
    public static func poissonInvCDF(u: SIMD4<Double>, rate: SIMD4<Double>) -> SIMD4<Double> {
        var out = SIMD4<Double>.zero
        for lane in 0..<4 { out[lane] = QuantileKernel.poissonInvCDF(u: u[lane], rate: rate[lane]) }
        return out
    }

    /// Poisson(rate) inverse CDF across 8 lanes.
    public static func poissonInvCDF(u: SIMD8<Double>, rate: SIMD8<Double>) -> SIMD8<Double> {
        var out = SIMD8<Double>.zero
        for lane in 0..<8 { out[lane] = QuantileKernel.poissonInvCDF(u: u[lane], rate: rate[lane]) }
        return out
    }

    /// Binomial(trials, probability) inverse CDF.
    @inline(__always)
    public static func binomialInvCDF(u: Double, trials: Double, probability: Double) -> Double {
        QuantileKernel.binomialInvCDF(u: u, trials: trials, probability: probability)
    }

    /// Binomial(trials, probability) inverse CDF across 2 lanes.
    public static func binomialInvCDF(
        u: SIMD2<Double>,
        trials: SIMD2<Double>,
        probability: SIMD2<Double>
    ) -> SIMD2<Double> {
        SIMD2<Double>(
            QuantileKernel.binomialInvCDF(u: u[0], trials: trials[0], probability: probability[0]),
            QuantileKernel.binomialInvCDF(u: u[1], trials: trials[1], probability: probability[1])
        )
    }

    /// Binomial(trials, probability) inverse CDF across 4 lanes.
    public static func binomialInvCDF(
        u: SIMD4<Double>,
        trials: SIMD4<Double>,
        probability: SIMD4<Double>
    ) -> SIMD4<Double> {
        var out = SIMD4<Double>.zero
        for lane in 0..<4 {
            out[lane] = QuantileKernel.binomialInvCDF(
                u: u[lane], trials: trials[lane], probability: probability[lane])
        }
        return out
    }

    /// Binomial(trials, probability) inverse CDF across 8 lanes.
    public static func binomialInvCDF(
        u: SIMD8<Double>,
        trials: SIMD8<Double>,
        probability: SIMD8<Double>
    ) -> SIMD8<Double> {
        var out = SIMD8<Double>.zero
        for lane in 0..<8 {
            out[lane] = QuantileKernel.binomialInvCDF(
                u: u[lane], trials: trials[lane], probability: probability[lane])
        }
        return out
    }

    /// NegativeBinomial(successes, probability) inverse CDF.
    @inline(__always)
    public static func negBinomialInvCDF(u: Double, successes: Double, probability: Double) -> Double {
        QuantileKernel.negBinomialInvCDF(u: u, successes: successes, probability: probability)
    }

    /// NegativeBinomial(successes, probability) inverse CDF across 2 lanes.
    public static func negBinomialInvCDF(
        u: SIMD2<Double>,
        successes: SIMD2<Double>,
        probability: SIMD2<Double>
    ) -> SIMD2<Double> {
        SIMD2<Double>(
            QuantileKernel.negBinomialInvCDF(u: u[0], successes: successes[0], probability: probability[0]),
            QuantileKernel.negBinomialInvCDF(u: u[1], successes: successes[1], probability: probability[1])
        )
    }

    /// NegativeBinomial(successes, probability) inverse CDF across 4 lanes.
    public static func negBinomialInvCDF(
        u: SIMD4<Double>,
        successes: SIMD4<Double>,
        probability: SIMD4<Double>
    ) -> SIMD4<Double> {
        var out = SIMD4<Double>.zero
        for lane in 0..<4 {
            out[lane] = QuantileKernel.negBinomialInvCDF(
                u: u[lane], successes: successes[lane], probability: probability[lane])
        }
        return out
    }

    /// NegativeBinomial(successes, probability) inverse CDF across 8 lanes.
    public static func negBinomialInvCDF(
        u: SIMD8<Double>,
        successes: SIMD8<Double>,
        probability: SIMD8<Double>
    ) -> SIMD8<Double> {
        var out = SIMD8<Double>.zero
        for lane in 0..<8 {
            out[lane] = QuantileKernel.negBinomialInvCDF(
                u: u[lane], successes: successes[lane], probability: probability[lane])
        }
        return out
    }
}

// MARK: - Scalar Safeguarded Quantile Kernels

enum QuantileKernel {
    static func gammaInvCDF(u: Double, shape a: Double) -> Double {
        guard u.isFinite, a.isFinite, u >= 0.0, u <= 1.0, a > 0.0 else { return .nan }
        if u == 0.0 { return 0.0 }
        if u == 1.0 { return .infinity }
        if a == 1.0 { return -SIMDMath.log1p(-u) }

        var x: Double
        if a > 1.0e6 {
            let d = 1.0 / (9.0 * a)
            let z = SIMDDistributions.standardNormalInvCDF(u)
            let w = 1.0 - d + z * d.squareRoot()
            return w > 0.0 ? a * w * w * w : 0.0
        }
        if a >= 1.0 {
            let d = 1.0 / (9.0 * a)
            let z = SIMDDistributions.standardNormalInvCDF(u)
            let w = 1.0 - d + z * d.squareRoot()
            x = w > 0.1 ? a * w * w * w : Swift.max(1.0e-12, a * 0.01)
        } else {
            let x0 = SIMDMath.exp((SIMDMath.log(u) + SIMDMath.lgamma(a + 1.0)) / a)
            x = (x0.isFinite && x0 > 0.0) ? x0 : Double.leastNormalMagnitude
        }

        var lo = 0.0
        var hi =
            a < 1.0 && x < 1.0
            ? Swift.max(x * 2.0, Double.leastNormalMagnitude * 4.0)
            : Swift.max(x * 2.0, a + 10.0 * a.squareRoot() + 20.0)
        var expand = 0
        while expand < 128, SIMDDistributions.regularizedLowerGamma(x: hi, shape: a) < u, hi < 1.0e300 {
            lo = hi
            hi *= 2.0
            expand += 1
        }
        x = Swift.min(Swift.max(x, lo > 0.0 ? lo : Double.leastNormalMagnitude), hi)

        let logGammaA = SIMDMath.lgamma(a)
        var prevSpan = hi - lo
        for iter in 0..<64 {
            let f = SIMDDistributions.regularizedLowerGamma(x: x, shape: a) - u
            if Swift.abs(f) <= 1.0e-14 * Swift.min(1.0, Swift.max(u, 1.0e-12)) { break }
            if f < 0.0 { lo = x } else { hi = x }
            let span = hi - lo
            if span <= 1.0e-14 * Swift.max(Double.leastNormalMagnitude, x) { break }
            let allowHalley = iter.isMultiple(of: 2) || span <= 0.5 * prevSpan
            let ratio = (a - 1.0) / x - 1.0
            let next = halleyBracketStep(
                x: x, lo: lo, hi: hi, f: f, logPdf: (a - 1.0) * SIMDMath.log(x) - x - logGammaA,
                dLogPdf: ratio, allowHalley: allowHalley)
            prevSpan = span
            if next == x { break }
            x = next
        }
        return x
    }

    static func betaInvCDF(u: Double, alpha a: Double, beta b: Double) -> Double {
        guard u.isFinite, a.isFinite, b.isFinite, u >= 0.0, u <= 1.0, a > 0.0, b > 0.0 else { return .nan }
        if u == 0.0 { return 0.0 }
        if u == 1.0 { return 1.0 }
        if a == 1.0, b == 1.0 { return u }
        if a == 1.0 { return 1.0 - SIMDMath.pow(1.0 - u, 1.0 / b) }
        if b == 1.0 { return SIMDMath.pow(u, 1.0 / a) }
        if u > 0.5 { return 1.0 - betaInvCDF(u: 1.0 - u, alpha: b, beta: a) }

        let logBeta = SIMDMath.lgamma(a) + SIMDMath.lgamma(b) - SIMDMath.lgamma(a + b)
        var x = betaInitialGuess(u: u, alpha: a, beta: b, logBeta: logBeta)
        if a > 1.0e6, b > 1.0e6 { return x }
        var lo = 0.0
        var hi = 1.0
        var prevSpan = hi - lo

        for iter in 0..<64 {
            let f = SIMDDistributions.regularizedIncompleteBeta(x: x, alpha: a, beta: b) - u
            if Swift.abs(f) <= 1.0e-14 * Swift.min(1.0, Swift.max(u, 1.0e-12)) { break }
            if f < 0.0 { lo = x } else { hi = x }
            let span = hi - lo
            if span <= 1.0e-14 * Swift.max(Double.leastNormalMagnitude, x) { break }
            let allowHalley = iter.isMultiple(of: 2) || span <= 0.5 * prevSpan
            let dLogPdf = (a - 1.0) / x - (b - 1.0) / (1.0 - x)
            let next = halleyBracketStep(
                x: x, lo: lo, hi: hi, f: f,
                logPdf: (a - 1.0) * SIMDMath.log(x) + (b - 1.0) * SIMDMath.log1p(-x) - logBeta,
                dLogPdf: dLogPdf, allowHalley: allowHalley)
            prevSpan = span
            if next == x { break }
            x = next
        }
        return x
    }

    private static func halleyBracketStep(
        x: Double,
        lo: Double,
        hi: Double,
        f: Double,
        logPdf: Double,
        dLogPdf: Double,
        allowHalley: Bool
    ) -> Double {
        let midpoint = (lo > 0.0 && hi > 100.0 * lo) ? (lo * hi).squareRoot() : 0.5 * (lo + hi)
        guard allowHalley else { return midpoint }
        let pdf = SIMDMath.exp(logPdf)
        guard pdf > 1.0e-300 else { return midpoint }
        let newton = f / pdf
        let denom = 1.0 - 0.5 * newton * dLogPdf
        let step = denom > 0.5 ? newton / denom : newton
        let cand = x - step
        return (cand > lo && cand < hi) ? cand : midpoint
    }

    private static func betaInitialGuess(u: Double, alpha a: Double, beta b: Double, logBeta: Double) -> Double {
        let logTail = SIMDMath.log(u * a) + logBeta
        let xTail = SIMDMath.exp(logTail / a)
        let mean = a / (a + b)
        if xTail.isFinite, xTail > 0.0, xTail < mean, a < 2.0 || b <= 0.5 || u <= 0.01 {
            return Swift.min(Swift.max(xTail, Double.leastNormalMagnitude), 1.0 - 1.0e-15)
        }
        if a > 0.5, b > 0.5 {
            let z = SIMDDistributions.standardNormalInvCDF(u)
            let r = (z * z - 3.0) / 6.0
            let s = 1.0 / (2.0 * a - 1.0)
            let t = 1.0 / (2.0 * b - 1.0)
            let h = 2.0 / (s + t)
            let w = z * (h + r).squareRoot() / h - (t - s) * (r + 5.0 / 6.0 - 2.0 / (3.0 * h))
            let approx = a / (a + b * SIMDMath.exp(2.0 * w))
            if approx.isFinite, approx > 0.0, approx < 1.0 { return approx }
        }
        return (xTail.isFinite && xTail > 0.0 && xTail < 1.0) ? xTail : mean
    }
}

extension QuantileKernel {
    static func poissonInvCDF(u: Double, rate lambda: Double) -> Double {
        guard u.isFinite, lambda.isFinite, u >= 0.0, u <= 1.0, lambda >= 0.0 else { return .nan }
        if lambda == 0.0 || u == 0.0 { return 0.0 }
        if u == 1.0 { return .infinity }

        if lambda <= 30.0 {
            var k = 0
            var pmf = SIMDMath.exp(-lambda)
            var cdf = pmf
            while cdf < u, k < 512 {
                k += 1
                pmf *= lambda / Double(k)
                cdf += pmf
            }
            return Double(k)
        }

        let z = SIMDDistributions.standardNormalInvCDF(u)
        let cf = lambda + z * lambda.squareRoot() + (z * z - 1.0) / 6.0
        if lambda > 1.0e6 { return Swift.max(0.0, cf.rounded()) }
        let guess = Swift.max(0.0, cf.rounded(.down))
        return searchDiscreteCDF(u: u, initialGuess: guess, maxBound: nil) { k in
            1.0 - SIMDDistributions.regularizedLowerGamma(x: lambda, shape: Double(k + 1))
        }
    }

    static func binomialInvCDF(u: Double, trials n: Double, probability p: Double) -> Double {
        guard u.isFinite, n.isFinite, p.isFinite,
            u >= 0.0, u <= 1.0, n >= 0.0, n.rounded() == n, p >= 0.0, p <= 1.0
        else { return .nan }
        if n == 0.0 || p == 0.0 || u == 0.0 { return 0.0 }
        if p == 1.0 || u == 1.0 { return n }

        let maxExactIntDouble = Double(1 << 52)
        let nInt = Int(Swift.min(n, maxExactIntDouble))
        if n <= 64.0, p <= 0.5 {
            var k = 0
            let logOneMinusP = SIMDMath.log1p(-p)
            var pmf = SIMDMath.exp(n * logOneMinusP)
            var cdf = pmf
            let odds = p / (1.0 - p)
            while cdf < u, k < nInt {
                let ratio = Double(nInt - k) / Double(k + 1)
                pmf *= ratio * odds
                k += 1
                cdf += pmf
            }
            return Double(k)
        }

        let mean = n * p
        let std = (n * p * (1.0 - p)).squareRoot()
        let guess = Swift.min(
            Swift.max((mean + SIMDDistributions.standardNormalInvCDF(u) * std).rounded(), 0.0), n)
        if n > 1.0e6 { return guess }
        return searchDiscreteCDF(u: u, initialGuess: guess, maxBound: nInt) { k in
            if k >= nInt { return 1.0 }
            return SIMDDistributions.regularizedIncompleteBeta(x: 1.0 - p, alpha: Double(nInt - k), beta: Double(k + 1))
        }
    }

    static func negBinomialInvCDF(u: Double, successes r: Double, probability p: Double) -> Double {
        guard u.isFinite, r.isFinite, p.isFinite,
            u >= 0.0, u <= 1.0, r > 0.0, p > 0.0, p <= 1.0
        else { return .nan }
        if p == 1.0 || u == 0.0 { return 0.0 }
        if u == 1.0 { return .infinity }

        let q = 1.0 - p
        let mean = r * q / p
        if mean <= 30.0 {
            var k = 0
            var pmf = SIMDMath.exp(r * SIMDMath.log(p))
            var cdf = pmf
            while cdf < u, k < 512 {
                k += 1
                pmf *= ((r + Double(k - 1)) / Double(k)) * q
                cdf += pmf
            }
            if cdf >= u { return Double(k) }
        }

        let std = (r * q / (p * p)).squareRoot()
        let guess = Swift.max(0.0, (mean + SIMDDistributions.standardNormalInvCDF(u) * std).rounded())
        if mean > 1.0e6 || r > 1.0e6 { return guess }
        return searchDiscreteCDF(u: u, initialGuess: guess, maxBound: nil) { k in
            SIMDDistributions.regularizedIncompleteBeta(x: p, alpha: r, beta: Double(k + 1))
        }
    }

    private static func searchDiscreteCDF(
        u: Double,
        initialGuess: Double,
        maxBound: Int?,
        cdfAt: (Int) -> Double
    ) -> Double {
        let cap = maxBound ?? (1 << 52)
        var lo = 0
        let boundedGuess = initialGuess.isFinite ? Swift.min(Swift.max(initialGuess, 0.0), Double(cap)) : Double(cap)
        var hi = Int(boundedGuess)
        if cdfAt(hi) < u {
            var step = 1
            while hi < cap, cdfAt(hi) < u {
                lo = hi + 1
                let nextHi = hi <= cap - step ? hi + step : cap
                hi = nextHi
                step = Swift.min(step * 2, 1 << 24)
            }
        } else {
            var step = 1
            while hi > 0, cdfAt(hi) >= u {
                let prev = hi >= step ? hi - step : 0
                if prev == 0, cdfAt(0) >= u { return 0.0 }
                if cdfAt(prev) < u {
                    lo = prev + 1
                    break
                }
                hi = prev
                step = Swift.min(step * 2, 1 << 24)
            }
        }

        while lo < hi {
            let mid = lo + (hi - lo) / 2
            if cdfAt(mid) >= u { hi = mid } else { lo = mid + 1 }
        }
        return Double(lo)
    }
}
