import SwiftSIMDMath

// MARK: - Public Special & Inverse-CDF Functions (Double / SIMD2 / SIMD4 / SIMD8)

extension SIMDDistributions {
    /// Standard normal cumulative distribution function `Phi(x)`.
    @inline(__always)
    public static func normalCDF(_ x: Double) -> Double {
        normalCDF(SIMD2<Double>(repeating: x))[0]
    }

    /// Standard normal cumulative distribution function `Phi(x)` across 2 lanes.
    @inline(__always)
    public static func normalCDF(_ x: SIMD2<Double>) -> SIMD2<Double> {
        SpecialFunctionKernels.normalCDF(x)
    }

    /// Standard normal cumulative distribution function `Phi(x)` across 4 lanes.
    @inline(__always)
    public static func normalCDF(_ x: SIMD4<Double>) -> SIMD4<Double> {
        SIMD4<Double>(lowHalf: normalCDF(x.lowHalf), highHalf: normalCDF(x.highHalf))
    }

    /// Standard normal cumulative distribution function `Phi(x)` across 8 lanes.
    @inline(__always)
    public static func normalCDF(_ x: SIMD8<Double>) -> SIMD8<Double> {
        SIMD8<Double>(lowHalf: normalCDF(x.lowHalf), highHalf: normalCDF(x.highHalf))
    }

    /// Standard normal inverse CDF `Phi^{-1}(u)`.
    @inline(__always)
    public static func standardNormalInvCDF(_ u: Double) -> Double {
        standardNormalInvCDF(SIMD2<Double>(repeating: u))[0]
    }

    /// Standard normal inverse CDF `Phi^{-1}(u)` across 2 lanes.
    @inline(__always)
    public static func standardNormalInvCDF(_ u: SIMD2<Double>) -> SIMD2<Double> {
        SpecialFunctionKernels.standardNormalInvCDF(u)
    }

    /// Standard normal inverse CDF `Phi^{-1}(u)` across 4 lanes.
    @inline(__always)
    public static func standardNormalInvCDF(_ u: SIMD4<Double>) -> SIMD4<Double> {
        SIMD4<Double>(lowHalf: standardNormalInvCDF(u.lowHalf), highHalf: standardNormalInvCDF(u.highHalf))
    }

    /// Standard normal inverse CDF `Phi^{-1}(u)` across 8 lanes.
    @inline(__always)
    public static func standardNormalInvCDF(_ u: SIMD8<Double>) -> SIMD8<Double> {
        SIMD8<Double>(lowHalf: standardNormalInvCDF(u.lowHalf), highHalf: standardNormalInvCDF(u.highHalf))
    }

    /// Standard Student-t CDF `F_t(t; df)`.
    @inline(__always)
    public static func studentTCDF(_ t: Double, df: Double) -> Double {
        studentTCDF(SIMD2<Double>(repeating: t), df: SIMD2<Double>(repeating: df))[0]
    }

    /// Standard Student-t CDF `F_t(t; df)` across 2 lanes.
    @inline(__always)
    public static func studentTCDF(_ t: SIMD2<Double>, df: SIMD2<Double>) -> SIMD2<Double> {
        SpecialFunctionKernels.studentTCDF(t, df: df)
    }

    /// Standard Student-t CDF `F_t(t; df)` across 4 lanes.
    @inline(__always)
    public static func studentTCDF(_ t: SIMD4<Double>, df: SIMD4<Double>) -> SIMD4<Double> {
        SIMD4<Double>(
            lowHalf: studentTCDF(t.lowHalf, df: df.lowHalf),
            highHalf: studentTCDF(t.highHalf, df: df.highHalf)
        )
    }

    /// Standard Student-t CDF `F_t(t; df)` across 8 lanes.
    @inline(__always)
    public static func studentTCDF(_ t: SIMD8<Double>, df: SIMD8<Double>) -> SIMD8<Double> {
        SIMD8<Double>(
            lowHalf: studentTCDF(t.lowHalf, df: df.lowHalf),
            highHalf: studentTCDF(t.highHalf, df: df.highHalf)
        )
    }

    /// Regularized lower incomplete gamma `P(shape, x)`.
    @inline(__always)
    public static func regularizedLowerGamma(x: Double, shape: Double) -> Double {
        regularizedLowerGamma(x: SIMD2<Double>(repeating: x), shape: SIMD2<Double>(repeating: shape))[0]
    }

    /// Regularized lower incomplete gamma `P(shape, x)` across 2 lanes.
    @inline(__always)
    public static func regularizedLowerGamma(x: SIMD2<Double>, shape: SIMD2<Double>) -> SIMD2<Double> {
        SpecialFunctionKernels.regularizedLowerGamma(x: x, shape: shape)
    }

    /// Regularized lower incomplete gamma `P(shape, x)` across 4 lanes.
    @inline(__always)
    public static func regularizedLowerGamma(x: SIMD4<Double>, shape: SIMD4<Double>) -> SIMD4<Double> {
        SIMD4<Double>(
            lowHalf: regularizedLowerGamma(x: x.lowHalf, shape: shape.lowHalf),
            highHalf: regularizedLowerGamma(x: x.highHalf, shape: shape.highHalf)
        )
    }

    /// Regularized lower incomplete gamma `P(shape, x)` across 8 lanes.
    @inline(__always)
    public static func regularizedLowerGamma(x: SIMD8<Double>, shape: SIMD8<Double>) -> SIMD8<Double> {
        SIMD8<Double>(
            lowHalf: regularizedLowerGamma(x: x.lowHalf, shape: shape.lowHalf),
            highHalf: regularizedLowerGamma(x: x.highHalf, shape: shape.highHalf)
        )
    }

    /// Regularized upper incomplete gamma `Q(shape, x) = Gamma(shape, x) / Gamma(shape)`.
    @inline(__always)
    public static func regularizedUpperGamma(x: Double, shape: Double) -> Double {
        regularizedUpperGamma(x: SIMD2<Double>(repeating: x), shape: SIMD2<Double>(repeating: shape))[0]
    }

    /// Regularized upper incomplete gamma `Q(shape, x)` across 2 lanes.
    @inline(__always)
    public static func regularizedUpperGamma(x: SIMD2<Double>, shape: SIMD2<Double>) -> SIMD2<Double> {
        SpecialFunctionKernels.regularizedUpperGamma(x: x, shape: shape)
    }

    /// Regularized upper incomplete gamma `Q(shape, x)` across 4 lanes.
    @inline(__always)
    public static func regularizedUpperGamma(x: SIMD4<Double>, shape: SIMD4<Double>) -> SIMD4<Double> {
        SIMD4<Double>(
            lowHalf: regularizedUpperGamma(x: x.lowHalf, shape: shape.lowHalf),
            highHalf: regularizedUpperGamma(x: x.highHalf, shape: shape.highHalf)
        )
    }

    /// Regularized upper incomplete gamma `Q(shape, x)` across 8 lanes.
    @inline(__always)
    public static func regularizedUpperGamma(x: SIMD8<Double>, shape: SIMD8<Double>) -> SIMD8<Double> {
        SIMD8<Double>(
            lowHalf: regularizedUpperGamma(x: x.lowHalf, shape: shape.lowHalf),
            highHalf: regularizedUpperGamma(x: x.highHalf, shape: shape.highHalf)
        )
    }

    /// Regularized incomplete beta `I_x(alpha, beta)`.
    @inline(__always)
    public static func regularizedIncompleteBeta(x: Double, alpha: Double, beta: Double) -> Double {
        regularizedIncompleteBeta(
            x: SIMD2<Double>(repeating: x),
            alpha: SIMD2<Double>(repeating: alpha),
            beta: SIMD2<Double>(repeating: beta)
        )[0]
    }

    /// Regularized incomplete beta `I_x(alpha, beta)` across 2 lanes.
    @inline(__always)
    public static func regularizedIncompleteBeta(
        x: SIMD2<Double>,
        alpha: SIMD2<Double>,
        beta: SIMD2<Double>
    ) -> SIMD2<Double> {
        SpecialFunctionKernels.regularizedIncompleteBeta(x: x, alpha: alpha, beta: beta)
    }

    /// Regularized incomplete beta `I_x(alpha, beta)` across 4 lanes.
    @inline(__always)
    public static func regularizedIncompleteBeta(
        x: SIMD4<Double>,
        alpha: SIMD4<Double>,
        beta: SIMD4<Double>
    ) -> SIMD4<Double> {
        SIMD4<Double>(
            lowHalf: regularizedIncompleteBeta(x: x.lowHalf, alpha: alpha.lowHalf, beta: beta.lowHalf),
            highHalf: regularizedIncompleteBeta(x: x.highHalf, alpha: alpha.highHalf, beta: beta.highHalf)
        )
    }

    /// Regularized incomplete beta `I_x(alpha, beta)` across 8 lanes.
    @inline(__always)
    public static func regularizedIncompleteBeta(
        x: SIMD8<Double>,
        alpha: SIMD8<Double>,
        beta: SIMD8<Double>
    ) -> SIMD8<Double> {
        SIMD8<Double>(
            lowHalf: regularizedIncompleteBeta(x: x.lowHalf, alpha: alpha.lowHalf, beta: beta.lowHalf),
            highHalf: regularizedIncompleteBeta(x: x.highHalf, alpha: alpha.highHalf, beta: beta.highHalf)
        )
    }
}

extension SIMDDistributions {
    /// Gamma(shape, rate = 1) inverse CDF.
    @inline(__always)
    public static func gammaInvCDF(u: Double, shape: Double) -> Double {
        gammaInvCDF(u: SIMD2<Double>(repeating: u), shape: SIMD2<Double>(repeating: shape))[0]
    }

    /// Gamma(shape, rate = 1) inverse CDF across 2 lanes.
    @inline(__always)
    public static func gammaInvCDF(u: SIMD2<Double>, shape: SIMD2<Double>) -> SIMD2<Double> {
        SpecialFunctionKernels.gammaInvCDF(u: u, shape: shape)
    }

    /// Gamma(shape, rate = 1) inverse CDF across 4 lanes.
    @inline(__always)
    public static func gammaInvCDF(u: SIMD4<Double>, shape: SIMD4<Double>) -> SIMD4<Double> {
        SIMD4<Double>(
            lowHalf: gammaInvCDF(u: u.lowHalf, shape: shape.lowHalf),
            highHalf: gammaInvCDF(u: u.highHalf, shape: shape.highHalf)
        )
    }

    /// Gamma(shape, rate = 1) inverse CDF across 8 lanes.
    @inline(__always)
    public static func gammaInvCDF(u: SIMD8<Double>, shape: SIMD8<Double>) -> SIMD8<Double> {
        SIMD8<Double>(
            lowHalf: gammaInvCDF(u: u.lowHalf, shape: shape.lowHalf),
            highHalf: gammaInvCDF(u: u.highHalf, shape: shape.highHalf)
        )
    }

    /// Beta(alpha, beta) inverse CDF.
    @inline(__always)
    public static func betaInvCDF(u: Double, alpha: Double, beta: Double) -> Double {
        betaInvCDF(
            u: SIMD2<Double>(repeating: u),
            alpha: SIMD2<Double>(repeating: alpha),
            beta: SIMD2<Double>(repeating: beta)
        )[0]
    }

    /// Beta(alpha, beta) inverse CDF across 2 lanes.
    @inline(__always)
    public static func betaInvCDF(
        u: SIMD2<Double>,
        alpha: SIMD2<Double>,
        beta: SIMD2<Double>
    ) -> SIMD2<Double> {
        SpecialFunctionKernels.betaInvCDF(u: u, alpha: alpha, beta: beta)
    }

    /// Beta(alpha, beta) inverse CDF across 4 lanes.
    @inline(__always)
    public static func betaInvCDF(
        u: SIMD4<Double>,
        alpha: SIMD4<Double>,
        beta: SIMD4<Double>
    ) -> SIMD4<Double> {
        SIMD4<Double>(
            lowHalf: betaInvCDF(u: u.lowHalf, alpha: alpha.lowHalf, beta: beta.lowHalf),
            highHalf: betaInvCDF(u: u.highHalf, alpha: alpha.highHalf, beta: beta.highHalf)
        )
    }

    /// Beta(alpha, beta) inverse CDF across 8 lanes.
    @inline(__always)
    public static func betaInvCDF(
        u: SIMD8<Double>,
        alpha: SIMD8<Double>,
        beta: SIMD8<Double>
    ) -> SIMD8<Double> {
        SIMD8<Double>(
            lowHalf: betaInvCDF(u: u.lowHalf, alpha: alpha.lowHalf, beta: beta.lowHalf),
            highHalf: betaInvCDF(u: u.highHalf, alpha: alpha.highHalf, beta: beta.highHalf)
        )
    }

    /// Poisson(rate) inverse CDF.
    @inline(__always)
    public static func poissonInvCDF(u: Double, rate: Double) -> Double {
        SpecialFunctionKernels.poissonInvCDF(u: u, rate: rate)
    }

    /// Poisson(rate) inverse CDF across 2 lanes.
    public static func poissonInvCDF(u: SIMD2<Double>, rate: SIMD2<Double>) -> SIMD2<Double> {
        SIMD2<Double>(
            SpecialFunctionKernels.poissonInvCDF(u: u[0], rate: rate[0]),
            SpecialFunctionKernels.poissonInvCDF(u: u[1], rate: rate[1])
        )
    }

    /// Poisson(rate) inverse CDF across 4 lanes.
    public static func poissonInvCDF(u: SIMD4<Double>, rate: SIMD4<Double>) -> SIMD4<Double> {
        var out = SIMD4<Double>.zero
        for lane in 0..<4 { out[lane] = SpecialFunctionKernels.poissonInvCDF(u: u[lane], rate: rate[lane]) }
        return out
    }

    /// Poisson(rate) inverse CDF across 8 lanes.
    public static func poissonInvCDF(u: SIMD8<Double>, rate: SIMD8<Double>) -> SIMD8<Double> {
        var out = SIMD8<Double>.zero
        for lane in 0..<8 { out[lane] = SpecialFunctionKernels.poissonInvCDF(u: u[lane], rate: rate[lane]) }
        return out
    }

    /// Binomial(trials, probability) inverse CDF.
    @inline(__always)
    public static func binomialInvCDF(u: Double, trials: Double, probability: Double) -> Double {
        SpecialFunctionKernels.binomialInvCDF(u: u, trials: trials, probability: probability)
    }

    /// Binomial(trials, probability) inverse CDF across 2 lanes.
    public static func binomialInvCDF(
        u: SIMD2<Double>,
        trials: SIMD2<Double>,
        probability: SIMD2<Double>
    ) -> SIMD2<Double> {
        SIMD2<Double>(
            SpecialFunctionKernels.binomialInvCDF(u: u[0], trials: trials[0], probability: probability[0]),
            SpecialFunctionKernels.binomialInvCDF(u: u[1], trials: trials[1], probability: probability[1])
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
            out[lane] = SpecialFunctionKernels.binomialInvCDF(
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
            out[lane] = SpecialFunctionKernels.binomialInvCDF(
                u: u[lane], trials: trials[lane], probability: probability[lane])
        }
        return out
    }

    /// NegativeBinomial(successes, probability) inverse CDF.
    @inline(__always)
    public static func negBinomialInvCDF(u: Double, successes: Double, probability: Double) -> Double {
        SpecialFunctionKernels.negBinomialInvCDF(u: u, successes: successes, probability: probability)
    }

    /// NegativeBinomial(successes, probability) inverse CDF across 2 lanes.
    public static func negBinomialInvCDF(
        u: SIMD2<Double>,
        successes: SIMD2<Double>,
        probability: SIMD2<Double>
    ) -> SIMD2<Double> {
        SIMD2<Double>(
            SpecialFunctionKernels.negBinomialInvCDF(u: u[0], successes: successes[0], probability: probability[0]),
            SpecialFunctionKernels.negBinomialInvCDF(u: u[1], successes: successes[1], probability: probability[1])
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
            out[lane] = SpecialFunctionKernels.negBinomialInvCDF(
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
            out[lane] = SpecialFunctionKernels.negBinomialInvCDF(
                u: u[lane], successes: successes[lane], probability: probability[lane])
        }
        return out
    }
}

// MARK: - Native NEON SIMD2 Special Function Kernels

enum SpecialFunctionKernels {
    @inline(__always)
    static func stirlingSeries(_ a: SIMD2<Double>) -> SIMD2<Double> {
        let inv = 1.0 / a
        let inv2 = inv * inv
        let p0 = 1.0 / 1188.0 + inv2 * (-691.0 / 360_360.0)
        let p1 = -1.0 / 1680.0 + inv2 * p0
        let p2 = 1.0 / 1260.0 + inv2 * p1
        let p3 = -1.0 / 360.0 + inv2 * p2
        return inv * (1.0 / 12.0 + inv2 * p3)
    }

    @inline(__always)
    static func logRatioMinusOffset(ratio: SIMD2<Double>, offset u: SIMD2<Double>) -> SIMD2<Double> {
        let small = SIMDMath.abs(u) .<= 0.3
        var res = SIMD2<Double>.zero
        if any(small) {
            let su = u.replacing(with: 0.0, where: .!small)
            let v = su / (2.0 + su)
            let v2 = v * v
            let p0 = 1.0 / 15.0 + v2 * (1.0 / 17.0)
            let p1 = 1.0 / 11.0 + v2 * (1.0 / 13.0 + v2 * p0)
            let p2 = 1.0 / 7.0 + v2 * (1.0 / 9.0 + v2 * p1)
            let poly = 1.0 / 3.0 + v2 * (1.0 / 5.0 + v2 * p2)
            let val = (-su * su) / (2.0 + su) + 2.0 * v * v2 * poly
            res = res.replacing(with: val, where: small)
        }
        let large = .!small
        if any(large) {
            let sr = ratio.replacing(with: 1.0, where: small)
            res = res.replacing(with: SIMDMath.log(sr) - u, where: large)
        }
        return res
    }

    @inline(__always)
    static func normalCDF(_ x: SIMD2<Double>) -> SIMD2<Double> {
        let invSqrt2Hi = SIMD2<Double>(repeating: 0x1.6a09e667f3bcdp-1)
        let invSqrt2Lo = SIMD2<Double>(repeating: -0x1.bdd3413b26456p-55)
        let invSqrtPi = 0.56418958354775627928
        let nx = -x
        let yHi = nx * invSqrt2Hi
        var res = 0.5 * SIMDMath.erfc(yHi)
        let needCorr = (x .< -2.0) .& (x .> -38.5)
        if any(needCorr) {
            let yLo = (-yHi).addingProduct(nx, invSqrt2Hi) + nx * invSqrt2Lo
            let safeY = yHi.replacing(with: 0.0, where: .!needCorr)
            let eHalf = SIMDMath.exp(-0.5 * safeY * safeY)
            let corr = (invSqrtPi * eHalf) * (eHalf * yLo)
            res = res.replacing(with: SIMDMath.max(res - corr, SIMD2<Double>.zero), where: needCorr)
        }
        return res
    }
}

extension SpecialFunctionKernels {
    @inline(__always)
    static func regularizedLowerGamma(x: SIMD2<Double>, shape: SIMD2<Double>) -> SIMD2<Double> {
        regularizedGammaSIMD2(x: x, shape: shape, useUpper: false)
    }

    @inline(__always)
    static func regularizedUpperGamma(x: SIMD2<Double>, shape: SIMD2<Double>) -> SIMD2<Double> {
        regularizedGammaSIMD2(x: x, shape: shape, useUpper: true)
    }

    @inline(__always)
    private static func regularizedGammaSIMD2(
        x: SIMD2<Double>,
        shape: SIMD2<Double>,
        useUpper: Bool
    ) -> SIMD2<Double> {
        let isValid = (x .== x) .& (shape .> 0.0) .& (shape .< .infinity)
        let isInterior = isValid .& (x .> 0.0) .& (x .< .infinity)
        if all(isInterior), shape[0] == shape[1], shape[0] >= 1.0, shape[0] <= 12.0,
            shape[0].rounded() == shape[0], useUpper || all(x .>= 0.5 * shape)
        {
            let n = Int(shape[0])
            var sum = SIMD2<Double>(repeating: 1.0)
            for k in stride(from: n - 1, through: 1, by: -1) {
                sum = 1.0 + sum * (x / Double(k))
            }
            let tail = SIMDMath.exp(-x) * sum
            let val = useUpper ? tail : (1.0 - tail)
            return SIMDMath.min(SIMDMath.max(val, SIMD2<Double>.zero), SIMD2<Double>(repeating: 1.0))
        }

        var res = SIMD2<Double>.zero
        if any(isInterior) {
            let sx = x.replacing(with: 1.0, where: .!isInterior)
            let sa = shape.replacing(with: 1.0, where: .!isInterior)
            let isSmallA = isInterior .& (sa .< 12.0)
            let lgSmall = any(isSmallA) ? SIMDMath.lgamma(sa.replacing(with: 1.0, where: .!isSmallA)) : .zero
            let (cdf, _) = gammaCDFAndFrontSIMD2(
                x: sx, shape: sa, logGammaSmall: lgSmall,
                useUpper: SIMDMask<SIMD2<Int64>>(repeating: useUpper), active: isInterior
            )
            res = res.replacing(with: cdf, where: isInterior)
        }

        res = res.replacing(with: useUpper ? 1.0 : 0.0, where: isValid .& (x .<= 0.0))
        res = res.replacing(with: useUpper ? 0.0 : 1.0, where: isValid .& (x .== .infinity))
        return res.replacing(with: .nan, where: .!isValid)
    }

    @inline(__always)
    static func gammaFrontSIMD2(
        x: SIMD2<Double>,
        shape a: SIMD2<Double>,
        logGammaSmall: SIMD2<Double>
    ) -> SIMD2<Double> {
        let isLarge = a .>= 12.0
        var front = SIMD2<Double>.zero
        if any(isLarge) {
            let sa = a.replacing(with: 12.0, where: .!isLarge)
            let sx = x.replacing(with: 12.0, where: .!isLarge)
            let u = (sx - sa) / sa
            let logDiff = logRatioMinusOffset(ratio: sx / sa, offset: u)
            let val = (sa * (0.5 / Double.pi)).squareRoot() * SIMDMath.exp(sa * logDiff - stirlingSeries(sa))
            front = front.replacing(with: val, where: isLarge)
        }
        let isSmall = .!isLarge
        if any(isSmall) {
            let sa = a.replacing(with: 1.0, where: isLarge)
            let sx = x.replacing(with: 1.0, where: isLarge)
            let val = SIMDMath.exp(-sx + sa * SIMDMath.log(sx) - logGammaSmall)
            front = front.replacing(with: val, where: isSmall)
        }
        return front
    }

    @inline(__always)
    static func gammaCDFAndFrontSIMD2(
        x: SIMD2<Double>,
        shape: SIMD2<Double>,
        logGammaSmall: SIMD2<Double>,
        useUpper: SIMDMask<SIMD2<Int64>>,
        active: SIMDMask<SIMD2<Int64>>
    ) -> (cdf: SIMD2<Double>, front: SIMD2<Double>) {
        let front = gammaFrontSIMD2(x: x, shape: shape, logGammaSmall: logGammaSmall)
        let useSeries = active .& (x .< shape + 1.0)
        let useCF = active .& (.!useSeries)
        var cdf = SIMD2<Double>.zero
        if any(useSeries) {
            let sum = gammaSeriesSIMD2(x: x, a: shape, active: useSeries)
            let pVal = SIMDMath.min(SIMDMath.max(sum * front, SIMD2<Double>.zero), SIMD2<Double>(repeating: 1.0))
            let val = pVal.replacing(with: 1.0 - pVal, where: useUpper)
            cdf = cdf.replacing(with: val, where: useSeries)
        }
        if any(useCF) {
            let h = gammaContinuedFractionSIMD2(x: x, a: shape, active: useCF)
            let qVal = SIMDMath.min(SIMDMath.max(front * h, SIMD2<Double>.zero), SIMD2<Double>(repeating: 1.0))
            let val = (1.0 - qVal).replacing(with: qVal, where: useUpper)
            cdf = cdf.replacing(with: val, where: useCF)
        }
        return (cdf, front)
    }

    private static func gammaSeriesSIMD2(
        x: SIMD2<Double>,
        a: SIMD2<Double>,
        active initialActive: SIMDMask<SIMD2<Int64>>
    ) -> SIMD2<Double> {
        var active = initialActive
        var ap = a
        var term = 1.0 / a
        var sum = term
        for _ in 0..<2000 {
            if !any(active) { break }
            ap += 1.0
            let nextTerm = term * (x / ap)
            let nextSum = sum + nextTerm
            term = term.replacing(with: nextTerm, where: active)
            sum = sum.replacing(with: nextSum, where: active)
            active .&= term .> sum * 1.0e-15
        }
        return sum
    }

    private static func gammaContinuedFractionSIMD2(
        x: SIMD2<Double>,
        a: SIMD2<Double>,
        active initialActive: SIMDMask<SIMD2<Int64>>
    ) -> SIMD2<Double> {
        let fpMin = SIMD2<Double>(repeating: 1.0e-300)
        var active = initialActive
        var b = x + 1.0 - a
        var c = SIMD2<Double>(repeating: 1.0e300)
        var d = 1.0 / b.replacing(with: 1.0, where: SIMDMath.abs(b) .< fpMin)
        var h = d
        for i in 1...2000 {
            if !any(active) { break }
            let di = Double(i)
            let an = -di * (di - a)
            let nextB = b + 2.0
            var nextD = an * d + nextB
            nextD = nextD.replacing(with: fpMin, where: SIMDMath.abs(nextD) .< fpMin)
            var nextC = nextB + an / c
            nextC = nextC.replacing(with: fpMin, where: SIMDMath.abs(nextC) .< fpMin)
            nextD = 1.0 / nextD
            let delta = nextD * nextC
            let nextH = h * delta
            b = b.replacing(with: nextB, where: active)
            d = d.replacing(with: nextD, where: active)
            c = c.replacing(with: nextC, where: active)
            h = h.replacing(with: nextH, where: active)
            let stillActive = SIMDMath.abs(delta - 1.0) .> 1.0e-15
            active .&= stillActive
        }
        return h
    }

    @inline(__always)
    private static func powInt(_ x: SIMD2<Double>, _ n: Int) -> SIMD2<Double> {
        var res = SIMD2<Double>(repeating: 1.0)
        var base = x
        var e = n
        while e > 0 {
            if (e & 1) != 0 { res *= base }
            e >>= 1
            if e > 0 { base *= base }
        }
        return res
    }

    @inline(__always)
    private static func betaPolyIntBeta(
        x: SIMD2<Double>,
        oneMinusX: SIMD2<Double>,
        alpha: SIMD2<Double>,
        m: Int
    ) -> SIMD2<Double> {
        let xa: SIMD2<Double> =
            if alpha[0] == alpha[1], alpha[0] >= 1.0, alpha[0] <= 8.0, alpha[0].rounded() == alpha[0] {
                powInt(x, Int(alpha[0]))
            } else {
                SIMDMath.exp(alpha * SIMDMath.log(x).replacing(with: SIMDMath.log1p(-oneMinusX), where: x .> 0.5))
            }
        var term = SIMD2<Double>(repeating: 1.0)
        var sum = term
        for k in 1..<m {
            term *= (alpha + Double(k - 1)) * (oneMinusX / Double(k))
            sum += term
        }
        return SIMDMath.min(SIMDMath.max(xa * sum, SIMD2<Double>.zero), SIMD2<Double>(repeating: 1.0))
    }

    @inline(__always)
    static func regularizedIncompleteBeta(
        x: SIMD2<Double>,
        alpha: SIMD2<Double>,
        beta: SIMD2<Double>
    ) -> SIMD2<Double> {
        regularizedIncompleteBetaPair(x: x, oneMinusX: 1.0 - x, alpha: alpha, beta: beta)
    }

    @inline(__always)
    static func regularizedIncompleteBetaPair(
        x: SIMD2<Double>,
        oneMinusX: SIMD2<Double>,
        alpha: SIMD2<Double>,
        beta: SIMD2<Double>
    ) -> SIMD2<Double> {
        let isValid = (x .== x) .& (alpha .> 0.0) .& (alpha .< .infinity) .& (beta .> 0.0) .& (beta .< .infinity)
        let isInterior = isValid .& (x .> 0.0) .& (x .< 1.0)
        if all(isInterior) {
            if beta[0] == beta[1], beta[0] >= 1.0, beta[0] <= 8.0, beta[0].rounded() == beta[0] {
                return betaPolyIntBeta(x: x, oneMinusX: oneMinusX, alpha: alpha, m: Int(beta[0]))
            }
            if alpha[0] == alpha[1], alpha[0] >= 1.0, alpha[0] <= 8.0, alpha[0].rounded() == alpha[0],
                all(x .>= alpha / (alpha + beta))
            {
                return 1.0 - betaPolyIntBeta(x: oneMinusX, oneMinusX: x, alpha: beta, m: Int(alpha[0]))
            }
        }

        var res = SIMD2<Double>.zero
        if any(isInterior) {
            let sx = x.replacing(with: 0.5, where: .!isInterior)
            let s1mX = oneMinusX.replacing(with: 0.5, where: .!isInterior)
            let sa = alpha.replacing(with: 1.0, where: .!isInterior)
            let sb = beta.replacing(with: 1.0, where: .!isInterior)
            let bothSmall = isInterior .& (sa .< 12.0) .& (sb .< 12.0)
            let lbSmall =
                any(bothSmall)
                ? (SIMDMath.lgamma(sa.replacing(with: 1.0, where: .!bothSmall))
                    + SIMDMath.lgamma(sb.replacing(with: 1.0, where: .!bothSmall))
                    - SIMDMath.lgamma((sa + sb).replacing(with: 2.0, where: .!bothSmall)))
                : .zero
            let (cdf, _) = betaCDFAndFrontSIMD2(
                x: sx, oneMinusX: s1mX, alpha: sa, beta: sb, logBetaSmall: lbSmall,
                useUpper: SIMDMask<SIMD2<Int64>>(repeating: false), active: isInterior
            )
            res = res.replacing(with: cdf, where: isInterior)
        }

        res = res.replacing(with: 0.0, where: isValid .& (x .<= 0.0))
        res = res.replacing(with: 1.0, where: isValid .& (x .>= 1.0))
        return res.replacing(with: .nan, where: .!isValid)
    }

    @inline(__always)
    static func betaFrontSIMD2(
        x: SIMD2<Double>,
        oneMinusX: SIMD2<Double>,
        alpha a: SIMD2<Double>,
        beta b: SIMD2<Double>,
        logBetaSmall: SIMD2<Double>
    ) -> SIMD2<Double> {
        let logX = SIMDMath.log(x).replacing(with: SIMDMath.log1p(-oneMinusX), where: x .> 0.5)
        let log1mX = SIMDMath.log(oneMinusX).replacing(with: SIMDMath.log1p(-x), where: oneMinusX .> 0.5)
        let aLarge = a .>= 12.0
        let bLarge = b .>= 12.0
        let bothLarge = aLarge .& bLarge
        let bothSmall = (.!aLarge) .& (.!bLarge)
        let oneLarge = aLarge .!= bLarge
        var front = SIMD2<Double>.zero

        if any(bothLarge) {
            let sa = a.replacing(with: 12.0, where: .!bothLarge)
            let sb = b.replacing(with: 12.0, where: .!bothLarge)
            let sx = x.replacing(with: 0.5, where: .!bothLarge)
            let s1mX = oneMinusX.replacing(with: 0.5, where: .!bothLarge)
            let sum = sa + sb
            let mu = sa / sum
            let oneMinusMu = sb / sum
            let u = (sx - mu) / mu
            let v = (s1mX - oneMinusMu) / oneMinusMu
            let sDiff = stirlingSeries(sum) - stirlingSeries(sa) - stirlingSeries(sb)
            let scale = ((sa * sb) / (2.0 * Double.pi * sum)).squareRoot()
            let logU = logRatioMinusOffset(ratio: sx / mu, offset: u)
            let logV = logRatioMinusOffset(ratio: s1mX / oneMinusMu, offset: v)
            let val = scale * SIMDMath.exp(sa * logU + sb * logV + sDiff)
            front = front.replacing(with: val, where: bothLarge)
        }
        if any(oneLarge) {
            let sa = a.replacing(with: 12.0, where: .!oneLarge)
            let sb = b.replacing(with: 1.0, where: .!oneLarge)
            let hi = SIMDMath.max(sa, sb)
            let lo = SIMDMath.min(sa, sb)
            let r = lo / hi
            let lgRatio =
                hi * logRatioMinusOffset(ratio: 1.0 + r, offset: r) - 0.5 * SIMDMath.log1p(r)
                + lo * SIMDMath.log(hi + lo) + stirlingSeries(hi + lo) - stirlingSeries(hi) - SIMDMath.lgamma(lo)
            let val = SIMDMath.exp(sa * logX + sb * log1mX + lgRatio)
            front = front.replacing(with: val, where: oneLarge)
        }
        if any(bothSmall) {
            let val = SIMDMath.exp(a * logX + b * log1mX - logBetaSmall)
            front = front.replacing(with: val, where: bothSmall)
        }
        return front
    }

    @inline(__always)
    static func betaCDFAndFrontSIMD2(
        x: SIMD2<Double>,
        oneMinusX: SIMD2<Double>,
        alpha: SIMD2<Double>,
        beta: SIMD2<Double>,
        logBetaSmall: SIMD2<Double>,
        useUpper: SIMDMask<SIMD2<Int64>>,
        active: SIMDMask<SIMD2<Int64>>
    ) -> (cdf: SIMD2<Double>, front: SIMD2<Double>) {
        let front = betaFrontSIMD2(x: x, oneMinusX: oneMinusX, alpha: alpha, beta: beta, logBetaSmall: logBetaSmall)
        let reflect = x .>= (alpha + 1.0) / (alpha + beta + 2.0)
        let cfX = x.replacing(with: oneMinusX, where: reflect)
        let cfA = alpha.replacing(with: beta, where: reflect)
        let cfB = beta.replacing(with: alpha, where: reflect)
        let cf = betaContinuedFractionSIMD2(x: cfX, a: cfA, b: cfB, active: active)
        let raw = front * cf / cfA
        let folded = raw.replacing(with: 1.0 - raw, where: reflect .!= useUpper)
        let clamped = SIMDMath.min(SIMDMath.max(folded, SIMD2<Double>.zero), SIMD2<Double>(repeating: 1.0))
        return (clamped, front)
    }

    private static func betaContinuedFractionSIMD2(
        x: SIMD2<Double>,
        a: SIMD2<Double>,
        b: SIMD2<Double>,
        active initialActive: SIMDMask<SIMD2<Int64>>
    ) -> SIMD2<Double> {
        let eps = 1.0e-15
        let fpMin = SIMD2<Double>(repeating: 1.0e-300)
        let qab = a + b
        let qap = a + 1.0
        let qam = a - 1.0
        var c = SIMD2<Double>(repeating: 1.0)
        var d = 1.0 - qab * x / qap
        d = 1.0 / d.replacing(with: fpMin, where: SIMDMath.abs(d) .< fpMin)
        var h = d
        var active = initialActive

        for m in 1...1000 {
            if !any(active) { break }
            let dm = Double(m)
            let m2 = 2.0 * dm
            let aaEven = dm * (b - dm) * x / ((qam + m2) * (a + m2))
            var nextD = 1.0 + aaEven * d
            nextD = 1.0 / nextD.replacing(with: fpMin, where: SIMDMath.abs(nextD) .< fpMin)
            var nextC = 1.0 + aaEven / c
            nextC = nextC.replacing(with: fpMin, where: SIMDMath.abs(nextC) .< fpMin)
            var nextH = h * nextD * nextC

            let aaOdd = -(a + dm) * (qab + dm) * x / ((a + m2) * (qap + m2))
            nextD = 1.0 + aaOdd * nextD
            nextD = 1.0 / nextD.replacing(with: fpMin, where: SIMDMath.abs(nextD) .< fpMin)
            nextC = 1.0 + aaOdd / nextC
            nextC = nextC.replacing(with: fpMin, where: SIMDMath.abs(nextC) .< fpMin)
            let del = nextD * nextC
            nextH *= del

            d = d.replacing(with: nextD, where: active)
            c = c.replacing(with: nextC, where: active)
            h = h.replacing(with: nextH, where: active)
            let stillActive = SIMDMath.abs(del - 1.0) .>= eps
            active .&= stillActive
        }
        return h
    }
}

extension SpecialFunctionKernels {
    static func studentTCDF(_ t: SIMD2<Double>, df: SIMD2<Double>) -> SIMD2<Double> {
        let isValid = (t .== t) .& (df .> 0.0) .& (df .< .infinity)
        let t2 = t * t
        let isFiniteT = isValid .& (t2 .< .infinity)
        let useCenter = isFiniteT .& (t2 .< 1.0)
        let useTail = isFiniteT .& (.!useCenter)
        var res = SIMD2<Double>.zero

        if any(useCenter) {
            let safeT2 = t2.replacing(with: 0.0, where: .!useCenter)
            let safeDF = df.replacing(with: 1.0, where: .!useCenter)
            let denom = safeDF + safeT2
            let u = safeT2 / denom
            let oneMinusU = safeDF / denom
            let centerHalf =
                0.5
                * regularizedIncompleteBetaPair(
                    x: u, oneMinusX: oneMinusU, alpha: SIMD2<Double>(repeating: 0.5), beta: 0.5 * safeDF)
            let centerVal = (0.5 - centerHalf).replacing(with: 0.5 + centerHalf, where: t .> 0.0)
            res = res.replacing(with: centerVal, where: useCenter)
        }

        if any(useTail) {
            let safeT2 = t2.replacing(with: 1.0, where: .!useTail)
            let safeDF = df.replacing(with: 1.0, where: .!useTail)
            let denom = safeDF + safeT2
            let w = safeDF / denom
            let oneMinusW = safeT2 / denom
            let halfTail =
                0.5
                * regularizedIncompleteBetaPair(
                    x: w, oneMinusX: oneMinusW, alpha: 0.5 * safeDF, beta: SIMD2<Double>(repeating: 0.5))
            let tailVal = halfTail.replacing(with: 1.0 - halfTail, where: t .> 0.0)
            res = res.replacing(with: tailVal, where: useTail)
        }

        res = res.replacing(with: 0.5, where: isValid .& (t .== 0.0))
        res = res.replacing(with: 1.0, where: isValid .& (t .== .infinity))
        res = res.replacing(with: 0.0, where: isValid .& (t .== -.infinity))
        return res.replacing(with: .nan, where: .!isValid)
    }

    @inline(__always)
    static func standardNormalInvCDF(_ u: SIMD2<Double>) -> SIMD2<Double> {
        let isValid = (u .>= 0.0) .& (u .<= 1.0)
        let isInterior = (u .> 0.0) .& (u .< 1.0)
        let q = u - 0.5
        let isCentral = isInterior .& (SIMDMath.abs(q) .<= 0.425)
        let isTail = isInterior .& (.!isCentral)
        var x = SIMD2<Double>.zero

        if any(isCentral) {
            let safeQ = q.replacing(with: 0.0, where: .!isCentral)
            let r = 0.180625 - safeQ * safeQ
            let num =
                (((((((2.5090809287301226727e3 * r + 3.3430575583588128105e4) * r
                    + 6.7265770927008700853e4) * r + 4.5921953931549871457e4) * r
                    + 1.3731693765509461125e4) * r + 1.9715909503065514427e3) * r
                    + 1.3314166789178437745e2) * r + 3.3871328727963666080) * safeQ
            let den =
                (((((((5.2264952788528545610e3 * r + 2.8729085735721942674e4) * r
                    + 3.9307895800092710610e4) * r + 2.1213794301586595867e4) * r
                    + 5.3941960214247511077e3) * r + 6.8718700749205790830e2) * r
                    + 4.2313330701600911252e1) * r + 1.0)
            x = x.replacing(with: num / den, where: isCentral)
        }

        if any(isTail) {
            let safeU = u.replacing(with: 0.5, where: .!isTail)
            let p = safeU.replacing(with: 1.0 - safeU, where: q .>= 0.0)
            let r = (-SIMDMath.log(p)).squareRoot()
            let isMid = isTail .& (r .<= 5.0)
            let isFar = isTail .& (.!isMid)
            var mag = SIMD2<Double>.zero

            if any(isMid) {
                let t = r - 1.6
                let num =
                    (((((((7.74545014278341407640e-4 * t + 2.27238449892691845833e-2) * t
                        + 2.41780725177450611770e-1) * t + 1.27045825245236838258) * t
                        + 3.64784832476320460504) * t + 5.76949722146069140550) * t
                        + 4.63033784615654529590) * t + 1.42343711074968357734)
                let den =
                    (((((((1.05075007164441684324e-9 * t + 5.47593808499534494600e-4) * t
                        + 1.51986665636164571966e-2) * t + 1.48103976427480074590e-1) * t
                        + 6.89767334985100004550e-1) * t + 1.67638483018380384940) * t
                        + 2.05319162663775882187) * t + 1.0)
                mag = mag.replacing(with: num / den, where: isMid)
            }

            if any(isFar) {
                let t = r - 5.0
                let num =
                    (((((((2.01033439929228813265e-7 * t + 2.71155556874348757815e-5) * t
                        + 1.24266094738807843860e-3) * t + 2.65321895265761230930e-2) * t
                        + 2.96560571828504891230e-1) * t + 1.78482653991729133580) * t
                        + 5.46378491116411436990) * t + 6.65790464350110377720)
                let den =
                    (((((((2.04426310338993978564e-15 * t + 1.42151175831644588870e-7) * t
                        + 1.84631831751005468180e-5) * t + 7.86869131145613259100e-4) * t
                        + 1.48753612908506148525e-2) * t + 1.36929880922735805310e-1) * t
                        + 5.99832206555887937690e-1) * t + 1.0)
                mag = mag.replacing(with: num / den, where: isFar)
            }

            let signedMag = mag.replacing(with: -mag, where: q .< 0.0)
            x = x.replacing(with: signedMag, where: isTail)
        }

        x = x.replacing(with: -.infinity, where: u .== 0.0)
        x = x.replacing(with: .infinity, where: u .== 1.0)
        return x.replacing(with: .nan, where: .!isValid)
    }
}

// Scalar gammaInvCDF & betaInvCDF moved to vectorized SIMD2 kernels in SpecialFunctions+InvCDF.swift

extension SpecialFunctionKernels {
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
