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
        DistributionRecipes.standardNormalCDF(x, using: SIMDDistributionBackend<SIMD2<Double>>.self)
    }

    /// Standard normal cumulative distribution function `Phi(x)` across 4 lanes.
    @inline(__always)
    public static func normalCDF(_ x: SIMD4<Double>) -> SIMD4<Double> {
        DistributionRecipes.standardNormalCDF(x, using: SIMDDistributionBackend<SIMD4<Double>>.self)
    }

    /// Standard normal cumulative distribution function `Phi(x)` across 8 lanes.
    @inline(__always)
    public static func normalCDF(_ x: SIMD8<Double>) -> SIMD8<Double> {
        DistributionRecipes.standardNormalCDF(x, using: SIMDDistributionBackend<SIMD8<Double>>.self)
    }

    /// Standard normal inverse CDF `Phi^{-1}(u)`.
    @inline(__always)
    public static func standardNormalInvCDF(_ u: Double) -> Double {
        standardNormalInvCDF(SIMD2<Double>(repeating: u))[0]
    }

    /// Standard normal inverse CDF `Phi^{-1}(u)` across 2 lanes.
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
        SpecialFunctionKernels.gammaInvCDF(u: u, shape: shape)
    }

    /// Gamma(shape, rate = 1) inverse CDF across 2 lanes.
    public static func gammaInvCDF(u: SIMD2<Double>, shape: SIMD2<Double>) -> SIMD2<Double> {
        SIMD2<Double>(
            SpecialFunctionKernels.gammaInvCDF(u: u[0], shape: shape[0]),
            SpecialFunctionKernels.gammaInvCDF(u: u[1], shape: shape[1])
        )
    }

    /// Gamma(shape, rate = 1) inverse CDF across 4 lanes.
    public static func gammaInvCDF(u: SIMD4<Double>, shape: SIMD4<Double>) -> SIMD4<Double> {
        var out = SIMD4<Double>.zero
        for lane in 0..<4 { out[lane] = SpecialFunctionKernels.gammaInvCDF(u: u[lane], shape: shape[lane]) }
        return out
    }

    /// Gamma(shape, rate = 1) inverse CDF across 8 lanes.
    public static func gammaInvCDF(u: SIMD8<Double>, shape: SIMD8<Double>) -> SIMD8<Double> {
        var out = SIMD8<Double>.zero
        for lane in 0..<8 { out[lane] = SpecialFunctionKernels.gammaInvCDF(u: u[lane], shape: shape[lane]) }
        return out
    }

    /// Beta(alpha, beta) inverse CDF.
    @inline(__always)
    public static func betaInvCDF(u: Double, alpha: Double, beta: Double) -> Double {
        SpecialFunctionKernels.betaInvCDF(u: u, alpha: alpha, beta: beta)
    }

    /// Beta(alpha, beta) inverse CDF across 2 lanes.
    public static func betaInvCDF(
        u: SIMD2<Double>,
        alpha: SIMD2<Double>,
        beta: SIMD2<Double>
    ) -> SIMD2<Double> {
        SIMD2<Double>(
            SpecialFunctionKernels.betaInvCDF(u: u[0], alpha: alpha[0], beta: beta[0]),
            SpecialFunctionKernels.betaInvCDF(u: u[1], alpha: alpha[1], beta: beta[1])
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
            out[lane] = SpecialFunctionKernels.betaInvCDF(u: u[lane], alpha: alpha[lane], beta: beta[lane])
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
            out[lane] = SpecialFunctionKernels.betaInvCDF(u: u[lane], alpha: alpha[lane], beta: beta[lane])
        }
        return out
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

private enum SpecialFunctionKernels {
    static func regularizedLowerGamma(x: SIMD2<Double>, shape: SIMD2<Double>) -> SIMD2<Double> {
        let isValid = (x .== x) .& (shape .> 0.0) .& (shape .< .infinity)
        let isInterior = isValid .& (x .> 0.0) .& (x .< .infinity)
        var res = SIMD2<Double>.zero

        if any(isInterior) {
            let sx = x.replacing(with: 1.0, where: .!isInterior)
            let sa = shape.replacing(with: 1.0, where: .!isInterior)
            let front = SIMDMath.exp(-sx + sa * SIMDMath.log(sx) - SIMDMath.lgamma(sa))
            let useSeries = isInterior .& (sx .< sa + 1.0)
            let useCF = isInterior .& (.!useSeries)
            if any(useSeries) {
                let sum = gammaSeriesSIMD2(x: sx, a: sa, active: useSeries)
                let sVal = SIMDMath.min(SIMDMath.max(sum * front, SIMD2<Double>.zero), SIMD2<Double>(repeating: 1.0))
                res = res.replacing(with: sVal, where: useSeries)
            }
            if any(useCF) {
                let h = gammaContinuedFractionSIMD2(x: sx, a: sa, active: useCF)
                let cVal = SIMDMath.min(
                    SIMDMath.max(1.0 - front * h, SIMD2<Double>.zero), SIMD2<Double>(repeating: 1.0))
                res = res.replacing(with: cVal, where: useCF)
            }
        }

        res = res.replacing(with: 0.0, where: isValid .& (x .<= 0.0))
        res = res.replacing(with: 1.0, where: isValid .& (x .== .infinity))
        return res.replacing(with: .nan, where: .!isValid)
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
            let stillActive = SIMDMath.abs(term) .> SIMDMath.abs(sum) * 1.0e-15
            active .&= stillActive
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

    private static func regularizedUpperGamma(x: Double, shape a: Double) -> Double {
        if x < a + 1.0 {
            return 1.0 - SIMDDistributions.regularizedLowerGamma(x: x, shape: a)
        }
        let xv = SIMD2<Double>(repeating: x)
        let av = SIMD2<Double>(repeating: a)
        let front = SIMDMath.exp(-xv + av * SIMDMath.log(xv) - SIMDMath.lgamma(av))
        let h = gammaContinuedFractionSIMD2(x: xv, a: av, active: SIMDMask<SIMD2<Int64>>(repeating: true))
        return Swift.min(Swift.max((front * h)[0], 0.0), 1.0)
    }

    private static func stirlingHalfDiff(_ a: SIMD2<Double>) -> SIMD2<Double> {
        let invA = 1.0 / a
        let invA2 = invA * invA
        return 0.5 * SIMDMath.log(a) - 0.125 * invA + (invA * invA2) * (1.0 / 192.0 - invA2 * (1.0 / 640.0))
    }

    static func regularizedIncompleteBeta(
        x: SIMD2<Double>,
        alpha: SIMD2<Double>,
        beta: SIMD2<Double>
    ) -> SIMD2<Double> {
        let isValid = (x .== x) .& (alpha .> 0.0) .& (alpha .< .infinity) .& (beta .> 0.0) .& (beta .< .infinity)
        let isInterior = isValid .& (x .> 0.0) .& (x .< 1.0)
        var res = SIMD2<Double>.zero

        if any(isInterior) {
            let sx = x.replacing(with: 0.5, where: .!isInterior)
            let sa = alpha.replacing(with: 1.0, where: .!isInterior)
            let sb = beta.replacing(with: 1.0, where: .!isInterior)
            var logBetaTerm = SIMDMath.lgamma(sa + sb) - SIMDMath.lgamma(sa) - SIMDMath.lgamma(sb)
            let lgammaHalf = 0.572364942924700087
            let halfB = (sb .== 0.5) .& (sa .>= 100.0)
            let halfA = (sa .== 0.5) .& (sb .>= 100.0)
            if any(halfB) {
                logBetaTerm = logBetaTerm.replacing(with: stirlingHalfDiff(sa) - lgammaHalf, where: halfB)
            }
            if any(halfA) {
                logBetaTerm = logBetaTerm.replacing(with: stirlingHalfDiff(sb) - lgammaHalf, where: halfA)
            }
            let logFront = logBetaTerm + sa * SIMDMath.log(sx) + sb * SIMDMath.log1p(-sx)
            let front = SIMDMath.exp(logFront)
            let reflect = sx .>= (sa + 1.0) / (sa + sb + 2.0)
            let cfX = sx.replacing(with: 1.0 - sx, where: reflect)
            let cfA = sa.replacing(with: sb, where: reflect)
            let cfB = sb.replacing(with: sa, where: reflect)
            let cf = betaContinuedFractionSIMD2(x: cfX, a: cfA, b: cfB, active: isInterior)
            let raw = front * cf / cfA
            let folded = raw.replacing(with: 1.0 - raw, where: reflect)
            let clamped = SIMDMath.min(SIMDMath.max(folded, SIMD2<Double>.zero), SIMD2<Double>(repeating: 1.0))
            res = res.replacing(with: clamped, where: isInterior)
        }

        res = res.replacing(with: 0.0, where: isValid .& (x .<= 0.0))
        res = res.replacing(with: 1.0, where: isValid .& (x .>= 1.0))
        return res.replacing(with: .nan, where: .!isValid)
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
        let useCenter = isFiniteT .& (t2 .< df)
        let useTail = isFiniteT .& (.!useCenter)
        var res = SIMD2<Double>.zero

        if any(useCenter) {
            let safeT2 = t2.replacing(with: 0.0, where: .!useCenter)
            let safeDF = df.replacing(with: 1.0, where: .!useCenter)
            let u = safeT2 / (safeDF + safeT2)
            let centerHalf =
                0.5 * regularizedIncompleteBeta(x: u, alpha: SIMD2<Double>(repeating: 0.5), beta: 0.5 * safeDF)
            let centerVal = (0.5 - centerHalf).replacing(with: 0.5 + centerHalf, where: t .> 0.0)
            res = res.replacing(with: centerVal, where: useCenter)
        }

        if any(useTail) {
            let safeT2 = t2.replacing(with: 1.0, where: .!useTail)
            let safeDF = df.replacing(with: 1.0, where: .!useTail)
            let w = safeDF / (safeDF + safeT2)
            let halfTail =
                0.5 * regularizedIncompleteBeta(x: w, alpha: 0.5 * safeDF, beta: SIMD2<Double>(repeating: 0.5))
            let tailVal = halfTail.replacing(with: 1.0 - halfTail, where: t .> 0.0)
            res = res.replacing(with: tailVal, where: useTail)
        }

        res = res.replacing(with: 0.5, where: isValid .& (t .== 0.0))
        res = res.replacing(with: 1.0, where: isValid .& (t .== .infinity))
        res = res.replacing(with: 0.0, where: isValid .& (t .== -.infinity))
        return res.replacing(with: .nan, where: .!isValid)
    }

    static func standardNormalInvCDF(_ u: SIMD2<Double>) -> SIMD2<Double> {
        let isValid = (u .>= 0.0) .& (u .<= 1.0)
        let isInterior = (u .> 0.0) .& (u .< 1.0)
        let pLow = 0.02425
        let pHigh = 1.0 - pLow
        let isLow = isInterior .& (u .< pLow)
        let isHigh = isInterior .& (u .> pHigh)
        let isCentral = isInterior .& (.!isLow) .& (.!isHigh)
        let isTail = isLow .| isHigh
        var x = SIMD2<Double>.zero

        if any(isCentral) {
            let q = u.replacing(with: 0.5, where: .!isCentral) - 0.5
            let r = q * q
            let num =
                (((((-3.969683028665376e+1 * r + 2.209460984245205e+2) * r - 2.759285104469687e+2) * r
                    + 1.383577518672690e+2) * r - 3.066479806614716e+1) * r + 2.506628277459239) * q
            let den =
                (((((-5.447609879822406e+1 * r + 1.615858368580409e+2) * r - 1.556989798598866e+2) * r
                    + 6.680131188771972e+1) * r - 1.328068155288572e+1) * r + 1.0)
            x = x.replacing(with: num / den, where: isCentral)
        }

        if any(isTail) {
            let qLow = (-2.0 * SIMDMath.log(u.replacing(with: 0.5, where: .!isLow))).squareRoot()
            let qHigh = (-2.0 * SIMDMath.log1p(-u.replacing(with: 0.5, where: .!isHigh))).squareRoot()
            let q = qLow.replacing(with: qHigh, where: isHigh)
            let num =
                (((((-7.784894002430293e-3 * q - 0.3223964580411365) * q - 2.400758277161838) * q
                    - 2.549732539343734) * q + 4.374664141464968) * q + 2.938163982698783)
            let den =
                ((((7.784695709041462e-3 * q + 0.3224671290700398) * q + 2.445134137142996) * q
                    + 3.754408661907416) * q + 1.0)
            let rawTail = num / den
            x = x.replacing(with: rawTail.replacing(with: -rawTail, where: isHigh), where: isTail)
        }

        if any(isInterior) {
            let safeX = x.replacing(with: 0.0, where: .!isInterior)
            let safeU = u.replacing(with: 0.5, where: .!isInterior)
            let invSqrt2 = 0.5.squareRoot()
            let invSqrt2Pi = 1.0 / (2.0 * Double.pi).squareRoot()
            let errLo = 0.5 * SIMDMath.erfc(-safeX * invSqrt2) - safeU
            let errHi = (1.0 - safeU) - 0.5 * SIMDMath.erfc(safeX * invSqrt2)
            let cdfErr = errHi.replacing(with: errLo, where: safeU .<= 0.5)
            let pdf = invSqrt2Pi * SIMDMath.exp(-0.5 * safeX * safeX)
            let hasPdf = isInterior .& (pdf .> 0.0)
            let step = cdfErr / pdf.replacing(with: 1.0, where: .!hasPdf)
            let refined = safeX - step / (1.0 + 0.5 * safeX * step)
            x = x.replacing(with: refined, where: hasPdf)
        }

        x = x.replacing(with: -.infinity, where: u .== 0.0)
        x = x.replacing(with: .infinity, where: u .== 1.0)
        return x.replacing(with: .nan, where: .!isValid)
    }
}

// MARK: - Scalar Safeguarded Inverse-CDF Kernels

extension SpecialFunctionKernels {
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

        let useUpper = u > 0.5
        let q = 1.0 - u
        var lo = 0.0
        var hi =
            a < 1.0 && x < 1.0
            ? Swift.max(x * 2.0, Double.leastNormalMagnitude * 4.0)
            : Swift.max(x * 2.0, a + 10.0 * a.squareRoot() + 20.0)
        var expand = 0
        while expand < 128, hi < 1.0e300,
            useUpper
                ? (regularizedUpperGamma(x: hi, shape: a) > q)
                : (SIMDDistributions.regularizedLowerGamma(x: hi, shape: a) < u)
        {
            lo = hi
            hi *= 2.0
            expand += 1
        }
        x = Swift.min(Swift.max(x, lo > 0.0 ? lo : Double.leastNormalMagnitude), hi)

        let logGammaA = SIMDMath.lgamma(a)
        let fTol = 1.0e-15 * Swift.max(useUpper ? q : u, 1.0e-300)
        var prevSpan = hi - lo
        for iter in 0..<64 {
            let f =
                useUpper
                ? (q - regularizedUpperGamma(x: x, shape: a))
                : (SIMDDistributions.regularizedLowerGamma(x: x, shape: a) - u)
            if Swift.abs(f) <= fTol { break }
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
