import SwiftSIMDMath

// MARK: - Public Special Functions (Double / SIMD2 / SIMD4 / SIMD8)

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
        SIMD2SpecialFunctionKernels.standardNormalInvCDF(u)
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
        SIMD2SpecialFunctionKernels.studentTCDF(t, df: df)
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
        SIMD2SpecialFunctionKernels.regularizedLowerGamma(x: x, shape: shape)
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
        SIMD2SpecialFunctionKernels.regularizedIncompleteBeta(x: x, alpha: alpha, beta: beta)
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

// MARK: - Native NEON SIMD2 Special Function Kernels

private enum SIMD2SpecialFunctionKernels {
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
        for _ in 0..<200 {
            if !any(active) { break }
            ap += 1.0
            let nextTerm = term * (x / ap)
            let nextSum = sum + nextTerm
            term = term.replacing(with: nextTerm, where: active)
            sum = sum.replacing(with: nextSum, where: active)
            let stillActive = SIMDMath.abs(term) .> SIMDMath.abs(sum) * 3.0e-15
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
        for i in 1...200 {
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
            let stillActive = SIMDMath.abs(delta - 1.0) .> 3.0e-15
            active .&= stillActive
        }
        return h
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
            let logFront =
                SIMDMath.lgamma(sa + sb) - SIMDMath.lgamma(sa) - SIMDMath.lgamma(sb)
                + sa * SIMDMath.log(sx) + sb * SIMDMath.log1p(-sx)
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
        let eps = 3.0e-15
        let fpMin = SIMD2<Double>(repeating: 1.0e-300)
        let qab = a + b
        let qap = a + 1.0
        let qam = a - 1.0
        var c = SIMD2<Double>(repeating: 1.0)
        var d = 1.0 - qab * x / qap
        d = 1.0 / d.replacing(with: fpMin, where: SIMDMath.abs(d) .< fpMin)
        var h = d
        var active = initialActive

        for m in 1...200 {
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

extension SIMD2SpecialFunctionKernels {
    static func studentTCDF(_ t: SIMD2<Double>, df: SIMD2<Double>) -> SIMD2<Double> {
        let isValid = (t .== t) .& (df .> 0.0) .& (df .< .infinity)
        let t2 = t * t
        let w = SIMD2<Double>.zero.replacing(with: df / (df + t2), where: t2 .< .infinity)
        let safeW = w.replacing(with: 0.5, where: .!isValid)
        let safeDF = df.replacing(with: 1.0, where: .!isValid)
        let halfTail =
            0.5 * regularizedIncompleteBeta(x: safeW, alpha: 0.5 * safeDF, beta: SIMD2<Double>(repeating: 0.5))
        var res = halfTail.replacing(with: 1.0 - halfTail, where: t .> 0.0)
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
