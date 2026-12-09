import SwiftSIMDMath

// MARK: - Public Special Functions (SIMD2 / SIMD4 / SIMD8)

extension SIMDDistributions {
    /// Standard normal cumulative distribution function `Phi(x)` across 2 lanes.
    @inline(__always)
    public static func normalCDF(_ x: SIMD2<Double>) -> SIMD2<Double> {
        let invSqrt2 = SIMD2<Double>(repeating: 0.5.squareRoot())
        return SIMD2<Double>(repeating: 0.5) * SIMDMath.erfc(-x * invSqrt2)
    }

    /// Standard normal cumulative distribution function `Phi(x)` across 4 lanes.
    @inline(__always)
    public static func normalCDF(_ x: SIMD4<Double>) -> SIMD4<Double> {
        let invSqrt2 = SIMD4<Double>(repeating: 0.5.squareRoot())
        return SIMD4<Double>(repeating: 0.5) * SIMDMath.erfc(-x * invSqrt2)
    }

    /// Standard normal cumulative distribution function `Phi(x)` across 8 lanes.
    @inline(__always)
    public static func normalCDF(_ x: SIMD8<Double>) -> SIMD8<Double> {
        let invSqrt2 = SIMD8<Double>(repeating: 0.5.squareRoot())
        return SIMD8<Double>(repeating: 0.5) * SIMDMath.erfc(-x * invSqrt2)
    }

    /// Standard normal inverse CDF `Phi^{-1}(u)` across 2 lanes.
    public static func standardNormalInvCDF(_ u: SIMD2<Double>) -> SIMD2<Double> {
        SIMD2<Double>(
            SpecialFunctionKernel.standardNormalInvCDF(u[0]),
            SpecialFunctionKernel.standardNormalInvCDF(u[1])
        )
    }

    /// Standard normal inverse CDF `Phi^{-1}(u)` across 4 lanes.
    public static func standardNormalInvCDF(_ u: SIMD4<Double>) -> SIMD4<Double> {
        var out = SIMD4<Double>.zero
        for lane in 0..<4 { out[lane] = SpecialFunctionKernel.standardNormalInvCDF(u[lane]) }
        return out
    }

    /// Standard normal inverse CDF `Phi^{-1}(u)` across 8 lanes.
    public static func standardNormalInvCDF(_ u: SIMD8<Double>) -> SIMD8<Double> {
        var out = SIMD8<Double>.zero
        for lane in 0..<8 { out[lane] = SpecialFunctionKernel.standardNormalInvCDF(u[lane]) }
        return out
    }

    /// Standard Student-t CDF `F_t(t; df)` across 2 lanes.
    public static func studentTCDF(_ t: SIMD2<Double>, df: SIMD2<Double>) -> SIMD2<Double> {
        SIMD2<Double>(
            SpecialFunctionKernel.studentTCDF(t[0], df: df[0]),
            SpecialFunctionKernel.studentTCDF(t[1], df: df[1])
        )
    }

    /// Standard Student-t CDF `F_t(t; df)` across 4 lanes.
    public static func studentTCDF(_ t: SIMD4<Double>, df: SIMD4<Double>) -> SIMD4<Double> {
        var out = SIMD4<Double>.zero
        for lane in 0..<4 { out[lane] = SpecialFunctionKernel.studentTCDF(t[lane], df: df[lane]) }
        return out
    }

    /// Standard Student-t CDF `F_t(t; df)` across 8 lanes.
    public static func studentTCDF(_ t: SIMD8<Double>, df: SIMD8<Double>) -> SIMD8<Double> {
        var out = SIMD8<Double>.zero
        for lane in 0..<8 { out[lane] = SpecialFunctionKernel.studentTCDF(t[lane], df: df[lane]) }
        return out
    }

    /// Regularized lower incomplete gamma `P(shape, x)` across 2 lanes.
    public static func regularizedLowerGamma(
        x: SIMD2<Double>,
        shape: SIMD2<Double>
    ) -> SIMD2<Double> {
        SIMD2<Double>(
            SpecialFunctionKernel.regularizedLowerGamma(x: x[0], a: shape[0]),
            SpecialFunctionKernel.regularizedLowerGamma(x: x[1], a: shape[1])
        )
    }

    /// Regularized lower incomplete gamma `P(shape, x)` across 4 lanes.
    public static func regularizedLowerGamma(
        x: SIMD4<Double>,
        shape: SIMD4<Double>
    ) -> SIMD4<Double> {
        var out = SIMD4<Double>.zero
        for lane in 0..<4 { out[lane] = SpecialFunctionKernel.regularizedLowerGamma(x: x[lane], a: shape[lane]) }
        return out
    }

    /// Regularized lower incomplete gamma `P(shape, x)` across 8 lanes.
    public static func regularizedLowerGamma(
        x: SIMD8<Double>,
        shape: SIMD8<Double>
    ) -> SIMD8<Double> {
        var out = SIMD8<Double>.zero
        for lane in 0..<8 { out[lane] = SpecialFunctionKernel.regularizedLowerGamma(x: x[lane], a: shape[lane]) }
        return out
    }

    /// Regularized incomplete beta `I_x(alpha, beta)` across 2 lanes.
    public static func regularizedIncompleteBeta(
        x: SIMD2<Double>,
        alpha: SIMD2<Double>,
        beta: SIMD2<Double>
    ) -> SIMD2<Double> {
        SIMD2<Double>(
            SpecialFunctionKernel.regularizedIncompleteBeta(x: x[0], a: alpha[0], b: beta[0]),
            SpecialFunctionKernel.regularizedIncompleteBeta(x: x[1], a: alpha[1], b: beta[1])
        )
    }

    /// Regularized incomplete beta `I_x(alpha, beta)` across 4 lanes.
    public static func regularizedIncompleteBeta(
        x: SIMD4<Double>,
        alpha: SIMD4<Double>,
        beta: SIMD4<Double>
    ) -> SIMD4<Double> {
        var out = SIMD4<Double>.zero
        for lane in 0..<4 {
            out[lane] = SpecialFunctionKernel.regularizedIncompleteBeta(
                x: x[lane], a: alpha[lane], b: beta[lane])
        }
        return out
    }

    /// Regularized incomplete beta `I_x(alpha, beta)` across 8 lanes.
    public static func regularizedIncompleteBeta(
        x: SIMD8<Double>,
        alpha: SIMD8<Double>,
        beta: SIMD8<Double>
    ) -> SIMD8<Double> {
        var out = SIMD8<Double>.zero
        for lane in 0..<8 {
            out[lane] = SpecialFunctionKernel.regularizedIncompleteBeta(
                x: x[lane], a: alpha[lane], b: beta[lane])
        }
        return out
    }
}

// MARK: - Scalar Special Function Kernels (SwiftSIMDMath-Backed)

enum SpecialFunctionKernel {
    static func regularizedLowerGamma(x: Double, a: Double) -> Double {
        guard !x.isNaN, a.isFinite, a > 0.0 else { return .nan }
        if x <= 0.0 { return 0.0 }
        if x == .infinity { return 1.0 }
        let logGammaA = scalarLogGamma(a)
        if x < a + 1.0 {
            var ap = a
            var term = 1.0 / a
            var sum = term
            for _ in 0..<200 {
                ap += 1.0
                term *= x / ap
                sum += term
                if Swift.abs(term) <= Swift.abs(sum) * 3.0e-15 { break }
            }
            return Swift.min(Swift.max(sum * scalarExp(-x + a * scalarLog(x) - logGammaA), 0.0), 1.0)
        }
        let fpMin = 1.0e-300
        var b = x + 1.0 - a
        var c = 1.0 / fpMin
        var d = 1.0 / b
        var h = d
        for i in 1...200 {
            let di = Double(i)
            let an = -di * (di - a)
            b += 2.0
            d = an * d + b
            if Swift.abs(d) < fpMin { d = fpMin }
            c = b + an / c
            if Swift.abs(c) < fpMin { c = fpMin }
            d = 1.0 / d
            let delta = d * c
            h *= delta
            if Swift.abs(delta - 1.0) <= 3.0e-15 { break }
        }
        return Swift.min(Swift.max(1.0 - scalarExp(-x + a * scalarLog(x) - logGammaA) * h, 0.0), 1.0)
    }

    static func regularizedIncompleteBeta(x: Double, a: Double, b: Double) -> Double {
        guard !x.isNaN, a.isFinite, b.isFinite, a > 0.0, b > 0.0 else { return .nan }
        if x <= 0.0 { return 0.0 }
        if x >= 1.0 { return 1.0 }
        let lgAB = scalarLogGamma(a + b)
        let lgA = scalarLogGamma(a)
        let lgB = scalarLogGamma(b)
        let logFront = lgAB - lgA - lgB + a * scalarLog(x) + b * scalarLog1p(-x)
        let front = scalarExp(logFront)
        if x < (a + 1.0) / (a + b + 2.0) {
            return Swift.min(Swift.max(front * betaContinuedFraction(x: x, a: a, b: b) / a, 0.0), 1.0)
        }
        return Swift.min(Swift.max(1.0 - front * betaContinuedFraction(x: 1.0 - x, a: b, b: a) / b, 0.0), 1.0)
    }

    private static func betaContinuedFraction(x: Double, a: Double, b: Double) -> Double {
        let eps = 3.0e-15
        let fpMin = 1.0e-300
        let qab = a + b
        let qap = a + 1.0
        let qam = a - 1.0
        var c = 1.0
        var d = 1.0 - qab * x / qap
        if Swift.abs(d) < fpMin { d = fpMin }
        d = 1.0 / d
        var h = d
        for m in 1...200 {
            let dm = Double(m)
            let m2 = 2.0 * dm
            let aaEven = dm * (b - dm) * x / ((qam + m2) * (a + m2))
            d = 1.0 + aaEven * d
            if Swift.abs(d) < fpMin { d = fpMin }
            c = 1.0 + aaEven / c
            if Swift.abs(c) < fpMin { c = fpMin }
            d = 1.0 / d
            h *= d * c
            let aaOdd = -(a + dm) * (qab + dm) * x / ((a + m2) * (qap + m2))
            d = 1.0 + aaOdd * d
            if Swift.abs(d) < fpMin { d = fpMin }
            c = 1.0 + aaOdd / c
            if Swift.abs(c) < fpMin { c = fpMin }
            d = 1.0 / d
            let del = d * c
            h *= del
            if Swift.abs(del - 1.0) < eps { break }
        }
        return h
    }

    static func studentTCDF(_ t: Double, df: Double) -> Double {
        guard !t.isNaN, df.isFinite, df > 0.0 else { return .nan }
        if t == 0.0 { return 0.5 }
        if t == .infinity { return 1.0 }
        if t == -.infinity { return 0.0 }
        let t2 = t * t
        let w = t2.isFinite ? (df / (df + t2)) : 0.0
        let halfTail = 0.5 * regularizedIncompleteBeta(x: w, a: 0.5 * df, b: 0.5)
        return t > 0.0 ? (1.0 - halfTail) : halfTail
    }

    static func standardNormalInvCDF(_ u: Double) -> Double {
        guard u.isFinite || u == 0.0 || u == 1.0 else { return .nan }
        if u.isNaN || u < 0.0 || u > 1.0 { return .nan }
        if u == 0.0 { return -.infinity }
        if u == 1.0 { return .infinity }

        let pLow = 0.02425
        let pHigh = 1.0 - pLow
        let x: Double
        if u < pLow {
            let q = (-2.0 * scalarLog(u)).squareRoot()
            x =
                (((((-7.784894002430293e-3 * q - 0.3223964580411365) * q - 2.400758277161838) * q
                    - 2.549732539343734) * q + 4.374664141464968) * q + 2.938163982698783)
                / ((((7.784695709041462e-3 * q + 0.3224671290700398) * q + 2.445134137142996) * q
                    + 3.754408661907416) * q + 1.0)
        } else if u <= pHigh {
            let q = u - 0.5
            let r = q * q
            x =
                (((((-3.969683028665376e+1 * r + 2.209460984245205e+2) * r - 2.759285104469687e+2) * r
                    + 1.383577518672690e+2) * r - 3.066479806614716e+1) * r + 2.506628277459239) * q
                / (((((-5.447609879822406e+1 * r + 1.615858368580409e+2) * r - 1.556989798598866e+2) * r
                    + 6.680131188771972e+1) * r - 1.328068155288572e+1) * r + 1.0)
        } else {
            let q = (-2.0 * scalarLog1p(-u)).squareRoot()
            x =
                -(((((-7.784894002430293e-3 * q - 0.3223964580411365) * q - 2.400758277161838) * q
                - 2.549732539343734) * q + 4.374664141464968) * q + 2.938163982698783)
                / ((((7.784695709041462e-3 * q + 0.3224671290700398) * q + 2.445134137142996) * q
                    + 3.754408661907416) * q + 1.0)
        }

        let invSqrt2 = 0.5.squareRoot()
        let invSqrt2Pi = 1.0 / (2.0 * Double.pi).squareRoot()
        let cdfErr = u <= 0.5 ? (0.5 * scalarErfc(-x * invSqrt2) - u) : ((1.0 - u) - 0.5 * scalarErfc(x * invSqrt2))
        let pdf = invSqrt2Pi * scalarExp(-0.5 * x * x)
        if pdf > 0.0 {
            let step = cdfErr / pdf
            return x - step / (1.0 + 0.5 * x * step)
        }
        return x
    }
}
