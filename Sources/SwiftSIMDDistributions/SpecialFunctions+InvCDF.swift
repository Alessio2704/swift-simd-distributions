import SwiftSIMDMath

// MARK: - Vectorized Native NEON SIMD2 Gamma & Beta Inverse-CDF Kernels

extension SpecialFunctionKernels {
    static func gammaInvCDF(u: SIMD2<Double>, shape a: SIMD2<Double>) -> SIMD2<Double> {
        let isValid = (u .>= 0.0) .& (u .<= 1.0) .& (a .> 0.0) .& (a .< .infinity)
        let isZero = isValid .& (u .== 0.0)
        let isOne = isValid .& (u .== 1.0)
        let isExp = isValid .& (.!isZero) .& (.!isOne) .& (a .== 1.0)
        let isHuge = isValid .& (.!isZero) .& (.!isOne) .& (a .> 1.0e6)
        let active0 = isValid .& (.!isZero) .& (.!isOne) .& (.!isExp) .& (.!isHuge)

        var res = SIMD2<Double>.zero
        if any(isExp) {
            res = res.replacing(with: -SIMDMath.log1p(-u.replacing(with: 0.5, where: .!isExp)), where: isExp)
        }
        if any(isHuge) {
            let sa = a.replacing(with: 1.0, where: .!isHuge)
            let d = 1.0 / (9.0 * sa)
            let z = standardNormalInvCDF(u.replacing(with: 0.5, where: .!isHuge))
            let w = 1.0 - d + z * d.squareRoot()
            let approx = (sa * w * w * w).replacing(with: 0.0, where: w .<= 0.0)
            res = res.replacing(with: approx, where: isHuge)
        }

        if any(active0) {
            let solved = solveGammaInvCDFSIMD2(
                u: u.replacing(with: 0.5, where: .!active0),
                a: a.replacing(with: 1.0, where: .!active0),
                initialActive: active0
            )
            res = res.replacing(with: solved, where: active0)
        }

        res = res.replacing(with: 0.0, where: isZero)
        res = res.replacing(with: .infinity, where: isOne)
        return res.replacing(with: .nan, where: .!isValid)
    }

    private static func solveGammaInvCDFSIMD2(
        u: SIMD2<Double>,
        a: SIMD2<Double>,
        initialActive: SIMDMask<SIMD2<Int64>>
    ) -> SIMD2<Double> {
        let isSmallA = initialActive .& (a .< 12.0)
        let logGammaSmall =
            any(isSmallA) ? SIMDMath.lgamma(a.replacing(with: 1.0, where: .!isSmallA)) : SIMD2<Double>.zero
        let d = 1.0 / (9.0 * a)
        let z = standardNormalInvCDF(u)
        let w = 1.0 - d + z * d.squareRoot()
        var x = (a * w * w * w).replacing(
            with: SIMDMath.max(SIMD2<Double>(repeating: 1.0e-12), a * 0.01), where: w .<= 0.1)
        let minPos = SIMD2<Double>(repeating: Double.leastNormalMagnitude)
        let needSubOne = initialActive .& (a .< 1.0)
        if any(needSubOne) {
            let logGammaAPlus1 = logGammaSmall + SIMDMath.log(a)
            let xLt1Raw = SIMDMath.exp((SIMDMath.log(u) + logGammaAPlus1) / a)
            let xLt1 = xLt1Raw.replacing(with: minPos, where: (.!(xLt1Raw .< .infinity)) .| (xLt1Raw .<= 0.0))
            x = x.replacing(with: xLt1, where: needSubOne)
        }
        x = SIMDMath.max(x, minPos)

        let useUpper = u .> 0.5
        let target = u.replacing(with: 1.0 - u, where: useUpper)
        let fTol = 1.0e-14 * SIMDMath.max(target, SIMD2<Double>(repeating: 1.0e-300))
        var lo = SIMD2<Double>.zero
        var hi = SIMD2<Double>(repeating: .infinity)
        var prevSpan = hi
        var active = initialActive

        for iter in 0..<64 {
            if !any(active) { break }
            let (cdf, front) = gammaCDFAndFrontSIMD2(
                x: x, shape: a, logGammaSmall: logGammaSmall, useUpper: useUpper, active: active)
            let f = (cdf - target).replacing(with: target - cdf, where: useUpper)
            active .&= SIMDMath.abs(f) .> fTol
            if !any(active) { break }

            lo = lo.replacing(with: x, where: active .& (f .< 0.0))
            hi = hi.replacing(with: x, where: active .& (f .>= 0.0))
            let span = hi - lo
            active .&= span .> 1.0e-14 * SIMDMath.max(minPos, x)
            if !any(active) { break }

            let pdf = front / x
            let dLogPdf = (a - 1.0) / x - 1.0
            let next = halleyBracketSIMD2(
                x: x, bounds: (lo, hi), f: f, pdf: pdf, dLogPdf: dLogPdf,
                prevSpan: prevSpan, iter: iter, active: active
            )
            prevSpan = span
            let delta = SIMDMath.abs(next - x)
            let stepDone = delta .<= 1.0e-14 * SIMDMath.max(minPos, x)
            x = x.replacing(with: next, where: active)
            active .&= .!stepDone
        }
        return x
    }

    static func betaInvCDF(u: SIMD2<Double>, alpha: SIMD2<Double>, beta: SIMD2<Double>) -> SIMD2<Double> {
        let isValid =
            (u .>= 0.0) .& (u .<= 1.0)
            .& (alpha .> 0.0) .& (alpha .< .infinity)
            .& (beta .> 0.0) .& (beta .< .infinity)
        let isZero = isValid .& (u .== 0.0)
        let isOne = isValid .& (u .== 1.0)
        let isA1 = isValid .& (.!isZero) .& (.!isOne) .& (alpha .== 1.0)
        let isB1 = isValid .& (.!isZero) .& (.!isOne) .& (.!isA1) .& (beta .== 1.0)
        let active0 = isValid .& (.!isZero) .& (.!isOne) .& (.!isA1) .& (.!isB1)

        var res = SIMD2<Double>.zero
        if any(isA1) {
            let su = u.replacing(with: 0.5, where: .!isA1)
            let sb = beta.replacing(with: 1.0, where: .!isA1)
            let val = (1.0 - SIMDMath.pow(1.0 - su, 1.0 / sb)).replacing(with: su, where: sb .== 1.0)
            res = res.replacing(with: val, where: isA1)
        }
        if any(isB1) {
            let su = u.replacing(with: 0.5, where: .!isB1)
            let sa = alpha.replacing(with: 1.0, where: .!isB1)
            res = res.replacing(with: SIMDMath.pow(su, 1.0 / sa), where: isB1)
        }

        if any(active0) {
            let su = u.replacing(with: 0.5, where: .!active0)
            let sa = alpha.replacing(with: 2.0, where: .!active0)
            let sb = beta.replacing(with: 2.0, where: .!active0)
            let wantUpper = su .> 0.5
            let checkMid = active0 .& wantUpper .& (sa .< sb)
            var reflect = wantUpper .& (sa .>= sb)
            if any(checkMid) {
                let pHalf = regularizedIncompleteBeta(x: SIMD2<Double>(repeating: 0.5), alpha: sa, beta: sb)
                let midReflect = checkMid .& (su .> pHalf)
                reflect .|= midReflect
            }
            let ru = su.replacing(with: 1.0 - su, where: reflect)
            let ra = sa.replacing(with: sb, where: reflect)
            let rb = sb.replacing(with: sa, where: reflect)
            let useUpper = wantUpper .& (.!reflect)
            let solved = solveBetaInvCDFSIMD2(u: ru, a: ra, b: rb, useUpper: useUpper, initialActive: active0)
            res = res.replacing(with: solved.replacing(with: 1.0 - solved, where: reflect), where: active0)
        }

        res = res.replacing(with: 0.0, where: isZero)
        res = res.replacing(with: 1.0, where: isOne)
        return res.replacing(with: .nan, where: .!isValid)
    }

    private static func logBetaSIMD2(a: SIMD2<Double>, b: SIMD2<Double>) -> SIMD2<Double> {
        let bothSmall = (a .< 12.0) .& (b .< 12.0)
        let bothLarge = (a .>= 12.0) .& (b .>= 12.0)
        let oneLarge = (.!bothSmall) .& (.!bothLarge)
        var res = SIMD2<Double>.zero
        if any(bothSmall) {
            let sa = a.replacing(with: 1.0, where: .!bothSmall)
            let sb = b.replacing(with: 1.0, where: .!bothSmall)
            let val = SIMDMath.lgamma(sa) + SIMDMath.lgamma(sb) - SIMDMath.lgamma(sa + sb)
            res = res.replacing(with: val, where: bothSmall)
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
            res = res.replacing(with: -lgRatio, where: oneLarge)
        }
        if any(bothLarge) {
            let sa = a.replacing(with: 12.0, where: .!bothLarge)
            let sb = b.replacing(with: 12.0, where: .!bothLarge)
            let sum = sa + sb
            let halfLog = 0.5 * SIMDMath.log((2.0 * Double.pi * sum) / (sa * sb))
            let mu = sa / sum
            let oneMinusMu = sb / sum
            let term =
                halfLog + (sa - 0.5) * SIMDMath.log(mu) + (sb - 0.5) * SIMDMath.log(oneMinusMu)
                + stirlingSeries(sa) + stirlingSeries(sb) - stirlingSeries(sum)
            res = res.replacing(with: term, where: bothLarge)
        }
        return res
    }

    private static func solveBetaInvCDFSIMD2(
        u: SIMD2<Double>,
        a: SIMD2<Double>,
        b: SIMD2<Double>,
        useUpper: SIMDMask<SIMD2<Int64>>,
        initialActive: SIMDMask<SIMD2<Int64>>
    ) -> SIMD2<Double> {
        let logBeta = logBetaSIMD2(a: a, b: b)
        let target = u.replacing(with: 1.0 - u, where: useUpper)
        let minPos = SIMD2<Double>(repeating: Double.leastNormalMagnitude)
        var x = betaInitialGuessSIMD2(u: u, a: a, b: b, logBeta: logBeta)
        x = x.replacing(
            with: SIMDMath.min(SIMDMath.max(x, minPos), SIMD2<Double>(repeating: 0.5 - 1.0e-12)), where: useUpper)
        var active = initialActive .& (.!((a .> 1.0e6) .& (b .> 1.0e6)))
        var lo = SIMD2<Double>.zero
        var hi = SIMD2<Double>(repeating: 1.0).replacing(with: 0.5, where: useUpper)
        var prevSpan = hi - lo
        let fTol = 1.0e-15 * SIMDMath.max(target, SIMD2<Double>(repeating: 1.0e-300))

        for iter in 0..<64 {
            if !any(active) { break }
            let (cdf, front) = betaCDFAndFrontSIMD2(
                x: x, oneMinusX: 1.0 - x, alpha: a, beta: b,
                logBetaSmall: logBeta, useUpper: useUpper, active: active)
            let f = (cdf - target).replacing(with: target - cdf, where: useUpper)
            active .&= SIMDMath.abs(f) .> fTol
            if !any(active) { break }

            lo = lo.replacing(with: x, where: active .& (f .< 0.0))
            hi = hi.replacing(with: x, where: active .& (f .>= 0.0))
            let span = hi - lo
            active .&= span .> 1.0e-14 * SIMDMath.max(minPos, x)
            if !any(active) { break }

            let pdf = front / (x * (1.0 - x))
            let dLogPdf = (a - 1.0) / x - (b - 1.0) / (1.0 - x)
            let next = halleyBracketSIMD2(
                x: x, bounds: (lo, hi), f: f, pdf: pdf, dLogPdf: dLogPdf,
                prevSpan: prevSpan, iter: iter, active: active
            )
            prevSpan = span
            let stepDone = SIMDMath.abs(next - x) .<= 1.0e-14 * SIMDMath.max(minPos, x)
            x = x.replacing(with: next, where: active)
            active .&= .!stepDone
        }
        return x
    }

    @inline(__always)
    private static func halleyBracketSIMD2(
        x: SIMD2<Double>,
        bounds: (lo: SIMD2<Double>, hi: SIMD2<Double>),
        f: SIMD2<Double>,
        pdf: SIMD2<Double>,
        dLogPdf: SIMD2<Double>,
        prevSpan: SIMD2<Double>,
        iter: Int,
        active: SIMDMask<SIMD2<Int64>>
    ) -> SIMD2<Double> {
        let lo = bounds.lo
        let hi = bounds.hi
        let hiInf = hi .== .infinity
        let geoMid = (lo * hi).squareRoot()
        let ariMid = 0.5 * (lo + hi)
        let finiteMid = ariMid.replacing(with: geoMid, where: (lo .> 0.0) .& (hi .> 100.0 * lo))
        let expandFallback = x * 2.0
        let midpoint = finiteMid.replacing(with: expandFallback, where: hiInf)

        let safePdf = pdf.replacing(with: 1.0, where: pdf .<= 1.0e-300)
        let newton = f / safePdf
        let denom = 1.0 - 0.5 * newton * dLogPdf
        let step = newton / denom.replacing(with: 1.0, where: denom .<= 0.5)
        let cand = x - step

        let span = hi - lo
        let stalled =
            if iter >= 4 {
                (.!hiInf) .& (prevSpan .< .infinity) .& (span .> 0.75 * prevSpan)
            } else {
                SIMDMask<SIMD2<Int64>>(repeating: false)
            }
        let inBounds = (cand .> lo) .& (cand .< hi) .& (pdf .> 1.0e-300) .& (.!stalled)
        return midpoint.replacing(with: cand, where: active .& inBounds)
    }

    @inline(__always)
    private static func betaInitialGuessSIMD2(
        u: SIMD2<Double>,
        a: SIMD2<Double>,
        b: SIMD2<Double>,
        logBeta: SIMD2<Double>
    ) -> SIMD2<Double> {
        let mean = a / (a + b)
        let xTail = SIMDMath.exp((SIMDMath.log(u * a) + logBeta) / a)
        let tailValid = (xTail .< .infinity) .& (xTail .> 0.0)
        let useTail = tailValid .& (xTail .< mean) .& ((a .< 2.0) .| (b .<= 0.5) .| (u .<= 0.01))
        let clampedTail = SIMDMath.min(
            SIMDMath.max(xTail, SIMD2<Double>(repeating: Double.leastNormalMagnitude)),
            SIMD2<Double>(repeating: 1.0 - 1.0e-15))

        let z = standardNormalInvCDF(u)
        let r = (z * z - 3.0) / 6.0
        let safeA = SIMDMath.max(a, SIMD2<Double>(repeating: 0.6))
        let safeB = SIMDMath.max(b, SIMD2<Double>(repeating: 0.6))
        let s = 1.0 / (2.0 * safeA - 1.0)
        let t = 1.0 / (2.0 * safeB - 1.0)
        let h = 2.0 / (s + t)
        let w = z * (h + r).squareRoot() / h - (t - s) * (r + 5.0 / 6.0 - 2.0 / (3.0 * h))
        let approx = a / (a + b * SIMDMath.exp(2.0 * w))
        let useNormal = (a .> 0.5) .& (b .> 0.5) .& (approx .> 0.0) .& (approx .< 1.0)

        var guess = mean.replacing(with: xTail, where: tailValid .& (xTail .< 1.0))
        guess = guess.replacing(with: approx, where: useNormal)
        return guess.replacing(with: clampedTail, where: useTail)
    }
}
