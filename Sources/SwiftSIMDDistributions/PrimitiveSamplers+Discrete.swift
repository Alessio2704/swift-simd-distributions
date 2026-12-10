import SwiftSIMDMath

// MARK: - Public Discrete Stochastic Primitives (SIMD2 / SIMD4 / SIMD8)

extension SIMDDistributions {
    /// Generates a `Poisson(rate)` variate.
    @inline(__always)
    public static func poisson(
        rate: Double,
        using rng: inout DualXoshiro256StarStar
    ) -> Double {
        poisson2(rate: rate, using: &rng)[0]
    }

    /// Generates 2 independent `Poisson(rate)` variates for a constant `rate`.
    public static func poisson2(
        rate: Double,
        using rng: inout DualXoshiro256StarStar
    ) -> SIMD2<Double> {
        PoissonSamplerKernel.nextConstSIMD2(rate: rate, rng: &rng)
    }

    /// Generates 4 independent `Poisson(rate)` variates for a constant `rate`.
    public static func poisson4(
        rate: Double,
        using rng: inout DualXoshiro256StarStar
    ) -> SIMD4<Double> {
        PoissonSamplerKernel.nextConstSIMD4(rate: rate, rng: &rng)
    }

    /// Generates 8 independent `Poisson(rate)` variates for a constant `rate`.
    public static func poisson8(
        rate: Double,
        using rng: inout DualXoshiro256StarStar
    ) -> SIMD8<Double> {
        PoissonSamplerKernel.nextConstSIMD8(rate: rate, rng: &rng)
    }

    /// Generates 2 independent `Poisson(rate[lane])` variates for per-lane `rate`.
    @inline(__always)
    public static func poisson(
        rate: SIMD2<Double>,
        using rng: inout DualXoshiro256StarStar
    ) -> SIMD2<Double> {
        if rate[0] == rate[1] {
            return PoissonSamplerKernel.nextConstSIMD2(rate: rate[0], rng: &rng)
        }
        return PoissonSamplerKernel.nextDynamicSIMD2(rate: rate, rng: &rng)
    }

    /// Generates 4 independent `Poisson(rate[lane])` variates for per-lane `rate`.
    @inline(__always)
    public static func poisson(
        rate: SIMD4<Double>,
        using rng: inout DualXoshiro256StarStar
    ) -> SIMD4<Double> {
        if all(rate .== SIMD4<Double>(repeating: rate[0])) {
            return PoissonSamplerKernel.nextConstSIMD4(rate: rate[0], rng: &rng)
        }
        return PoissonSamplerKernel.nextDynamicSIMD4(rate: rate, rng: &rng)
    }

    /// Generates 8 independent `Poisson(rate[lane])` variates for per-lane `rate`.
    @inline(__always)
    public static func poisson(
        rate: SIMD8<Double>,
        using rng: inout DualXoshiro256StarStar
    ) -> SIMD8<Double> {
        if all(rate.lowHalf .== SIMD4<Double>(repeating: rate[0])),
            all(rate.highHalf .== SIMD4<Double>(repeating: rate[0]))
        {
            return PoissonSamplerKernel.nextConstSIMD8(rate: rate[0], rng: &rng)
        }
        return PoissonSamplerKernel.nextDynamicSIMD8(rate: rate, rng: &rng)
    }

    /// Generates a `Binomial(trials, probability)` variate.
    @inline(__always)
    public static func binomial(
        trials: Double,
        probability: Double,
        using rng: inout DualXoshiro256StarStar
    ) -> Double {
        binomial2(trials: trials, probability: probability, using: &rng)[0]
    }

    /// Generates 2 independent `Binomial(trials, probability)` variates for constant parameters.
    public static func binomial2(
        trials: Double,
        probability: Double,
        using rng: inout DualXoshiro256StarStar
    ) -> SIMD2<Double> {
        BinomialSamplerKernel.nextConstSIMD2(trials: trials, probability: probability, rng: &rng)
    }

    /// Generates 4 independent `Binomial(trials, probability)` variates for constant parameters.
    public static func binomial4(
        trials: Double,
        probability: Double,
        using rng: inout DualXoshiro256StarStar
    ) -> SIMD4<Double> {
        BinomialSamplerKernel.nextConstSIMD4(trials: trials, probability: probability, rng: &rng)
    }

    /// Generates 8 independent `Binomial(trials, probability)` variates for constant parameters.
    public static func binomial8(
        trials: Double,
        probability: Double,
        using rng: inout DualXoshiro256StarStar
    ) -> SIMD8<Double> {
        BinomialSamplerKernel.nextConstSIMD8(trials: trials, probability: probability, rng: &rng)
    }

    /// Generates 2 independent `Binomial(trials[lane], probability[lane])` variates.
    @inline(__always)
    public static func binomial(
        trials: SIMD2<Double>,
        probability: SIMD2<Double>,
        using rng: inout DualXoshiro256StarStar
    ) -> SIMD2<Double> {
        if trials[0] == trials[1], probability[0] == probability[1] {
            return BinomialSamplerKernel.nextConstSIMD2(trials: trials[0], probability: probability[0], rng: &rng)
        }
        return BinomialSamplerKernel.nextDynamicSIMD2(trials: trials, probability: probability, rng: &rng)
    }

    /// Generates 4 independent `Binomial(trials[lane], probability[lane])` variates.
    @inline(__always)
    public static func binomial(
        trials: SIMD4<Double>,
        probability: SIMD4<Double>,
        using rng: inout DualXoshiro256StarStar
    ) -> SIMD4<Double> {
        let t0 = SIMD4<Double>(repeating: trials[0])
        let p0 = SIMD4<Double>(repeating: probability[0])
        if all(trials .== t0), all(probability .== p0) {
            return BinomialSamplerKernel.nextConstSIMD4(trials: trials[0], probability: probability[0], rng: &rng)
        }
        return BinomialSamplerKernel.nextDynamicSIMD4(trials: trials, probability: probability, rng: &rng)
    }

    /// Generates 8 independent `Binomial(trials[lane], probability[lane])` variates.
    @inline(__always)
    public static func binomial(
        trials: SIMD8<Double>,
        probability: SIMD8<Double>,
        using rng: inout DualXoshiro256StarStar
    ) -> SIMD8<Double> {
        let t0 = SIMD4<Double>(repeating: trials[0])
        let p0 = SIMD4<Double>(repeating: probability[0])
        if all(trials.lowHalf .== t0), all(trials.highHalf .== t0),
            all(probability.lowHalf .== p0), all(probability.highHalf .== p0)
        {
            return BinomialSamplerKernel.nextConstSIMD8(trials: trials[0], probability: probability[0], rng: &rng)
        }
        return BinomialSamplerKernel.nextDynamicSIMD8(trials: trials, probability: probability, rng: &rng)
    }
}

// MARK: - Poisson Kernel (Knuth + Hormann PTRS)

enum PoissonSamplerKernel {
    private struct PTRSConstants {
        let lambda: Double
        let logLambda: Double
        let b: Double
        let a: Double
        let invAlpha: Double
        let vr: Double
        let negLambda: Double

        init(lambda: Double) {
            let slam = lambda.squareRoot()
            let bVal = 0.931 + 2.53 * slam
            self.lambda = lambda
            self.logLambda = SIMDMath.log(lambda)
            self.b = bVal
            self.a = -0.059 + 0.02483 * bVal
            self.invAlpha = 1.1239 + 1.1328 / (bVal - 3.4)
            self.vr = 0.9277 - 3.6224 / (bVal - 2.0)
            self.negLambda = -lambda
        }
    }

    @inline(never)
    static func nextConstSIMD2(rate: Double, rng: inout DualXoshiro256StarStar) -> SIMD2<Double> {
        guard rate.isFinite, rate >= 0.0 else { return SIMD2<Double>(repeating: .nan) }
        if rate == 0.0 { return .zero }
        if rate < 10.0 {
            let expNeg = SIMDMath.exp(-rate)
            return SIMD2<Double>(
                sampleKnuth(expNegLambda: expNeg, rng: &rng.rng0),
                sampleKnuth(expNegLambda: expNeg, rng: &rng.rng1)
            )
        }
        let c = PTRSConstants(lambda: rate)
        return SIMD2<Double>(
            samplePTRS(constants: c, rng: &rng.rng0),
            samplePTRS(constants: c, rng: &rng.rng1)
        )
    }

    @inline(never)
    static func nextConstSIMD4(rate: Double, rng: inout DualXoshiro256StarStar) -> SIMD4<Double> {
        guard rate.isFinite, rate >= 0.0 else { return SIMD4<Double>(repeating: .nan) }
        if rate == 0.0 { return .zero }
        if rate < 10.0 {
            let expNeg = SIMDMath.exp(-rate)
            var out = SIMD4<Double>.zero
            for lane in 0..<4 {
                out[lane] =
                    (lane & 1) == 0
                    ? sampleKnuth(expNegLambda: expNeg, rng: &rng.rng0)
                    : sampleKnuth(expNegLambda: expNeg, rng: &rng.rng1)
            }
            return out
        }
        let c = PTRSConstants(lambda: rate)
        var out = SIMD4<Double>.zero
        for lane in 0..<4 {
            out[lane] =
                (lane & 1) == 0
                ? samplePTRS(constants: c, rng: &rng.rng0)
                : samplePTRS(constants: c, rng: &rng.rng1)
        }
        return out
    }

    @inline(never)
    static func nextConstSIMD8(rate: Double, rng: inout DualXoshiro256StarStar) -> SIMD8<Double> {
        guard rate.isFinite, rate >= 0.0 else { return SIMD8<Double>(repeating: .nan) }
        if rate == 0.0 { return .zero }
        if rate < 10.0 {
            let expNeg = SIMDMath.exp(-rate)
            var out = SIMD8<Double>.zero
            for lane in 0..<8 {
                out[lane] =
                    (lane & 1) == 0
                    ? sampleKnuth(expNegLambda: expNeg, rng: &rng.rng0)
                    : sampleKnuth(expNegLambda: expNeg, rng: &rng.rng1)
            }
            return out
        }
        let c = PTRSConstants(lambda: rate)
        var out = SIMD8<Double>.zero
        for lane in 0..<8 {
            out[lane] =
                (lane & 1) == 0
                ? samplePTRS(constants: c, rng: &rng.rng0)
                : samplePTRS(constants: c, rng: &rng.rng1)
        }
        return out
    }

    @inline(never)
    static func nextDynamicSIMD2(rate: SIMD2<Double>, rng: inout DualXoshiro256StarStar) -> SIMD2<Double> {
        SIMD2<Double>(
            sampleDynamic(rate: rate[0], rng: &rng.rng0),
            sampleDynamic(rate: rate[1], rng: &rng.rng1)
        )
    }

    @inline(never)
    static func nextDynamicSIMD4(rate: SIMD4<Double>, rng: inout DualXoshiro256StarStar) -> SIMD4<Double> {
        var out = SIMD4<Double>.zero
        for lane in 0..<4 {
            out[lane] =
                (lane & 1) == 0
                ? sampleDynamic(rate: rate[lane], rng: &rng.rng0)
                : sampleDynamic(rate: rate[lane], rng: &rng.rng1)
        }
        return out
    }

    @inline(never)
    static func nextDynamicSIMD8(rate: SIMD8<Double>, rng: inout DualXoshiro256StarStar) -> SIMD8<Double> {
        var out = SIMD8<Double>.zero
        for lane in 0..<8 {
            out[lane] =
                (lane & 1) == 0
                ? sampleDynamic(rate: rate[lane], rng: &rng.rng0)
                : sampleDynamic(rate: rate[lane], rng: &rng.rng1)
        }
        return out
    }

    private static func sampleDynamic(rate: Double, rng: inout Xoshiro256StarStar) -> Double {
        guard rate.isFinite, rate >= 0.0 else { return .nan }
        if rate == 0.0 { return 0.0 }
        if rate < 10.0 { return sampleKnuth(expNegLambda: SIMDMath.exp(-rate), rng: &rng) }
        return samplePTRS(constants: PTRSConstants(lambda: rate), rng: &rng)
    }

    private static func sampleKnuth(expNegLambda: Double, rng: inout Xoshiro256StarStar) -> Double {
        var count = 0
        var product = 1.0
        repeat {
            count += 1
            product *= rng.nextUniform01()
        } while product > expNegLambda
        return Double(count - 1)
    }

    private static func samplePTRS(constants: PTRSConstants, rng: inout Xoshiro256StarStar) -> Double {
        while true {
            let u = rng.nextUniform01() - 0.5
            let v = rng.nextUniform01()
            let us = 0.5 - Swift.abs(u)
            if us <= 0.0 { continue }
            let kDouble = ((2.0 * constants.a / us + constants.b) * u + constants.lambda + 0.43).rounded(.down)
            if kDouble < 0.0 { continue }
            if us >= 0.07, v <= constants.vr { return kDouble }
            if us < 0.013, v > us { continue }
            let lhs = SIMDMath.log(v * constants.invAlpha / (constants.a / (us * us) + constants.b))
            let rhs = constants.negLambda + kDouble * constants.logLambda - SIMDMath.lgamma(kDouble + 1.0)
            if lhs <= rhs { return kDouble }
        }
    }
}

// MARK: - Binomial Kernel (BINV + BTPE)

enum BinomialSamplerKernel {
    private struct BINVConstants {
        let n: Double
        let p0: Double
        let ratio: Double
        let flipped: Bool

        init(n: Double, p: Double) {
            let flip = p > 0.5
            let qVal = flip ? 1.0 - p : p
            self.n = n
            self.p0 = SIMDMath.pow(1.0 - qVal, n)
            self.ratio = qVal / (1.0 - qVal)
            self.flipped = flip
        }
    }

    private struct BTPEConstants {
        let n: Double
        let flipped: Bool
        let m: Double
        let xm: Double
        let p1: Double
        let p2: Double
        let p3: Double
        let p4: Double
        let xl: Double
        let xr: Double
        let c: Double
        let lambdaL: Double
        let lambdaR: Double
        let g: Double
        let ratio: Double
        let npq: Double
        let logRatio: Double
        let logGammaMPlus1: Double
        let logGammaNMinusMPlus1: Double

        init(n: Double, p: Double) {
            let flip = p > 0.5
            let qVal = flip ? 1.0 - p : p
            let rVal = qVal / (1.0 - qVal)
            let npqVal = n * qVal * (1.0 - qVal)
            let ffmVal = n * qVal + qVal
            let mVal = ffmVal.rounded(.down)
            let xmVal = mVal + 0.5
            let p1Val = (2.195 * npqVal.squareRoot() - 4.6 * (1.0 - qVal)).rounded(.down) + 0.5
            let xlVal = xmVal - p1Val
            let xrVal = xmVal + p1Val
            let cVal = 0.134 + 20.5 / (15.3 + mVal)
            let al = (ffmVal - xlVal) / (ffmVal - xlVal * qVal)
            let lamL = al * (1.0 + 0.5 * al)
            let ar = (xrVal - ffmVal) / (xrVal * (1.0 - qVal))
            let lamR = ar * (1.0 + 0.5 * ar)
            let p2Val = p1Val * (1.0 + 2.0 * cVal)
            let p3Val = p2Val + cVal / lamL

            self.n = n
            self.flipped = flip
            self.m = mVal
            self.xm = xmVal
            self.p1 = p1Val
            self.p2 = p2Val
            self.p3 = p3Val
            self.p4 = p3Val + cVal / lamR
            self.xl = xlVal
            self.xr = xrVal
            self.c = cVal
            self.lambdaL = lamL
            self.lambdaR = lamR
            self.g = (n + 1.0) * rVal
            self.ratio = rVal
            self.npq = npqVal
            self.logRatio = SIMDMath.log(rVal)
            self.logGammaMPlus1 = SIMDMath.lgamma(mVal + 1.0)
            self.logGammaNMinusMPlus1 = SIMDMath.lgamma(n - mVal + 1.0)
        }
    }

    private enum EdgeOutcome {
        case exact(Double)
        case sample
    }

    @inline(never)
    static func nextConstSIMD2(
        trials: Double,
        probability: Double,
        rng: inout DualXoshiro256StarStar
    ) -> SIMD2<Double> {
        switch classifyEdge(trials: trials, probability: probability) {
        case let .exact(val): return SIMD2<Double>(repeating: val)

        case .sample:
            let q = Swift.min(probability, 1.0 - probability)
            if trials * q < 30.0 {
                let c = BINVConstants(n: trials, p: probability)
                return SIMD2<Double>(sampleBINV(constants: c, rng: &rng.rng0), sampleBINV(constants: c, rng: &rng.rng1))
            }
            let c = BTPEConstants(n: trials, p: probability)
            return SIMD2<Double>(sampleBTPE(constants: c, rng: &rng.rng0), sampleBTPE(constants: c, rng: &rng.rng1))
        }
    }

    @inline(never)
    static func nextConstSIMD4(
        trials: Double,
        probability: Double,
        rng: inout DualXoshiro256StarStar
    ) -> SIMD4<Double> {
        switch classifyEdge(trials: trials, probability: probability) {
        case let .exact(val): return SIMD4<Double>(repeating: val)

        case .sample:
            let q = Swift.min(probability, 1.0 - probability)
            var out = SIMD4<Double>.zero
            if trials * q < 30.0 {
                let c = BINVConstants(n: trials, p: probability)
                for lane in 0..<4 {
                    out[lane] =
                        (lane & 1) == 0
                        ? sampleBINV(constants: c, rng: &rng.rng0)
                        : sampleBINV(constants: c, rng: &rng.rng1)
                }
                return out
            }
            let c = BTPEConstants(n: trials, p: probability)
            for lane in 0..<4 {
                out[lane] =
                    (lane & 1) == 0
                    ? sampleBTPE(constants: c, rng: &rng.rng0)
                    : sampleBTPE(constants: c, rng: &rng.rng1)
            }
            return out
        }
    }

    @inline(never)
    static func nextConstSIMD8(
        trials: Double,
        probability: Double,
        rng: inout DualXoshiro256StarStar
    ) -> SIMD8<Double> {
        switch classifyEdge(trials: trials, probability: probability) {
        case let .exact(val): return SIMD8<Double>(repeating: val)

        case .sample:
            let q = Swift.min(probability, 1.0 - probability)
            var out = SIMD8<Double>.zero
            if trials * q < 30.0 {
                let c = BINVConstants(n: trials, p: probability)
                for lane in 0..<8 {
                    out[lane] =
                        (lane & 1) == 0
                        ? sampleBINV(constants: c, rng: &rng.rng0)
                        : sampleBINV(constants: c, rng: &rng.rng1)
                }
                return out
            }
            let c = BTPEConstants(n: trials, p: probability)
            for lane in 0..<8 {
                out[lane] =
                    (lane & 1) == 0
                    ? sampleBTPE(constants: c, rng: &rng.rng0)
                    : sampleBTPE(constants: c, rng: &rng.rng1)
            }
            return out
        }
    }

    @inline(never)
    static func nextDynamicSIMD2(
        trials: SIMD2<Double>,
        probability: SIMD2<Double>,
        rng: inout DualXoshiro256StarStar
    ) -> SIMD2<Double> {
        SIMD2<Double>(
            sampleDynamic(trials: trials[0], probability: probability[0], rng: &rng.rng0),
            sampleDynamic(trials: trials[1], probability: probability[1], rng: &rng.rng1)
        )
    }

    @inline(never)
    static func nextDynamicSIMD4(
        trials: SIMD4<Double>,
        probability: SIMD4<Double>,
        rng: inout DualXoshiro256StarStar
    ) -> SIMD4<Double> {
        var out = SIMD4<Double>.zero
        for lane in 0..<4 {
            out[lane] =
                (lane & 1) == 0
                ? sampleDynamic(trials: trials[lane], probability: probability[lane], rng: &rng.rng0)
                : sampleDynamic(trials: trials[lane], probability: probability[lane], rng: &rng.rng1)
        }
        return out
    }

    @inline(never)
    static func nextDynamicSIMD8(
        trials: SIMD8<Double>,
        probability: SIMD8<Double>,
        rng: inout DualXoshiro256StarStar
    ) -> SIMD8<Double> {
        var out = SIMD8<Double>.zero
        for lane in 0..<8 {
            out[lane] =
                (lane & 1) == 0
                ? sampleDynamic(trials: trials[lane], probability: probability[lane], rng: &rng.rng0)
                : sampleDynamic(trials: trials[lane], probability: probability[lane], rng: &rng.rng1)
        }
        return out
    }
}

extension BinomialSamplerKernel {
    private static func classifyEdge(trials: Double, probability: Double) -> EdgeOutcome {
        guard trials.isFinite, trials >= 0.0, trials.rounded() == trials, trials <= Double(1 << 53),
            probability.isFinite, probability >= 0.0, probability <= 1.0
        else { return .exact(.nan) }
        if trials == 0.0 || probability == 0.0 { return .exact(0.0) }
        if probability == 1.0 { return .exact(trials) }
        return .sample
    }

    private static func sampleDynamic(
        trials: Double,
        probability: Double,
        rng: inout Xoshiro256StarStar
    ) -> Double {
        switch classifyEdge(trials: trials, probability: probability) {
        case let .exact(val): return val

        case .sample:
            let q = Swift.min(probability, 1.0 - probability)
            if trials * q < 30.0 {
                return sampleBINV(constants: BINVConstants(n: trials, p: probability), rng: &rng)
            }
            return sampleBTPE(constants: BTPEConstants(n: trials, p: probability), rng: &rng)
        }
    }

    private static func sampleBINV(constants: BINVConstants, rng: inout Xoshiro256StarStar) -> Double {
        var u = rng.nextUniform01()
        var x = 0.0
        var pCur = constants.p0
        while u > pCur {
            u -= pCur
            x += 1.0
            if x > constants.n {
                x = 0.0
                pCur = constants.p0
                u = rng.nextUniform01()
                continue
            }
            pCur *= ((constants.n - x + 1.0) / x) * constants.ratio
        }
        return constants.flipped ? (constants.n - x) : x
    }

    private static func sampleBTPE(constants: BTPEConstants, rng: inout Xoshiro256StarStar) -> Double {
        while true {
            let u = rng.nextUniform01() * constants.p4
            let vInit = rng.nextUniform01()
            if u <= constants.p1 {
                let y = (constants.xm - constants.p1 * vInit + u).rounded(.down)
                return constants.flipped ? (constants.n - y) : y
            }
            guard let candidate = proposeBTPERegion(u: u, vInit: vInit, constants: constants) else { continue }
            if acceptBTPE(y: candidate.y, v: candidate.v, constants: constants) {
                return constants.flipped ? (constants.n - candidate.y) : candidate.y
            }
        }
    }

    private static func proposeBTPERegion(
        u: Double,
        vInit: Double,
        constants: BTPEConstants
    ) -> (y: Double, v: Double)? {
        if u <= constants.p2 {
            let x = constants.xl + (u - constants.p1) / constants.c
            let v = vInit * constants.c + 1.0 - Swift.abs(constants.m - x + 0.5) / constants.p1
            if v > 1.0 || v <= 0.0 { return nil }
            return (x.rounded(.down), v)
        }
        if u <= constants.p3 {
            let y = (constants.xl + SIMDMath.log(vInit) / constants.lambdaL).rounded(.down)
            if y < 0.0 { return nil }
            let v = vInit * (u - constants.p2) * constants.lambdaL
            return (y, v)
        }
        let y = (constants.xr - SIMDMath.log(vInit) / constants.lambdaR).rounded(.down)
        if y > constants.n { return nil }
        let v = vInit * (u - constants.p3) * constants.lambdaR
        return (y, v)
    }

    private static func acceptBTPE(y: Double, v: Double, constants: BTPEConstants) -> Bool {
        let k = Swift.abs(y - constants.m)
        if k <= 20.0 { return acceptBTPERecurrence(y: y, vInitial: v, constants: constants) }
        if k < 0.5 * constants.npq - 1.0 {
            let rho =
                (k / constants.npq)
                * ((k * (k / 3.0 + 0.625) + 1.0 / 6.0) / constants.npq + 0.5)
            let t = -k * k / (2.0 * constants.npq)
            let logV = SIMDMath.log(v)
            if logV < t - rho { return true }
            if logV > t + rho { return false }
        }
        let logAcceptance =
            constants.logGammaMPlus1 + constants.logGammaNMinusMPlus1
            - SIMDMath.lgamma(y + 1.0) - SIMDMath.lgamma(constants.n - y + 1.0)
            + (y - constants.m) * constants.logRatio
        return SIMDMath.log(v) <= logAcceptance
    }

    private static func acceptBTPERecurrence(
        y: Double,
        vInitial: Double,
        constants: BTPEConstants
    ) -> Bool {
        var f = 1.0
        var v = vInitial
        if constants.m < y {
            var i = constants.m + 1.0
            while i <= y {
                f *= (constants.g / i - constants.ratio)
                i += 1.0
            }
        } else if constants.m > y {
            var i = y + 1.0
            while i <= constants.m {
                v *= (constants.g / i - constants.ratio)
                i += 1.0
            }
        }
        return v <= f
    }
}
