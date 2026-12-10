import SwiftSIMDMath

// MARK: - Public Standard Normal & Gamma Primitives (SIMD2 / SIMD4 / SIMD8)

extension SIMDDistributions {
    /// Generates a standard normal `N(0, 1)` variate using 512-entry Ziggurat.
    @inline(__always)
    public static func standardNormal(using rng: inout DualXoshiro256StarStar) -> Double {
        standardNormal2(using: &rng)[0]
    }

    /// Generates 2 independent standard normal `N(0, 1)` variates using 512-entry Ziggurat.
    @inline(__always)
    public static func standardNormal2(using rng: inout DualXoshiro256StarStar) -> SIMD2<Double> {
        NormalSamplerKernel.nextSIMD2(rng: &rng)
    }

    /// Generates 4 independent standard normal `N(0, 1)` variates using 512-entry Ziggurat.
    @inline(__always)
    public static func standardNormal4(using rng: inout DualXoshiro256StarStar) -> SIMD4<Double> {
        NormalSamplerKernel.nextSIMD4(rng: &rng)
    }

    /// Generates 8 independent standard normal `N(0, 1)` variates using 512-entry Ziggurat.
    @inline(__always)
    public static func standardNormal8(using rng: inout DualXoshiro256StarStar) -> SIMD8<Double> {
        NormalSamplerKernel.nextSIMD8(rng: &rng)
    }

    /// Generates a `Gamma(shape, rate = 1)` variate.
    @inline(__always)
    public static func standardGamma(
        shape: Double,
        using rng: inout DualXoshiro256StarStar
    ) -> Double {
        standardGamma2(shape: shape, using: &rng)[0]
    }

    /// Generates 2 independent `Gamma(shape, rate = 1)` variates for a constant `shape`.
    public static func standardGamma2(
        shape: Double,
        using rng: inout DualXoshiro256StarStar
    ) -> SIMD2<Double> {
        GammaSamplerKernel.nextConstSIMD2(shape: shape, rng: &rng)
    }

    /// Generates 4 independent `Gamma(shape, rate = 1)` variates for a constant `shape`.
    public static func standardGamma4(
        shape: Double,
        using rng: inout DualXoshiro256StarStar
    ) -> SIMD4<Double> {
        GammaSamplerKernel.nextConstSIMD4(shape: shape, rng: &rng)
    }

    /// Generates 8 independent `Gamma(shape, rate = 1)` variates for a constant `shape`.
    public static func standardGamma8(
        shape: Double,
        using rng: inout DualXoshiro256StarStar
    ) -> SIMD8<Double> {
        GammaSamplerKernel.nextConstSIMD8(shape: shape, rng: &rng)
    }

    /// Generates 2 independent `Gamma(shape[lane], rate = 1)` variates for per-lane `shape`.
    @inline(__always)
    public static func standardGamma(
        shape: SIMD2<Double>,
        using rng: inout DualXoshiro256StarStar
    ) -> SIMD2<Double> {
        if shape[0] == shape[1] {
            return GammaSamplerKernel.nextConstSIMD2(shape: shape[0], rng: &rng)
        }
        return GammaSamplerKernel.nextDynamicSIMD2(shape: shape, rng: &rng)
    }

    /// Generates 4 independent `Gamma(shape[lane], rate = 1)` variates for per-lane `shape`.
    @inline(__always)
    public static func standardGamma(
        shape: SIMD4<Double>,
        using rng: inout DualXoshiro256StarStar
    ) -> SIMD4<Double> {
        if all(shape .== SIMD4<Double>(repeating: shape[0])) {
            return GammaSamplerKernel.nextConstSIMD4(shape: shape[0], rng: &rng)
        }
        return GammaSamplerKernel.nextDynamicSIMD4(shape: shape, rng: &rng)
    }

    /// Generates 8 independent `Gamma(shape[lane], rate = 1)` variates for per-lane `shape`.
    @inline(__always)
    public static func standardGamma(
        shape: SIMD8<Double>,
        using rng: inout DualXoshiro256StarStar
    ) -> SIMD8<Double> {
        if all(shape.lowHalf .== SIMD4<Double>(repeating: shape[0])),
            all(shape.highHalf .== SIMD4<Double>(repeating: shape[0]))
        {
            return GammaSamplerKernel.nextConstSIMD8(shape: shape[0], rng: &rng)
        }
        return GammaSamplerKernel.nextDynamicSIMD8(shape: shape, rng: &rng)
    }
}

// MARK: - 512-Entry Marsaglia-Tsang / Doornik Ziggurat Normal Kernel

enum NormalSamplerKernel {
    static let layerCount = 512
    static let sharedTable = ZigguratTable()

    struct ZigguratTable: @unchecked Sendable {
        let kn: UnsafePointer<UInt64>
        let wn: UnsafePointer<Double>
        let fn: UnsafePointer<Double>
        let tailR: Double
        let invTailR: Double

        init() {
            let count = NormalSamplerKernel.layerCount
            let knMutable = UnsafeMutablePointer<UInt64>.allocate(capacity: count)
            let wnMutable = UnsafeMutablePointer<Double>.allocate(capacity: count)
            let fnMutable = UnsafeMutablePointer<Double>.allocate(capacity: count)

            let halfSqrt = 0.5.squareRoot()
            let halfPiSqrt = (0.5 * Double.pi).squareRoot()

            func computeTailArea(_ r: Double) -> Double {
                r * SIMDMath.exp(-0.5 * r * r) + halfPiSqrt * SIMDMath.erfc(r * halfSqrt)
            }

            var rLo = 3.5
            var rHi = 4.2
            for _ in 0..<100 {
                let rMid = 0.5 * (rLo + rHi)
                let v = computeTailArea(rMid)
                var xPrev = rMid
                var fPrev = SIMDMath.exp(-0.5 * rMid * rMid)
                var tooSmall = false
                for _ in 1..<(count - 1) {
                    let fCurr = fPrev + v / xPrev
                    if fCurr >= 1.0 {
                        tooSmall = true
                        break
                    }
                    xPrev = (-2.0 * SIMDMath.log(fCurr)).squareRoot()
                    fPrev = fCurr
                }
                if tooSmall || (fPrev + v / xPrev > 1.0) {
                    rLo = rMid
                } else {
                    rHi = rMid
                }
            }

            let r = 0.5 * (rLo + rHi)
            let v = computeTailArea(r)
            let scale = 0x1.0p53

            var xCoords = [Double](repeating: 0.0, count: count)
            var fCoords = [Double](repeating: 0.0, count: count)
            xCoords[0] = r
            fCoords[0] = SIMDMath.exp(-0.5 * r * r)
            for i in 1..<(count - 1) {
                let fCurr = fCoords[i - 1] + v / xCoords[i - 1]
                fCoords[i] = fCurr
                xCoords[i] = (-2.0 * SIMDMath.log(fCurr)).squareRoot()
            }
            xCoords[count - 1] = 0.0
            fCoords[count - 1] = 1.0

            let xBox0 = v / fCoords[0]
            knMutable[0] = UInt64((r / xBox0) * scale)
            wnMutable[0] = xBox0 / scale
            fnMutable[0] = fCoords[0]

            for i in 1..<(count - 1) {
                knMutable[i] = UInt64((xCoords[i] / xCoords[i - 1]) * scale)
                wnMutable[i] = xCoords[i - 1] / scale
                fnMutable[i] = fCoords[i]
            }

            knMutable[count - 1] = 0
            wnMutable[count - 1] = xCoords[count - 2] / scale
            fnMutable[count - 1] = 1.0

            self.kn = UnsafePointer(knMutable)
            self.wn = UnsafePointer(wnMutable)
            self.fn = UnsafePointer(fnMutable)
            self.tailR = r
            self.invTailR = 1.0 / r
        }
    }

    @inline(__always)
    static func nextSIMD2(rng: inout DualXoshiro256StarStar) -> SIMD2<Double> {
        let table = sharedTable
        let a0 = drawFast(kn: table.kn, wn: table.wn, rng: &rng.rng0)
        let b0 = drawFast(kn: table.kn, wn: table.wn, rng: &rng.rng1)
        return SIMD2<Double>(a0, b0)
    }

    @inline(__always)
    static func nextSIMD4(rng: inout DualXoshiro256StarStar) -> SIMD4<Double> {
        let table = sharedTable
        let a0 = drawFast(kn: table.kn, wn: table.wn, rng: &rng.rng0)
        let b0 = drawFast(kn: table.kn, wn: table.wn, rng: &rng.rng1)
        let a1 = drawFast(kn: table.kn, wn: table.wn, rng: &rng.rng0)
        let b1 = drawFast(kn: table.kn, wn: table.wn, rng: &rng.rng1)
        return SIMD4<Double>(a0, b0, a1, b1)
    }

    @inline(never)
    static func nextSIMD8(rng: inout DualXoshiro256StarStar) -> SIMD8<Double> {
        let table = sharedTable
        let kn = table.kn
        let wn = table.wn
        let a0 = drawFast(kn: kn, wn: wn, rng: &rng.rng0)
        let b0 = drawFast(kn: kn, wn: wn, rng: &rng.rng1)
        let a1 = drawFast(kn: kn, wn: wn, rng: &rng.rng0)
        let b1 = drawFast(kn: kn, wn: wn, rng: &rng.rng1)
        let a2 = drawFast(kn: kn, wn: wn, rng: &rng.rng0)
        let b2 = drawFast(kn: kn, wn: wn, rng: &rng.rng1)
        let a3 = drawFast(kn: kn, wn: wn, rng: &rng.rng0)
        let b3 = drawFast(kn: kn, wn: wn, rng: &rng.rng1)
        return SIMD8<Double>(a0, b0, a1, b1, a2, b2, a3, b3)
    }

    @inline(__always)
    static func nextScalar(rng: inout Xoshiro256StarStar) -> Double {
        let table = sharedTable
        return drawFast(kn: table.kn, wn: table.wn, rng: &rng)
    }

    @inline(__always)
    private static func drawFast(
        kn: UnsafePointer<UInt64>,
        wn: UnsafePointer<Double>,
        rng: inout Xoshiro256StarStar
    ) -> Double {
        let r = rng.nextUInt64()
        let idx = Int(r & 0x1FF)
        let signed = Int64(bitPattern: r) >> 10
        if signed.magnitude < kn[idx] {
            return Double(signed) * wn[idx]
        }
        return drawCold(idx: idx, signed: signed, rng: &rng)
    }

    @inline(never)
    private static func drawCold(
        idx: Int,
        signed: Int64,
        rng: inout Xoshiro256StarStar
    ) -> Double {
        let table = sharedTable
        var curIdx = idx
        var curSigned = signed

        while true {
            if curIdx == 0 {
                while true {
                    let x = -SIMDMath.log(1.0 - rng.nextUniform01()) * table.invTailR
                    let y = -SIMDMath.log(1.0 - rng.nextUniform01())
                    if y + y >= x * x {
                        let mag = table.tailR + x
                        return curSigned < 0 ? -mag : mag
                    }
                }
            }

            let x = Double(curSigned) * table.wn[curIdx]
            let fBot = table.fn[curIdx - 1]
            let fTop = table.fn[curIdx]
            if fBot + rng.nextUniform01() * (fTop - fBot) < SIMDMath.exp(-0.5 * x * x) {
                return x
            }

            let r = rng.nextUInt64()
            curIdx = Int(r & 0x1FF)
            curSigned = Int64(bitPattern: r) >> 10
            if curSigned.magnitude < table.kn[curIdx] {
                return Double(curSigned) * table.wn[curIdx]
            }
        }
    }
}

// MARK: - Vectorized Marsaglia-Tsang Gamma Kernel

enum GammaSamplerKernel {
    @inline(never)
    static func nextConstSIMD2(shape alpha: Double, rng: inout DualXoshiro256StarStar) -> SIMD2<Double> {
        guard alpha > 0.0, alpha.isFinite else { return SIMD2<Double>(repeating: .nan) }
        if alpha < 1.0 {
            let boosted = sampleConstGeOneSIMD2(alpha: alpha + 1.0, rng: &rng)
            let u = SIMD2<Double>(repeating: 1.0) - rng.nextUniformSIMD2()
            return SIMDMath.exp(SIMDMath.log(boosted) + SIMDMath.log(u) / SIMD2<Double>(repeating: alpha))
        }
        return sampleConstGeOneSIMD2(alpha: alpha, rng: &rng)
    }

    @inline(never)
    static func nextConstSIMD4(shape alpha: Double, rng: inout DualXoshiro256StarStar) -> SIMD4<Double> {
        guard alpha > 0.0, alpha.isFinite else { return SIMD4<Double>(repeating: .nan) }
        if alpha < 1.0 {
            let boosted = sampleConstGeOneSIMD4(alpha: alpha + 1.0, rng: &rng)
            let u = SIMD4<Double>(repeating: 1.0) - rng.nextUniformSIMD4()
            return SIMDMath.exp(SIMDMath.log(boosted) + SIMDMath.log(u) / SIMD4<Double>(repeating: alpha))
        }
        return sampleConstGeOneSIMD4(alpha: alpha, rng: &rng)
    }

    @inline(never)
    static func nextConstSIMD8(shape alpha: Double, rng: inout DualXoshiro256StarStar) -> SIMD8<Double> {
        guard alpha > 0.0, alpha.isFinite else { return SIMD8<Double>(repeating: .nan) }
        if alpha < 1.0 {
            let lo = sampleConstGeOneSIMD4(alpha: alpha + 1.0, rng: &rng)
            let hi = sampleConstGeOneSIMD4(alpha: alpha + 1.0, rng: &rng)
            let boosted = SIMD8<Double>(lowHalf: lo, highHalf: hi)
            let u = SIMD8<Double>(repeating: 1.0) - rng.nextUniformSIMD8()
            return SIMDMath.exp(SIMDMath.log(boosted) + SIMDMath.log(u) / SIMD8<Double>(repeating: alpha))
        }
        let lo = sampleConstGeOneSIMD4(alpha: alpha, rng: &rng)
        let hi = sampleConstGeOneSIMD4(alpha: alpha, rng: &rng)
        return SIMD8<Double>(lowHalf: lo, highHalf: hi)
    }

    @inline(never)
    static func nextDynamicSIMD2(shape: SIMD2<Double>, rng: inout DualXoshiro256StarStar) -> SIMD2<Double> {
        let np = NormalSamplerKernel.nextSIMD2(rng: &rng)
        let u = rng.nextUniformSIMD2()
        return sampleDynamicSIMD2(alpha: shape, normals: np, uniforms: u, rng: &rng)
    }

    @inline(never)
    static func nextDynamicSIMD4(shape: SIMD4<Double>, rng: inout DualXoshiro256StarStar) -> SIMD4<Double> {
        let np = NormalSamplerKernel.nextSIMD4(rng: &rng)
        let u = rng.nextUniformSIMD4()
        return sampleDynamicSIMD4(alpha: shape, normals: np, uniforms: u, rng: &rng)
    }

    @inline(never)
    static func nextDynamicSIMD8(shape: SIMD8<Double>, rng: inout DualXoshiro256StarStar) -> SIMD8<Double> {
        let np = NormalSamplerKernel.nextSIMD8(rng: &rng)
        let u = rng.nextUniformSIMD8()
        return SIMD8<Double>(
            lowHalf: sampleDynamicSIMD4(
                alpha: shape.lowHalf, normals: np.lowHalf, uniforms: u.lowHalf, rng: &rng),
            highHalf: sampleDynamicSIMD4(
                alpha: shape.highHalf, normals: np.highHalf, uniforms: u.highHalf, rng: &rng)
        )
    }
}

extension GammaSamplerKernel {
    @inline(__always)
    private static func sampleConstGeOneSIMD2(
        alpha: Double,
        rng: inout DualXoshiro256StarStar
    ) -> SIMD2<Double> {
        let d = alpha - (1.0 / 3.0)
        let c = (1.0 / 3.0) / d.squareRoot()
        let normals = NormalSamplerKernel.nextSIMD2(rng: &rng)
        let uniforms = rng.nextUniformSIMD2()
        let t = SIMD2<Double>(repeating: 1.0).addingProduct(SIMD2<Double>(repeating: c), normals)
        let v = t * t * t
        let x2 = normals * normals
        let squeeze = SIMD2<Double>(repeating: 1.0).addingProduct(SIMD2<Double>(repeating: -0.0331), x2 * x2)
        let accepted = (t .> 0.0) .& (uniforms .< squeeze)
        var out = SIMD2<Double>(repeating: d) * v
        if any(.!accepted) {
            if !accepted[0] {
                out[0] = coldGeOne(d: d, c: c, x0: normals[0], u0: uniforms[0], rng: &rng.rng0)
            }
            if !accepted[1] {
                out[1] = coldGeOne(d: d, c: c, x0: normals[1], u0: uniforms[1], rng: &rng.rng1)
            }
        }
        return out
    }

    @inline(__always)
    private static func sampleConstGeOneSIMD4(
        alpha: Double,
        rng: inout DualXoshiro256StarStar
    ) -> SIMD4<Double> {
        let d = alpha - (1.0 / 3.0)
        let c = (1.0 / 3.0) / d.squareRoot()
        let normals = NormalSamplerKernel.nextSIMD4(rng: &rng)
        let uniforms = rng.nextUniformSIMD4()
        let t = SIMD4<Double>(repeating: 1.0).addingProduct(SIMD4<Double>(repeating: c), normals)
        let v = t * t * t
        let x2 = normals * normals
        let squeeze = SIMD4<Double>(repeating: 1.0).addingProduct(SIMD4<Double>(repeating: -0.0331), x2 * x2)
        let accepted = (t .> 0.0) .& (uniforms .< squeeze)
        var out = SIMD4<Double>(repeating: d) * v
        if any(.!accepted) {
            for lane in 0..<4 where !accepted[lane] {
                if (lane & 1) == 0 {
                    out[lane] = coldGeOne(d: d, c: c, x0: normals[lane], u0: uniforms[lane], rng: &rng.rng0)
                } else {
                    out[lane] = coldGeOne(d: d, c: c, x0: normals[lane], u0: uniforms[lane], rng: &rng.rng1)
                }
            }
        }
        return out
    }

    @inline(__always)
    private static func sampleDynamicSIMD2(
        alpha: SIMD2<Double>,
        normals: SIMD2<Double>,
        uniforms: SIMD2<Double>,
        rng: inout DualXoshiro256StarStar
    ) -> SIMD2<Double> {
        let validGeOne = (alpha .>= 1.0) .& (alpha .< SIMD2<Double>(repeating: .infinity))
        let safeAlpha = alpha.replacing(with: SIMD2<Double>(repeating: 1.0), where: .!validGeOne)
        let d = safeAlpha - SIMD2<Double>(repeating: 1.0 / 3.0)
        let c = SIMD2<Double>(repeating: 1.0 / 3.0) / d.squareRoot()
        let t = SIMD2<Double>(repeating: 1.0).addingProduct(c, normals)
        let v = t * t * t
        let x2 = normals * normals
        let squeeze = SIMD2<Double>(repeating: 1.0).addingProduct(SIMD2<Double>(repeating: -0.0331), x2 * x2)
        let accepted = validGeOne .& (t .> 0.0) .& (uniforms .< squeeze)
        var out = d * v
        if any(.!accepted) {
            if !accepted[0] {
                out[0] = coldDynamicLane(
                    alpha: alpha[0], d: d[0], c: c[0], x0: normals[0], u0: uniforms[0], rng: &rng.rng0)
            }
            if !accepted[1] {
                out[1] = coldDynamicLane(
                    alpha: alpha[1], d: d[1], c: c[1], x0: normals[1], u0: uniforms[1], rng: &rng.rng1)
            }
        }
        return out
    }

    @inline(__always)
    private static func sampleDynamicSIMD4(
        alpha: SIMD4<Double>,
        normals: SIMD4<Double>,
        uniforms: SIMD4<Double>,
        rng: inout DualXoshiro256StarStar
    ) -> SIMD4<Double> {
        let validGeOne = (alpha .>= 1.0) .& (alpha .< SIMD4<Double>(repeating: .infinity))
        let safeAlpha = alpha.replacing(with: SIMD4<Double>(repeating: 1.0), where: .!validGeOne)
        let d = safeAlpha - SIMD4<Double>(repeating: 1.0 / 3.0)
        let c = SIMD4<Double>(repeating: 1.0 / 3.0) / d.squareRoot()
        let t = SIMD4<Double>(repeating: 1.0).addingProduct(c, normals)
        let v = t * t * t
        let x2 = normals * normals
        let squeeze = SIMD4<Double>(repeating: 1.0).addingProduct(SIMD4<Double>(repeating: -0.0331), x2 * x2)
        let accepted = validGeOne .& (t .> 0.0) .& (uniforms .< squeeze)
        var out = d * v
        if any(.!accepted) {
            for lane in 0..<4 where !accepted[lane] {
                if (lane & 1) == 0 {
                    out[lane] = coldDynamicLane(
                        alpha: alpha[lane], d: d[lane], c: c[lane], x0: normals[lane], u0: uniforms[lane],
                        rng: &rng.rng0)
                } else {
                    out[lane] = coldDynamicLane(
                        alpha: alpha[lane], d: d[lane], c: c[lane], x0: normals[lane], u0: uniforms[lane],
                        rng: &rng.rng1)
                }
            }
        }
        return out
    }

    @inline(never)
    private static func coldDynamicLane(
        alpha: Double,
        d: Double,
        c: Double,
        x0: Double,
        u0: Double,
        rng: inout Xoshiro256StarStar
    ) -> Double {
        guard alpha > 0.0, alpha.isFinite else { return .nan }
        if alpha < 1.0 {
            let dp = (alpha + 1.0) - (1.0 / 3.0)
            let cp = (1.0 / 3.0) / dp.squareRoot()
            let boosted = coldGeOne(d: dp, c: cp, x0: x0, u0: u0, rng: &rng)
            let uBoost = 1.0 - rng.nextUniform01()
            return SIMDMath.exp(SIMDMath.log(boosted) + SIMDMath.log(uBoost) / alpha)
        }
        return coldGeOne(d: d, c: c, x0: x0, u0: u0, rng: &rng)
    }

    @inline(never)
    private static func coldGeOne(
        d: Double,
        c: Double,
        x0: Double,
        u0: Double,
        rng: inout Xoshiro256StarStar
    ) -> Double {
        var x = x0
        var u = u0
        while true {
            let t = 1.0 + c * x
            if t > 0.0 {
                let v = t * t * t
                let x2 = x * x
                if u < 1.0 - 0.0331 * (x2 * x2) {
                    return d * v
                }
                if SIMDMath.log(u) < 0.5 * x2 + d * (1.0 - v + SIMDMath.log(v)) {
                    return d * v
                }
            }
            x = NormalSamplerKernel.nextScalar(rng: &rng)
            u = rng.nextUniform01()
        }
    }
}
