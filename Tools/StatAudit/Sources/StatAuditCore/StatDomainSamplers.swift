// MARK: - Deterministic Stratified Domain Samplers for Statistical Functions

public enum StatDomainSamplers {
    private struct SplitMix64 {
        var state: UInt64

        mutating func nextUInt64() -> UInt64 {
            state &+= 0x9E37_79B9_7F4A_7C15
            var z = state
            z = (z ^ (z >> 30)) &* 0xBF58_476D_1CE4_E5B9
            z = (z ^ (z >> 27)) &* 0x94D0_49BB_1331_11EB
            return z ^ (z >> 31)
        }

        mutating func nextUnitOpen() -> Double {
            let bits = nextUInt64() >> 11
            return (Double(bits) + 0.5) * (1.0 / 9_007_199_254_740_992.0)
        }

        mutating func nextLogUniform(min: Double, max: Double) -> Double {
            let t = nextUnitOpen()
            let logMin = logApprox(min)
            let logMax = logApprox(max)
            return expSimple(logMin + t * (logMax - logMin))
        }
    }

    private static func logApprox(_ x: Double) -> Double {
        var lo = -700.0
        var hi = 700.0
        for _ in 0..<60 {
            let mid = 0.5 * (lo + hi)
            if expSimple(mid) < x { lo = mid } else { hi = mid }
        }
        return 0.5 * (lo + hi)
    }

    private static func expSimple(_ x: Double) -> Double {
        // Pure-Swift scalar exp via range reduction (independent of SwiftSIMDMath)
        var k = Int((x * 1.4426950408889634).rounded())
        if k > 1020 { k = 1020 }
        if k < -1020 { k = -1020 }
        let r = x - Double(k) * 0.6931471805599453
        var term = 1.0
        var sum = 1.0
        for n in 1...18 {
            term *= r / Double(n)
            sum += term
        }
        return sum * Double(sign: .plus, exponent: k, significand: 1.0)
    }

    /// Generates stratified inputs for `normalCDF` across deep tails, central body, and specials.
    public static func normalCDFSamples(count: Int) -> [Double] {
        var out: [Double] = [.nan, -.infinity, .infinity, -0.0, 0.0, -37.0, -12.0, -8.0, 8.0, 12.0, 37.0]
        var rng = SplitMix64(state: 0xA101_0001)
        while out.count < count {
            let u = rng.nextUnitOpen()
            switch out.count % 4 {
            case 0: out.append((u - 0.5) * 4.0)
            case 1: out.append((u - 0.5) * 16.0)
            case 2: out.append(-rng.nextLogUniform(min: 1.0e-6, max: 35.0))
            default: out.append(rng.nextLogUniform(min: 1.0e-6, max: 35.0))
            }
        }
        return Array(out.prefix(count))
    }

    /// Generates stratified probability inputs for `standardNormalInvCDF` across central, moderate, and extreme tails.
    public static func standardNormalInvCDFSamples(count: Int) -> [Double] {
        var out: [Double] = [.nan, -0.1, 1.1, -.infinity, .infinity, 0.0, 1.0, 0.5, 1.0e-12, 1.0 - 1.0e-12]
        var rng = SplitMix64(state: 0xA101_0002)
        while out.count < count {
            switch out.count % 4 {
            case 0: out.append(rng.nextUnitOpen())
            case 1: out.append(rng.nextLogUniform(min: 1.0e-15, max: 0.02425))
            case 2: out.append(1.0 - rng.nextLogUniform(min: 1.0e-15, max: 0.02425))
            default: out.append(0.02425 + rng.nextUnitOpen() * (0.97575 - 0.02425))
            }
        }
        return Array(out.prefix(count))
    }

    public static func studentTCDFSamples(count: Int) -> [StatBinaryInput] {
        var out: [StatBinaryInput] = [
            StatBinaryInput(.nan, 5.0), StatBinaryInput(1.0, .nan),
            StatBinaryInput(1.0, 0.0), StatBinaryInput(1.0, -2.0), StatBinaryInput(1.0, .infinity),
            StatBinaryInput(0.0, 1.0), StatBinaryInput(-.infinity, 3.0), StatBinaryInput(.infinity, 3.0)
        ]
        var rng = SplitMix64(state: 0xA102_0001)
        while out.count < count {
            let df = rng.nextLogUniform(min: 0.25, max: 1.0e5)
            let mag = rng.nextLogUniform(min: 1.0e-6, max: 500.0)
            let t = (out.count.isMultiple(of: 2) ? 1.0 : -1.0) * mag
            out.append(StatBinaryInput(t, df))
        }
        return Array(out.prefix(count))
    }

    public static func regularizedLowerGammaSamples(count: Int) -> [StatBinaryInput] {
        var out: [StatBinaryInput] = [
            StatBinaryInput(.nan, 2.0), StatBinaryInput(1.0, .nan),
            StatBinaryInput(1.0, 0.0), StatBinaryInput(1.0, -1.0), StatBinaryInput(1.0, .infinity),
            StatBinaryInput(-1.0, 2.0), StatBinaryInput(0.0, 2.0), StatBinaryInput(.infinity, 2.0)
        ]
        var rng = SplitMix64(state: 0xA102_0002)
        while out.count < count {
            let a = rng.nextLogUniform(min: 0.05, max: 1000.0)
            let x: Double =
                switch out.count % 3 {
                case 0: rng.nextLogUniform(min: 1.0e-6, max: a + 1.0)
                case 1: a + rng.nextLogUniform(min: 0.1, max: 50.0 + 10.0 * a.squareRoot())
                default: rng.nextLogUniform(min: 1.0e-4, max: 2000.0)
                }
            out.append(StatBinaryInput(x, a))
        }
        return Array(out.prefix(count))
    }

    public static func gammaInvCDFSamples(count: Int) -> [StatBinaryInput] {
        var out: [StatBinaryInput] = [
            StatBinaryInput(.nan, 2.0), StatBinaryInput(-0.1, 2.0), StatBinaryInput(1.1, 2.0),
            StatBinaryInput(0.5, 0.0), StatBinaryInput(0.5, -1.0),
            StatBinaryInput(0.0, 2.0), StatBinaryInput(1.0, 2.0), StatBinaryInput(0.5, 1.0)
        ]
        var rng = SplitMix64(state: 0xA102_0003)
        while out.count < count {
            let a = rng.nextLogUniform(min: 0.15, max: 1000.0)
            let u: Double =
                switch out.count % 3 {
                case 0: rng.nextUnitOpen()
                case 1: rng.nextLogUniform(min: 1.0e-8, max: 0.05)
                default: 1.0 - rng.nextLogUniform(min: 1.0e-8, max: 0.05)
                }
            out.append(StatBinaryInput(u, a))
        }
        return Array(out.prefix(count))
    }

    public static func poissonInvCDFSamples(count: Int) -> [StatBinaryInput] {
        var out: [StatBinaryInput] = [
            StatBinaryInput(.nan, 2.0), StatBinaryInput(-0.1, 2.0), StatBinaryInput(1.1, 2.0),
            StatBinaryInput(0.5, -1.0), StatBinaryInput(0.5, 0.0),
            StatBinaryInput(0.0, 4.5), StatBinaryInput(1.0, 4.5)
        ]
        var rng = SplitMix64(state: 0xA102_0004)
        while out.count < count {
            let rate = rng.nextLogUniform(min: 0.05, max: 5000.0)
            let u = 1.0e-6 + rng.nextUnitOpen() * (1.0 - 2.0e-6)
            out.append(StatBinaryInput(u, rate))
        }
        return Array(out.prefix(count))
    }
}

extension StatDomainSamplers {
    public static func regularizedIncompleteBetaSamples(count: Int) -> [StatTernaryInput] {
        var out: [StatTernaryInput] = [
            StatTernaryInput(.nan, 2.0, 3.0), StatTernaryInput(0.5, 0.0, 3.0), StatTernaryInput(0.5, 2.0, -1.0),
            StatTernaryInput(-0.1, 2.0, 3.0), StatTernaryInput(0.0, 2.0, 3.0),
            StatTernaryInput(1.0, 2.0, 3.0), StatTernaryInput(1.5, 2.0, 3.0)
        ]
        var rng = SplitMix64(state: 0xA103_0001)
        while out.count < count {
            let a = rng.nextLogUniform(min: 0.1, max: 200.0)
            let b = rng.nextLogUniform(min: 0.1, max: 200.0)
            let x: Double =
                switch out.count % 3 {
                case 0: rng.nextUnitOpen()
                case 1: rng.nextLogUniform(min: 1.0e-8, max: 0.05)
                default: 1.0 - rng.nextLogUniform(min: 1.0e-8, max: 0.05)
                }
            out.append(StatTernaryInput(x, a, b))
        }
        return Array(out.prefix(count))
    }

    public static func betaInvCDFSamples(count: Int) -> [StatTernaryInput] {
        var out: [StatTernaryInput] = [
            StatTernaryInput(.nan, 2.0, 3.0), StatTernaryInput(-0.1, 2.0, 3.0), StatTernaryInput(1.1, 2.0, 3.0),
            StatTernaryInput(0.5, 0.0, 3.0), StatTernaryInput(0.5, 2.0, -1.0),
            StatTernaryInput(0.0, 2.0, 3.0), StatTernaryInput(1.0, 2.0, 3.0), StatTernaryInput(0.37, 1.0, 1.0)
        ]
        var rng = SplitMix64(state: 0xA103_0002)
        while out.count < count {
            let a = rng.nextLogUniform(min: 0.2, max: 200.0)
            let b = rng.nextLogUniform(min: 0.2, max: 200.0)
            let u: Double =
                switch out.count % 3 {
                case 0: rng.nextUnitOpen()
                case 1: rng.nextLogUniform(min: 1.0e-7, max: 0.05)
                default: 1.0 - rng.nextLogUniform(min: 1.0e-7, max: 0.05)
                }
            out.append(StatTernaryInput(u, a, b))
        }
        return Array(out.prefix(count))
    }

    public static func binomialInvCDFSamples(count: Int) -> [StatTernaryInput] {
        var out: [StatTernaryInput] = [
            StatTernaryInput(.nan, 10.0, 0.5), StatTernaryInput(-0.1, 10.0, 0.5), StatTernaryInput(1.1, 10.0, 0.5),
            StatTernaryInput(0.5, 10.5, 0.5), StatTernaryInput(0.5, 10.0, 1.2),
            StatTernaryInput(0.0, 10.0, 0.5), StatTernaryInput(1.0, 10.0, 0.5),
            StatTernaryInput(0.5, 0.0, 0.5), StatTernaryInput(0.5, 10.0, 0.0), StatTernaryInput(0.5, 10.0, 1.0)
        ]
        var rng = SplitMix64(state: 0xA103_0003)
        while out.count < count {
            let n = Double(Int(rng.nextLogUniform(min: 1.0, max: 5000.0).rounded()))
            let p = 0.001 + rng.nextUnitOpen() * 0.998
            let u = 1.0e-6 + rng.nextUnitOpen() * (1.0 - 2.0e-6)
            out.append(StatTernaryInput(u, n, p))
        }
        return Array(out.prefix(count))
    }

    public static func negBinomialInvCDFSamples(count: Int) -> [StatTernaryInput] {
        var out: [StatTernaryInput] = [
            StatTernaryInput(.nan, 5.0, 0.4), StatTernaryInput(-0.1, 5.0, 0.4), StatTernaryInput(1.1, 5.0, 0.4),
            StatTernaryInput(0.5, 0.0, 0.4), StatTernaryInput(0.5, 5.0, 0.0), StatTernaryInput(0.5, 5.0, 1.2),
            StatTernaryInput(0.0, 5.0, 0.4), StatTernaryInput(1.0, 5.0, 0.4), StatTernaryInput(0.5, 5.0, 1.0)
        ]
        var rng = SplitMix64(state: 0xA103_0004)
        while out.count < count {
            let r = rng.nextLogUniform(min: 0.25, max: 500.0)
            let p = 0.02 + rng.nextUnitOpen() * 0.96
            let u = 1.0e-6 + rng.nextUnitOpen() * (1.0 - 2.0e-6)
            out.append(StatTernaryInput(u, r, p))
        }
        return Array(out.prefix(count))
    }
}
