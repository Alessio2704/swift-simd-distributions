public import SwiftSIMDDistributions

// MARK: - Deterministic Stratified Samplers for Derived Distribution Audits

public enum DistributionDomainSamplers {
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

        mutating func nextOpenRange(_ min: Double, _ max: Double) -> Double {
            min + nextUnitOpen() * (max - min)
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

    public static func samples(
        for id: DistributionID,
        kind: DistributionAuditKind,
        count: Int
    ) -> [DistributionSamplePoint] {
        switch (id, kind) {
        case (.uniform, .cdf): return uniformCDFSamples(count: count)

        case (.uniform, .invCDF): return uniformInvCDFSamples(count: count)

        case (.normal, .cdf): return normalCDFSamples(count: count)

        case (.normal, .invCDF): return normalInvCDFSamples(count: count)

        case (.triangular, .cdf): return triangularCDFSamples(count: count)

        case (.triangular, .invCDF): return triangularInvCDFSamples(count: count)

        case (.pert, .cdf): return pertCDFSamples(count: count)

        case (.pert, .invCDF): return pertInvCDFSamples(count: count)

        case (.logNormal, .cdf): return logNormalCDFSamples(count: count)

        case (.logNormal, .invCDF): return logNormalInvCDFSamples(count: count)

        case (.studentT, .cdf): return studentTCDFSamples(count: count)

        case (.studentT, .invCDF): return studentTInvCDFSamples(count: count)

        case (.beta, .cdf): return betaCDFSamples(count: count)

        case (.beta, .invCDF): return betaInvCDFSamples(count: count)

        case (.gamma, .cdf): return gammaCDFSamples(count: count)

        case (.gamma, .invCDF): return gammaInvCDFSamples(count: count)

        case (.exponential, .cdf): return exponentialCDFSamples(count: count)

        case (.exponential, .invCDF): return exponentialInvCDFSamples(count: count)

        case (.bernoulli, .cdf): return bernoulliCDFSamples(count: count)

        case (.bernoulli, .invCDF): return bernoulliInvCDFSamples(count: count)

        case (.categorical, .cdf): return categoricalCDFSamples(count: count)

        case (.categorical, .invCDF): return categoricalInvCDFSamples(count: count)

        case (.discreteUniform, .cdf): return discreteUniformCDFSamples(count: count)

        case (.discreteUniform, .invCDF): return discreteUniformInvCDFSamples(count: count)

        case (.geometric, .cdf): return geometricCDFSamples(count: count)

        case (.geometric, .invCDF): return geometricInvCDFSamples(count: count)

        case (.poisson, .cdf): return poissonCDFSamples(count: count)

        case (.poisson, .invCDF): return poissonInvCDFSamples(count: count)

        case (.negativeBinomial, .cdf): return negativeBinomialCDFSamples(count: count)

        case (.negativeBinomial, .invCDF): return negativeBinomialInvCDFSamples(count: count)

        case (.binomial, .cdf): return binomialCDFSamples(count: count)

        case (.binomial, .invCDF): return binomialInvCDFSamples(count: count)

        case (.dirichlet, .cdf), (.dirichlet, .invCDF):
            preconditionFailure("dirichlet has no scalar CDF/InvCDF")
        }
    }
}

// MARK: - Continuous Distribution Samplers (Uniform, Normal, Triangular, PERT, LogNormal)

extension DistributionDomainSamplers {
    private static func uniformCDFSamples(count: Int) -> [DistributionSamplePoint] {
        var out: [DistributionSamplePoint] = [
            DistributionSamplePoint([.nan, 0.0, 1.0], description: "x=nan"),
            DistributionSamplePoint([0.5, 2.0, 1.0], description: "min>max"),
            DistributionSamplePoint([-.infinity, 0.0, 1.0], description: "x=-inf"),
            DistributionSamplePoint([.infinity, 0.0, 1.0], description: "x=+inf"),
            DistributionSamplePoint([1.5, 2.0, 2.0], description: "degen_left"),
            DistributionSamplePoint([2.0, 2.0, 2.0], description: "degen_eq"),
            DistributionSamplePoint([2.5, 2.0, 2.0], description: "degen_right")
        ]
        var rng = SplitMix64(state: 0xD001_0001)
        while out.count < count {
            let a = (rng.nextUnitOpen() - 0.5) * 200.0
            let span = rng.nextLogUniform(min: 1.0e-6, max: 500.0)
            let b = a + span
            let x: Double =
                switch out.count % 4 {
                case 0: a + rng.nextUnitOpen() * span
                case 1: a - rng.nextLogUniform(min: 1.0e-6, max: 100.0)
                case 2: b + rng.nextLogUniform(min: 1.0e-6, max: 100.0)
                default: a + span * 1.0e-10
                }
            out.append(DistributionSamplePoint([x, a, b], description: "x=\(x),min=\(a),max=\(b)"))
        }
        return Array(out.prefix(count))
    }

    private static func uniformInvCDFSamples(count: Int) -> [DistributionSamplePoint] {
        var out: [DistributionSamplePoint] = [
            DistributionSamplePoint([.nan, 0.0, 1.0], description: "u=nan"),
            DistributionSamplePoint([-0.1, 0.0, 1.0], description: "u=-0.1"),
            DistributionSamplePoint([1.1, 0.0, 1.0], description: "u=1.1"),
            DistributionSamplePoint([0.5, 2.0, 1.0], description: "min>max"),
            DistributionSamplePoint([0.0, -3.0, 5.0], description: "u=0"),
            DistributionSamplePoint([1.0, -3.0, 5.0], description: "u=1"),
            DistributionSamplePoint([0.5, 2.0, 2.0], description: "degen")
        ]
        var rng = SplitMix64(state: 0xD001_0002)
        while out.count < count {
            let a = (rng.nextUnitOpen() - 0.5) * 200.0
            let b = a + rng.nextLogUniform(min: 1.0e-6, max: 500.0)
            let u = rng.nextUnitOpen()
            out.append(DistributionSamplePoint([u, a, b], description: "u=\(u),min=\(a),max=\(b)"))
        }
        return Array(out.prefix(count))
    }

    private static func normalCDFSamples(count: Int) -> [DistributionSamplePoint] {
        var out: [DistributionSamplePoint] = [
            DistributionSamplePoint([.nan, 0.0, 1.0], description: "x=nan"),
            DistributionSamplePoint([0.0, 0.0, -1.0], description: "std<0"),
            DistributionSamplePoint([-.infinity, 1.0, 2.0], description: "x=-inf"),
            DistributionSamplePoint([.infinity, 1.0, 2.0], description: "x=+inf"),
            DistributionSamplePoint([0.9, 1.0, 0.0], description: "degen_left"),
            DistributionSamplePoint([1.0, 1.0, 0.0], description: "degen_eq")
        ]
        var rng = SplitMix64(state: 0xD002_0001)
        while out.count < count {
            let mean = (rng.nextUnitOpen() - 0.5) * 100.0
            let std = rng.nextLogUniform(min: 1.0e-3, max: 100.0)
            let z: Double =
                switch out.count % 4 {
                case 0: (rng.nextUnitOpen() - 0.5) * 6.0
                case 1: -rng.nextLogUniform(min: 1.0e-5, max: 35.0)
                case 2: rng.nextLogUniform(min: 1.0e-5, max: 35.0)
                default: (rng.nextUnitOpen() - 0.5) * 0.1
                }
            let x = mean + std * z
            out.append(DistributionSamplePoint([x, mean, std], description: "x=\(x),m=\(mean),s=\(std)"))
        }
        return Array(out.prefix(count))
    }

    private static func normalInvCDFSamples(count: Int) -> [DistributionSamplePoint] {
        var out: [DistributionSamplePoint] = [
            DistributionSamplePoint([.nan, 0.0, 1.0], description: "u=nan"),
            DistributionSamplePoint([-0.1, 0.0, 1.0], description: "u=-0.1"),
            DistributionSamplePoint([1.1, 0.0, 1.0], description: "u=1.1"),
            DistributionSamplePoint([0.5, 1.0, -0.5], description: "std<0"),
            DistributionSamplePoint([0.5, 3.0, 0.0], description: "degen")
        ]
        var rng = SplitMix64(state: 0xD002_0002)
        while out.count < count {
            let mean = (rng.nextUnitOpen() - 0.5) * 100.0
            let std = rng.nextLogUniform(min: 1.0e-3, max: 100.0)
            let u: Double =
                switch out.count % 3 {
                case 0: rng.nextOpenRange(1.0e-12, 1.0 - 1.0e-12)
                case 1: rng.nextLogUniform(min: 1.0e-12, max: 0.025)
                default: 1.0 - rng.nextLogUniform(min: 1.0e-12, max: 0.025)
                }
            out.append(DistributionSamplePoint([u, mean, std], description: "u=\(u),m=\(mean),s=\(std)"))
        }
        return Array(out.prefix(count))
    }

    private static func triangularCDFSamples(count: Int) -> [DistributionSamplePoint] {
        var out: [DistributionSamplePoint] = [
            DistributionSamplePoint([.nan, 0.0, 0.5, 1.0], description: "x=nan"),
            DistributionSamplePoint([0.5, 1.0, 0.5, 2.0], description: "mode<min"),
            DistributionSamplePoint([-.infinity, 0.0, 0.5, 1.0], description: "x=-inf"),
            DistributionSamplePoint([.infinity, 0.0, 0.5, 1.0], description: "x=+inf"),
            DistributionSamplePoint([2.0, 2.0, 2.0, 2.0], description: "degen")
        ]
        var rng = SplitMix64(state: 0xD003_0001)
        while out.count < count {
            let lo = (rng.nextUnitOpen() - 0.5) * 100.0
            let span = rng.nextLogUniform(min: 1.0e-3, max: 200.0)
            let hi = lo + span
            let mode: Double =
                switch out.count % 5 {
                case 0: lo
                case 1: hi
                default: lo + rng.nextOpenRange(1.0e-4, 1.0 - 1.0e-4) * span
                }
            let x = lo - 0.1 * span + rng.nextUnitOpen() * (1.2 * span)
            out.append(DistributionSamplePoint([x, lo, mode, hi], description: "x=\(x),(\(lo),\(mode),\(hi))"))
        }
        return Array(out.prefix(count))
    }

    private static func triangularInvCDFSamples(count: Int) -> [DistributionSamplePoint] {
        var out: [DistributionSamplePoint] = [
            DistributionSamplePoint([.nan, 0.0, 0.5, 1.0], description: "u=nan"),
            DistributionSamplePoint([-0.1, 0.0, 0.5, 1.0], description: "u=-0.1"),
            DistributionSamplePoint([1.1, 0.0, 0.5, 1.0], description: "u=1.1"),
            DistributionSamplePoint([0.0, 1.0, 3.0, 5.0], description: "u=0"),
            DistributionSamplePoint([1.0, 1.0, 3.0, 5.0], description: "u=1"),
            DistributionSamplePoint([0.5, 2.0, 2.0, 2.0], description: "degen")
        ]
        var rng = SplitMix64(state: 0xD003_0002)
        while out.count < count {
            let lo = (rng.nextUnitOpen() - 0.5) * 100.0
            let span = rng.nextLogUniform(min: 1.0e-3, max: 200.0)
            let hi = lo + span
            let mode = lo + rng.nextOpenRange(1.0e-4, 1.0 - 1.0e-4) * span
            let u = rng.nextUnitOpen()
            out.append(DistributionSamplePoint([u, lo, mode, hi], description: "u=\(u),(\(lo),\(mode),\(hi))"))
        }
        return Array(out.prefix(count))
    }

    private static func pertCDFSamples(count: Int) -> [DistributionSamplePoint] {
        var out: [DistributionSamplePoint] = [
            DistributionSamplePoint([.nan, 0.0, 0.5, 1.0], description: "x=nan"),
            DistributionSamplePoint([0.5, 1.0, 0.5, 2.0], description: "mode<min"),
            DistributionSamplePoint([-.infinity, 0.0, 0.5, 1.0], description: "x=-inf"),
            DistributionSamplePoint([.infinity, 0.0, 0.5, 1.0], description: "x=+inf"),
            DistributionSamplePoint([2.0, 2.0, 2.0, 2.0], description: "degen")
        ]
        var rng = SplitMix64(state: 0xD004_0001)
        while out.count < count {
            let lo = (rng.nextUnitOpen() - 0.5) * 100.0
            let span = rng.nextLogUniform(min: 1.0e-2, max: 200.0)
            let hi = lo + span
            let mode = lo + rng.nextOpenRange(0.01, 0.99) * span
            let x = lo - 0.05 * span + rng.nextUnitOpen() * (1.1 * span)
            out.append(DistributionSamplePoint([x, lo, mode, hi], description: "x=\(x),(\(lo),\(mode),\(hi))"))
        }
        return Array(out.prefix(count))
    }

    private static func pertInvCDFSamples(count: Int) -> [DistributionSamplePoint] {
        var out: [DistributionSamplePoint] = [
            DistributionSamplePoint([.nan, 0.0, 0.5, 1.0], description: "u=nan"),
            DistributionSamplePoint([-0.1, 0.0, 0.5, 1.0], description: "u=-0.1"),
            DistributionSamplePoint([1.1, 0.0, 0.5, 1.0], description: "u=1.1"),
            DistributionSamplePoint([0.0, 1.0, 3.0, 5.0], description: "u=0"),
            DistributionSamplePoint([1.0, 1.0, 3.0, 5.0], description: "u=1"),
            DistributionSamplePoint([0.5, 2.0, 2.0, 2.0], description: "degen")
        ]
        var rng = SplitMix64(state: 0xD004_0002)
        while out.count < count {
            let lo = (rng.nextUnitOpen() - 0.5) * 100.0
            let span = rng.nextLogUniform(min: 1.0e-2, max: 200.0)
            let hi = lo + span
            let mode = lo + rng.nextOpenRange(0.01, 0.99) * span
            let u = rng.nextOpenRange(1.0e-6, 1.0 - 1.0e-6)
            out.append(DistributionSamplePoint([u, lo, mode, hi], description: "u=\(u),(\(lo),\(mode),\(hi))"))
        }
        return Array(out.prefix(count))
    }

    private static func logNormalCDFSamples(count: Int) -> [DistributionSamplePoint] {
        var out: [DistributionSamplePoint] = [
            DistributionSamplePoint([.nan, 0.0, 1.0], description: "x=nan"),
            DistributionSamplePoint([1.0, 0.0, -1.0], description: "sigma<0"),
            DistributionSamplePoint([-1.0, 0.0, 1.0], description: "x<0"),
            DistributionSamplePoint([0.0, 0.0, 1.0], description: "x=0"),
            DistributionSamplePoint([.infinity, 0.0, 1.0], description: "x=+inf"),
            DistributionSamplePoint([2.0, 1.0, 0.0], description: "degen")
        ]
        var rng = SplitMix64(state: 0xD005_0001)
        while out.count < count {
            let mu = (rng.nextUnitOpen() - 0.5) * 6.0
            let sigma = rng.nextLogUniform(min: 0.05, max: 3.0)
            let x = rng.nextLogUniform(min: 1.0e-6, max: 1.0e6)
            out.append(DistributionSamplePoint([x, mu, sigma], description: "x=\(x),mu=\(mu),sig=\(sigma)"))
        }
        return Array(out.prefix(count))
    }

    private static func logNormalInvCDFSamples(count: Int) -> [DistributionSamplePoint] {
        var out: [DistributionSamplePoint] = [
            DistributionSamplePoint([.nan, 0.0, 1.0], description: "u=nan"),
            DistributionSamplePoint([-0.1, 0.0, 1.0], description: "u=-0.1"),
            DistributionSamplePoint([1.1, 0.0, 1.0], description: "u=1.1"),
            DistributionSamplePoint([0.5, 0.0, -1.0], description: "sigma<0"),
            DistributionSamplePoint([0.5, 1.0, 0.0], description: "degen")
        ]
        var rng = SplitMix64(state: 0xD005_0002)
        while out.count < count {
            let mu = (rng.nextUnitOpen() - 0.5) * 6.0
            let sigma = rng.nextLogUniform(min: 0.05, max: 3.0)
            let u = rng.nextOpenRange(1.0e-12, 1.0 - 1.0e-12)
            out.append(DistributionSamplePoint([u, mu, sigma], description: "u=\(u),mu=\(mu),sig=\(sigma)"))
        }
        return Array(out.prefix(count))
    }
}

// MARK: - Continuous Distribution Samplers (StudentT, Beta, Gamma, Exponential)

extension DistributionDomainSamplers {
    private static func studentTCDFSamples(count: Int) -> [DistributionSamplePoint] {
        var out: [DistributionSamplePoint] = [
            DistributionSamplePoint([.nan, 5.0, 0.0, 1.0], description: "x=nan"),
            DistributionSamplePoint([1.0, 0.0, 0.0, 1.0], description: "df=0"),
            DistributionSamplePoint([1.0, 5.0, 0.0, -1.0], description: "scale<0"),
            DistributionSamplePoint([-.infinity, 3.0, 1.0, 2.0], description: "x=-inf"),
            DistributionSamplePoint([.infinity, 3.0, 1.0, 2.0], description: "x=+inf"),
            DistributionSamplePoint([1.5, 5.0, 2.0, 0.0], description: "degen")
        ]
        var rng = SplitMix64(state: 0xD006_0001)
        while out.count < count {
            let df = rng.nextLogUniform(min: 0.5, max: 5000.0)
            let loc = (rng.nextUnitOpen() - 0.5) * 40.0
            let scale = rng.nextLogUniform(min: 0.05, max: 20.0)
            let t = (out.count.isMultiple(of: 2) ? 1.0 : -1.0) * rng.nextLogUniform(min: 1.0e-4, max: 100.0)
            let x = loc + scale * t
            out.append(DistributionSamplePoint([x, df, loc, scale], description: "x=\(x),df=\(df)"))
        }
        return Array(out.prefix(count))
    }

    private static func studentTInvCDFSamples(count: Int) -> [DistributionSamplePoint] {
        var out: [DistributionSamplePoint] = [
            DistributionSamplePoint([.nan, 5.0, 0.0, 1.0], description: "u=nan"),
            DistributionSamplePoint([-0.1, 5.0, 0.0, 1.0], description: "u=-0.1"),
            DistributionSamplePoint([1.1, 5.0, 0.0, 1.0], description: "u=1.1"),
            DistributionSamplePoint([0.5, 0.0, 0.0, 1.0], description: "df=0"),
            DistributionSamplePoint([0.5, 5.0, 2.0, 0.0], description: "degen"),
            DistributionSamplePoint([0.5, 5.0, 2.0, 1.5], description: "u=0.5")
        ]
        var rng = SplitMix64(state: 0xD006_0002)
        while out.count < count {
            let df = rng.nextLogUniform(min: 0.5, max: 5000.0)
            let loc = (rng.nextUnitOpen() - 0.5) * 40.0
            let scale = rng.nextLogUniform(min: 0.05, max: 20.0)
            let u: Double =
                switch out.count % 3 {
                case 0: rng.nextOpenRange(1.0e-6, 1.0 - 1.0e-6)
                case 1: 0.5 + (rng.nextUnitOpen() - 0.5) * 1.0e-4
                default: rng.nextOpenRange(0.24, 0.26)
                }
            out.append(DistributionSamplePoint([u, df, loc, scale], description: "u=\(u),df=\(df)"))
        }
        return Array(out.prefix(count))
    }

    private static func betaCDFSamples(count: Int) -> [DistributionSamplePoint] {
        var out: [DistributionSamplePoint] = [
            DistributionSamplePoint([.nan, 2.0, 3.0], description: "x=nan"),
            DistributionSamplePoint([-0.1, 2.0, 3.0], description: "x<0"),
            DistributionSamplePoint([0.0, 2.0, 3.0], description: "x=0"),
            DistributionSamplePoint([1.0, 2.0, 3.0], description: "x=1"),
            DistributionSamplePoint([1.5, 2.0, 3.0], description: "x>1"),
            DistributionSamplePoint([0.5, 0.0, 3.0], description: "alpha=0")
        ]
        var rng = SplitMix64(state: 0xD007_0001)
        while out.count < count {
            let a = rng.nextLogUniform(min: 0.15, max: 150.0)
            let b = rng.nextLogUniform(min: 0.15, max: 150.0)
            let x = rng.nextUnitOpen()
            out.append(DistributionSamplePoint([x, a, b], description: "x=\(x),a=\(a),b=\(b)"))
        }
        return Array(out.prefix(count))
    }

    private static func betaInvCDFSamples(count: Int) -> [DistributionSamplePoint] {
        var out: [DistributionSamplePoint] = [
            DistributionSamplePoint([.nan, 2.0, 3.0], description: "u=nan"),
            DistributionSamplePoint([-0.1, 2.0, 3.0], description: "u=-0.1"),
            DistributionSamplePoint([1.1, 2.0, 3.0], description: "u=1.1"),
            DistributionSamplePoint([0.0, 2.0, 3.0], description: "u=0"),
            DistributionSamplePoint([1.0, 2.0, 3.0], description: "u=1"),
            DistributionSamplePoint([0.5, 0.0, 3.0], description: "alpha=0")
        ]
        var rng = SplitMix64(state: 0xD007_0002)
        while out.count < count {
            let a = rng.nextLogUniform(min: 0.2, max: 150.0)
            let b = rng.nextLogUniform(min: 0.2, max: 150.0)
            let u = rng.nextOpenRange(1.0e-7, 1.0 - 1.0e-7)
            out.append(DistributionSamplePoint([u, a, b], description: "u=\(u),a=\(a),b=\(b)"))
        }
        return Array(out.prefix(count))
    }

    private static func gammaCDFSamples(count: Int) -> [DistributionSamplePoint] {
        var out: [DistributionSamplePoint] = [
            DistributionSamplePoint([.nan, 2.0, 1.0], description: "x=nan"),
            DistributionSamplePoint([1.0, 0.0, 1.0], description: "shape=0"),
            DistributionSamplePoint([1.0, 2.0, 0.0], description: "scale=0"),
            DistributionSamplePoint([-1.0, 2.0, 1.0], description: "x<0"),
            DistributionSamplePoint([0.0, 2.0, 1.0], description: "x=0"),
            DistributionSamplePoint([.infinity, 2.0, 1.0], description: "x=+inf")
        ]
        var rng = SplitMix64(state: 0xD008_0001)
        while out.count < count {
            let shape = rng.nextLogUniform(min: 0.1, max: 300.0)
            let scale = rng.nextLogUniform(min: 0.05, max: 50.0)
            let x = scale * rng.nextLogUniform(min: 1.0e-5, max: 2.0 * shape + 30.0)
            out.append(DistributionSamplePoint([x, shape, scale], description: "x=\(x),k=\(shape),sc=\(scale)"))
        }
        return Array(out.prefix(count))
    }

    private static func gammaInvCDFSamples(count: Int) -> [DistributionSamplePoint] {
        var out: [DistributionSamplePoint] = [
            DistributionSamplePoint([.nan, 2.0, 1.0], description: "u=nan"),
            DistributionSamplePoint([-0.1, 2.0, 1.0], description: "u=-0.1"),
            DistributionSamplePoint([1.1, 2.0, 1.0], description: "u=1.1"),
            DistributionSamplePoint([0.5, 0.0, 1.0], description: "shape=0"),
            DistributionSamplePoint([0.5, 2.0, 0.0], description: "scale=0")
        ]
        var rng = SplitMix64(state: 0xD008_0002)
        while out.count < count {
            let shape = rng.nextLogUniform(min: 0.15, max: 300.0)
            let scale = rng.nextLogUniform(min: 0.05, max: 50.0)
            let u = rng.nextOpenRange(1.0e-7, 1.0 - 1.0e-7)
            out.append(DistributionSamplePoint([u, shape, scale], description: "u=\(u),k=\(shape),sc=\(scale)"))
        }
        return Array(out.prefix(count))
    }

    private static func exponentialCDFSamples(count: Int) -> [DistributionSamplePoint] {
        var out: [DistributionSamplePoint] = [
            DistributionSamplePoint([.nan, 1.0], description: "x=nan"),
            DistributionSamplePoint([1.0, 0.0], description: "rate=0"),
            DistributionSamplePoint([-1.0, 2.0], description: "x<0"),
            DistributionSamplePoint([0.0, 2.0], description: "x=0"),
            DistributionSamplePoint([.infinity, 2.0], description: "x=+inf")
        ]
        var rng = SplitMix64(state: 0xD009_0001)
        while out.count < count {
            let rate = rng.nextLogUniform(min: 1.0e-3, max: 100.0)
            let x: Double =
                switch out.count % 3 {
                case 0: rng.nextLogUniform(min: 1.0e-12, max: 1.0e-3) / rate
                case 1: rng.nextLogUniform(min: 1.0e-3, max: 10.0) / rate
                default: rng.nextLogUniform(min: 10.0, max: 40.0) / rate
                }
            out.append(DistributionSamplePoint([x, rate], description: "x=\(x),rate=\(rate)"))
        }
        return Array(out.prefix(count))
    }

    private static func exponentialInvCDFSamples(count: Int) -> [DistributionSamplePoint] {
        var out: [DistributionSamplePoint] = [
            DistributionSamplePoint([.nan, 1.0], description: "u=nan"),
            DistributionSamplePoint([-0.1, 1.0], description: "u=-0.1"),
            DistributionSamplePoint([1.1, 1.0], description: "u=1.1"),
            DistributionSamplePoint([0.5, 0.0], description: "rate=0")
        ]
        var rng = SplitMix64(state: 0xD009_0002)
        while out.count < count {
            let rate = rng.nextLogUniform(min: 1.0e-3, max: 100.0)
            let u: Double =
                switch out.count % 3 {
                case 0: rng.nextLogUniform(min: 1.0e-12, max: 1.0e-3)
                case 1: rng.nextOpenRange(1.0e-3, 1.0 - 1.0e-3)
                default: 1.0 - rng.nextLogUniform(min: 1.0e-12, max: 1.0e-3)
                }
            out.append(DistributionSamplePoint([u, rate], description: "u=\(u),rate=\(rate)"))
        }
        return Array(out.prefix(count))
    }
}

// MARK: - Discrete Distribution Samplers

extension DistributionDomainSamplers {
    private static func bernoulliCDFSamples(count: Int) -> [DistributionSamplePoint] {
        var out: [DistributionSamplePoint] = [
            DistributionSamplePoint([.nan, 0.5], description: "x=nan"),
            DistributionSamplePoint([0.5, -0.1], description: "p<0"),
            DistributionSamplePoint([0.5, 1.1], description: "p>1"),
            DistributionSamplePoint([-0.5, 0.3], description: "x<0"),
            DistributionSamplePoint([0.0, 0.3], description: "x=0"),
            DistributionSamplePoint([1.0, 0.3], description: "x=1"),
            DistributionSamplePoint([.infinity, 0.3], description: "x=+inf")
        ]
        var rng = SplitMix64(state: 0xD010_0001)
        while out.count < count {
            let p = rng.nextUnitOpen()
            let x = Double(Int(rng.nextUnitOpen() * 5.0) - 1) + (out.count.isMultiple(of: 2) ? 0.0 : 0.3)
            out.append(DistributionSamplePoint([x, p], description: "x=\(x),p=\(p)"))
        }
        return Array(out.prefix(count))
    }

    private static func bernoulliInvCDFSamples(count: Int) -> [DistributionSamplePoint] {
        var out: [DistributionSamplePoint] = [
            DistributionSamplePoint([.nan, 0.5], description: "u=nan"),
            DistributionSamplePoint([-0.1, 0.5], description: "u=-0.1"),
            DistributionSamplePoint([1.1, 0.5], description: "u=1.1"),
            DistributionSamplePoint([0.0, 0.35], description: "u=0"),
            DistributionSamplePoint([1.0, 0.35], description: "u=1"),
            DistributionSamplePoint([0.5, 0.0], description: "p=0"),
            DistributionSamplePoint([0.5, 1.0], description: "p=1")
        ]
        var rng = SplitMix64(state: 0xD010_0002)
        while out.count < count {
            let p = rng.nextUnitOpen()
            let u = rng.nextUnitOpen()
            out.append(DistributionSamplePoint([u, p], description: "u=\(u),p=\(p)"))
        }
        return Array(out.prefix(count))
    }

    private static func categoricalCDFSamples(count: Int) -> [DistributionSamplePoint] {
        var out: [DistributionSamplePoint] = [
            DistributionSamplePoint(
                x: .nan, weights: [1.0, 2.0, 3.0], values: [1.0, 2.0, 3.0], description: "x=nan"),
            DistributionSamplePoint(
                x: 2.0, weights: [-1.0, 2.0, 3.0], values: [1.0, 2.0, 3.0], description: "neg_w"),
            DistributionSamplePoint(
                x: 2.0, weights: [0.0, 0.0, 0.0], values: [1.0, 2.0, 3.0], description: "zero_sum"),
            DistributionSamplePoint(
                x: .infinity, weights: [1.0, 2.0, 3.0], values: [1.0, 2.0, 3.0], description: "x=+inf")
        ]
        var rng = SplitMix64(state: 0xD011_0001)
        while out.count < count {
            let w0 = rng.nextLogUniform(min: 0.1, max: 10.0)
            let w1 = rng.nextLogUniform(min: 0.1, max: 10.0)
            let w2 = rng.nextLogUniform(min: 0.1, max: 10.0)
            let v0 = -5.0 + rng.nextUnitOpen() * 3.0
            let v1 = v0 + 1.0 + rng.nextUnitOpen() * 3.0
            let v2 = v1 + 1.0 + rng.nextUnitOpen() * 3.0
            let x = v0 - 1.0 + rng.nextUnitOpen() * (v2 - v0 + 2.0)
            out.append(
                DistributionSamplePoint(
                    x: x, weights: [w0, w1, w2], values: [v0, v1, v2], description: "x=\(x)"))
        }
        return Array(out.prefix(count))
    }

    private static func categoricalInvCDFSamples(count: Int) -> [DistributionSamplePoint] {
        var out: [DistributionSamplePoint] = [
            DistributionSamplePoint(
                x: .nan, weights: [1.0, 2.0, 3.0], values: [1.0, 2.0, 3.0], description: "u=nan"),
            DistributionSamplePoint(
                x: -0.1, weights: [1.0, 2.0, 3.0], values: [1.0, 2.0, 3.0], description: "u=-0.1"),
            DistributionSamplePoint(
                x: 1.1, weights: [1.0, 2.0, 3.0], values: [1.0, 2.0, 3.0], description: "u=1.1"),
            DistributionSamplePoint(
                x: 0.5, weights: [-1.0, 2.0, 3.0], values: [1.0, 2.0, 3.0], description: "neg_w")
        ]
        var rng = SplitMix64(state: 0xD011_0002)
        while out.count < count {
            let w0 = rng.nextLogUniform(min: 0.1, max: 10.0)
            let w1 = rng.nextLogUniform(min: 0.1, max: 10.0)
            let w2 = rng.nextLogUniform(min: 0.1, max: 10.0)
            let v0 = -5.0 + rng.nextUnitOpen() * 3.0
            let v1 = v0 + 1.0 + rng.nextUnitOpen() * 3.0
            let v2 = v1 + 1.0 + rng.nextUnitOpen() * 3.0
            let u = rng.nextOpenRange(1.0e-12, 1.0 - 1.0e-12)
            out.append(
                DistributionSamplePoint(
                    x: u, weights: [w0, w1, w2], values: [v0, v1, v2], description: "u=\(u)"))
        }
        return Array(out.prefix(count))
    }

    private static func discreteUniformCDFSamples(count: Int) -> [DistributionSamplePoint] {
        var out: [DistributionSamplePoint] = [
            DistributionSamplePoint([.nan, 1.0, 5.0], description: "x=nan"),
            DistributionSamplePoint([2.0, 5.0, 1.0], description: "min>max"),
            DistributionSamplePoint([2.0, 1.5, 5.0], description: "non_int_min"),
            DistributionSamplePoint([.infinity, 1.0, 5.0], description: "x=+inf"),
            DistributionSamplePoint([3.0, 3.0, 3.0], description: "degen")
        ]
        var rng = SplitMix64(state: 0xD012_0001)
        while out.count < count {
            let lo = Double(Int(rng.nextUnitOpen() * 40.0) - 20)
            let hi = lo + Double(Int(rng.nextLogUniform(min: 1.0, max: 200.0).rounded()))
            let x = lo - 2.0 + rng.nextUnitOpen() * (hi - lo + 4.0)
            out.append(DistributionSamplePoint([x, lo, hi], description: "x=\(x),[\(lo),\(hi)]"))
        }
        return Array(out.prefix(count))
    }

    private static func discreteUniformInvCDFSamples(count: Int) -> [DistributionSamplePoint] {
        var out: [DistributionSamplePoint] = [
            DistributionSamplePoint([.nan, 1.0, 5.0], description: "u=nan"),
            DistributionSamplePoint([-0.1, 1.0, 5.0], description: "u=-0.1"),
            DistributionSamplePoint([1.1, 1.0, 5.0], description: "u=1.1"),
            DistributionSamplePoint([0.5, 5.0, 1.0], description: "min>max"),
            DistributionSamplePoint([0.5, 3.0, 3.0], description: "degen")
        ]
        var rng = SplitMix64(state: 0xD012_0002)
        while out.count < count {
            let lo = Double(Int(rng.nextUnitOpen() * 40.0) - 20)
            let hi = lo + Double(Int(rng.nextLogUniform(min: 1.0, max: 200.0).rounded()))
            let u = rng.nextOpenRange(1.0e-12, 1.0 - 1.0e-12)
            out.append(DistributionSamplePoint([u, lo, hi], description: "u=\(u),[\(lo),\(hi)]"))
        }
        return Array(out.prefix(count))
    }

    private static func geometricCDFSamples(count: Int) -> [DistributionSamplePoint] {
        var out: [DistributionSamplePoint] = [
            DistributionSamplePoint([.nan, 0.3], description: "x=nan"),
            DistributionSamplePoint([1.0, 0.0], description: "p=0"),
            DistributionSamplePoint([1.0, 1.2], description: "p>1"),
            DistributionSamplePoint([-1.0, 0.3], description: "x<0"),
            DistributionSamplePoint([.infinity, 0.3], description: "x=+inf"),
            DistributionSamplePoint([0.0, 1.0], description: "p=1")
        ]
        var rng = SplitMix64(state: 0xD013_0001)
        while out.count < count {
            let p = rng.nextLogUniform(min: 1.0e-4, max: 0.999)
            let k = Double(Int(rng.nextLogUniform(min: 1.0, max: 500.0)) - 1)
            out.append(DistributionSamplePoint([k, p], description: "k=\(k),p=\(p)"))
        }
        return Array(out.prefix(count))
    }

    private static func geometricInvCDFSamples(count: Int) -> [DistributionSamplePoint] {
        var out: [DistributionSamplePoint] = [
            DistributionSamplePoint([.nan, 0.3], description: "u=nan"),
            DistributionSamplePoint([-0.1, 0.3], description: "u=-0.1"),
            DistributionSamplePoint([1.1, 0.3], description: "u=1.1"),
            DistributionSamplePoint([0.5, 0.0], description: "p=0"),
            DistributionSamplePoint([0.5, 1.0], description: "p=1")
        ]
        var rng = SplitMix64(state: 0xD013_0002)
        while out.count < count {
            let p = rng.nextLogUniform(min: 1.0e-4, max: 0.999)
            let u = rng.nextOpenRange(1.0e-12, 1.0 - 1.0e-12)
            out.append(DistributionSamplePoint([u, p], description: "u=\(u),p=\(p)"))
        }
        return Array(out.prefix(count))
    }

    private static func poissonCDFSamples(count: Int) -> [DistributionSamplePoint] {
        var out: [DistributionSamplePoint] = [
            DistributionSamplePoint([.nan, 4.5], description: "x=nan"),
            DistributionSamplePoint([1.0, -1.0], description: "rate<0"),
            DistributionSamplePoint([-1.0, 4.5], description: "x<0"),
            DistributionSamplePoint([0.0, 0.0], description: "rate=0"),
            DistributionSamplePoint([.infinity, 4.5], description: "x=+inf")
        ]
        var rng = SplitMix64(state: 0xD014_0001)
        while out.count < count {
            let rate = rng.nextLogUniform(min: 0.05, max: 500.0)
            let k = Double(Int(rng.nextLogUniform(min: 1.0, max: 2.0 * rate + 30.0)) - 1)
            out.append(DistributionSamplePoint([k, rate], description: "k=\(k),rate=\(rate)"))
        }
        return Array(out.prefix(count))
    }

    private static func poissonInvCDFSamples(count: Int) -> [DistributionSamplePoint] {
        StatDomainSamplers.poissonInvCDFSamples(count: count).map { item in
            DistributionSamplePoint([item.first, item.second], description: "u=\(item.first),rate=\(item.second)")
        }
    }

    private static func negativeBinomialCDFSamples(count: Int) -> [DistributionSamplePoint] {
        var out: [DistributionSamplePoint] = [
            DistributionSamplePoint([.nan, 5.0, 0.4], description: "x=nan"),
            DistributionSamplePoint([1.0, 0.0, 0.4], description: "r=0"),
            DistributionSamplePoint([1.0, 5.0, 0.0], description: "p=0"),
            DistributionSamplePoint([-1.0, 5.0, 0.4], description: "x<0"),
            DistributionSamplePoint([.infinity, 5.0, 0.4], description: "x=+inf"),
            DistributionSamplePoint([0.0, 5.0, 1.0], description: "p=1")
        ]
        var rng = SplitMix64(state: 0xD015_0001)
        while out.count < count {
            let r = rng.nextLogUniform(min: 0.25, max: 200.0)
            let p = rng.nextOpenRange(0.02, 0.98)
            let k = Double(Int(rng.nextLogUniform(min: 1.0, max: 400.0)) - 1)
            out.append(DistributionSamplePoint([k, r, p], description: "k=\(k),r=\(r),p=\(p)"))
        }
        return Array(out.prefix(count))
    }

    private static func negativeBinomialInvCDFSamples(count: Int) -> [DistributionSamplePoint] {
        StatDomainSamplers.negBinomialInvCDFSamples(count: count).map { item in
            DistributionSamplePoint(
                [item.first, item.second, item.third], description: "u=\(item.first),r=\(item.second),p=\(item.third)")
        }
    }

    private static func binomialCDFSamples(count: Int) -> [DistributionSamplePoint] {
        var out: [DistributionSamplePoint] = [
            DistributionSamplePoint([.nan, 20.0, 0.35], description: "x=nan"),
            DistributionSamplePoint([5.0, 10.5, 0.5], description: "non_int_n"),
            DistributionSamplePoint([5.0, 20.0, 1.2], description: "p>1"),
            DistributionSamplePoint([-1.0, 20.0, 0.35], description: "x<0"),
            DistributionSamplePoint([25.0, 20.0, 0.35], description: "x>n"),
            DistributionSamplePoint([.infinity, 20.0, 0.35], description: "x=+inf")
        ]
        var rng = SplitMix64(state: 0xD016_0001)
        while out.count < count {
            let n = Double(Int(rng.nextLogUniform(min: 1.0, max: 500.0).rounded()))
            let p = rng.nextOpenRange(0.001, 0.999)
            let k = Double(Int(rng.nextUnitOpen() * (n + 1.0)))
            out.append(DistributionSamplePoint([k, n, p], description: "k=\(k),n=\(n),p=\(p)"))
        }
        return Array(out.prefix(count))
    }

    private static func binomialInvCDFSamples(count: Int) -> [DistributionSamplePoint] {
        StatDomainSamplers.binomialInvCDFSamples(count: count).map { item in
            DistributionSamplePoint(
                [item.first, item.second, item.third], description: "u=\(item.first),n=\(item.second),p=\(item.third)")
        }
    }
}
