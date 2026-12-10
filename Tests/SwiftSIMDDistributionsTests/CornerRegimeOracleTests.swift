import SwiftSIMDDistributions
import SwiftSIMDMath
import Testing

@Suite("Layer 9: Corner & Stress Regime Oracle Tests")
struct CornerRegimeOracleTests {
    @Test("Every DistributionID passes tough corner & extreme parameter regimes")
    func verifyCornerRegimes() {
        for id in DistributionID.allCases {
            switch id {
            case .uniform: verifyUniformCorner()
            case .normal: verifyNormalCorner()
            case .triangular: verifyTriangularCorner()
            case .pert: verifyPertCorner()
            case .logNormal: verifyLogNormalCorner()
            case .studentT: verifyStudentTCorner()
            case .beta: verifyBetaCorner()
            case .gamma: verifyGammaCorner()
            case .exponential: verifyExponentialCorner()
            case .bernoulli: verifyBernoulliCorner()
            case .categorical: verifyCategoricalCorner()
            case .discreteUniform: verifyDiscreteUniformCorner()
            case .geometric: verifyGeometricCorner()
            case .poisson: verifyPoissonCorner()
            case .negativeBinomial: verifyNegativeBinomialCorner()
            case .binomial: verifyBinomialCorner()
            case .dirichlet: verifyDirichletCorner()
            }
        }
    }

    @Test("Ziggurat standardNormal8 exercises deep tail fallback accurately")
    func verifyZigguratTailFallback() {
        var rng = DualXoshiro256StarStar(seed: 0xFACE_B00C_0000_0001)
        let batches = 50_000
        let total = batches * 8
        var samples: [Double] = []
        samples.reserveCapacity(total)
        var tailHits = 0

        for _ in 0..<batches {
            let v = SIMDDistributions.standardNormal8(using: &rng)
            for lane in 0..<8 {
                let z = v[lane]
                #expect(z.isFinite)
                if Swift.abs(z) > 3.65 { tailHits += 1 }
                samples.append(z)
            }
        }

        // P(|Z| > 3.65) ≈ 2.62e-4 -> ~105 hits in 400_000 draws
        #expect(tailHits >= 50 && tailHits <= 200, "Unexpected Ziggurat tail hit count: \(tailHits)")
        let m = StatisticalHelpers.sampleMoments(samples)
        #expect(Swift.abs(m.mean) < 0.01)
        #expect(Swift.abs(m.stdDev - 1.0) < 0.01)
        #expect(Swift.abs(m.skewness) < 0.05)
        #expect(Swift.abs(m.excessKurtosis) < 0.08)
        let ks = StatisticalHelpers.kolmogorovSmirnovD(samples) { x in
            SIMDDistributions.normalCDF(x)
        }
        #expect(ks <= 1.95 / Double(total).squareRoot(), "Ziggurat KS \(ks)")
    }
}

// MARK: - Continuous Corner Regimes

extension CornerRegimeOracleTests {
    private func verifyUniformCorner() {
        let (lo, hi) = (-1_000_000.0, -999_999.999)
        let dist = ScalarDistribution.uniform(min: SIMD8(repeating: lo), max: SIMD8(repeating: hi))
        let samples = drawSIMD8Samples(dist, count: 24_000, seed: 0xC001_0001)
        for x in samples { #expect(x >= lo && x <= hi && x.isFinite) }
        let m = StatisticalHelpers.sampleMoments(samples)
        let expMean = 0.5 * (lo + hi)
        let expStd = (hi - lo) / 12.0.squareRoot()
        #expect(Swift.abs(m.mean - expMean) < 5.0 * expStd / Double(samples.count).squareRoot())
        #expect(Swift.abs(m.stdDev - expStd) / expStd < 0.04)
        verifyContinuousKSAndRoundTrip(dist, samples: samples, roundTripTol: 1.0e-6)
    }

    private func verifyNormalCorner() {
        let regimes: [(mean: Double, std: Double, seed: UInt64)] = [
            (-5000.0, 1.0e-4, 0xC001_0002),
            (0.0, 10_000.0, 0xC001_0003)
        ]
        for r in regimes {
            let dist = ScalarDistribution.normal(mean: SIMD8(repeating: r.mean), std: SIMD8(repeating: r.std))
            let samples = drawSIMD8Samples(dist, count: 24_000, seed: r.seed)
            let m = StatisticalHelpers.sampleMoments(samples)
            #expect(Swift.abs(m.mean - r.mean) < 5.0 * r.std / Double(samples.count).squareRoot())
            #expect(Swift.abs(m.stdDev - r.std) / r.std < 0.04)
            verifyContinuousKSAndRoundTrip(dist, samples: samples)
        }
    }

    private func verifyTriangularCorner() {
        for (idx, (a, c, b)) in [(0.0, 0.0, 10.0), (0.0, 10.0, 10.0)].enumerated() {
            let dist = ScalarDistribution.triangular(
                min: SIMD8(repeating: a), mode: SIMD8(repeating: c), max: SIMD8(repeating: b))
            let samples = drawSIMD8Samples(dist, count: 24_000, seed: 0xC001_0010 &+ UInt64(idx))
            for x in samples { #expect(x >= a && x <= b && x.isFinite) }
            let expMean = (a + c + b) / 3.0
            let expStd = ((a * a + c * c + b * b - a * c - a * b - c * b) / 18.0).squareRoot()
            let m = StatisticalHelpers.sampleMoments(samples)
            #expect(Swift.abs(m.mean - expMean) < 5.0 * expStd / Double(samples.count).squareRoot())
            #expect(Swift.abs(m.stdDev - expStd) / expStd < 0.04)
            verifyContinuousKSAndRoundTrip(dist, samples: samples)
        }
    }

    private func verifyPertCorner() {
        for (idx, (a, c, b)) in [(0.0, 0.5, 100.0), (0.0, 99.5, 100.0)].enumerated() {
            let dist = ScalarDistribution.pert(
                min: SIMD8(repeating: a), mode: SIMD8(repeating: c), max: SIMD8(repeating: b))
            let samples = drawSIMD8Samples(dist, count: 24_000, seed: 0xC001_0020 &+ UInt64(idx))
            for x in samples { #expect(x >= a && x <= b && x.isFinite) }
            let expMean = (a + 4.0 * c + b) / 6.0
            let expStd = ((expMean - a) * (b - expMean) / 7.0).squareRoot()
            let m = StatisticalHelpers.sampleMoments(samples)
            #expect(Swift.abs(m.mean - expMean) < 5.0 * expStd / Double(samples.count).squareRoot())
            #expect(Swift.abs(m.stdDev - expStd) / expStd < 0.05)
            verifyContinuousKSAndRoundTrip(dist, samples: samples)
        }
    }

    private func verifyLogNormalCorner() {
        let (mu, sigma) = (0.0, 1.5)
        let dist = ScalarDistribution.logNormal(mu: SIMD8(repeating: mu), sigma: SIMD8(repeating: sigma))
        let samples = drawSIMD8Samples(dist, count: 32_000, seed: 0xC001_0030)
        for x in samples { #expect(x > 0.0 && x.isFinite) }
        verifyContinuousKSAndRoundTrip(dist, samples: samples)
    }

    private func verifyStudentTCorner() {
        // df = 1.0 (Cauchy): exact analytical CDF is 0.5 + atan(x) / pi
        let cauchy = ScalarDistribution.studentT(df: SIMD8(repeating: 1.0), loc: .zero, scale: .one)
        let cSamples = drawSIMD8Samples(cauchy, count: 24_000, seed: 0xC001_0040)
        for x in cSamples { #expect(x.isFinite) }
        let cauchyKS = StatisticalHelpers.kolmogorovSmirnovD(cSamples) { x in
            0.5 + SIMDMath.atan(SIMD2(repeating: x))[0] / Double.pi
        }
        #expect(cauchyKS <= 1.95 / Double(cSamples.count).squareRoot(), "Cauchy KS \(cauchyKS)")
        verifyContinuousKSAndRoundTrip(cauchy, samples: cSamples, checkKS: false)

        // df = 2.0: infinite variance, finite mean
        let t2 = ScalarDistribution.studentT(df: SIMD8(repeating: 2.0), loc: .zero, scale: .one)
        let t2Samples = drawSIMD8Samples(t2, count: 24_000, seed: 0xC001_0041)
        verifyContinuousKSAndRoundTrip(t2, samples: t2Samples)

        // df = 2.5: finite variance df/(df - 2) = 5.0
        let t25 = ScalarDistribution.studentT(df: SIMD8(repeating: 2.5), loc: .zero, scale: .one)
        let t25Samples = drawSIMD8Samples(t25, count: 40_000, seed: 0xC001_0042)
        let m = StatisticalHelpers.sampleMoments(t25Samples)
        #expect(Swift.abs(m.mean) < 0.08)
        #expect(Swift.abs(m.stdDev - 5.0.squareRoot()) < 0.30)
        verifyContinuousKSAndRoundTrip(t25, samples: t25Samples)
    }

    private func verifyBetaCorner() {
        for (idx, (alpha, beta)) in [(0.3, 0.3), (0.4, 3.0)].enumerated() {
            let dist = ScalarDistribution.beta(alpha: SIMD8(repeating: alpha), beta: SIMD8(repeating: beta))
            let samples = drawSIMD8Samples(dist, count: 24_000, seed: 0xC001_0050 &+ UInt64(idx))
            for x in samples { #expect(x >= 0.0 && x <= 1.0 && x.isFinite) }
            let sum = alpha + beta
            let expMean = alpha / sum
            let expStd = (alpha * beta / (sum * sum * (sum + 1.0))).squareRoot()
            let m = StatisticalHelpers.sampleMoments(samples)
            #expect(Swift.abs(m.mean - expMean) < 5.0 * expStd / Double(samples.count).squareRoot())
            #expect(Swift.abs(m.stdDev - expStd) / expStd < 0.04)
            verifyContinuousKSAndRoundTrip(dist, samples: samples, maxGridU: alpha == 0.3 ? 0.999 : 1.0 - 1.0e-6)
            if alpha == 0.3 {
                let x999 = dist.invCDF(u: SIMD8(repeating: 0.999), using: SIMDDistributionBackend<SIMD8<Double>>.self)[
                    0]
                let xTail = dist.invCDF(
                    u: SIMD8(repeating: 1.0 - 1.0e-6), using: SIMDDistributionBackend<SIMD8<Double>>.self)[0]
                #expect(xTail >= x999 && xTail <= 1.0)
            }
        }
    }

    private func verifyGammaCorner() {
        for (idx, (shape, scale)) in [(0.2, 1.5), (0.5, 2.0)].enumerated() {
            let dist = ScalarDistribution.gamma(shape: SIMD8(repeating: shape), scale: SIMD8(repeating: scale))
            let samples = drawSIMD8Samples(dist, count: 24_000, seed: 0xC001_0060 &+ UInt64(idx))
            for x in samples { #expect(x >= 0.0 && x.isFinite) }
            let expMean = shape * scale
            let expStd = shape.squareRoot() * scale
            let m = StatisticalHelpers.sampleMoments(samples)
            #expect(Swift.abs(m.mean - expMean) < 5.0 * expStd / Double(samples.count).squareRoot())
            #expect(Swift.abs(m.stdDev - expStd) / expStd < 0.06)
            verifyContinuousKSAndRoundTrip(dist, samples: samples)
        }
    }

    private func verifyExponentialCorner() {
        for (idx, rate) in [1.0e-4, 10_000.0].enumerated() {
            let dist = ScalarDistribution.exponential(rate: SIMD8(repeating: rate))
            let samples = drawSIMD8Samples(dist, count: 24_000, seed: 0xC001_0070 &+ UInt64(idx))
            for x in samples { #expect(x >= 0.0 && x.isFinite) }
            let expMean = 1.0 / rate
            let m = StatisticalHelpers.sampleMoments(samples)
            #expect(Swift.abs(m.mean - expMean) / expMean < 0.04)
            #expect(Swift.abs(m.stdDev - expMean) / expMean < 0.04)
            verifyContinuousKSAndRoundTrip(dist, samples: samples)
        }
    }
}

// MARK: - Discrete & Multivariate Corner Regimes

extension CornerRegimeOracleTests {
    private func verifyBernoulliCorner() {
        for (idx, p) in [0.001, 0.999].enumerated() {
            let dist = ScalarDistribution.bernoulli(probability: SIMD8(repeating: p))
            let samples = drawSIMD8Samples(dist, count: 40_000, seed: 0xC002_0001 &+ UInt64(idx))
            for x in samples { #expect(x == 0.0 || x == 1.0) }
            let expStd = (p * (1.0 - p)).squareRoot()
            let m = StatisticalHelpers.sampleMoments(samples)
            #expect(Swift.abs(m.mean - p) < 5.0 * expStd / Double(samples.count).squareRoot())
            verifyDiscreteRoundTrip(dist)
        }
    }

    private func verifyCategoricalCorner() {
        let weights = [1.0e-3, 1.0, 1000.0]
        let values = [-50.0, 0.0, 100.0]
        let dist = ScalarDistribution.categorical(
            weights: weights.map { SIMD8(repeating: $0) },
            values: values.map { SIMD8(repeating: $0) })
        let samples = drawSIMD8Samples(dist, count: 40_000, seed: 0xC002_0010)
        for x in samples { #expect(values.contains(x)) }
        let totalW = weights.reduce(0.0, +)
        for (v, w) in zip(values, weights) {
            let emp = Double(samples.filter { $0 == v }.count) / Double(samples.count)
            let theo = w / totalW
            #expect(Swift.abs(emp - theo) < 0.01)
        }
        verifyDiscreteRoundTrip(dist)
    }

    private func verifyDiscreteUniformCorner() {
        let (lo, hi) = (-1000.0, 1000.0)
        let dist = ScalarDistribution.discreteUniform(min: SIMD8(repeating: lo), max: SIMD8(repeating: hi))
        let samples = drawSIMD8Samples(dist, count: 24_000, seed: 0xC002_0020)
        for x in samples { #expect(x >= lo && x <= hi && x.rounded() == x) }
        let span = hi - lo + 1.0
        let expStd = ((span * span - 1.0) / 12.0).squareRoot()
        let m = StatisticalHelpers.sampleMoments(samples)
        #expect(Swift.abs(m.mean) < 5.0 * expStd / Double(samples.count).squareRoot())
        #expect(Swift.abs(m.stdDev - expStd) / expStd < 0.04)
        verifyDiscreteRoundTrip(dist)
    }

    private func verifyGeometricCorner() {
        for (idx, p) in [0.01, 0.95].enumerated() {
            let dist = ScalarDistribution.geometric(probability: SIMD8(repeating: p))
            let samples = drawSIMD8Samples(dist, count: 32_000, seed: 0xC002_0030 &+ UInt64(idx))
            for x in samples { #expect(x >= 0.0 && x.rounded() == x && x.isFinite) }
            let expMean = (1.0 - p) / p
            let expStd = (1.0 - p).squareRoot() / p
            let m = StatisticalHelpers.sampleMoments(samples)
            #expect(Swift.abs(m.mean - expMean) < 5.0 * expStd / Double(samples.count).squareRoot())
            #expect(Swift.abs(m.stdDev - expStd) / expStd < 0.05)
            verifyDiscreteRoundTrip(dist)
        }
    }

    private func verifyPoissonCorner() {
        for (idx, rate) in [0.1, 500.0].enumerated() {
            let dist = ScalarDistribution.poisson(rate: SIMD8(repeating: rate))
            let samples = drawSIMD8Samples(dist, count: 32_000, seed: 0xC002_0040 &+ UInt64(idx))
            for x in samples { #expect(x >= 0.0 && x.rounded() == x && x.isFinite) }
            let expStd = rate.squareRoot()
            let m = StatisticalHelpers.sampleMoments(samples)
            #expect(Swift.abs(m.mean - rate) < 5.0 * expStd / Double(samples.count).squareRoot())
            #expect(Swift.abs(m.stdDev - expStd) / expStd < 0.04)
            verifyDiscreteEmpiricalCDF(dist, samples: samples)
            verifyDiscreteRoundTrip(dist)
        }
    }

    private func verifyNegativeBinomialCorner() {
        for (idx, (r, p)) in [(0.5, 0.2), (50.0, 0.95)].enumerated() {
            let dist = ScalarDistribution.negativeBinomial(
                successes: SIMD8(repeating: r), probability: SIMD8(repeating: p))
            let samples = drawSIMD8Samples(dist, count: 32_000, seed: 0xC002_0050 &+ UInt64(idx))
            for x in samples { #expect(x >= 0.0 && x.rounded() == x && x.isFinite) }
            let expMean = r * (1.0 - p) / p
            let expStd = (r * (1.0 - p) / (p * p)).squareRoot()
            let m = StatisticalHelpers.sampleMoments(samples)
            #expect(Swift.abs(m.mean - expMean) < 5.0 * expStd / Double(samples.count).squareRoot())
            #expect(Swift.abs(m.stdDev - expStd) / expStd < 0.06)
            verifyDiscreteRoundTrip(dist)
        }
    }

    private func verifyBinomialCorner() {
        for (idx, (n, p)) in [(1000.0, 0.001), (1000.0, 0.5), (50.0, 0.99)].enumerated() {
            let dist = ScalarDistribution.binomial(trials: SIMD8(repeating: n), probability: SIMD8(repeating: p))
            let samples = drawSIMD8Samples(dist, count: 32_000, seed: 0xC002_0060 &+ UInt64(idx))
            for x in samples { #expect(x >= 0.0 && x <= n && x.rounded() == x) }
            let expMean = n * p
            let expStd = (n * p * (1.0 - p)).squareRoot()
            let m = StatisticalHelpers.sampleMoments(samples)
            #expect(Swift.abs(m.mean - expMean) < 5.0 * expStd / Double(samples.count).squareRoot())
            #expect(Swift.abs(m.stdDev - expStd) / expStd < 0.04)
            verifyDiscreteEmpiricalCDF(dist, samples: samples)
            verifyDiscreteRoundTrip(dist)
        }
    }

    private func verifyDirichletCorner() {
        let alphas = [0.2, 0.3, 0.5]
        let alphaSum = alphas.reduce(0.0, +)
        let alphaVecs = alphas.map { SIMD8<Double>(repeating: $0) }
        var rng = DualXoshiro256StarStar(seed: 0xC002_0070)
        let n = 24_000
        var cols = [[Double]](repeating: [], count: alphas.count)
        for idx in cols.indices { cols[idx].reserveCapacity(n) }

        for _ in 0..<(n / 8) {
            let draw = SIMDDistributions.dirichlet(alphas: alphaVecs, using: &rng)
            for lane in 0..<8 {
                var sum = 0.0
                for idx in alphas.indices {
                    let v = draw[idx][lane]
                    #expect(v >= 0.0 && v <= 1.0 && v.isFinite)
                    sum += v
                    cols[idx].append(v)
                }
                #expect(Swift.abs(sum - 1.0) <= 1.0e-13)
            }
        }

        for idx in alphas.indices {
            let expMean = alphas[idx] / alphaSum
            let expStd = (alphas[idx] * (alphaSum - alphas[idx]) / (alphaSum * alphaSum * (alphaSum + 1.0)))
                .squareRoot()
            let m = StatisticalHelpers.sampleMoments(cols[idx])
            #expect(Swift.abs(m.mean - expMean) < 5.0 * expStd / Double(n).squareRoot())
            #expect(Swift.abs(m.stdDev - expStd) / expStd < 0.04)
        }
    }
}

// MARK: - Shared Corner Verification Helpers

extension CornerRegimeOracleTests {
    private func drawSIMD8Samples(
        _ dist: ScalarDistribution<SIMD8<Double>>,
        count: Int,
        seed: UInt64
    ) -> [Double] {
        var backend = SIMDDistributionBackend<SIMD8<Double>>(rng: DualXoshiro256StarStar(seed: seed))
        var samples: [Double] = []
        samples.reserveCapacity(count)
        for _ in 0..<(count / 8) {
            let v = dist.sample(using: &backend)
            for lane in 0..<8 { samples.append(v[lane]) }
        }
        return samples
    }

    private func verifyContinuousKSAndRoundTrip(
        _ dist: ScalarDistribution<SIMD8<Double>>,
        samples: [Double],
        checkKS: Bool = true,
        roundTripTol: Double = 1.0e-9,
        maxGridU: Double = 1.0 - 1.0e-6
    ) {
        if checkKS {
            let ks = StatisticalHelpers.kolmogorovSmirnovD(samples) { x in
                dist.cdf(SIMD8(repeating: x), using: SIMDDistributionBackend<SIMD8<Double>>.self)[0]
            }
            let crit = 2.05 / Double(samples.count).squareRoot()
            #expect(ks <= crit, "\(dist.id) corner KS \(ks) > \(crit)")
        }
        let grid = [1.0e-6, 1.0e-3, 0.05, 0.25, 0.5, 0.75, 0.95, 0.999, 1.0 - 1.0e-6].filter { $0 <= maxGridU }
        var prev = -Double.infinity
        for u in grid {
            let x = dist.invCDF(u: SIMD8(repeating: u), using: SIMDDistributionBackend<SIMD8<Double>>.self)[0]
            #expect(x.isFinite && x > prev, "\(dist.id) corner invCDF non-monotonic at u=\(u)")
            let rt = dist.cdf(SIMD8(repeating: x), using: SIMDDistributionBackend<SIMD8<Double>>.self)[0]
            #expect(Swift.abs(rt - u) < roundTripTol, "\(dist.id) corner CDF(invCDF(\(u))) = \(rt)")
            prev = x
        }
    }

    private func verifyDiscreteEmpiricalCDF(
        _ dist: ScalarDistribution<SIMD8<Double>>,
        samples: [Double]
    ) {
        let sorted = samples.sorted()
        for q in [0.1, 0.25, 0.5, 0.75, 0.9] {
            let pt = sorted[Int(q * Double(sorted.count - 1))]
            let empCDF = Double(samples.filter { $0 <= pt }.count) / Double(samples.count)
            let theoCDF = dist.cdf(SIMD8(repeating: pt), using: SIMDDistributionBackend<SIMD8<Double>>.self)[0]
            #expect(Swift.abs(empCDF - theoCDF) <= 0.02, "\(dist.id) empCDF \(empCDF) != theoCDF \(theoCDF)")
        }
    }

    private func verifyDiscreteRoundTrip(_ dist: ScalarDistribution<SIMD8<Double>>) {
        let grid = [1.0e-6, 1.0e-3, 0.05, 0.25, 0.5, 0.75, 0.95, 1.0 - 1.0e-3, 1.0 - 1.0e-6]
        var prev = -Double.infinity
        for u in grid {
            let x = dist.invCDF(u: SIMD8(repeating: u), using: SIMDDistributionBackend<SIMD8<Double>>.self)[0]
            #expect(x.isFinite && x >= prev, "\(dist.id) corner discrete invCDF non-monotonic at u=\(u)")
            let fAtX = dist.cdf(SIMD8(repeating: x), using: SIMDDistributionBackend<SIMD8<Double>>.self)[0]
            #expect(fAtX >= u - 1.0e-12, "\(dist.id) F(\(x))=\(fAtX) < u=\(u)")
            prev = x
        }
    }
}
