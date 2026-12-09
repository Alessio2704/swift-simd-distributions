import SwiftSIMDDistributions
import Testing

@Suite("Layer 1: Exhaustive Statistical Oracle Tests (SIMD8)")
struct StatisticalOracleTests {
    @Test("Every DistributionID passes 4-moment, KS/Chi-squared, support, invalid-NaN, and degenerate checks")
    func verifyAllDistributions() {
        let sampleCount = 80_000
        let batchCount = sampleCount / 8

        for (idx, id) in DistributionID.allCases.enumerated() {
            var rng = DualXoshiro256StarStar(seed: 0xA1B2_C3D4_0000_0001 &+ UInt64(idx))

            switch id.category {
            case .continuous, .discrete:
                let spec = DistributionTestCatalog.spec(for: id)
                var samples: [Double] = []
                samples.reserveCapacity(sampleCount)

                for _ in 0..<batchCount {
                    let v = spec.sampleSIMD8(&rng)
                    for lane in 0..<8 {
                        let x = v[lane]
                        #expect(x.isFinite, "\(id): non-finite sample \(x)")
                        if let lo = spec.minSupport {
                            #expect(x >= lo, "\(id): sample \(x) < minSupport \(lo)")
                        }
                        if let hi = spec.maxSupport {
                            #expect(x <= hi, "\(id): sample \(x) > maxSupport \(hi)")
                        }
                        if id.isDiscrete, id != .categorical {
                            #expect(x.rounded() == x, "\(id): discrete sample \(x) is not an integer")
                        }
                        samples.append(x)
                    }
                }

                let m = StatisticalHelpers.sampleMoments(samples)
                let meanTol = Swift.max(0.05, 5.0 * spec.exactStdDev / Double(sampleCount).squareRoot())
                let stdTol = Swift.max(0.05, 0.06 * spec.exactStdDev)
                let skewTol = id == .studentT ? 0.25 : 0.20
                let kurtTol = id == .exponential || id == .geometric || id == .logNormal ? 1.5 : 0.65

                #expect(Swift.abs(m.mean - spec.exactMean) <= meanTol, "\(id) mean \(m.mean) != \(spec.exactMean)")
                #expect(
                    Swift.abs(m.stdDev - spec.exactStdDev) <= stdTol, "\(id) std \(m.stdDev) != \(spec.exactStdDev)")
                #expect(
                    Swift.abs(m.skewness - spec.exactSkewness) <= skewTol,
                    "\(id) skew \(m.skewness) != \(spec.exactSkewness)")
                #expect(
                    Swift.abs(m.excessKurtosis - spec.exactExcessKurtosis) <= kurtTol,
                    "\(id) kurt \(m.excessKurtosis) != \(spec.exactExcessKurtosis)")

                if id.isDiscrete {
                    guard let support = spec.discreteSupport, let pmf = spec.pmf else {
                        Issue.record("\(id) missing discreteSupport/pmf")
                        continue
                    }
                    let (chi2, dof) = StatisticalHelpers.discreteChiSquared(
                        samples: samples, support: support, pmf: pmf)
                    let crit = StatisticalHelpers.chiSquaredCritical(dof: dof)
                    #expect(chi2 <= crit, "\(id) Chi2 \(chi2) > critical \(crit) (dof=\(dof))")
                } else {
                    let ks = StatisticalHelpers.kolmogorovSmirnovD(samples) { spec.cdfScalar($0) }
                    let ksCrit = 1.95 / Double(sampleCount).squareRoot()
                    #expect(ks <= ksCrit, "\(id) KS \(ks) > critical \(ksCrit)")
                }

                // Invalid parameters must return NaN across every lane
                let invalid = spec.sampleInvalidSIMD8(&rng)
                for lane in 0..<8 {
                    #expect(invalid[lane].isNaN, "\(id) invalid param lane \(lane) was \(invalid[lane]), expected NaN")
                }

                // Degenerate parameters must return exact deterministic constant
                if let degen = spec.sampleDegenerateSIMD8?(&rng) {
                    for lane in 0..<8 {
                        #expect(
                            degen.actual[lane] == degen.expected,
                            "\(id) degenerate lane \(lane): got \(degen.actual[lane]), expected \(degen.expected)")
                    }
                }

            case .multivariate:
                switch id {
                case .dirichlet:
                    verifyDirichlet(using: &rng, sampleCount: sampleCount)

                case .uniform, .normal, .triangular, .pert, .logNormal, .studentT, .beta, .gamma, .exponential,
                    .bernoulli, .categorical, .discreteUniform, .geometric, .poisson, .negativeBinomial, .binomial:
                    preconditionFailure("\(id) is not multivariate")
                }
            }
        }
    }

    private func verifyDirichlet(using rng: inout DualXoshiro256StarStar, sampleCount: Int) {
        let alphas = DistributionTestCatalog.dirichletAlphas
        let alphaVecs = alphas.map { SIMD8<Double>(repeating: $0) }
        let alphaSum = alphas.reduce(0.0, +)
        let batchCount = sampleCount / 8

        var c0: [Double] = []
        var c1: [Double] = []
        c0.reserveCapacity(sampleCount)
        c1.reserveCapacity(sampleCount)

        for _ in 0..<batchCount {
            let draw = SIMDDistributions.dirichlet(alphas: alphaVecs, using: &rng)
            #expect(draw.count == alphas.count)
            for lane in 0..<8 {
                var sum = 0.0
                for d in draw {
                    let x = d[lane]
                    #expect(x >= 0.0 && x <= 1.0 && x.isFinite)
                    sum += x
                }
                #expect(Swift.abs(sum - 1.0) <= 1.0e-14, "Dirichlet simplex sum \(sum) != 1.0")
                c0.append(draw[0][lane])
                c1.append(draw[1][lane])
            }
        }

        let m0 = StatisticalHelpers.sampleMoments(c0)
        let expMean0 = alphas[0] / alphaSum
        let expVar0 = (alphas[0] * (alphaSum - alphas[0])) / (alphaSum * alphaSum * (alphaSum + 1.0))
        #expect(Swift.abs(m0.mean - expMean0) <= 0.005)
        #expect(Swift.abs(m0.stdDev - expVar0.squareRoot()) <= 0.005)
        #expect(
            StatisticalHelpers.pearsonCorrelation(c0, c1) < -0.1, "Dirichlet marginals must be negatively correlated")
    }
}
