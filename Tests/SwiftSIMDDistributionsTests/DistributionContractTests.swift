import SwiftSIMDDistributions
import SwiftSIMDDistributionsTestSupport
import Testing

@Suite("Distribution Structural Contracts, Bounds & Double Parity")
struct DistributionContractTests {
    @Test("Every DistributionID satisfies support bounds, integrality, invalid-NaN, and degenerate constants")
    func verifyDistributionContracts() {
        for (idx, id) in DistributionID.allCases.enumerated() {
            var rng = DualXoshiro256StarStar(seed: 0xC000_0001 &+ UInt64(idx))
            switch id.category {
            case .continuous, .discrete:
                let spec = DistributionOracleCatalog.spec(for: id)
                for _ in 0..<16 {
                    let v = spec.sampleSIMD8(&rng)
                    for lane in 0..<8 {
                        let x = v[lane]
                        #expect(x.isFinite)
                        if let lo = spec.minSupport { #expect(x >= lo) }
                        if let hi = spec.maxSupport { #expect(x <= hi) }
                        if id.isDiscrete, id != .categorical { #expect(x.rounded() == x) }
                    }
                }
                let invalid = spec.sampleInvalidSIMD8(&rng)
                for lane in 0..<8 { #expect(invalid[lane].isNaN) }
                if let degen = spec.sampleDegenerateSIMD8?(&rng) {
                    for lane in 0..<8 { #expect(degen.actual[lane] == degen.expected) }
                }

            case .multivariate:
                let alphas = DistributionOracleCatalog.dirichletAlphas.map { SIMD8<Double>(repeating: $0) }
                let draw = SIMDDistributions.dirichlet(alphas: alphas, using: &rng)
                for lane in 0..<8 {
                    var sum = 0.0
                    for d in draw {
                        #expect(d[lane] >= 0.0 && d[lane] <= 1.0 && d[lane].isFinite)
                        sum += d[lane]
                    }
                    #expect(Swift.abs(sum - 1.0) <= 1.0e-14)
                }
            }
        }
    }

    @Test("Scalar Double overloads match SIMD2 lane 0 bit-for-bit across primitives and correlatedUniforms")
    func verifyDoublePrimitiveAndCopulaParity() {
        for prim in StochasticPrimitive.allCases {
            var r1 = DualXoshiro256StarStar(seed: 0x1234_5678)
            var r2 = DualXoshiro256StarStar(seed: 0x1234_5678)
            let d: Double
            let v2: Double
            switch prim {
            case .uniform01:
                d = r1.nextUniform01()
                v2 = r2.nextUniformSIMD2()[0]

            case .standardNormal:
                d = SIMDDistributions.standardNormal(using: &r1)
                v2 = SIMDDistributions.standardNormal2(using: &r2)[0]

            case .standardGamma:
                d = SIMDDistributions.standardGamma(shape: 3.0, using: &r1)
                v2 = SIMDDistributions.standardGamma2(shape: 3.0, using: &r2)[0]

            case .poisson:
                d = SIMDDistributions.poisson(rate: 4.5, using: &r1)
                v2 = SIMDDistributions.poisson2(rate: 4.5, using: &r2)[0]

            case .binomial:
                d = SIMDDistributions.binomial(trials: 10.0, probability: 0.4, using: &r1)
                v2 = SIMDDistributions.binomial2(trials: 10.0, probability: 0.4, using: &r2)[0]
            }
            #expect(d.bitPattern == v2.bitPattern)
        }

        let chol = CopulaLinearAlgebra.cholesky(rawRows: [[1.0, 0.5], [0.5, 1.0]], kind: .spearman)
        var cr1 = DualXoshiro256StarStar(seed: 0xABCD_EF01)
        var cr2 = DualXoshiro256StarStar(seed: 0xABCD_EF01)
        let cuScalar = SIMDDistributions.correlatedUniforms(choleskyRows: chol, copula: .gaussian, using: &cr1)
        let cuSIMD2 = SIMDDistributions.correlatedUniforms2(choleskyRows: chol, copula: .gaussian, using: &cr2)
        for i in cuScalar.indices { #expect(cuScalar[i].bitPattern == cuSIMD2[i][0].bitPattern) }
    }

    @Test("Truncated contracts enforce bounds and return NaN on reversed bounds across all truncatable IDs")
    func verifyTruncatedContracts() {
        for (idx, id) in DistributionID.truncatableCases.enumerated() {
            let (a, b) = DistributionOracleCatalog.spec(for: id).truncationTwoSided
            var rng = DualXoshiro256StarStar(seed: 0x2222_0000 &+ UInt64(idx))
            let sample = DistributionOracleCatalog.truncatedSample8(
                id: id, min: SIMD8(repeating: a), max: SIMD8(repeating: b), rng: &rng)
            for lane in 0..<8 {
                #expect(sample[lane].isFinite && sample[lane] >= a && sample[lane] <= b)
            }
            let reversed = DistributionOracleCatalog.truncatedInvCDF8(
                id: id, u: SIMD8(repeating: 0.5), min: SIMD8(repeating: 100.0), max: SIMD8(repeating: 50.0))
            for lane in 0..<8 { #expect(reversed[lane].isNaN) }
        }
    }

    @Test("Bivariate comonotonic/countermonotonic copulas have zero inversions across Gaussian and Student-t")
    func verifyCopulaExtremalInversionContracts() {
        for kind in CopulaKind.allCases {
            let copula = DistributionOracleCatalog.copulaSpec(for: kind, studentTDF: 4.0)
            for rho in [-1.0, 1.0] {
                var rng = DualXoshiro256StarStar(seed: 0xCAFE_1234)
                let (u0, u1) = DistributionOracleCatalog.bivariateUniforms8(
                    rho: rho, kind: .spearman, copula: copula, rng: &rng)
                for a in stride(from: 0, to: 8, by: 2) {
                    let prod = (u0[a] - u0[a + 1]) * (u1[a] - u1[a + 1])
                    #expect(rho > 0.0 ? prod >= 0.0 : prod <= 0.0)
                }
            }
        }
    }
}
