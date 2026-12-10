import StatAuditCore
import SwiftSIMDDistributions
import SwiftSIMDDistributionsTestSupport
import Testing

@Suite("StatAuditExecutor Fault Injection & Cross-Width Guards")
struct StatAuditExecutorTests {
    @Test("Unary fault injection catches rel-error drift, NaN mismatches, and single-width divergence")
    func verifyUnaryFaultInjection() {
        let profile = StatUnaryAuditProfile(
            maxULP: 4,
            nearZeroAbsTol: 1.0e-300,
            referenceEvaluator: { $0 },
            sampleGenerator: { _ in [] },
            goldenAnchors: []
        )

        let relFail = StatAuditExecutor.auditUnaryWithEvaluators(
            function: .normalCDF,
            inputs: [1.0, 2.0, .nan, .infinity],
            profile: profile,
            eval1: { $0 == 2.0 ? 2.0001 : $0 },
            eval2: { v in SIMD2(v[0] == 2.0 ? 2.0001 : v[0], v[1] == 2.0 ? 2.0001 : v[1]) },
            eval4: { v in SIMD4((0..<4).map { v[$0] == 2.0 ? 2.0001 : v[$0] }) },
            eval8: { v in SIMD8((0..<8).map { v[$0] == 2.0 ? 2.0001 : v[$0] }) }
        )
        #expect(!relFail.passed && relFail.errorViolationCount == 1)

        let specialFail = StatAuditExecutor.auditUnaryWithEvaluators(
            function: .normalCDF,
            inputs: [.nan, 1.0],
            profile: profile,
            eval1: { $0.isNaN ? 0.0 : $0 },
            eval2: { v in SIMD2(v[0].isNaN ? 0.0 : v[0], v[1].isNaN ? 0.0 : v[1]) },
            eval4: { v in SIMD4((0..<4).map { v[$0].isNaN ? 0.0 : v[$0] }) },
            eval8: { v in SIMD8((0..<8).map { v[$0].isNaN ? 0.0 : v[$0] }) }
        )
        #expect(!specialFail.passed && specialFail.specialValueMismatchCount == 1)

        let scalarOnlyFail = StatAuditExecutor.auditUnaryWithEvaluators(
            function: .normalCDF,
            inputs: [1.0, 2.0],
            profile: profile,
            eval1: { $0 + 0.5 },
            eval2: { $0 },
            eval4: { $0 },
            eval8: { $0 }
        )
        #expect(!scalarOnlyFail.passed && scalarOnlyFail.crossWidthMismatchCount == 2)

        let simd4OnlyFail = StatAuditExecutor.auditUnaryWithEvaluators(
            function: .normalCDF,
            inputs: [1.0, 2.0],
            profile: profile,
            eval1: { $0 },
            eval2: { $0 },
            eval4: { $0 + SIMD4(repeating: 0.5) },
            eval8: { $0 }
        )
        #expect(!simd4OnlyFail.passed && simd4OnlyFail.crossWidthMismatchCount == 2)
    }

    @Test("Binary discrete fault injection catches off-by-one quantile mismatch")
    func verifyDiscreteFaultInjection() {
        let profile = StatBinaryAuditProfile(
            maxULP: 0,
            nearZeroAbsTol: 0.0,
            isDiscreteExact: true,
            referenceEvaluator: { _, _ in 7.0 },
            sampleGenerator: { _ in [] },
            goldenAnchors: []
        )

        let pass = StatAuditExecutor.auditBinaryWithEvaluators(
            function: .poissonInvCDF,
            inputs: [StatBinaryInput(0.5, 7.0)],
            profile: profile,
            eval1: { _, _ in 7.0 },
            eval2: { _, _ in SIMD2(repeating: 7.0) },
            eval4: { _, _ in SIMD4(repeating: 7.0) },
            eval8: { _, _ in SIMD8(repeating: 7.0) }
        )
        #expect(pass.passed)

        let fail = StatAuditExecutor.auditBinaryWithEvaluators(
            function: .poissonInvCDF,
            inputs: [StatBinaryInput(0.5, 7.0)],
            profile: profile,
            eval1: { _, _ in 8.0 },
            eval2: { _, _ in SIMD2(repeating: 8.0) },
            eval4: { _, _ in SIMD4(repeating: 8.0) },
            eval8: { _, _ in SIMD8(repeating: 8.0) }
        )
        #expect(!fail.passed && fail.errorViolationCount == 1)
    }

    @Test("Derived distribution fault injection catches ULP drift, NaN mismatch, and cross-width divergence")
    func verifyDerivedDistributionFaultInjection() {
        let key = DistributionAuditKey(distribution: .exponential, kind: .cdf)
        let inputs = [DistributionSamplePoint([1.0, 2.0], description: "x=1,rate=2")]

        let driftProfile = DistributionAuditProfile(
            key: key,
            maxULP: 4,
            nearZeroAbsTol: 1.0e-300,
            referenceEvaluator: { $0.args[0] },
            sampleGenerator: { _ in inputs },
            eval1: { $0.args[0] + 0.01 },
            eval2: { pts in SIMD2(pts[0].args[0] + 0.01, pts[1].args[0] + 0.01) },
            eval4: { pts in SIMD4((0..<4).map { pts[$0].args[0] + 0.01 }) },
            eval8: { pts in SIMD8((0..<8).map { pts[$0].args[0] + 0.01 }) }
        )
        let driftCard = DistributionAuditExecutor.auditWithProfile(driftProfile, inputs: inputs)
        #expect(!driftCard.passed && driftCard.errorViolationCount == 1)

        let widthMismatchProfile = DistributionAuditProfile(
            key: key,
            maxULP: 4,
            nearZeroAbsTol: 1.0e-300,
            referenceEvaluator: { $0.args[0] },
            sampleGenerator: { _ in inputs },
            eval1: { $0.args[0] + 0.5 },
            eval2: { pts in SIMD2(pts[0].args[0], pts[1].args[0]) },
            eval4: { pts in SIMD4((0..<4).map { pts[$0].args[0] }) },
            eval8: { pts in SIMD8((0..<8).map { pts[$0].args[0] }) }
        )
        let widthCard = DistributionAuditExecutor.auditWithProfile(widthMismatchProfile, inputs: inputs)
        #expect(!widthCard.passed && widthCard.crossWidthMismatchCount == 1)
    }
}
