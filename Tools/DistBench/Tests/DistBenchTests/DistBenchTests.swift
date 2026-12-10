import DistBenchCore
import SwiftSIMDDistributions
import SwiftSIMDDistributionsTestSupport
import Testing

@Suite("DistBench Coverage, Baseline Parity & Fault Injection")
struct DistBenchTests {
    @Test("Every StochasticPrimitive, DistributionID, and SpecialFunctionID is wired into DistBenchRunner")
    func verifyCatalogCoverage() {
        #expect(DistBenchRunner.benchmarkedPrimitiveNames() == StochasticPrimitive.allCases.map(\.rawValue))
        #expect(DistBenchRunner.benchmarkedDistributionNames() == DistributionID.allCases.map(\.rawValue))
        #expect(DistBenchRunner.benchmarkedSpecialFunctionNames() == SpecialFunctionID.allCases.map(\.rawValue))
    }

    @Test("All 5 primitives, 17 distributions, and 10 special functions pass baseline parity across Double and SIMD8")
    func verifyQuickBaselineParity() {
        for width in [EvaluationWidth.scalar, EvaluationWidth.simd(.lanes8)] {
            let outcomes = DistBenchRunner.runAll(mode: .coherent, width: width, isQuick: true)
            for item in outcomes {
                #expect(
                    item.parityPassed,
                    "\(item.label) (\(width.swiftTypeName)) failed parity: \(item.parityDetail)")
                #expect(item.swiftMPerSec > 0.0 && item.baselineMPerSec > 0.0)
            }
        }
    }

    @Test("Fault injection catches rel-error drift, NaN output, discrete mismatch, mean drift, and ratio regressions")
    func verifyFaultInjection() {
        let okSpec = DistBenchParity.verifySpecialParity(swift: [1.0, 2.0], ref: [1.0, 2.0], maxRelErr: 1.0e-12)
        #expect(okSpec.passed)

        let relFail = DistBenchParity.verifySpecialParity(swift: [1.0, 2.01], ref: [1.0, 2.0], maxRelErr: 1.0e-12)
        #expect(!relFail.passed)

        let nanFail = DistBenchParity.verifySpecialParity(swift: [.nan, 2.0], ref: [1.0, 2.0], maxRelErr: 1.0e-12)
        #expect(!nanFail.passed)

        let discFail = DistBenchParity.verifySpecialParity(
            swift: [7.0, 8.0], ref: [7.0, 7.0], maxRelErr: 0.0, isDiscrete: true)
        #expect(!discFail.passed)

        #expect(!DistBenchParity.verifySamplerMeanParity(mean: 10.0, expectedMean: 5.0, stdDev: 1.0, count: 10_000))

        let slowOutcome = DistBenchmarkOutcome(
            category: .distributions,
            label: "slow",
            width: .simd(.lanes8),
            baselineName: "GSL",
            variates: 40_000,
            swiftMPerSec: 10.0,
            baselineMPerSec: 100.0,
            ratio: 0.10,
            parityPassed: true,
            parityDetail: "ok"
        )
        #expect(!DistBenchParity.evaluateOutcome(slowOutcome, minRatio: 0.25))
    }
}
