import SwiftSIMDDistributions
import SwiftSIMDDistributionsTestSupport

// MARK: - Parallel Derived Distribution StatAudit Executor (Double / SIMD2 / SIMD4 / SIMD8)

public enum DistributionAuditExecutor {
    private static let parallelChunkSize = 4096

    public static func auditAll(samplesPerOp: Int) async -> [DistributionAuditScorecard] {
        var cards: [DistributionAuditScorecard] = []
        cards.reserveCapacity(DistributionAuditKey.allKeys.count)
        for key in DistributionAuditKey.allKeys {
            if samplesPerOp > parallelChunkSize {
                cards.append(await auditDistributionAsync(key, samplesPerOp: samplesPerOp))
            } else {
                cards.append(auditDistribution(key, samplesPerOp: samplesPerOp))
            }
        }
        return cards
    }

    public static func auditDistributionAsync(
        _ key: DistributionAuditKey,
        samplesPerOp: Int
    ) async -> DistributionAuditScorecard {
        let profile = DistributionAuditProfiles.profile(for: key)
        let inputs = profile.sampleGenerator(samplesPerOp)
        let slices = splitChunks(inputs, chunkSize: parallelChunkSize)
        return await withTaskGroup(of: DistributionAuditScorecard.self) { group in
            for slice in slices {
                group.addTask {
                    auditWithProfile(profile, inputs: slice)
                }
            }
            var partials: [DistributionAuditScorecard] = []
            for await card in group { partials.append(card) }
            return mergeScorecards(partials)
        }
    }

    public static func auditDistribution(
        _ key: DistributionAuditKey,
        samplesPerOp: Int
    ) -> DistributionAuditScorecard {
        let profile = DistributionAuditProfiles.profile(for: key)
        let inputs = profile.sampleGenerator(samplesPerOp)
        return auditWithProfile(profile, inputs: inputs)
    }

    public static func auditWithProfile(
        _ profile: DistributionAuditProfile,
        inputs: [DistributionSamplePoint]
    ) -> DistributionAuditScorecard {
        var acc = DistributionAuditAccumulator(
            key: profile.key,
            contractMaxULP: profile.maxULP,
            nearZeroAbsTol: profile.nearZeroAbsTol
        )
        var idx = 0
        while idx < inputs.count {
            let chunk = buildChunk(inputs, start: idx)
            let out8 = profile.eval8(chunk)
            let out4Lo = profile.eval4(Array(chunk[0..<4]))
            let out4Hi = profile.eval4(Array(chunk[4..<8]))
            for lane in 0..<Swift.min(8, inputs.count - idx) {
                let pt = chunk[lane]
                let expected = profile.referenceEvaluator(pt)
                let v1 = profile.eval1(pt)
                let v2 = profile.eval2([pt, pt])[0]
                let v4 = lane < 4 ? out4Lo[lane] : out4Hi[lane - 4]
                let v8 = out8[lane]
                let boundaryOK = profile.discreteBoundaryCheck?(pt, v8, expected) ?? false
                acc.record(
                    inputDesc: pt.description,
                    expected: expected,
                    v1: v1,
                    v2: v2,
                    v4: v4,
                    v8: v8,
                    isDiscreteExact: profile.isDiscreteExact,
                    isDiscreteBoundaryMatch: boundaryOK
                )
            }
            idx += 8
        }
        return acc.finalize()
    }

    private static func splitChunks<T>(_ items: [T], chunkSize: Int) -> [[T]] {
        stride(from: 0, to: items.count, by: chunkSize).map { start in
            Array(items[start..<Swift.min(start + chunkSize, items.count)])
        }
    }

    private static func buildChunk<T>(_ items: [T], start: Int) -> [T] {
        (0..<8).map { offset in items[Swift.min(start + offset, items.count - 1)] }
    }

    private static func mergeScorecards(_ partials: [DistributionAuditScorecard]) -> DistributionAuditScorecard {
        var acc = DistributionAuditAccumulator(
            key: partials[0].key,
            contractMaxULP: partials[0].contractMaxULP,
            nearZeroAbsTol: partials[0].nearZeroAbsTol
        )
        for card in partials { acc.merge(card) }
        return acc.finalize()
    }
}

private struct DistributionAuditAccumulator {
    let key: DistributionAuditKey
    let contractMaxULP: UInt64
    let nearZeroAbsTol: Double
    var totalEvaluations = 0
    var observedMaxRelErr = 0.0
    var observedMaxULP: UInt64 = 0
    var exactRoundedCount = 0
    var crossWidthMismatchCount = 0
    var specialValueMismatchCount = 0
    var errorViolationCount = 0
    var worstInputDescription = "none"

    mutating func record(
        inputDesc: String,
        expected: Double,
        v1: Double,
        v2: Double,
        v4: Double,
        v8: Double,
        isDiscreteExact: Bool,
        isDiscreteBoundaryMatch: Bool
    ) {
        totalEvaluations += 1
        if !widthsAgree(v1: v1, v2: v2, v4: v4, v8: v8) {
            crossWidthMismatchCount += 1
        }
        let match = statMatchesReference(
            actual: v8,
            expectedBits: expected.bitPattern,
            maxULP: contractMaxULP,
            nearZeroAbsTol: nearZeroAbsTol,
            isDiscreteExact: isDiscreteExact
        )
        if match.isSpecialMismatch {
            specialValueMismatchCount += 1
            if worstInputDescription == "none" { worstInputDescription = inputDesc }
            return
        }
        if expected.isFinite, v8.isFinite {
            if match.ulp == 0 { exactRoundedCount += 1 }
            if !isDiscreteBoundaryMatch {
                if !match.passed || Swift.abs(expected) > nearZeroAbsTol {
                    if match.ulp > observedMaxULP {
                        observedMaxULP = match.ulp
                        worstInputDescription = inputDesc
                    }
                    if match.relErr > observedMaxRelErr {
                        observedMaxRelErr = match.relErr
                    }
                }
                if !match.passed { errorViolationCount += 1 }
            }
        }
    }

    mutating func merge(_ card: DistributionAuditScorecard) {
        totalEvaluations += card.totalEvaluations
        exactRoundedCount += card.exactRoundedCount
        crossWidthMismatchCount += card.crossWidthMismatchCount
        specialValueMismatchCount += card.specialValueMismatchCount
        errorViolationCount += card.errorViolationCount
        if card.observedMaxRelErr > observedMaxRelErr { observedMaxRelErr = card.observedMaxRelErr }
        if card.observedMaxULP > observedMaxULP {
            observedMaxULP = card.observedMaxULP
            worstInputDescription = card.worstInputDescription
        } else if worstInputDescription == "none", card.worstInputDescription != "none" {
            worstInputDescription = card.worstInputDescription
        }
    }

    private func widthsAgree(v1: Double, v2: Double, v4: Double, v8: Double) -> Bool {
        if v1.isNaN, v2.isNaN, v4.isNaN, v8.isNaN { return true }
        if v1.isNaN || v2.isNaN || v4.isNaN || v8.isNaN { return false }
        if nearZeroAbsTol > 0.0, Swift.abs(v2) <= nearZeroAbsTol, Swift.abs(v4) <= nearZeroAbsTol,
            Swift.abs(v8) <= nearZeroAbsTol
        {
            return v1.bitPattern == v2.bitPattern
        }
        let tol = Swift.max(1, contractMaxULP * 2)
        return v1.bitPattern == v2.bitPattern
            && statULPDistance(v2, v4) <= tol
            && statULPDistance(v2, v8) <= tol
    }

    func finalize() -> DistributionAuditScorecard {
        DistributionAuditScorecard(
            key: key,
            totalEvaluations: totalEvaluations,
            observedMaxRelErr: observedMaxRelErr,
            contractMaxULP: contractMaxULP,
            nearZeroAbsTol: nearZeroAbsTol,
            observedMaxULP: observedMaxULP,
            exactRoundedCount: exactRoundedCount,
            crossWidthMismatchCount: crossWidthMismatchCount,
            specialValueMismatchCount: specialValueMismatchCount,
            errorViolationCount: errorViolationCount,
            worstInputDescription: worstInputDescription
        )
    }
}
