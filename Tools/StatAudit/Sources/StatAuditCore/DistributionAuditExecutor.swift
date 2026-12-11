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
        let anchors = collectAnchors(profile: profile, inputs: inputs)
        let slices = splitChunks(inputs, chunkSize: parallelChunkSize)
        return await withTaskGroup(of: DistributionAuditScorecard.self) { group in
            for slice in slices {
                group.addTask {
                    auditWithProfile(profile, inputs: slice)
                }
            }
            var partials: [DistributionAuditScorecard] = []
            for await card in group { partials.append(card) }
            return mergeScorecards(partials, anchors: anchors)
        }
    }

    public static func auditDistribution(
        _ key: DistributionAuditKey,
        samplesPerOp: Int
    ) -> DistributionAuditScorecard {
        let profile = DistributionAuditProfiles.profile(for: key)
        let inputs = profile.sampleGenerator(samplesPerOp)
        let anchors = collectAnchors(profile: profile, inputs: inputs)
        return auditWithProfile(profile, inputs: inputs, anchors: anchors)
    }

    public static func auditWithProfile(
        _ profile: DistributionAuditProfile,
        inputs: [DistributionSamplePoint],
        anchors: [DistributionGoldenPoint] = []
    ) -> DistributionAuditScorecard {
        var acc = DistributionAuditAccumulator(
            key: profile.key,
            contractMaxULP: profile.maxULP,
            nearZeroAbsTol: profile.nearZeroAbsTol,
            isDiscreteExact: profile.isDiscreteExact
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
                    point: pt,
                    expected: expected,
                    v1: v1,
                    v2: v2,
                    v4: v4,
                    v8: v8,
                    isDiscreteBoundaryMatch: boundaryOK
                )
            }
            idx += 8
        }
        return acc.finalize(anchors: anchors)
    }

    private static func collectAnchors(
        profile: DistributionAuditProfile,
        inputs: [DistributionSamplePoint]
    ) -> [DistributionGoldenPoint] {
        var out: [DistributionGoldenPoint] = []
        let limit = Swift.min(12, inputs.count)
        for idx in 0..<limit {
            let pt = inputs[idx]
            let expected = profile.referenceEvaluator(pt)
            let v8 = profile.eval8(Array(repeating: pt, count: 8))[0]
            if profile.discreteBoundaryCheck?(pt, v8, expected) == true {
                continue
            }
            let rawDesc = String(pt.description.filter { $0 != "\"" && $0 != "\\" })
            let label = (!rawDesc.isEmpty && rawDesc.count <= 24) ? rawDesc : "sample_\(idx + 1)"
            out.append(
                DistributionGoldenPoint(
                    argBits: pt.args.map(\.bitPattern),
                    weightBits: pt.weights.map(\.bitPattern),
                    valueBits: pt.values.map(\.bitPattern),
                    expectedBits: expected.bitPattern,
                    relErr: 0.0,
                    ulp: 0,
                    label: label
                )
            )
        }
        return out
    }

    private static func splitChunks<T>(_ items: [T], chunkSize: Int) -> [[T]] {
        stride(from: 0, to: items.count, by: chunkSize).map { start in
            Array(items[start..<Swift.min(start + chunkSize, items.count)])
        }
    }

    private static func buildChunk<T>(_ items: [T], start: Int) -> [T] {
        (0..<8).map { offset in items[Swift.min(start + offset, items.count - 1)] }
    }

    private static func mergeScorecards(
        _ partials: [DistributionAuditScorecard],
        anchors: [DistributionGoldenPoint]
    ) -> DistributionAuditScorecard {
        var acc = DistributionAuditAccumulator(
            key: partials[0].key,
            contractMaxULP: partials[0].contractMaxULP,
            nearZeroAbsTol: partials[0].nearZeroAbsTol,
            isDiscreteExact: partials[0].isDiscreteExact
        )
        for card in partials { acc.merge(card) }
        return acc.finalize(anchors: anchors)
    }
}

private struct DistributionAuditAccumulator {
    let key: DistributionAuditKey
    let contractMaxULP: UInt64
    let nearZeroAbsTol: Double
    let isDiscreteExact: Bool
    var totalEvaluations = 0
    var observedMaxRelErr = 0.0
    var observedMaxULP: UInt64 = 0
    var exactRoundedCount = 0
    var crossWidthMismatchCount = 0
    var specialValueMismatchCount = 0
    var errorViolationCount = 0
    var worstInputDescription = "none"
    var topWorstPoints: [DistributionGoldenPoint] = []

    mutating func record(
        point: DistributionSamplePoint,
        expected: Double,
        v1: Double,
        v2: Double,
        v4: Double,
        v8: Double,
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
            if worstInputDescription == "none" { worstInputDescription = point.description }
            return
        }
        if expected.isFinite, v8.isFinite {
            if match.ulp == 0 { exactRoundedCount += 1 }
            if !isDiscreteBoundaryMatch {
                if !match.passed || Swift.abs(expected) > nearZeroAbsTol {
                    if match.ulp > observedMaxULP {
                        observedMaxULP = match.ulp
                        worstInputDescription = point.description
                    }
                    if match.relErr > observedMaxRelErr {
                        observedMaxRelErr = match.relErr
                    }
                    recordWorst(
                        DistributionGoldenPoint(
                            argBits: point.args.map(\.bitPattern),
                            weightBits: point.weights.map(\.bitPattern),
                            valueBits: point.values.map(\.bitPattern),
                            expectedBits: expected.bitPattern,
                            relErr: match.relErr,
                            ulp: match.ulp,
                            label: "worst"
                        )
                    )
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
        for pt in card.topWorstPoints { recordWorst(pt) }
    }

    private mutating func recordWorst(_ point: DistributionGoldenPoint) {
        let pointKey = point.uniqueKey
        if let idx = topWorstPoints.firstIndex(where: { $0.uniqueKey == pointKey }) {
            if point.ulp > topWorstPoints[idx].ulp { topWorstPoints[idx] = point }
            return
        }
        topWorstPoints.append(point)
        topWorstPoints.sort { lhs, rhs in
            if lhs.ulp != rhs.ulp { return lhs.ulp > rhs.ulp }
            if lhs.relErr != rhs.relErr { return lhs.relErr > rhs.relErr }
            return lhs.uniqueKey.lexicographicallyPrecedes(rhs.uniqueKey)
        }
        if topWorstPoints.count > 8 { topWorstPoints.removeLast() }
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

    func finalize(anchors: [DistributionGoldenPoint]) -> DistributionAuditScorecard {
        DistributionAuditScorecard(
            key: key,
            totalEvaluations: totalEvaluations,
            observedMaxRelErr: observedMaxRelErr,
            contractMaxULP: contractMaxULP,
            nearZeroAbsTol: nearZeroAbsTol,
            isDiscreteExact: isDiscreteExact,
            observedMaxULP: observedMaxULP,
            exactRoundedCount: exactRoundedCount,
            crossWidthMismatchCount: crossWidthMismatchCount,
            specialValueMismatchCount: specialValueMismatchCount,
            errorViolationCount: errorViolationCount,
            worstInputDescription: worstInputDescription,
            anchorVectors: anchors,
            topWorstPoints: topWorstPoints
        )
    }
}
