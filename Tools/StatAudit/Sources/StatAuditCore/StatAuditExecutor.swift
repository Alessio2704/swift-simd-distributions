public import SwiftSIMDDistributions
import SwiftSIMDDistributionsTestSupport

// MARK: - Parallel StatAudit Executor (Double / SIMD2 / SIMD4 / SIMD8)

public enum StatAuditExecutor {
    private static let parallelChunkSize = 4096

    public static func auditAll(samplesPerOp: Int) async -> [StatAuditScorecard] {
        var cards: [StatAuditScorecard] = []
        cards.reserveCapacity(SpecialFunctionID.allCases.count)
        for fn in SpecialFunctionID.allCases {
            if samplesPerOp > parallelChunkSize {
                cards.append(await auditFunctionAsync(fn, samplesPerOp: samplesPerOp))
            } else {
                cards.append(auditFunction(fn, samplesPerOp: samplesPerOp))
            }
        }
        return cards
    }

    public static func auditFunctionAsync(_ fn: SpecialFunctionID, samplesPerOp: Int) async -> StatAuditScorecard {
        switch fn.arity {
        case .unary:
            let profile = StatAuditProfiles.unaryProfile(for: fn)
            let inputs = profile.sampleGenerator(samplesPerOp)
            let slices = splitChunks(inputs, chunkSize: parallelChunkSize)
            return await withTaskGroup(of: StatAuditScorecard.self) { group in
                for slice in slices {
                    group.addTask {
                        auditUnaryWithEvaluators(
                            function: fn, inputs: slice, profile: profile,
                            eval1: { fn.evaluateUnary($0) }, eval2: { fn.evaluateUnary($0) },
                            eval4: { fn.evaluateUnary($0) }, eval8: { fn.evaluateUnary($0) }
                        )
                    }
                }
                var partials: [StatAuditScorecard] = []
                for await card in group { partials.append(card) }
                return mergeScorecards(partials)
            }

        case .binary:
            let profile = StatAuditProfiles.binaryProfile(for: fn)
            let inputs = profile.sampleGenerator(samplesPerOp)
            let slices = splitChunks(inputs, chunkSize: parallelChunkSize)
            return await withTaskGroup(of: StatAuditScorecard.self) { group in
                for slice in slices {
                    group.addTask {
                        auditBinaryWithEvaluators(
                            function: fn, inputs: slice, profile: profile,
                            eval1: { fn.evaluateBinary($0, $1) }, eval2: { fn.evaluateBinary($0, $1) },
                            eval4: { fn.evaluateBinary($0, $1) }, eval8: { fn.evaluateBinary($0, $1) }
                        )
                    }
                }
                var partials: [StatAuditScorecard] = []
                for await card in group { partials.append(card) }
                return mergeScorecards(partials)
            }

        case .ternary:
            let profile = StatAuditProfiles.ternaryProfile(for: fn)
            let inputs = profile.sampleGenerator(samplesPerOp)
            let slices = splitChunks(inputs, chunkSize: parallelChunkSize)
            return await withTaskGroup(of: StatAuditScorecard.self) { group in
                for slice in slices {
                    group.addTask {
                        auditTernaryWithEvaluators(
                            function: fn, inputs: slice, profile: profile,
                            eval1: { fn.evaluateTernary($0, $1, $2) },
                            eval2: { fn.evaluateTernary($0, $1, $2) },
                            eval4: { fn.evaluateTernary($0, $1, $2) },
                            eval8: { fn.evaluateTernary($0, $1, $2) }
                        )
                    }
                }
                var partials: [StatAuditScorecard] = []
                for await card in group { partials.append(card) }
                return mergeScorecards(partials)
            }
        }
    }

    private static func splitChunks<T>(_ items: [T], chunkSize: Int) -> [[T]] {
        stride(from: 0, to: items.count, by: chunkSize).map { start in
            Array(items[start..<Swift.min(start + chunkSize, items.count)])
        }
    }

    private static func mergeScorecards(_ partials: [StatAuditScorecard]) -> StatAuditScorecard {
        var acc = AuditAccumulator(
            function: partials[0].function,
            contractMaxULP: partials[0].contractMaxULP,
            nearZeroAbsTol: partials[0].nearZeroAbsTol
        )
        for card in partials { acc.merge(card) }
        return acc.finalize(anchors: partials[0].anchorVectors)
    }

    public static func auditFunction(_ fn: SpecialFunctionID, samplesPerOp: Int) -> StatAuditScorecard {
        switch fn.arity {
        case .unary:
            let profile = StatAuditProfiles.unaryProfile(for: fn)
            let inputs = profile.sampleGenerator(samplesPerOp)
            return auditUnaryWithEvaluators(
                function: fn,
                inputs: inputs,
                profile: profile,
                eval1: { fn.evaluateUnary($0) },
                eval2: { fn.evaluateUnary($0) },
                eval4: { fn.evaluateUnary($0) },
                eval8: { fn.evaluateUnary($0) }
            )

        case .binary:
            let profile = StatAuditProfiles.binaryProfile(for: fn)
            let inputs = profile.sampleGenerator(samplesPerOp)
            return auditBinaryWithEvaluators(
                function: fn,
                inputs: inputs,
                profile: profile,
                eval1: { fn.evaluateBinary($0, $1) },
                eval2: { fn.evaluateBinary($0, $1) },
                eval4: { fn.evaluateBinary($0, $1) },
                eval8: { fn.evaluateBinary($0, $1) }
            )

        case .ternary:
            let profile = StatAuditProfiles.ternaryProfile(for: fn)
            let inputs = profile.sampleGenerator(samplesPerOp)
            return auditTernaryWithEvaluators(
                function: fn,
                inputs: inputs,
                profile: profile,
                eval1: { fn.evaluateTernary($0, $1, $2) },
                eval2: { fn.evaluateTernary($0, $1, $2) },
                eval4: { fn.evaluateTernary($0, $1, $2) },
                eval8: { fn.evaluateTernary($0, $1, $2) }
            )
        }
    }

    public static func auditUnaryWithEvaluators(
        function: SpecialFunctionID,
        inputs: [Double],
        profile: StatUnaryAuditProfile,
        eval1: (Double) -> Double,
        eval2: (SIMD2<Double>) -> SIMD2<Double>,
        eval4: (SIMD4<Double>) -> SIMD4<Double>,
        eval8: (SIMD8<Double>) -> SIMD8<Double>
    ) -> StatAuditScorecard {
        var acc = AuditAccumulator(
            function: function,
            contractMaxULP: profile.maxULP,
            nearZeroAbsTol: profile.nearZeroAbsTol
        )
        var idx = 0
        while idx < inputs.count {
            let chunk = buildChunk(inputs, start: idx)
            let out8 = eval8(SIMD8(chunk))
            let out4Lo = eval4(SIMD4(chunk[0], chunk[1], chunk[2], chunk[3]))
            let out4Hi = eval4(SIMD4(chunk[4], chunk[5], chunk[6], chunk[7]))
            for lane in 0..<Swift.min(8, inputs.count - idx) {
                let x = chunk[lane]
                let expected = profile.referenceEvaluator(x)
                let v1 = eval1(x)
                let v2 = eval2(SIMD2(repeating: x))[0]
                let v4 = lane < 4 ? out4Lo[lane] : out4Hi[lane - 4]
                let v8 = out8[lane]
                acc.record(
                    inputBits: [x.bitPattern],
                    inputDesc: "x=\(x)",
                    expected: expected,
                    actuals: WidthActuals(v1: v1, v2: v2, v4: v4, v8: v8),
                    isDiscreteBoundaryMatch: false
                )
            }
            idx += 8
        }
        let anchors = profile.goldenAnchors.map { anchor -> StatRegimeWorstPoint in
            let x = anchor.inputs[0]
            let expected = profile.referenceEvaluator(x)
            return StatRegimeWorstPoint(
                inputBits: [x.bitPattern],
                expectedBits: expected.bitPattern,
                relErr: 0.0,
                ulp: 0,
                label: anchor.label
            )
        }
        return acc.finalize(anchors: anchors)
    }
}

extension StatAuditExecutor {
    public static func auditBinaryWithEvaluators(
        function: SpecialFunctionID,
        inputs: [StatBinaryInput],
        profile: StatBinaryAuditProfile,
        eval1: (Double, Double) -> Double,
        eval2: (SIMD2<Double>, SIMD2<Double>) -> SIMD2<Double>,
        eval4: (SIMD4<Double>, SIMD4<Double>) -> SIMD4<Double>,
        eval8: (SIMD8<Double>, SIMD8<Double>) -> SIMD8<Double>
    ) -> StatAuditScorecard {
        var acc = AuditAccumulator(
            function: function,
            contractMaxULP: profile.maxULP,
            nearZeroAbsTol: profile.nearZeroAbsTol
        )
        var idx = 0
        while idx < inputs.count {
            let chunk = buildChunk(inputs, start: idx)
            let a8 = SIMD8(chunk.map(\.first))
            let b8 = SIMD8(chunk.map(\.second))
            let out8 = eval8(a8, b8)
            let out4Lo = eval4(a8.lowHalf, b8.lowHalf)
            let out4Hi = eval4(a8.highHalf, b8.highHalf)
            for lane in 0..<Swift.min(8, inputs.count - idx) {
                let item = chunk[lane]
                let expected = profile.referenceEvaluator(item.first, item.second)
                let v1 = eval1(item.first, item.second)
                let v2 = eval2(SIMD2(repeating: item.first), SIMD2(repeating: item.second))[0]
                let v4 = lane < 4 ? out4Lo[lane] : out4Hi[lane - 4]
                let v8 = out8[lane]
                let boundaryOK = checkDiscreteBoundary(
                    isDiscrete: profile.isDiscreteExact,
                    actual: v8,
                    expected: expected,
                    u: item.first,
                    cdfAt: profile.discreteCDFAt.map { fn in { k in fn(k, item.second) } }
                )
                acc.record(
                    inputBits: [item.first.bitPattern, item.second.bitPattern],
                    inputDesc: "(\(item.first), \(item.second))",
                    expected: expected,
                    actuals: WidthActuals(v1: v1, v2: v2, v4: v4, v8: v8),
                    isDiscreteExact: profile.isDiscreteExact,
                    isDiscreteBoundaryMatch: boundaryOK
                )
            }
            idx += 8
        }
        let anchors = profile.goldenAnchors.map { anchor -> StatRegimeWorstPoint in
            let (a, b) = (anchor.inputs[0], anchor.inputs[1])
            let expected = profile.referenceEvaluator(a, b)
            return StatRegimeWorstPoint(
                inputBits: [a.bitPattern, b.bitPattern],
                expectedBits: expected.bitPattern,
                relErr: 0.0,
                ulp: 0,
                label: anchor.label
            )
        }
        return acc.finalize(anchors: anchors)
    }

    public static func auditTernaryWithEvaluators(
        function: SpecialFunctionID,
        inputs: [StatTernaryInput],
        profile: StatTernaryAuditProfile,
        eval1: (Double, Double, Double) -> Double,
        eval2: (SIMD2<Double>, SIMD2<Double>, SIMD2<Double>) -> SIMD2<Double>,
        eval4: (SIMD4<Double>, SIMD4<Double>, SIMD4<Double>) -> SIMD4<Double>,
        eval8: (SIMD8<Double>, SIMD8<Double>, SIMD8<Double>) -> SIMD8<Double>
    ) -> StatAuditScorecard {
        var acc = AuditAccumulator(
            function: function,
            contractMaxULP: profile.maxULP,
            nearZeroAbsTol: profile.nearZeroAbsTol
        )
        var idx = 0
        while idx < inputs.count {
            let chunk = buildChunk(inputs, start: idx)
            let a8 = SIMD8(chunk.map(\.first))
            let b8 = SIMD8(chunk.map(\.second))
            let c8 = SIMD8(chunk.map(\.third))
            let out8 = eval8(a8, b8, c8)
            let out4Lo = eval4(a8.lowHalf, b8.lowHalf, c8.lowHalf)
            let out4Hi = eval4(a8.highHalf, b8.highHalf, c8.highHalf)
            for lane in 0..<Swift.min(8, inputs.count - idx) {
                let item = chunk[lane]
                let expected = profile.referenceEvaluator(item.first, item.second, item.third)
                let v1 = eval1(item.first, item.second, item.third)
                let v2 = eval2(
                    SIMD2(repeating: item.first), SIMD2(repeating: item.second), SIMD2(repeating: item.third))[0]
                let v4 = lane < 4 ? out4Lo[lane] : out4Hi[lane - 4]
                let v8 = out8[lane]
                let boundaryOK = checkDiscreteBoundary(
                    isDiscrete: profile.isDiscreteExact,
                    actual: v8,
                    expected: expected,
                    u: item.first,
                    cdfAt: profile.discreteCDFAt.map { fn in { k in fn(k, item.second, item.third) } }
                )
                acc.record(
                    inputBits: [item.first.bitPattern, item.second.bitPattern, item.third.bitPattern],
                    inputDesc: "(\(item.first), \(item.second), \(item.third))",
                    expected: expected,
                    actuals: WidthActuals(v1: v1, v2: v2, v4: v4, v8: v8),
                    isDiscreteExact: profile.isDiscreteExact,
                    isDiscreteBoundaryMatch: boundaryOK
                )
            }
            idx += 8
        }
        let anchors = profile.goldenAnchors.map { anchor -> StatRegimeWorstPoint in
            let (a, b, c) = (anchor.inputs[0], anchor.inputs[1], anchor.inputs[2])
            let expected = profile.referenceEvaluator(a, b, c)
            return StatRegimeWorstPoint(
                inputBits: [a.bitPattern, b.bitPattern, c.bitPattern],
                expectedBits: expected.bitPattern,
                relErr: 0.0,
                ulp: 0,
                label: anchor.label
            )
        }
        return acc.finalize(anchors: anchors)
    }

    private static func buildChunk<T>(_ items: [T], start: Int) -> [T] {
        (0..<8).map { offset in items[Swift.min(start + offset, items.count - 1)] }
    }

    private static func checkDiscreteBoundary(
        isDiscrete: Bool,
        actual: Double,
        expected: Double,
        u: Double,
        cdfAt: ((Int) -> Double)?
    ) -> Bool {
        guard isDiscrete, actual.isFinite, expected.isFinite, actual != expected,
            Swift.abs(actual - expected) == 1.0, let cdfFn = cdfAt
        else { return false }
        let kLo = Int(Swift.min(actual, expected))
        return Swift.abs(cdfFn(kLo) - u) <= 1.0e-11
    }
}

private struct WidthActuals {
    let v1: Double
    let v2: Double
    let v4: Double
    let v8: Double
}

private struct AuditAccumulator {
    let function: SpecialFunctionID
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
    var tracker = StatRegimeWorstTracker()

    mutating func record(
        inputBits: [UInt64],
        inputDesc: String,
        expected: Double,
        actuals: WidthActuals,
        isDiscreteExact: Bool = false,
        isDiscreteBoundaryMatch: Bool
    ) {
        totalEvaluations += 1
        let expectedBits = expected.bitPattern

        if !widthsAgree(actuals) {
            crossWidthMismatchCount += 1
        }

        let match = statMatchesReference(
            actual: actuals.v8,
            expectedBits: expectedBits,
            maxULP: contractMaxULP,
            nearZeroAbsTol: nearZeroAbsTol,
            isDiscreteExact: isDiscreteExact
        )

        if match.isSpecialMismatch {
            specialValueMismatchCount += 1
            if worstInputDescription == "none" { worstInputDescription = inputDesc }
            return
        }

        if expected.isFinite, actuals.v8.isFinite {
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
                    tracker.record(
                        StatRegimeWorstPoint(
                            inputBits: inputBits,
                            expectedBits: expectedBits,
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

    mutating func merge(_ card: StatAuditScorecard) {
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
        for pt in card.topWorstPoints { tracker.record(pt) }
    }

    private func widthsAgree(_ a: WidthActuals) -> Bool {
        if a.v1.isNaN, a.v2.isNaN, a.v4.isNaN, a.v8.isNaN { return true }
        if a.v1.isNaN || a.v2.isNaN || a.v4.isNaN || a.v8.isNaN { return false }
        return a.v1.bitPattern == a.v2.bitPattern
            && statULPDistance(a.v2, a.v4) <= 1
            && statULPDistance(a.v2, a.v8) <= 1
    }

    func finalize(anchors: [StatRegimeWorstPoint]) -> StatAuditScorecard {
        StatAuditScorecard(
            function: function,
            totalEvaluations: totalEvaluations,
            observedMaxRelErr: observedMaxRelErr,
            contractMaxULP: contractMaxULP,
            nearZeroAbsTol: nearZeroAbsTol,
            observedMaxULP: observedMaxULP,
            exactRoundedCount: exactRoundedCount,
            crossWidthMismatchCount: crossWidthMismatchCount,
            specialValueMismatchCount: specialValueMismatchCount,
            errorViolationCount: errorViolationCount,
            worstInputDescription: worstInputDescription,
            topWorstPoints: tracker.entries,
            anchorVectors: anchors
        )
    }
}
