// MARK: - DistQuality Profiles & Result Types

public enum QualityProfile: String, CaseIterable, Sendable {
    case quick
    case full
    case exhaustive

    public var oracleN: Int {
        switch self {
        case .quick: 100_000
        case .full: 400_000
        case .exhaustive: 1_600_000
        }
    }

    public var cornerN: Int {
        switch self {
        case .quick: 40_000
        case .full: 100_000
        case .exhaustive: 240_000
        }
    }

    public var directVsQuantN: Int {
        switch self {
        case .quick: 40_000
        case .full: 100_000
        case .exhaustive: 240_000
        }
    }

    public var truncN: Int {
        switch self {
        case .quick: 20_000
        case .full: 40_000
        case .exhaustive: 80_000
        }
    }

    public var copulaPairN: Int {
        switch self {
        case .quick: 4000
        case .full: 8000
        case .exhaustive: 16_000
        }
    }

    public var copulaMultiN: Int {
        switch self {
        case .quick: 32_000
        case .full: 80_000
        case .exhaustive: 200_000
        }
    }

    public var tailDepN: Int {
        switch self {
        case .quick: 80_000
        case .full: 200_000
        case .exhaustive: 400_000
        }
    }

    public var zigguratTailN: Int {
        switch self {
        case .quick: 400_000
        case .full: 1_600_000
        case .exhaustive: 4_000_000
        }
    }

    public var laneN: Int {
        switch self {
        case .quick: 10_000
        case .full: 24_000
        case .exhaustive: 48_000
        }
    }
}

public struct QualityCheckResult: Sendable {
    public let suite: String
    public let label: String
    public let passed: Bool
    public let samples: Int
    public let metricSummary: String
    public let failureReason: String?

    public init(
        suite: String,
        label: String,
        passed: Bool,
        samples: Int,
        metricSummary: String,
        failureReason: String? = nil
    ) {
        self.suite = suite
        self.label = label
        self.passed = passed
        self.samples = samples
        self.metricSummary = metricSummary
        self.failureReason = failureReason
    }
}
