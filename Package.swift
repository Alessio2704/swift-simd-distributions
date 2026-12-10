// swift-tools-version: 6.0
import PackageDescription

let swiftSettings: [SwiftSetting] = [
    .swiftLanguageMode(.v6),
    .enableUpcomingFeature("ExistentialAny"),
    .enableUpcomingFeature("InternalImportsByDefault"),
    .enableUpcomingFeature("MemberImportVisibility")
]

let package = Package(
    name: "swift-simd-distributions",
    platforms: [
        .macOS(.v14)
    ],
    products: [
        .library(name: "SwiftSIMDDistributions", targets: ["SwiftSIMDDistributions"]),
        // Internal testing/certification support consumed by Tools/StatAudit; not part of the public API.
        .library(name: "_SwiftSIMDDistributionsTestSupport", targets: ["SwiftSIMDDistributionsTestSupport"])
    ],
    dependencies: [
        .package(url: "https://github.com/Alessio2704/swift-simd-math.git", from: "1.2.1")
    ],
    targets: [
        .target(
            name: "SwiftSIMDDistributions",
            dependencies: [
                .product(name: "SwiftSIMDMath", package: "swift-simd-math")
            ],
            swiftSettings: swiftSettings
        ),
        .target(
            name: "SwiftSIMDDistributionsTestSupport",
            dependencies: [
                "SwiftSIMDDistributions",
                .product(name: "SwiftSIMDMath", package: "swift-simd-math")
            ],
            swiftSettings: swiftSettings
        ),
        .testTarget(
            name: "SwiftSIMDDistributionsTests",
            dependencies: [
                "SwiftSIMDDistributions",
                "SwiftSIMDDistributionsTestSupport",
                .product(name: "SwiftSIMDMath", package: "swift-simd-math")
            ],
            swiftSettings: swiftSettings
        )
    ]
)
