// swift-tools-version: 6.0
import PackageDescription

let swiftSettings: [SwiftSetting] = [
    .swiftLanguageMode(.v6),
    .enableUpcomingFeature("ExistentialAny"),
    .enableUpcomingFeature("InternalImportsByDefault"),
    .enableUpcomingFeature("MemberImportVisibility")
]

let package = Package(
    name: "dist-quality",
    platforms: [
        .macOS(.v15)
    ],
    dependencies: [
        .package(path: "../..")
    ],
    targets: [
        .target(
            name: "DistQualityCore",
            dependencies: [
                .product(name: "SwiftSIMDDistributions", package: "swift-simd-distributions"),
                .product(name: "_SwiftSIMDDistributionsTestSupport", package: "swift-simd-distributions")
            ],
            swiftSettings: swiftSettings
        ),
        .executableTarget(
            name: "DistQuality",
            dependencies: [
                "DistQualityCore",
                .product(name: "SwiftSIMDDistributions", package: "swift-simd-distributions")
            ],
            swiftSettings: swiftSettings
        ),
        .testTarget(
            name: "DistQualityTests",
            dependencies: [
                "DistQualityCore",
                .product(name: "SwiftSIMDDistributions", package: "swift-simd-distributions"),
                .product(name: "_SwiftSIMDDistributionsTestSupport", package: "swift-simd-distributions")
            ],
            swiftSettings: swiftSettings
        )
    ]
)
