//
//  LlamaCppTypes.swift
//  HealthApp
//
//  Core types for the llama.cpp on-device LLM provider.
//  Ported from BisonNotes-Ai's OnDeviceLLMTypes.swift.
//

import Foundation

#if !targetEnvironment(simulator)
import llama
#endif

// MARK: - Type Aliases

#if !targetEnvironment(simulator)
public typealias LlamaCppToken = llama_token
#else
public typealias LlamaCppToken = Int32
#endif

public typealias LlamaCppModelPointer = OpaquePointer

// MARK: - Chat Structure

public struct LlamaCppChat: Identifiable, Equatable {
    public var id: UUID?
    public var role: LlamaCppRole
    public var content: String

    public init(id: UUID? = UUID(), role: LlamaCppRole, content: String) {
        self.id = id
        self.role = role
        self.content = content
    }
}

public enum LlamaCppRole {
    case user
    case bot
}

// MARK: - Inference Actor

@globalActor public actor LlamaCppInferenceActor {
    public static let shared = LlamaCppInferenceActor()
}

// MARK: - Inference Metrics

public struct LlamaCppInferenceMetrics {
    public var inferenceTokenCount: Int32 = 0
    public var inputTokenCount: Int32 = 0
    public var totalTokens: Int32 = 0

    public var startTime: TimeInterval = 0
    public var endTime: TimeInterval = 0

    public var inferenceTokensPerSecond: Double {
        tokensPerSecond(count: inferenceTokenCount)
    }

    public func tokensPerSecond(count: Int32) -> Double {
        guard endTime > startTime else { return 0 }
        let duration = endTime - startTime
        return Double(count) / duration
    }

    public mutating func start() {
        startTime = ProcessInfo.processInfo.systemUptime
        totalTokens = 0
        inferenceTokenCount = 0
    }

    public mutating func recordToken() {
        inferenceTokenCount += 1
    }

    public mutating func stop() {
        endTime = ProcessInfo.processInfo.systemUptime
        totalTokens = inputTokenCount + inferenceTokenCount
    }

    public mutating func reset() {
        inferenceTokenCount = 0
        inputTokenCount = 0
        totalTokens = 0
        startTime = 0
        endTime = 0
    }
}

// MARK: - Errors

public enum LlamaCppError: Error, LocalizedError {
    case modelNotLoaded
    case modelNotDownloaded
    case modelLoadFailed(String)
    case downloadFailed(String)
    case inferenceFailed(String)
    case networkUnavailable
    case insufficientDiskSpace(required: Int64)
    case configurationError(String)
    case simulatorNotSupported

    public var errorDescription: String? {
        switch self {
        case .modelNotLoaded:
            return "llama.cpp model is not loaded"
        case .modelNotDownloaded:
            return "Model file has not been downloaded yet"
        case .modelLoadFailed(let reason):
            return "Failed to load model: \(reason)"
        case .downloadFailed(let message):
            return "Model download failed: \(message)"
        case .inferenceFailed(let message):
            return "Inference failed: \(message)"
        case .networkUnavailable:
            return "Network connection is not available"
        case .insufficientDiskSpace(let required):
            let gb = Double(required) / 1_000_000_000.0
            return String(format: "Insufficient disk space. Need %.2f GB free.", gb)
        case .configurationError(let message):
            return "Configuration error: \(message)"
        case .simulatorNotSupported:
            return "llama.cpp requires a physical device. The llama.xcframework is not loaded in the iOS Simulator."
        }
    }

    public var recoverySuggestion: String? {
        switch self {
        case .modelNotLoaded, .modelNotDownloaded:
            return "Go to Settings > AI Provider > llama.cpp On-Device to download and select a model."
        case .modelLoadFailed:
            return "Try restarting the app or re-downloading the model."
        case .inferenceFailed:
            return "Try sending your message again."
        case .simulatorNotSupported:
            return "Deploy the app to a physical iPhone or iPad to use llama.cpp on-device inference."
        default:
            return nil
        }
    }
}

// MARK: - Feature Flags

public enum LlamaCppFeatureFlags {
    /// Cache LLM state between calls for faster multi-turn chat.
    public static let useStateCaching = false

    /// Emit verbose tokenization/decoding logs.
    public static let verboseLogging = false
}
