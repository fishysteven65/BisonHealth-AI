//
//  LlamaCppModels.swift
//  HealthApp
//
//  Catalog of GGUF models available for the llama.cpp on-device provider.
//  Single-model scope to start (Gemma 3n E2B). Add more entries to `allModels` to expand.
//

import Foundation

// MARK: - Default Sampling Settings

public struct LlamaCppDefaultSettings: Equatable, Codable {
    public let temperature: Float
    public let topK: Int32
    public let topP: Float
    public let minP: Float
    public let repeatPenalty: Float
    public let penaltyLastN: Int32
    public let frequencyPenalty: Float
    public let presencePenalty: Float

    public init(
        temperature: Float = 0.7,
        topK: Int32 = 40,
        topP: Float = 0.95,
        minP: Float = 0.0,
        repeatPenalty: Float = 1.1,
        penaltyLastN: Int32 = 64,
        frequencyPenalty: Float = 0.0,
        presencePenalty: Float = 0.0
    ) {
        self.temperature = temperature
        self.topK = topK
        self.topP = topP
        self.minP = minP
        self.repeatPenalty = repeatPenalty
        self.penaltyLastN = penaltyLastN
        self.frequencyPenalty = frequencyPenalty
        self.presencePenalty = presencePenalty
    }
}

// MARK: - Model Info

public struct LlamaCppModelInfo: Identifiable, Equatable, Codable {
    public let id: String
    public let displayName: String
    public let description: String
    public let filename: String
    public let downloadURL: String
    public let downloadSizeBytes: Int64
    /// Minimum device RAM in GB required to run this model.
    public let requiredRAM: Double
    public let templateType: LlamaCppTemplateType
    public let contextWindow: Int
    public let defaultSettings: LlamaCppDefaultSettings
    public let maker: String

    public var downloadSize: String {
        let sizeInGB = Double(downloadSizeBytes) / 1_000_000_000.0
        if sizeInGB >= 1.0 {
            return String(format: "%.2f GB", sizeInGB)
        } else {
            let sizeInMB = Double(downloadSizeBytes) / 1_000_000.0
            return String(format: "%.0f MB", sizeInMB)
        }
    }

    public var fileURL: URL {
        URL.llamaCppModelsDirectory.appendingPathComponent(filename).appendingPathExtension("gguf")
    }

    public var isDownloaded: Bool {
        FileManager.default.fileExists(atPath: fileURL.path)
    }

    public var downloadedFileSize: Int64? {
        guard isDownloaded else { return nil }
        return fileURL.llamaCppFileSize
    }

    public var isDownloadComplete: Bool {
        guard let actualSize = downloadedFileSize else { return false }
        // 1% tolerance on stated size
        let tolerance = Int64(Double(downloadSizeBytes) * 0.01)
        return abs(actualSize - downloadSizeBytes) <= tolerance
    }
}

// MARK: - Predefined Models

extension LlamaCppModelInfo {

    /// Gemma 3n E2B — Q4_K_M. 3GB on disk, runs on 6GB+ RAM devices.
    /// Chosen as the first model because it's the smallest Gemma 3n that gives chat-quality
    /// output on mid-range iPhones/iPads.
    public static let gemma3nE2B = LlamaCppModelInfo(
        id: "gemma-3n-e2b",
        displayName: "Gemma 3n E2B (Q4_K_M)",
        description: "Google's compact instruction-tuned model. ~3 GB on disk, needs 6 GB+ RAM.",
        filename: "gemma-3n-E2B-it-Q4_K_M",
        downloadURL: "https://huggingface.co/unsloth/gemma-3n-E2B-it-GGUF/resolve/main/gemma-3n-E2B-it-Q4_K_M.gguf?download=true",
        downloadSizeBytes: 3_030_000_000,
        requiredRAM: 6.0,
        templateType: .gemma3,
        contextWindow: 16384,
        defaultSettings: LlamaCppDefaultSettings(
            temperature: 1.0,
            topK: 64,
            topP: 0.95,
            minP: 0.0,
            repeatPenalty: 1.1
        ),
        maker: "Google"
    )

    /// Every catalog entry. Add new `static let` model entries above and append here.
    public static let allModels: [LlamaCppModelInfo] = [
        gemma3nE2B
    ]

    /// Models the current device can actually run (filtered by RAM).
    public static var availableModels: [LlamaCppModelInfo] {
        let deviceRAM = LlamaCppDeviceCapabilities.totalRAMInGB
        return allModels.filter { deviceRAM >= $0.requiredRAM }
    }

    public static var defaultModel: LlamaCppModelInfo {
        availableModels.first ?? gemma3nE2B
    }

    public static func model(withId id: String) -> LlamaCppModelInfo? {
        allModels.first { $0.id == id }
    }
}

// MARK: - UserDefaults Keys

extension LlamaCppModelInfo {

    public struct SettingsKeys {
        public static let enableLlamaCpp = "enableLlamaCppOnDevice"
        public static let selectedModelId = "llamaCppSelectedModel"
        public static let temperature = "llamaCppTemperature"
        public static let topK = "llamaCppTopK"
        public static let topP = "llamaCppTopP"
        public static let minP = "llamaCppMinP"
        public static let repeatPenalty = "llamaCppRepeatPenalty"
        public static let maxOutputTokens = "llamaCppMaxOutputTokens"
    }

    public static var isEnabled: Bool {
        UserDefaults.standard.bool(forKey: SettingsKeys.enableLlamaCpp)
    }

    /// Returns the user's selected model, migrating gracefully if the saved ID is no
    /// longer in the catalog or no longer available on this device.
    public static var selectedModel: LlamaCppModelInfo {
        let modelId = UserDefaults.standard.string(forKey: SettingsKeys.selectedModelId)
            ?? defaultModel.id

        if let selected = model(withId: modelId),
           availableModels.contains(where: { $0.id == selected.id }) {
            return selected
        }

        let fallback = defaultModel
        UserDefaults.standard.set(fallback.id, forKey: SettingsKeys.selectedModelId)
        return fallback
    }

    public static var configuredTemperature: Float {
        let value = UserDefaults.standard.float(forKey: SettingsKeys.temperature)
        return value > 0 ? value : selectedModel.defaultSettings.temperature
    }

    public static var configuredTopK: Int32 {
        let value = UserDefaults.standard.integer(forKey: SettingsKeys.topK)
        return value > 0 ? Int32(value) : selectedModel.defaultSettings.topK
    }

    public static var configuredTopP: Float {
        let value = UserDefaults.standard.float(forKey: SettingsKeys.topP)
        return value > 0 ? value : selectedModel.defaultSettings.topP
    }

    public static var configuredMinP: Float {
        let value = UserDefaults.standard.object(forKey: SettingsKeys.minP) as? Float
        return value ?? selectedModel.defaultSettings.minP
    }

    public static var configuredRepeatPenalty: Float {
        let value = UserDefaults.standard.float(forKey: SettingsKeys.repeatPenalty)
        return value > 0 ? value : selectedModel.defaultSettings.repeatPenalty
    }

    public static var configuredMaxOutputTokens: Int32 {
        let value = UserDefaults.standard.integer(forKey: SettingsKeys.maxOutputTokens)
        return value > 0 ? Int32(value) : 1024
    }
}

// MARK: - Device Capabilities

/// Minimal device-capabilities helper. BisonHealth-AI doesn't have a shared one yet,
/// so this lives alongside the catalog. Mirrors the BisonNotes-Ai helper.
public enum LlamaCppDeviceCapabilities {
    public static var totalRAMInGB: Double {
        Double(ProcessInfo.processInfo.physicalMemory) / 1_073_741_824.0
    }

    /// Context size cap based on device RAM. Lower-RAM devices get a smaller KV cache.
    public static var contextSize: Int {
        totalRAMInGB >= 8.0 ? 16_384 : 8_192
    }
}
