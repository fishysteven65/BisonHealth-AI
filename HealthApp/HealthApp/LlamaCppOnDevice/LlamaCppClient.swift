//
//  LlamaCppClient.swift
//  HealthApp
//
//  AIProviderInterface adapter for the llama.cpp on-device LLM provider.
//  Mirrors the shape of MLXOnDeviceClient so AIChatManager can use it the same way.
//

import Foundation
import SwiftUI

// MARK: - Client

@MainActor
final class LlamaCppClient: ObservableObject, AIProviderInterface {

    // MARK: - AIProviderInterface (Published)

    @Published var isConnected: Bool = false
    @Published var connectionStatus: OllamaConnectionStatus = .disconnected
    @Published var lastError: Error?

    // MARK: - State

    #if !targetEnvironment(simulator)
    private var engine: LlamaCppEngine?
    #endif

    private var currentModelInfo: LlamaCppModelInfo?
    private var isModelLoaded = false
    private var isSuspendedForBackground = false
    private var loadedSystemPromptHash: Int?

    // MARK: - AIProviderInterface

    func testConnection() async throws -> Bool {
        #if targetEnvironment(simulator)
        connectionStatus = .error(LlamaCppError.simulatorNotSupported)
        isConnected = false
        return false
        #else
        guard LlamaCppModelInfo.isEnabled else {
            connectionStatus = .disconnected
            isConnected = false
            return false
        }

        do {
            try await loadModel(systemPrompt: nil)

            guard let engine else {
                throw LlamaCppError.modelNotLoaded
            }

            let response = await engine.respond(to: "Say OK")
            let success = !response.isEmpty
            connectionStatus = success ? .connected : .error(LlamaCppError.inferenceFailed("Empty test response"))
            isConnected = success
            return success
        } catch {
            connectionStatus = .error(error)
            isConnected = false
            lastError = error
            return false
        }
        #endif
    }

    func sendMessage(_ message: String, context: String) async throws -> AIResponse {
        #if targetEnvironment(simulator)
        throw LlamaCppError.simulatorNotSupported
        #else
        let instructions = buildInstructions(systemPrompt: nil, healthContext: context)
        try await ensureModelLoaded(systemPrompt: instructions)

        guard let engine else { throw LlamaCppError.modelNotLoaded }

        let startTime = Date()
        let response = await engine.respond(to: message)
        let responseTime = Date().timeIntervalSince(startTime)

        return LlamaCppResponse(content: response, responseTime: responseTime)
        #endif
    }

    func getCapabilities() async throws -> AICapabilities {
        let model = LlamaCppModelInfo.selectedModel
        return AICapabilities(
            supportedModels: LlamaCppModelInfo.allModels.map(\.displayName),
            maxTokens: model.contextWindow,
            supportsStreaming: true,
            supportsImages: false,
            supportsDocuments: false,
            supportedLanguages: ["en"]
        )
    }

    func updateConfiguration(_ config: AIProviderConfig) async throws {
        // Settings live in UserDefaults; force a reload so new values take effect.
        await unloadModel()
    }

    // MARK: - Streaming Chat (mirrors MLXOnDeviceClient.sendStreamingChatMessage)

    /// Stream a chat reply. `conversationHistory` is re-hydrated into the engine's chat history
    /// when the system prompt changes (forcing a model reload).
    ///
    /// Note: llama.cpp doesn't have a "session" concept like MLX — the multi-turn context
    /// lives in the engine's `history` array and is re-templated into a prompt each turn.
    func sendStreamingChatMessage(
        _ message: String,
        healthContext: String,
        conversationHistory: [ChatMessage] = [],
        conversationId: UUID,
        systemPrompt: String?,
        onUpdate: @escaping (String) -> Void,
        onComplete: @escaping (LlamaCppResponse) -> Void
    ) async throws {
        #if targetEnvironment(simulator)
        throw LlamaCppError.simulatorNotSupported
        #else
        let startTime = Date()

        let instructions = buildInstructions(systemPrompt: systemPrompt, healthContext: healthContext)
        try await ensureModelLoaded(systemPrompt: instructions)

        guard let engine else { throw LlamaCppError.modelNotLoaded }

        // Re-hydrate history into the engine. Engine history is what the template uses to
        // build the multi-turn prompt.
        let mappedHistory = makeEngineHistory(from: conversationHistory)
        await MainActor.run {
            engine.history = mappedHistory
        }

        var accumulated = ""

        let response = await engine.respondStreaming(to: message) { delta in
            accumulated += delta
            onUpdate(accumulated)
        }

        let responseTime = Date().timeIntervalSince(startTime)

        let result = LlamaCppResponse(
            content: response,
            responseTime: responseTime,
            tokenCount: nil,
            tokensPerSecond: nil,
            promptTokenCount: nil,
            metadata: [
                "conversationId": conversationId.uuidString,
                "modelId": currentModelInfo?.id ?? "unknown"
            ]
        )

        onComplete(result)
        #endif
    }

    // MARK: - Model Lifecycle

    /// Load (or reload) the selected model. If `systemPrompt` changed since the last load,
    /// the engine is rebuilt so the new prompt is baked into the template.
    func loadModel(systemPrompt: String?) async throws {
        #if targetEnvironment(simulator)
        throw LlamaCppError.simulatorNotSupported
        #else
        let selectedModel = LlamaCppModelInfo.selectedModel
        let promptHash = systemPrompt?.hashValue

        if isModelLoaded,
           currentModelInfo?.id == selectedModel.id,
           loadedSystemPromptHash == promptHash,
           engine != nil {
            return
        }

        if isModelLoaded {
            await unloadModel()
        }

        guard selectedModel.isDownloaded else {
            throw LlamaCppError.modelNotDownloaded
        }

        AppLog.shared.ai("[LlamaCppClient] Loading \(selectedModel.displayName)")

        let template = selectedModel.templateType.template(systemPrompt: systemPrompt)

        let newEngine = try LlamaCppEngine(
            from: selectedModel.fileURL,
            template: template,
            topK: LlamaCppModelInfo.configuredTopK,
            topP: LlamaCppModelInfo.configuredTopP,
            minP: LlamaCppModelInfo.configuredMinP,
            temp: LlamaCppModelInfo.configuredTemperature,
            repeatPenalty: LlamaCppModelInfo.configuredRepeatPenalty,
            maxTokenCount: Int32(LlamaCppDeviceCapabilities.contextSize),
            maxOutputTokens: LlamaCppModelInfo.configuredMaxOutputTokens
        )

        engine = newEngine
        currentModelInfo = selectedModel
        loadedSystemPromptHash = promptHash
        isModelLoaded = true
        connectionStatus = .connected
        isConnected = true

        AppLog.shared.ai("[LlamaCppClient] Loaded \(selectedModel.displayName)")
        #endif
    }

    func unloadModel() async {
        #if !targetEnvironment(simulator)
        if let engine {
            await engine.stop()
        }
        engine = nil
        #endif
        currentModelInfo = nil
        isModelLoaded = false
        loadedSystemPromptHash = nil
        connectionStatus = .disconnected
        isConnected = false
    }

    // MARK: - App Lifecycle

    func suspendForBackground() async {
        guard !isSuspendedForBackground else { return }
        isSuspendedForBackground = true
        #if !targetEnvironment(simulator)
        engine?.isAppBackgrounded = true
        #endif
        AppLog.shared.ai("[LlamaCppClient] Suspended for background")
    }

    func resumeAfterForeground() async {
        guard isSuspendedForBackground else { return }
        isSuspendedForBackground = false
        #if !targetEnvironment(simulator)
        engine?.isAppBackgrounded = false
        #endif
        AppLog.shared.ai("[LlamaCppClient] Resumed from background")
    }

    // MARK: - Helpers

    private func ensureModelLoaded(systemPrompt: String?) async throws {
        if !isModelLoaded || loadedSystemPromptHash != systemPrompt?.hashValue {
            try await loadModel(systemPrompt: systemPrompt)
        }
    }

    private func buildInstructions(systemPrompt: String?, healthContext: String) -> String? {
        switch (systemPrompt, healthContext.isEmpty) {
        case (let prompt?, false):
            return "\(prompt)\n\nPatient health data:\n\(healthContext)"
        case (let prompt?, true):
            return prompt
        case (nil, false):
            return "Patient health data:\n\(healthContext)"
        case (nil, true):
            return nil
        }
    }

    private func makeEngineHistory(from conversationHistory: [ChatMessage]) -> [LlamaCppChat] {
        conversationHistory.compactMap { message in
            switch message.role {
            case .user:
                return LlamaCppChat(role: .user, content: message.content)
            case .assistant:
                return LlamaCppChat(role: .bot, content: message.content)
            case .system:
                return nil
            }
        }
    }
}

// MARK: - Response Type

struct LlamaCppResponse: AIResponse {
    let content: String
    let responseTime: TimeInterval
    let tokenCount: Int?
    let metadata: [String: Any]?

    init(
        content: String,
        responseTime: TimeInterval,
        tokenCount: Int? = nil,
        tokensPerSecond: Double? = nil,
        promptTokenCount: Int? = nil,
        metadata: [String: Any]? = nil
    ) {
        self.content = content
        self.responseTime = responseTime
        self.tokenCount = tokenCount

        var merged = metadata ?? [:]
        if let tokensPerSecond {
            merged["tokensPerSecond"] = tokensPerSecond
        }
        if let promptTokenCount {
            merged["promptTokens"] = promptTokenCount
        }
        self.metadata = merged.isEmpty ? nil : merged
    }
}
