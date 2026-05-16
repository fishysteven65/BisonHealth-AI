//
//  LlamaCppEngine.swift
//  HealthApp
//
//  Core on-device inference engine wrapping llama.cpp.
//  Ported from BisonNotes-Ai's OnDeviceLLM.swift.
//
//  The whole class is compiled out on the iOS Simulator because llama.xcframework
//  doesn't provide x86_64 Metal kernels usable from the simulator runtime.
//

import Foundation
import os

#if !targetEnvironment(simulator)
import llama

@MainActor
open class LlamaCppEngine: ObservableObject {

    // MARK: - Background Safety

    private let _isAppBackgrounded = OSAllocatedUnfairLock(initialState: false)

    public nonisolated var isAppBackgrounded: Bool {
        get { _isAppBackgrounded.withLock { $0 } }
        set { _isAppBackgrounded.withLock { $0 = newValue } }
    }

    public private(set) var wasInterruptedByBackground = false

    // MARK: - Public State

    public var model: LlamaCppModelPointer
    public var history: [LlamaCppChat]

    public var preprocess: (_ input: String, _ history: [LlamaCppChat], _ engine: LlamaCppEngine) -> String = { input, _, _ in input }
    public var postprocess: (_ output: String) -> Void = { _ in }
    public var update: (_ delta: String?) -> Void = { _ in }

    public var template: LlamaCppTemplate? = nil {
        didSet {
            guard let template else {
                preprocess = { input, _, _ in input }
                stopSequences = []
                stopSequenceLengths = []
                return
            }
            preprocess = { [weak self] input, history, _ in
                guard let self else { return input }
                if self.savedState != nil {
                    return template.formatChat(message: input, history: [])
                }
                return template.formatChat(message: input, history: history)
            }
            stopSequences = template.stopSequences.map {
                let cString = $0.utf8CString
                return ContiguousArray(cString.dropLast())
            }
            stopSequenceLengths = stopSequences.map { $0.count - 1 }
        }
    }

    public var topK: Int32
    public var topP: Float
    public var minP: Float
    public var temp: Float
    public var repeatPenalty: Float

    public var path: [CChar]
    public var savedState: Data?
    public var metrics = LlamaCppInferenceMetrics()

    @Published public private(set) var output = ""

    @MainActor
    public func setOutput(to newOutput: consuming String) {
        output = newOutput
    }

    // MARK: - Private State

    private var batch: llama_batch!
    private var context: LlamaCppContext!
    private var inferenceTask: Task<Void, Never>?
    private var input: String = ""
    private let newlineToken: LlamaCppToken
    private let maxTokenCount: Int
    private var multibyteCharacter: [CUnsignedChar] = []
    private var params: llama_context_params
    private var sampler: UnsafeMutablePointer<llama_sampler>?
    private var stopSequences: [ContiguousArray<CChar>] = []
    private var stopSequenceLengths: [Int] = []
    private let totalTokenCount: Int
    private var nPast: Int32 = 0
    private var inputTokenCount: Int32 = 0
    private var outputTokenCount: Int32 = 0
    private let maxOutputTokens: Int32

    // MARK: - Logging

    private static var loggingConfigured = false

    private static func configureLogging() {
        guard !loggingConfigured else { return }
        loggingConfigured = true

        let logCallback: @convention(c) (ggml_log_level, UnsafePointer<CChar>?, UnsafeMutableRawPointer?) -> Void = { level, text, _ in
            let levelRaw = UInt32(level.rawValue)
            let warnRaw = UInt32(GGML_LOG_LEVEL_WARN.rawValue)
            let errorRaw = UInt32(GGML_LOG_LEVEL_ERROR.rawValue)

            guard levelRaw >= warnRaw else { return }
            guard let text else { return }
            let message = String(cString: text)

            if levelRaw == warnRaw {
                AppLog.shared.ai("[llama.cpp WARN] \(message)", level: .warning)
            } else if levelRaw == errorRaw {
                AppLog.shared.ai("[llama.cpp ERROR] \(message)", level: .error)
            }
        }

        llama_log_set(logCallback, nil)
        llama_backend_init()
    }

    // MARK: - Initialization

    public init(
        from path: String,
        stopSequences: [String] = [],
        stopSequence: String? = nil,
        history: [LlamaCppChat] = [],
        seed: UInt32 = .random(in: .min ... .max),
        topK: Int32 = 40,
        topP: Float = 0.95,
        minP: Float = 0.0,
        temp: Float = 0.7,
        repeatPenalty: Float = 1.1,
        penaltyLastN: Int32 = 64,
        frequencyPenalty: Float = 0.0,
        presencePenalty: Float = 0.0,
        maxTokenCount: Int32 = 8192,
        maxOutputTokens: Int32 = 1024
    ) throws {
        Self.configureLogging()

        self.path = path.cString(using: .utf8)!
        var modelParams = llama_model_default_params()
        modelParams.n_gpu_layers = 999
        AppLog.shared.ai("[LlamaCpp] Requesting all layers on GPU (n_gpu_layers=999)", level: .debug)

        guard let loadedModel = llama_model_load_from_file(self.path, modelParams) else {
            throw LlamaCppError.modelLoadFailed("llama_model_load_from_file returned nil for path: \(path)")
        }

        let modelSize = llama_model_size(loadedModel)
        let modelParams_n = llama_model_n_params(loadedModel)
        AppLog.shared.ai("[LlamaCpp] Model loaded - size: \(modelSize / 1_000_000)MB, params: \(modelParams_n / 1_000_000)M")

        self.params = llama_context_default_params()
        self.params.type_k = GGML_TYPE_Q8_0
        self.params.type_v = GGML_TYPE_Q8_0

        let processorCount = Int32(ProcessInfo().processorCount)
        let modelTrainCtx = llama_model_n_ctx_train(loadedModel)
        self.maxTokenCount = Int(min(maxTokenCount, modelTrainCtx))
        self.params.n_ctx = UInt32(self.maxTokenCount)

        // Batch size scaled by device RAM (matches BisonNotes-Ai's tuning).
        let deviceRAM = LlamaCppDeviceCapabilities.totalRAMInGB
        let nBatch: UInt32
        if deviceRAM >= 16.0 {
            nBatch = 2048
        } else if deviceRAM >= 8.0 {
            nBatch = 1024
        } else {
            nBatch = 512
        }
        self.params.n_batch = nBatch
        self.params.n_threads = processorCount
        self.params.n_threads_batch = processorCount

        AppLog.shared.ai("[LlamaCpp] Context: n_ctx=\(self.maxTokenCount), n_batch=\(nBatch), train_ctx=\(modelTrainCtx), threads=\(processorCount)", level: .debug)

        self.topK = topK
        self.topP = topP
        self.minP = minP
        self.temp = temp
        self.repeatPenalty = repeatPenalty
        self.maxOutputTokens = maxOutputTokens
        self.model = loadedModel
        self.history = history
        self.totalTokenCount = Int(llama_vocab_n_tokens(llama_model_get_vocab(loadedModel)))
        self.newlineToken = loadedModel.newLineToken

        var sequences = stopSequences
        if let s = stopSequence, !sequences.contains(s) {
            sequences.append(s)
        }
        self.stopSequences = sequences.map {
            let cString = $0.utf8CString
            return ContiguousArray(cString.dropLast())
        }
        self.stopSequenceLengths = self.stopSequences.map { $0.count - 1 }

        self.batch = llama_batch_init(Int32(self.maxTokenCount), 0, 1)

        let sparams = llama_sampler_chain_default_params()
        self.sampler = llama_sampler_chain_init(sparams)

        if let sampler = self.sampler {
            llama_sampler_chain_add(sampler, llama_sampler_init_top_k(topK))
            llama_sampler_chain_add(sampler, llama_sampler_init_top_p(topP, 1))
            if minP > 0 {
                llama_sampler_chain_add(sampler, llama_sampler_init_min_p(minP, 1))
            }
            llama_sampler_chain_add(sampler, llama_sampler_init_penalties(penaltyLastN, repeatPenalty, frequencyPenalty, presencePenalty))
            llama_sampler_chain_add(sampler, llama_sampler_init_temp(temp))
            llama_sampler_chain_add(sampler, llama_sampler_init_dist(seed))
        }
    }

    public convenience init(
        from url: URL,
        template: LlamaCppTemplate,
        history: [LlamaCppChat] = [],
        seed: UInt32 = .random(in: .min ... .max),
        topK: Int32 = 40,
        topP: Float = 0.95,
        minP: Float = 0.0,
        temp: Float = 0.7,
        repeatPenalty: Float = 1.1,
        penaltyLastN: Int32 = 64,
        frequencyPenalty: Float = 0.0,
        presencePenalty: Float = 0.0,
        maxTokenCount: Int32 = 8192,
        maxOutputTokens: Int32 = 1024
    ) throws {
        try self.init(
            from: url.path,
            stopSequences: template.stopSequences,
            history: history,
            seed: seed,
            topK: topK,
            topP: topP,
            minP: minP,
            temp: temp,
            repeatPenalty: repeatPenalty,
            penaltyLastN: penaltyLastN,
            frequencyPenalty: frequencyPenalty,
            presencePenalty: presencePenalty,
            maxTokenCount: maxTokenCount,
            maxOutputTokens: maxOutputTokens
        )
        self.template = template
    }

    deinit {
        llama_model_free(self.model)
    }

    // MARK: - Public API

    @LlamaCppInferenceActor
    public func stop() {
        guard self.inferenceTask != nil else { return }
        self.inferenceTask?.cancel()
        self.inferenceTask = nil
        self.batch.clear()
    }

    @LlamaCppInferenceActor
    public func clearHistory() async {
        history.removeAll()
        nPast = 0
        outputTokenCount = 0
        await setOutput(to: "")
        context = nil
        savedState = nil
        self.batch.clear()
    }

    /// Single-shot generation. Returns the full output once inference completes.
    open func respond(to input: String) async -> String {
        if let savedState = LlamaCppFeatureFlags.useStateCaching ? self.savedState : nil {
            await restoreState(from: savedState)
        }

        await performInference(to: input) { [self] stream in
            await setOutput(to: "")
            for await delta in stream {
                update(delta)
                await setOutput(to: output + delta)
            }
            update(nil)
            let trimmed = output.trimmingCharacters(in: .whitespacesAndNewlines)
            await setOutput(to: trimmed.isEmpty ? "..." : trimmed)
            return output
        }
        return output
    }

    /// Streaming generation. `onDelta` is called for each emitted chunk; returns the
    /// final accumulated output when done.
    open func respondStreaming(
        to input: String,
        onDelta: @escaping (String) -> Void
    ) async -> String {
        if let savedState = LlamaCppFeatureFlags.useStateCaching ? self.savedState : nil {
            await restoreState(from: savedState)
        }

        await performInference(to: input) { [self] stream in
            await setOutput(to: "")
            for await delta in stream {
                onDelta(delta)
                await setOutput(to: output + delta)
            }
            let trimmed = output.trimmingCharacters(in: .whitespacesAndNewlines)
            await setOutput(to: trimmed.isEmpty ? "..." : trimmed)
            return output
        }
        return output
    }

    @inlinable
    public func encode(_ text: borrowing String) -> [LlamaCppToken] {
        model.encode(text)
    }

    private func decode(_ token: LlamaCppToken) -> String {
        multibyteCharacter.removeAll(keepingCapacity: true)
        return model.decode(token, with: &multibyteCharacter)
    }

    // MARK: - Inference Core

    @LlamaCppInferenceActor
    private func predictNextToken() async -> LlamaCppToken {
        guard let context = self.context else { return self.model.endToken }
        guard !Task.isCancelled else { return self.model.endToken }
        guard self.inferenceTask != nil else { return self.model.endToken }
        guard self.batch.n_tokens > 0 else {
            AppLog.shared.ai("[LlamaCpp] Batch empty/invalid", level: .error)
            return model.endToken
        }
        guard self.batch.n_tokens < self.maxTokenCount else {
            AppLog.shared.ai("[LlamaCpp] Batch token limit exceeded", level: .error)
            return model.endToken
        }
        guard let sampler = self.sampler else {
            AppLog.shared.ai("[LlamaCpp] Sampler not initialized", level: .error)
            return model.endToken
        }

        if self.isAppBackgrounded {
            AppLog.shared.ai("[LlamaCpp] App backgrounded — stopping token generation to avoid Metal crash", level: .warning)
            self.wasInterruptedByBackground = true
            return self.model.endToken
        }

        let token = llama_sampler_sample(sampler, context.pointer, self.batch.n_tokens - 1)
        metrics.recordToken()

        self.batch.clear()
        self.batch.add(token, self.nPast, [0], true)
        self.nPast += 1

        if !context.decode(self.batch) {
            AppLog.shared.ai("[LlamaCpp] Decode failed during token prediction", level: .error)
            return self.model.endToken
        }
        return token
    }

    @LlamaCppInferenceActor
    private func tokenizeAndBatchInput(message input: borrowing String) -> Bool {
        guard self.inferenceTask != nil else { return false }
        guard !input.isEmpty else { return false }
        context = context ?? LlamaCppContext(model, params)
        self.batch.clear()
        var tokens = encode(input)

        // Reserve 10% of context (clamped 256...2048) for output tokens.
        let outputReserve = min(2048, max(256, maxTokenCount / 10))
        let maxInputTokens = maxTokenCount - outputReserve
        if tokens.count > maxInputTokens {
            AppLog.shared.ai("[LlamaCpp] Input too long (\(tokens.count) tokens), truncating to \(maxInputTokens) (reserving \(outputReserve) for output)", level: .warning)
            tokens = Array(tokens.prefix(maxInputTokens))
        }

        self.inputTokenCount = Int32(tokens.count)
        metrics.inputTokenCount = self.inputTokenCount

        if self.maxTokenCount <= self.nPast + self.inputTokenCount {
            self.trimKvCache()
        }

        let batchSize = Int(self.params.n_batch)
        let totalTokens = tokens.count
        var tokenIndex = 0

        AppLog.shared.ai("[LlamaCpp] Prefill: \(totalTokens) tokens, batch=\(batchSize)", level: .debug)

        while tokenIndex < totalTokens {
            self.batch.clear()

            let remainingTokens = totalTokens - tokenIndex
            let currentBatchSize = min(batchSize, remainingTokens)
            let isLastBatch = tokenIndex + currentBatchSize >= totalTokens

            for i in 0..<currentBatchSize {
                let token = tokens[tokenIndex + i]
                let isLastTokenInInput = isLastBatch && (i == currentBatchSize - 1)
                self.batch.add(token, self.nPast, [0], isLastTokenInInput)
                self.nPast += 1
            }

            guard self.batch.n_tokens > 0 else { return false }

            if self.isAppBackgrounded {
                AppLog.shared.ai("[LlamaCpp] App backgrounded mid-prefill — aborting", level: .warning)
                self.wasInterruptedByBackground = true
                return false
            }

            if !self.context.decode(self.batch) {
                AppLog.shared.ai("[LlamaCpp] Prefill batch decode failed at token \(tokenIndex)", level: .error)
                return false
            }

            if Task.isCancelled {
                AppLog.shared.ai("[LlamaCpp] Task cancelled during prefill")
                return false
            }

            tokenIndex += currentBatchSize
        }

        return true
    }

    @LlamaCppInferenceActor
    private func emitDecoded(token: LlamaCppToken, to output: borrowing AsyncStream<String>.Continuation) -> Bool {
        struct Saved {
            static var matchIndices: [Int] = []
            static var letters: [CChar] = []
        }
        guard self.inferenceTask != nil else { return false }
        guard token != model.endToken else { return false }

        let word = decode(token)

        guard !stopSequences.isEmpty else {
            output.yield(word)
            return true
        }

        if Saved.matchIndices.count != stopSequences.count {
            Saved.matchIndices = Array(repeating: 0, count: stopSequences.count)
        }

        for letter in word.utf8CString {
            guard letter != 0 else { break }

            var anyMatch = false
            var fullMatch = false

            for (index, sequence) in stopSequences.enumerated() {
                let matchIndex = Saved.matchIndices[index]
                if letter == sequence[matchIndex] {
                    Saved.matchIndices[index] += 1
                    if Saved.matchIndices[index] > stopSequenceLengths[index] {
                        fullMatch = true
                        break
                    }
                    anyMatch = true
                } else {
                    Saved.matchIndices[index] = 0
                    if letter == sequence[0] {
                        Saved.matchIndices[index] = 1
                        if 0 == stopSequenceLengths[index] {
                            fullMatch = true
                            break
                        }
                        anyMatch = true
                    }
                }
            }

            if fullMatch {
                Saved.matchIndices = Array(repeating: 0, count: stopSequences.count)
                Saved.letters.removeAll()
                return false
            }

            if anyMatch {
                Saved.letters.append(letter)
            } else {
                if !Saved.letters.isEmpty {
                    let prefix = String(cString: Saved.letters + [0])
                    output.yield(prefix)
                    Saved.letters.removeAll()
                }
                output.yield(String(cString: [letter, 0]))
            }
        }
        return true
    }

    @LlamaCppInferenceActor
    private func generateResponseStream(from input: String) -> AsyncStream<String> {
        self.wasInterruptedByBackground = false
        return AsyncStream<String> { output in
            Task { [weak self] in
                guard let self else { return output.finish() }
                guard self.inferenceTask != nil else { return output.finish() }

                defer {
                    if !LlamaCppFeatureFlags.useStateCaching {
                        self.context = nil
                    }
                }

                guard self.tokenizeAndBatchInput(message: input) else {
                    return output.finish()
                }

                metrics.start()
                self.outputTokenCount = 0
                var token = await self.predictNextToken()
                while self.emitDecoded(token: token, to: output) {
                    self.outputTokenCount += 1

                    if self.outputTokenCount >= self.maxOutputTokens {
                        AppLog.shared.ai("[LlamaCpp] Max output tokens (\(self.maxOutputTokens)) reached")
                        break
                    }

                    if Task.isCancelled { break }
                    if self.nPast >= self.maxTokenCount {
                        self.trimKvCache()
                    }
                    token = await self.predictNextToken()
                }

                metrics.stop()
                output.finish()
            }
        }
    }

    @LlamaCppInferenceActor
    private func trimKvCache() {
        let seqId: Int32 = 0
        let beginning: Int32 = 0
        let middle = Int32(self.maxTokenCount / 2)

        let memory = llama_get_memory(self.context.pointer)
        _ = llama_memory_seq_rm(memory, seqId, beginning, middle)
        llama_memory_seq_add(memory, seqId, middle, Int32(self.maxTokenCount), -middle)

        let kvCacheTokenCount: Int32 = llama_memory_seq_pos_max(memory, seqId)
        self.nPast = kvCacheTokenCount + 1
    }

    @LlamaCppInferenceActor
    public func performInference(to input: String, with makeOutputFrom: @escaping (AsyncStream<String>) async -> String) async {
        self.inferenceTask?.cancel()
        self.inferenceTask = Task { [weak self] in
            guard let self else { return }

            self.input = input
            let processedInput = self.preprocess(input, self.history, self)
            let responseStream = self.generateResponseStream(from: processedInput)

            let output = (await makeOutputFrom(responseStream)).trimmingCharacters(in: .whitespacesAndNewlines)

            await MainActor.run {
                if !output.isEmpty {
                    self.history.append(LlamaCppChat(role: .bot, content: output))
                }
                self.postprocess(output)
            }

            self.inputTokenCount = 0
            if LlamaCppFeatureFlags.useStateCaching {
                self.savedState = saveState()
            }
        }

        await inferenceTask?.value
    }

    // MARK: - State Persistence

    @LlamaCppInferenceActor
    public func saveState() -> Data? {
        guard let contextPointer = self.context?.pointer else { return nil }

        let stateSize = llama_state_get_size(contextPointer)
        guard stateSize > 0 else { return nil }

        var stateData = Data(count: stateSize)
        stateData.withUnsafeMutableBytes { (pointer: UnsafeMutableRawBufferPointer) in
            if let baseAddress = pointer.baseAddress {
                _ = llama_state_get_data(contextPointer, baseAddress.assumingMemoryBound(to: UInt8.self), stateSize)
            }
        }
        return stateData
    }

    @LlamaCppInferenceActor
    public func restoreState(from stateData: Data) {
        guard let contextPointer = self.context?.pointer else { return }

        stateData.withUnsafeBytes { (pointer: UnsafeRawBufferPointer) in
            if let baseAddress = pointer.baseAddress {
                _ = llama_state_set_data(contextPointer, baseAddress.assumingMemoryBound(to: UInt8.self), stateData.count)
            }
        }

        let beginningOfSequenceOffset: Int32 = 1
        let memory = llama_get_memory(self.context.pointer)
        let maxPos = llama_memory_seq_pos_max(memory, 0)
        self.nPast = maxPos + beginningOfSequenceOffset
    }
}

#endif
