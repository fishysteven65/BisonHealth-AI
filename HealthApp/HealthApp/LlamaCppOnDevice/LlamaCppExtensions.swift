//
//  LlamaCppExtensions.swift
//  HealthApp
//
//  llama.cpp C-API extensions and URL helpers.
//  Ported from BisonNotes-Ai's OnDeviceLLMExtensions.swift.
//

import Foundation

#if !targetEnvironment(simulator)
import llama

// MARK: - Model Pointer Extensions

extension LlamaCppModelPointer {
    private var vocab: OpaquePointer { llama_model_get_vocab(self)! }

    public var endToken: LlamaCppToken { llama_vocab_eos(vocab) }
    public var newLineToken: LlamaCppToken { llama_vocab_nl(vocab) }

    public func shouldAddBOS() -> Bool {
        let addBOS = llama_vocab_get_add_bos(vocab)
        guard !addBOS else {
            return llama_vocab_type(vocab) == LLAMA_VOCAB_TYPE_SPM
        }
        return addBOS
    }

    public func decodeOnly(_ token: LlamaCppToken) -> String {
        var nothing: [CUnsignedChar] = []
        return decode(token, with: &nothing)
    }

    public func decode(_ token: LlamaCppToken, with multibyteCharacter: inout [CUnsignedChar]) -> String {
        var bufferLength = 16
        var buffer: [CChar] = .init(repeating: 0, count: bufferLength)
        let actualLength = Int(llama_token_to_piece(vocab, token, &buffer, Int32(bufferLength), 0, false))
        guard 0 != actualLength else { return "" }
        if actualLength < 0 {
            bufferLength = -actualLength
            buffer = .init(repeating: 0, count: bufferLength)
            llama_token_to_piece(vocab, token, &buffer, Int32(bufferLength), 0, false)
        } else {
            buffer.removeLast(bufferLength - actualLength)
        }
        if multibyteCharacter.isEmpty, let decoded = String(cString: buffer + [0], encoding: .utf8) {
            return decoded
        }
        multibyteCharacter.append(contentsOf: buffer.map { CUnsignedChar(bitPattern: $0) })
        guard let decoded = String(data: .init(multibyteCharacter), encoding: .utf8) else { return "" }
        multibyteCharacter.removeAll(keepingCapacity: true)
        return decoded
    }

    public func encode(_ text: borrowing String) -> [LlamaCppToken] {
        let addBOS = true
        let count = Int32(text.cString(using: .utf8)!.count)
        var tokenCount = count + 1
        let cTokens = UnsafeMutablePointer<llama_token>.allocate(capacity: Int(tokenCount))
        defer { cTokens.deallocate() }
        tokenCount = llama_tokenize(vocab, text, count, cTokens, tokenCount, addBOS, false)
        let tokens = (0..<Int(tokenCount)).map { cTokens[$0] }

        if LlamaCppFeatureFlags.verboseLogging {
            AppLog.shared.ai("[LlamaCpp] Encoded \(tokens.count) tokens", level: .debug)
        }

        return tokens
    }
}

// MARK: - llama_batch Extensions

extension llama_batch {
    mutating func clear() {
        self.n_tokens = 0
    }

    mutating func add(_ token: LlamaCppToken, _ position: Int32, _ ids: [Int], _ logit: Bool) {
        let i = Int(self.n_tokens)
        self.token[i] = token
        self.pos[i] = position
        self.n_seq_id[i] = Int32(ids.count)
        if let seq_id = self.seq_id[i] {
            for (j, id) in ids.enumerated() {
                seq_id[j] = Int32(id)
            }
        }
        self.logits[i] = logit ? 1 : 0
        self.n_tokens += 1
    }
}

#endif

// MARK: - URL Extensions (available in simulator too — needed for download manager UI)

extension URL {
    /// Directory for storing downloaded llama.cpp GGUF model files.
    /// Located in Application Support, excluded from iCloud backup.
    public static var llamaCppModelsDirectory: URL {
        let paths = FileManager.default.urls(for: .applicationSupportDirectory, in: .userDomainMask)
        let url = paths[0].appendingPathComponent("LlamaCppOnDeviceModels")
        try? FileManager.default.createDirectory(at: url, withIntermediateDirectories: true)

        do {
            var mutableURL = url
            var resourceValues = URLResourceValues()
            resourceValues.isExcludedFromBackup = true
            try mutableURL.setResourceValues(resourceValues)
        } catch {
            AppLog.shared.ai("[LlamaCpp] Error excluding model directory from backup: \(error)", level: .error)
        }

        return url
    }

    public var llamaCppFileExists: Bool {
        FileManager.default.fileExists(atPath: path)
    }

    public var llamaCppFileSize: Int64? {
        guard let attrs = try? FileManager.default.attributesOfItem(atPath: path) else {
            return nil
        }
        return attrs[.size] as? Int64
    }
}
