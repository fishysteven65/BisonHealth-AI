//
//  LlamaCppContext.swift
//  HealthApp
//
//  llama.cpp context wrapper. Ported from BisonNotes-Ai's OnDeviceLLMContext.swift.
//

import Foundation

#if !targetEnvironment(simulator)
import llama

public enum LlamaCppDecodeError: Error, LocalizedError {
    case decodeFailed(code: Int32)
    case contextNotReady

    public var errorDescription: String? {
        switch self {
        case .decodeFailed(let code):
            return "llama_decode failed with error code: \(code)"
        case .contextNotReady:
            return "llama.cpp context is not ready for decoding"
        }
    }
}

public class LlamaCppContext {
    let pointer: OpaquePointer
    private(set) var lastDecodeError: LlamaCppDecodeError?

    init(_ model: LlamaCppModelPointer, _ params: llama_context_params) {
        self.pointer = llama_init_from_model(model, params)
    }

    deinit {
        llama_free(pointer)
    }

    @discardableResult
    func decode(_ batch: llama_batch) -> Bool {
        lastDecodeError = nil

        let ret = llama_decode(pointer, batch)

        if ret < 0 {
            lastDecodeError = .decodeFailed(code: ret)
            AppLog.shared.ai("[LlamaCpp] llama_decode failed with code: \(ret)", level: .error)
            return false
        } else if ret > 0 {
            if LlamaCppFeatureFlags.verboseLogging {
                AppLog.shared.ai("[LlamaCpp] llama_decode returned \(ret)", level: .debug)
            }
        }
        return true
    }
}

#endif
