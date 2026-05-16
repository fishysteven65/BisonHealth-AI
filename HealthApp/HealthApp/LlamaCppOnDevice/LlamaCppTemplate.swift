//
//  LlamaCppTemplate.swift
//  HealthApp
//
//  Prompt formatting templates for llama.cpp inference. Single-model scope (Gemma 3),
//  but the structure is preserved from BisonNotes-Ai so adding more is straightforward.
//

import Foundation

// MARK: - Template

public struct LlamaCppTemplate {
    public typealias Attachment = (prefix: String, suffix: String)

    public let system: Attachment
    public let user: Attachment
    public let bot: Attachment
    public let systemPrompt: String?
    public let stopSequences: [String]
    public var stopSequence: String? { stopSequences.first }
    public let prefix: String
    public let shouldDropLast: Bool

    public init(
        prefix: String = "",
        system: Attachment? = nil,
        user: Attachment? = nil,
        bot: Attachment? = nil,
        stopSequence: String? = nil,
        stopSequences: [String] = [],
        systemPrompt: String?,
        shouldDropLast: Bool = false
    ) {
        self.system = system ?? ("", "")
        self.user = user ?? ("", "")
        self.bot = bot ?? ("", "")

        var sequences = stopSequences
        if let single = stopSequence, !sequences.contains(single) {
            sequences.insert(single, at: 0)
        }
        self.stopSequences = sequences

        self.systemPrompt = systemPrompt
        self.prefix = prefix
        self.shouldDropLast = shouldDropLast
    }

    /// Formats a single-shot prompt (no multi-turn history).
    public func formatPrompt(_ input: String) -> String {
        var processed = prefix

        if let systemPrompt {
            processed += "\(system.prefix)\(systemPrompt)\(system.suffix)"
        }

        processed += "\(user.prefix)\(input)\(user.suffix)"

        if shouldDropLast {
            processed += String(bot.prefix.dropLast())
        } else {
            processed += bot.prefix
        }

        return processed
    }

    /// Formats a multi-turn prompt with prior history (used by chat).
    public func formatChat(message input: String, history: [LlamaCppChat]) -> String {
        var processed = prefix

        if let systemPrompt {
            processed += "\(system.prefix)\(systemPrompt)\(system.suffix)"
        }

        for entry in history {
            switch entry.role {
            case .user:
                processed += "\(user.prefix)\(entry.content)\(user.suffix)"
            case .bot:
                processed += "\(bot.prefix)\(entry.content)\(bot.suffix)"
            }
        }

        processed += "\(user.prefix)\(input)\(user.suffix)"

        if shouldDropLast {
            processed += String(bot.prefix.dropLast())
        } else {
            processed += bot.prefix
        }

        return processed
    }
}

// MARK: - Template Catalog

public enum LlamaCppTemplateType: String, Codable, CaseIterable {
    case gemma3

    public func template(systemPrompt: String?) -> LlamaCppTemplate {
        switch self {
        case .gemma3:
            return .gemma3(systemPrompt)
        }
    }
}

extension LlamaCppTemplate {
    /// Gemma 3 chat format. `<bos>` is auto-added by llama.cpp — do NOT add it manually.
    public static func gemma3(_ systemPrompt: String? = nil) -> LlamaCppTemplate {
        let systemText = systemPrompt.map { "<start_of_turn>user\n\($0)<end_of_turn>\n" } ?? ""
        return LlamaCppTemplate(
            prefix: systemText,
            system: ("", ""),
            user: ("<start_of_turn>user\n", "<end_of_turn>\n"),
            bot: ("<start_of_turn>model\n", "<end_of_turn>\n"),
            stopSequences: ["<end_of_turn>", "<eos>"],
            systemPrompt: nil
        )
    }
}
