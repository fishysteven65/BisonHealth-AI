//
//  LlamaCppSettingsView.swift
//  HealthApp
//
//  Settings UI for the llama.cpp on-device LLM provider.
//

import SwiftUI

struct LlamaCppSettingsView: View {

    @ObservedObject private var downloadManager = LlamaCppDownloadManager.shared
    @State private var isEnabled = LlamaCppModelInfo.isEnabled
    @State private var selectedModelId = LlamaCppModelInfo.selectedModel.id
    @State private var showDeleteConfirmation = false
    @State private var modelToDelete: LlamaCppModelInfo?
    @State private var showAdvancedSettings = false

    // Sampling parameters
    @State private var temperature = LlamaCppModelInfo.configuredTemperature
    @State private var topP = LlamaCppModelInfo.configuredTopP
    @State private var topK = Int(LlamaCppModelInfo.configuredTopK)
    @State private var repeatPenalty = LlamaCppModelInfo.configuredRepeatPenalty
    @State private var maxOutputTokens = Int(LlamaCppModelInfo.configuredMaxOutputTokens)

    var body: some View {
        List {
            enableSection
            simulatorWarningSection
            modelSelectionSection
            downloadSection
            advancedSettingsSection
            storageSection
        }
        .navigationTitle("On-Device LLM (llama.cpp)")
        .onAppear { refreshState() }
        .alert("Delete Model?", isPresented: $showDeleteConfirmation) {
            Button("Cancel", role: .cancel) {}
            Button("Delete", role: .destructive) {
                if let model = modelToDelete {
                    downloadManager.deleteModel(model)
                    refreshState()
                }
            }
        } message: {
            if let model = modelToDelete {
                Text("Delete \(model.displayName)? This will free up \(model.downloadSize) of storage.")
            }
        }
        .accessibilityIdentifier("llamaCppSettingsView")
    }

    // MARK: - Sections

    private var enableSection: some View {
        Section {
            Toggle("Enable llama.cpp", isOn: $isEnabled)
                .onChange(of: isEnabled) { _, newValue in
                    UserDefaults.standard.set(newValue, forKey: LlamaCppModelInfo.SettingsKeys.enableLlamaCpp)
                    SettingsManager.shared.invalidateClients()
                }
                .accessibilityIdentifier("enableLlamaCppToggle")
        } header: {
            Text("On-Device AI (llama.cpp)")
        } footer: {
            Text("Run GGUF-format models on your device using llama.cpp. No internet required after downloading. Fully private — data never leaves your device.")
        }
    }

    @ViewBuilder
    private var simulatorWarningSection: some View {
        #if targetEnvironment(simulator)
        Section {
            HStack(alignment: .top) {
                Image(systemName: "exclamationmark.triangle.fill")
                    .foregroundColor(.orange)
                Text("llama.cpp requires a physical device. The llama.xcframework is compiled out in the iOS Simulator.")
                    .font(.caption)
                    .foregroundColor(.secondary)
            }
        }
        #endif
    }

    private var modelSelectionSection: some View {
        Section {
            ForEach(LlamaCppModelInfo.allModels) { model in
                LlamaCppModelRowView(
                    model: model,
                    isSelected: model.id == selectedModelId && model.isDownloaded,
                    isDownloaded: model.isDownloaded,
                    onSelect: {
                        if model.isDownloaded {
                            downloadManager.selectModel(model)
                            selectedModelId = model.id
                            SettingsManager.shared.invalidateClients()
                        }
                    },
                    onDelete: {
                        modelToDelete = model
                        showDeleteConfirmation = true
                    }
                )
            }
        } header: {
            Text("Models")
        } footer: {
            Text("Models are downloaded from Hugging Face. The catalog ships with one model to start; more can be added in code.")
        }
    }

    @ViewBuilder
    private var downloadSection: some View {
        let modelToManage = LlamaCppModelInfo.model(withId: selectedModelId) ?? LlamaCppModelInfo.defaultModel
        Section {
            if downloadManager.isDownloading,
               let currentModel = downloadManager.currentlyDownloadingModel,
               currentModel.id == modelToManage.id {
                downloadProgressView
            } else if !modelToManage.isDownloaded {
                Button("Download \(modelToManage.displayName) (\(modelToManage.downloadSize))") {
                    downloadManager.startDownload(for: modelToManage)
                }
                .disabled(LlamaCppDeviceCapabilities.totalRAMInGB < modelToManage.requiredRAM)
            } else {
                HStack {
                    Image(systemName: "checkmark.circle.fill")
                        .foregroundColor(.green)
                    Text("\(modelToManage.displayName) is downloaded and ready.")
                        .font(.caption)
                }
            }

            if let error = downloadManager.downloadError {
                Text(error)
                    .font(.caption)
                    .foregroundColor(.red)
            }
        } header: {
            Text("Download")
        } footer: {
            if LlamaCppDeviceCapabilities.totalRAMInGB < modelToManage.requiredRAM {
                Text("This device has \(String(format: "%.1f", LlamaCppDeviceCapabilities.totalRAMInGB)) GB RAM, but this model requires \(String(format: "%.0f", modelToManage.requiredRAM)) GB.")
            } else {
                Text("Models are saved to Application Support and excluded from iCloud backup.")
            }
        }
    }

    private var downloadProgressView: some View {
        VStack(alignment: .leading, spacing: 8) {
            HStack {
                Text("Downloading…")
                    .font(.caption)
                Spacer()
                Button("Cancel") {
                    downloadManager.cancelDownload()
                }
                .font(.caption)
                .foregroundColor(.red)
            }
            ProgressView(value: downloadManager.downloadProgress)
            HStack {
                Text("\(formatBytes(downloadManager.downloadedSize)) / \(formatBytes(downloadManager.totalSize))")
                    .font(.caption2)
                    .foregroundColor(.secondary)
                Spacer()
                Text(downloadManager.formattedDownloadSpeed)
                    .font(.caption2)
                    .foregroundColor(.secondary)
            }
            if let eta = downloadManager.estimatedTimeRemaining {
                Text(eta)
                    .font(.caption2)
                    .foregroundColor(.secondary)
            }
        }
    }

    private var advancedSettingsSection: some View {
        Section {
            DisclosureGroup("Advanced Settings", isExpanded: $showAdvancedSettings) {
                VStack(alignment: .leading, spacing: 12) {
                    sliderRow("Temperature", value: $temperature, range: 0.0...2.0, step: 0.05, format: "%.2f") { newValue in
                        UserDefaults.standard.set(newValue, forKey: LlamaCppModelInfo.SettingsKeys.temperature)
                    }

                    sliderRow("Top P", value: $topP, range: 0.1...1.0, step: 0.05, format: "%.2f") { newValue in
                        UserDefaults.standard.set(newValue, forKey: LlamaCppModelInfo.SettingsKeys.topP)
                    }

                    stepperRow("Top K", value: $topK, range: 1...200, step: 1) { newValue in
                        UserDefaults.standard.set(newValue, forKey: LlamaCppModelInfo.SettingsKeys.topK)
                    }

                    sliderRow("Repeat Penalty", value: $repeatPenalty, range: 1.0...2.0, step: 0.05, format: "%.2f") { newValue in
                        UserDefaults.standard.set(newValue, forKey: LlamaCppModelInfo.SettingsKeys.repeatPenalty)
                    }

                    stepperRow("Max Output Tokens", value: $maxOutputTokens, range: 128...4096, step: 64) { newValue in
                        UserDefaults.standard.set(newValue, forKey: LlamaCppModelInfo.SettingsKeys.maxOutputTokens)
                    }
                }
                .padding(.vertical, 6)
            }
        } footer: {
            Text("Defaults are tuned per model. Reset by deleting and re-selecting the model.")
        }
    }

    @ViewBuilder
    private var storageSection: some View {
        let downloaded = downloadManager.downloadedModels
        Section("Storage") {
            if downloaded.isEmpty {
                Text("No models downloaded.")
                    .font(.caption)
                    .foregroundColor(.secondary)
            } else {
                ForEach(downloaded) { model in
                    HStack {
                        VStack(alignment: .leading) {
                            Text(model.displayName)
                                .font(.subheadline)
                            Text(model.downloadSize)
                                .font(.caption2)
                                .foregroundColor(.secondary)
                        }
                        Spacer()
                        Button(role: .destructive) {
                            modelToDelete = model
                            showDeleteConfirmation = true
                        } label: {
                            Image(systemName: "trash")
                        }
                        .buttonStyle(.borderless)
                    }
                }
            }
        }
    }

    // MARK: - Helpers

    private func refreshState() {
        downloadManager.refreshModelStatus()
        selectedModelId = LlamaCppModelInfo.selectedModel.id
        isEnabled = LlamaCppModelInfo.isEnabled
    }

    private func formatBytes(_ bytes: Int64) -> String {
        let mb = Double(bytes) / 1_000_000.0
        if mb >= 1000 {
            return String(format: "%.2f GB", mb / 1000)
        }
        return String(format: "%.0f MB", mb)
    }

    private func sliderRow(_ label: String, value: Binding<Float>, range: ClosedRange<Float>, step: Float, format: String, onCommit: @escaping (Float) -> Void) -> some View {
        VStack(alignment: .leading) {
            HStack {
                Text(label)
                Spacer()
                Text(String(format: format, value.wrappedValue))
                    .font(.caption)
                    .foregroundColor(.secondary)
            }
            Slider(value: value, in: range, step: step) { editing in
                if !editing { onCommit(value.wrappedValue) }
            }
        }
    }

    private func stepperRow(_ label: String, value: Binding<Int>, range: ClosedRange<Int>, step: Int, onCommit: @escaping (Int) -> Void) -> some View {
        Stepper(value: value, in: range, step: step) {
            HStack {
                Text(label)
                Spacer()
                Text("\(value.wrappedValue)")
                    .font(.caption)
                    .foregroundColor(.secondary)
            }
        }
        .onChange(of: value.wrappedValue) { _, newValue in
            onCommit(newValue)
        }
    }
}

// MARK: - Model Row

private struct LlamaCppModelRowView: View {
    let model: LlamaCppModelInfo
    let isSelected: Bool
    let isDownloaded: Bool
    let onSelect: () -> Void
    let onDelete: () -> Void

    var body: some View {
        HStack {
            VStack(alignment: .leading, spacing: 4) {
                HStack {
                    Text(model.displayName)
                        .font(.subheadline)
                    if isSelected {
                        Image(systemName: "checkmark.circle.fill")
                            .foregroundColor(.green)
                            .font(.caption)
                    }
                }
                Text(model.description)
                    .font(.caption2)
                    .foregroundColor(.secondary)
                Text("\(model.maker) • \(model.downloadSize) • Requires \(String(format: "%.0f", model.requiredRAM)) GB RAM")
                    .font(.caption2)
                    .foregroundColor(.secondary)
            }
            Spacer()
            if isDownloaded {
                Button(action: onSelect) {
                    Text(isSelected ? "Selected" : "Select")
                        .font(.caption)
                }
                .disabled(isSelected)
                .buttonStyle(.bordered)
            } else {
                Text("Not downloaded")
                    .font(.caption2)
                    .foregroundColor(.secondary)
            }
        }
        .contentShape(Rectangle())
    }
}
