//
//  LlamaCppDownloadManager.swift
//  HealthApp
//
//  Downloads GGUF model files from Hugging Face for the llama.cpp provider.
//  Ported from BisonNotes-Ai's OnDeviceLLMDownloadManager.swift.
//

import Foundation
import Combine
import Network

@MainActor
public final class LlamaCppDownloadManager: NSObject, ObservableObject {

    // MARK: - Singleton

    public static let shared = LlamaCppDownloadManager()

    // MARK: - Published State

    @Published public var downloadProgress: Float = 0
    @Published public var isDownloading = false
    @Published public var downloadError: String?
    @Published public var isModelReady = false
    @Published public var downloadedSize: Int64 = 0
    @Published public var totalSize: Int64 = 0
    @Published public var selectedModel: LlamaCppModelInfo = LlamaCppModelInfo.defaultModel
    @Published public var currentlyDownloadingModel: LlamaCppModelInfo?
    @Published public var downloadSpeed: Double = 0

    // MARK: - Private State

    private var networkMonitor: NWPathMonitor?
    private var downloadSession: URLSession!
    private var downloadTask: URLSessionDownloadTask?
    private var lastUpdateTime: Date = Date()
    private var lastBytesWritten: Int64 = 0
    private var hasCheckedDiskSpace = false
    private let updateInterval: TimeInterval = 0.5
    private var lastDispatchedBytesWritten: Int64 = 0

    private static let downloadingModelIdKey = "llamaCppCurrentlyDownloadingModelId"

    // MARK: - Init

    private override init() {
        super.init()

        let config = URLSessionConfiguration.default
        config.timeoutIntervalForRequest = 60
        config.timeoutIntervalForResource = 7200 // 2 hours for large model downloads
        config.waitsForConnectivity = true
        downloadSession = URLSession(configuration: config, delegate: self, delegateQueue: nil)

        startNetworkMonitoring()

        // Restore selection without invoking the migrating computed property.
        if let savedId = UserDefaults.standard.string(forKey: LlamaCppModelInfo.SettingsKeys.selectedModelId),
           let model = LlamaCppModelInfo.model(withId: savedId) {
            selectedModel = model
            isModelReady = model.isDownloaded
        } else if let existing = LlamaCppModelInfo.allModels.first(where: { $0.isDownloaded }) {
            selectedModel = existing
            isModelReady = true
            UserDefaults.standard.set(existing.id, forKey: LlamaCppModelInfo.SettingsKeys.selectedModelId)
        } else {
            selectedModel = LlamaCppModelInfo.defaultModel
            isModelReady = false
        }
    }

    // MARK: - Network Monitoring

    private func startNetworkMonitoring() {
        networkMonitor = NWPathMonitor()
        networkMonitor?.pathUpdateHandler = { [weak self] path in
            Task { @MainActor [weak self] in
                if path.status == .unsatisfied {
                    self?.downloadError = "Connection lost. Please check your internet connection."
                    self?.isDownloading = false
                    self?.hasCheckedDiskSpace = false
                    self?.lastDispatchedBytesWritten = 0
                    self?.downloadTask?.cancel()
                }
            }
        }
        let queue = DispatchQueue(label: "LlamaCppDownloadManager.NetworkMonitor")
        networkMonitor?.start(queue: queue)
    }

    // MARK: - Public API

    public func startDownload(for model: LlamaCppModelInfo? = nil) {
        if networkMonitor?.currentPath.status == .unsatisfied {
            downloadError = "No network connection available. Please check your internet connection."
            return
        }

        let target = model ?? selectedModel
        guard let url = URL(string: target.downloadURL) else {
            downloadError = "Invalid download URL for \(target.displayName)"
            return
        }

        AppLog.shared.ai("[LlamaCppDownload] Starting download for \(target.displayName)")

        downloadTask?.cancel()

        currentlyDownloadingModel = target
        isDownloading = true
        downloadError = nil
        downloadedSize = 0
        totalSize = 0
        downloadProgress = 0
        downloadSpeed = 0
        lastDispatchedBytesWritten = 0
        lastBytesWritten = 0
        hasCheckedDiskSpace = false

        UserDefaults.standard.set(target.id, forKey: Self.downloadingModelIdKey)

        var request = URLRequest(url: url)
        request.setValue("Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X)", forHTTPHeaderField: "User-Agent")
        request.setValue("*/*", forHTTPHeaderField: "Accept")

        downloadTask = downloadSession.downloadTask(with: request)
        downloadTask?.resume()
    }

    public func cancelDownload() {
        downloadTask?.cancel()
        downloadTask = nil
        isDownloading = false
        currentlyDownloadingModel = nil
        downloadProgress = 0
        downloadedSize = 0
        totalSize = 0
        downloadSpeed = 0
        UserDefaults.standard.removeObject(forKey: Self.downloadingModelIdKey)
        AppLog.shared.ai("[LlamaCppDownload] Download cancelled")
    }

    public func deleteModel(_ model: LlamaCppModelInfo? = nil) {
        let target = model ?? selectedModel
        do {
            if FileManager.default.fileExists(atPath: target.fileURL.path) {
                try FileManager.default.removeItem(at: target.fileURL)
                AppLog.shared.ai("[LlamaCppDownload] Deleted model: \(target.displayName)")
            }
            refreshModelStatus()
        } catch {
            downloadError = "Failed to delete model: \(error.localizedDescription)"
        }
    }

    public func selectModel(_ model: LlamaCppModelInfo) {
        selectedModel = model
        UserDefaults.standard.set(model.id, forKey: LlamaCppModelInfo.SettingsKeys.selectedModelId)
        isModelReady = model.isDownloaded
    }

    public func isModelDownloaded(_ model: LlamaCppModelInfo) -> Bool {
        model.isDownloaded
    }

    public func refreshModelStatus() {
        let savedId = UserDefaults.standard.string(forKey: LlamaCppModelInfo.SettingsKeys.selectedModelId)

        if let id = savedId, let model = LlamaCppModelInfo.model(withId: id), model.isDownloaded {
            selectedModel = model
            isModelReady = true
            return
        }

        if let downloaded = LlamaCppModelInfo.allModels.first(where: { $0.isDownloaded }) {
            selectedModel = downloaded
            UserDefaults.standard.set(downloaded.id, forKey: LlamaCppModelInfo.SettingsKeys.selectedModelId)
            isModelReady = true
        } else {
            isModelReady = selectedModel.isDownloaded
        }
    }

    public var downloadedModels: [LlamaCppModelInfo] {
        LlamaCppModelInfo.allModels.filter(\.isDownloaded)
    }

    // MARK: - Helpers

    private func hasEnoughDiskSpace(requiredSpace: Int64) -> Bool {
        let url = URL(fileURLWithPath: NSHomeDirectory())
        do {
            let values = try url.resourceValues(forKeys: [.volumeAvailableCapacityForImportantUsageKey])
            if let capacity = values.volumeAvailableCapacityForImportantUsage {
                let requiredWithBuffer = Int64(Double(requiredSpace) * 1.2)
                return capacity > requiredWithBuffer
            }
        } catch {
            AppLog.shared.ai("[LlamaCppDownload] Error checking disk space: \(error)", level: .error)
        }
        return false
    }

    private func formatSize(_ size: Int64) -> String {
        let sizeInGB = Double(size) / 1_000_000_000.0
        if sizeInGB >= 1.0 {
            return String(format: "%.2f GB", sizeInGB)
        } else {
            let sizeInMB = Double(size) / 1_000_000.0
            return String(format: "%.0f MB", sizeInMB)
        }
    }
}

// MARK: - URLSessionDownloadDelegate

extension LlamaCppDownloadManager: URLSessionDownloadDelegate {

    public nonisolated func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask, didFinishDownloadingTo location: URL) {
        // Must finish file move synchronously before this returns — URLSession deletes the temp file otherwise.
        let fileManager = FileManager.default

        let modelId = UserDefaults.standard.string(forKey: Self.downloadingModelIdKey)
        let model = LlamaCppModelInfo.allModels.first(where: { $0.id == modelId }) ?? LlamaCppModelInfo.defaultModel
        let destination = model.fileURL

        AppLog.shared.ai("[LlamaCppDownload] Download finished, moving to destination")

        var moveError: Error?

        do {
            let modelsDir = URL.llamaCppModelsDirectory
            if !fileManager.fileExists(atPath: modelsDir.path) {
                try fileManager.createDirectory(at: modelsDir, withIntermediateDirectories: true)
            }
            if fileManager.fileExists(atPath: destination.path) {
                try fileManager.removeItem(at: destination)
            }
            try fileManager.moveItem(at: location, to: destination)

            let fileSize = try fileManager.attributesOfItem(atPath: destination.path)[.size] as? Int64 ?? 0
            AppLog.shared.ai("[LlamaCppDownload] File saved. Size: \(fileSize) bytes")
        } catch {
            AppLog.shared.ai("[LlamaCppDownload] Failed to save file: \(error)", level: .error)
            moveError = error
        }

        Task { @MainActor in
            UserDefaults.standard.removeObject(forKey: Self.downloadingModelIdKey)

            if let error = moveError {
                downloadError = "Failed to save model: \(error.localizedDescription)"
                isDownloading = false
                currentlyDownloadingModel = nil
            } else {
                selectedModel = model
                UserDefaults.standard.set(model.id, forKey: LlamaCppModelInfo.SettingsKeys.selectedModelId)
                isModelReady = true
                isDownloading = false
                currentlyDownloadingModel = nil
                downloadProgress = 1.0
            }
        }
    }

    public nonisolated func urlSession(_ session: URLSession, task: URLSessionTask, didCompleteWithError error: Error?) {
        Task { @MainActor in
            if let httpResponse = task.response as? HTTPURLResponse {
                if httpResponse.statusCode != 200 {
                    downloadError = "Server returned status \(httpResponse.statusCode)"
                    isDownloading = false
                    hasCheckedDiskSpace = false
                    currentlyDownloadingModel = nil
                    return
                }
            }

            if let error {
                if downloadError == nil {
                    downloadError = "Download failed: \(error.localizedDescription)"
                }
                isDownloading = false
                hasCheckedDiskSpace = false
                currentlyDownloadingModel = nil
            }
        }
    }

    public nonisolated func urlSession(_ session: URLSession, downloadTask: URLSessionDownloadTask, didWriteData bytesWritten: Int64, totalBytesWritten: Int64, totalBytesExpectedToWrite: Int64) {
        Task { @MainActor in
            if !hasCheckedDiskSpace {
                hasCheckedDiskSpace = true
                if !hasEnoughDiskSpace(requiredSpace: totalBytesExpectedToWrite) {
                    downloadError = "Not enough disk space. Need \(formatSize(totalBytesExpectedToWrite)) free."
                    downloadTask.cancel()
                    return
                }
            }

            let currentTime = Date()
            guard currentTime.timeIntervalSince(lastUpdateTime) >= updateInterval else { return }

            let timeDelta = currentTime.timeIntervalSince(lastUpdateTime)
            let bytesDelta = totalBytesWritten - lastBytesWritten
            if timeDelta > 0 {
                downloadSpeed = Double(bytesDelta) / timeDelta
            }

            lastUpdateTime = currentTime
            lastBytesWritten = totalBytesWritten

            guard totalBytesWritten > lastDispatchedBytesWritten else { return }
            lastDispatchedBytesWritten = totalBytesWritten

            downloadProgress = Float(totalBytesWritten) / Float(totalBytesExpectedToWrite)
            downloadedSize = totalBytesWritten
            totalSize = totalBytesExpectedToWrite
        }
    }

    public nonisolated func urlSession(_ session: URLSession, task: URLSessionTask, willPerformHTTPRedirection response: HTTPURLResponse, newRequest request: URLRequest, completionHandler: @escaping (URLRequest?) -> Void) {
        completionHandler(request)
    }

    public nonisolated func urlSession(_ session: URLSession, task: URLSessionTask, didReceive challenge: URLAuthenticationChallenge, completionHandler: @escaping (URLSession.AuthChallengeDisposition, URLCredential?) -> Void) {
        completionHandler(.performDefaultHandling, nil)
    }
}

// MARK: - Display Formatters

extension LlamaCppDownloadManager {

    public var formattedDownloadSpeed: String {
        if downloadSpeed >= 1_000_000 {
            return String(format: "%.1f MB/s", downloadSpeed / 1_000_000)
        } else if downloadSpeed >= 1_000 {
            return String(format: "%.0f KB/s", downloadSpeed / 1_000)
        } else {
            return String(format: "%.0f B/s", downloadSpeed)
        }
    }

    public var estimatedTimeRemaining: String? {
        guard downloadSpeed > 0, totalSize > downloadedSize else { return nil }
        let remaining = totalSize - downloadedSize
        let seconds = Double(remaining) / downloadSpeed
        if seconds < 60 {
            return "Less than a minute"
        } else if seconds < 3600 {
            let minutes = Int(seconds / 60)
            return "\(minutes) minute\(minutes == 1 ? "" : "s") remaining"
        } else {
            let hours = Int(seconds / 3600)
            let minutes = Int((seconds.truncatingRemainder(dividingBy: 3600)) / 60)
            return "\(hours)h \(minutes)m remaining"
        }
    }
}
