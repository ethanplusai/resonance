import AppKit

// Services passes the selection directly. Never read the global clipboard.
final class Reader: NSObject, NSApplicationDelegate {
    private var task: Process?
    private var idle: Timer?
    private let home = FileManager.default.homeDirectoryForCurrentUser
        .appendingPathComponent("Library/Application Support/Resonance")

    func applicationDidFinishLaunching(_ notification: Notification) {
        NSApp.servicesProvider = self
        NSUpdateDynamicServices()
        retire()
    }

    private func retire() {
        idle?.invalidate()
        idle = Timer.scheduledTimer(withTimeInterval: 45, repeats: false) { _ in
            NSApp.terminate(nil)
        }
    }

    @objc func speak(_ pasteboard: NSPasteboard, userData: String?,
                     error: AutoreleasingUnsafeMutablePointer<NSString?>) {
        guard let text = pasteboard.string(forType: .string)?
            .trimmingCharacters(in: .whitespacesAndNewlines),
            !text.isEmpty, text.unicodeScalars.count <= 1500 else {
            error.pointee = "Select up to 1,500 characters."
            return
        }
        guard task == nil else {
            error.pointee = "Resonance is still speaking."
            return
        }
        let child = Process()
        let input = Pipe()
        child.standardInput = input
        child.standardOutput = FileHandle.nullDevice
        child.standardError = FileHandle.nullDevice
        child.currentDirectoryURL = Bundle.main.resourceURL
        child.executableURL = home.appendingPathComponent(".venv/bin/python")
        child.arguments = ["-B", "-E", "-s", "-m", "resonance.speech", "--models",
                           home.appendingPathComponent("models").path, "say", "default"]
        child.terminationHandler = { process in
            DispatchQueue.main.async {
                self.task = nil
                if process.terminationStatus != 0 {
                    let alert = NSAlert()
                    alert.messageText = "Resonance couldn't read the selection."
                    alert.informativeText = "Check local models and choose a saved voice in Studio."
                    alert.runModal()
                }
                self.retire()
            }
        }
        do {
            try child.run()
            idle?.invalidate()
            task = child
            defer { try? input.fileHandleForWriting.close() }
            try input.fileHandleForWriting.write(contentsOf: Data(text.utf8))
        } catch let failure {
            error.pointee = failure.localizedDescription as NSString
        }
    }
}

let delegate = Reader()
let app = NSApplication.shared
app.delegate = delegate
app.run()
