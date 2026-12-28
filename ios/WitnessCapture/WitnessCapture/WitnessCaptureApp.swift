import SwiftUI

@main
struct WitnessCaptureApp: App {
    @StateObject private var capture = SensorCaptureManager()
    @Environment(\.scenePhase) private var scenePhase

    var body: some Scene {
        WindowGroup {
            WitnessHUDView()
                .environmentObject(capture)
                .preferredColorScheme(.dark)
                .tint(Theme.cyan)
                .persistentSystemOverlays(.hidden)
                .statusBarHidden()
        }
        .onChange(of: scenePhase) { _, phase in
            switch phase {
            case .active: capture.activate()
            case .background: capture.suspend()
            default: break
            }
        }
    }
}

/// Dark telemetry palette shared by every screen.
enum Theme {
    static let background = Color(red: 0.035, green: 0.05, blue: 0.07)
    static let panel = Color(red: 0.05, green: 0.075, blue: 0.10).opacity(0.82)
    static let line = Color.white.opacity(0.14)
    static let cyan = Color(red: 0.286, green: 0.863, blue: 1.0)
    static let green = Color(red: 0.33, green: 0.90, blue: 0.55)
    static let amber = Color(red: 1.0, green: 0.73, blue: 0.25)
    static let red = Color(red: 1.0, green: 0.27, blue: 0.27)
    static let dim = Color.white.opacity(0.62)

    static func mono(_ size: CGFloat, _ weight: Font.Weight = .medium) -> Font {
        .system(size: size, weight: weight, design: .monospaced)
    }
}

extension View {
    func telemetryPanel() -> some View {
        padding(.horizontal, 10)
            .padding(.vertical, 7)
            .background(Theme.panel, in: RoundedRectangle(cornerRadius: 8))
            .overlay(RoundedRectangle(cornerRadius: 8).stroke(Theme.line, lineWidth: 1))
    }
}
