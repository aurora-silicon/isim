import SwiftUI

@main
struct HelloApp: App {
    var body: some Scene {
        WindowGroup { ContentView() }
    }
}

// The button sits at the exact screen center, so the dev loop can tap it at (0.5, 0.5).
struct ContentView: View {
    @State private var count = 0

    var body: some View {
        ZStack {
            Color(.systemBackground).ignoresSafeArea()
            Button { count += 1 } label: {
                Text("Tap me")
                    .font(.title.bold())
                    .frame(width: 240, height: 96)
            }
            .buttonStyle(.borderedProminent)
            .accessibilityIdentifier("tapButton")
            VStack(spacing: 12) {
                Text("isim hello")
                    .font(.largeTitle.bold())
                Text("Count: \(count)")
                    .font(.system(size: 48, weight: .semibold, design: .rounded))
                    .monospacedDigit()
                    .accessibilityIdentifier("countLabel")
            }
            .offset(y: -170)
        }
    }
}
