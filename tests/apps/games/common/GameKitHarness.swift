import UIKit
import GameController
import QuartzCore
import Metal

@main
final class AppDelegate: UIResponder, UIApplicationDelegate {
    func application(_ application: UIApplication,
                     configurationForConnecting session: UISceneSession,
                     options: UIScene.ConnectionOptions) -> UISceneConfiguration {
        UISceneConfiguration(name: "Default", sessionRole: session.role)
    }
}

final class SceneDelegate: UIResponder, UIWindowSceneDelegate {
    var window: UIWindow?

    func scene(_ scene: UIScene, willConnectTo session: UISceneSession,
               options: UIScene.ConnectionOptions) {
        guard let scene = scene as? UIWindowScene else { return }
        let window = UIWindow(windowScene: scene)
        window.rootViewController = GameController()
        self.window = window
        window.makeKeyAndVisible()
    }
}

struct Seed {
    private var state: UInt64 = 0x123456789
    mutating func unit() -> Float {
        state = state &* 6364136223846793005 &+ 1442695040888963407
        return Float(state >> 40) / 16777216
    }
}

struct GameInput {
    var size = CGSize.zero
    var safe = UIEdgeInsets.zero
    var finger: CGPoint?
    var stick = SIMD2<Float>.zero
    var button = false
    var action = 0
    var down: Bool { finger != nil || button }
    var marker: CGRect { CGRect(x: safe.left + 16, y: safe.top + 16, width: 64, height: 64) }
    // Metal NDC bounds, left/bottom/right/top.
    var clipRect: SIMD4<Float> {
        let x = 2 / max(1, size.width), y = 2 / max(1, size.height)
        return SIMD4(Float(marker.minX * x - 1), Float(1 - marker.maxY * y),
                     Float(marker.maxX * x - 1), Float(1 - marker.minY * y))
    }
}

// SceneKit renders on a worker. Copy the input once per frame, and serialize
// touch and frame log writes. Frame timing itself belongs to the renderer.
final class Harness {
    private let lock = NSLock()
    private var input = GameInput()
    private let name = Bundle.main.bundleIdentifier!.components(separatedBy: ".").last!
    private let logFile: FileHandle
    private var start: Double?
    private var previous = 0.0
    private var window = 0.0
    private var samples = [Double]()
    private(set) var time = 0.0
    private(set) var dt: Float = 0
    private var ready = false

    init() {
        let fm = FileManager.default
        let dir = try! fm.url(for: .documentDirectory, in: .userDomainMask, appropriateFor: nil, create: true)
        let url = dir.appendingPathComponent("gamestats.txt")
        if !fm.fileExists(atPath: url.path) { fm.createFile(atPath: url.path, contents: nil) }
        logFile = try! FileHandle(forWritingTo: url)
        logFile.seekToEndOfFile()
        // What the app is told about the GPU: engines pick their renderer from these answers.
        if let dev = MTLCreateSystemDefaultDevice() {
            // every Apple family by raw value (1001...1011, newer than the SDK included), then the others
            var fams: [(String, MTLGPUFamily)] = (1...11).compactMap { i in
                MTLGPUFamily(rawValue: 1000 + i).map { ("apple\(i)", $0) } }
            fams += [("mac2", .mac2), ("common1", .common1), ("common2", .common2), ("common3", .common3),
                     ("metal3", .metal3)]
            let yes = fams.filter { dev.supportsFamily($0.1) }.map { $0.0 }.joined(separator: ",")
            log("GAMESTAT metal device=\(dev.name.replacingOccurrences(of: " ", with: "_")) families=\(yes.isEmpty ? "none" : yes)")
        } else {
            log("GAMESTAT metal device=none")
        }
    }

    func note(_ line: String) { log("GAMESTAT " + line) }

    private func log(_ line: String) {
        lock.lock()
        defer { lock.unlock() }
        NSLog("%@", line)
        logFile.write(Data((line + "\n").utf8))
        logFile.synchronizeFile()
    }

    func change(_ edit: (inout GameInput) -> Void) {
        lock.lock()
        edit(&input)
        lock.unlock()
    }

    func press() {
        let now = CACurrentMediaTime()
        change { $0.action &+= 1 }
        log(String(format: "GAMESTAT touch down t=%.6f", now))
    }

    func frame() -> GameInput {
        let now = CACurrentMediaTime()
        if let start {
            time = now - start
            dt = Float(now - previous)
            samples.append((now - previous) * 1000)
            let duration = now - window
            if duration >= 1 {
                let sorted = samples.sorted()
                func percentile(_ p: Double) -> Double {
                    sorted[Int(ceil(p * Double(sorted.count))) - 1]
                }
                log(String(format: "GAMESTAT name=%@ t=%.3f frames=%d fps=%.2f p50_ms=%.3f p99_ms=%.3f max_ms=%.3f",
                           name, time, sorted.count, Double(sorted.count) / duration,
                           percentile(0.50), percentile(0.99), sorted.last!))
                samples.removeAll(keepingCapacity: true)
                window = now
            }
        } else {
            start = now
            window = now
        }
        previous = now
        lock.lock()
        defer { lock.unlock() }
        return input
    }

    func drawn() {
        if !ready {
            ready = true
            log("GAMESTAT ready")
        }
    }
}

class PlayController: UIViewController {
    let game = Harness()
    private var surface: UIView?
    private var pad: GCExtendedGamepad?
    override var prefersStatusBarHidden: Bool { true }
    override var prefersHomeIndicatorAutoHidden: Bool { true }
    override var supportedInterfaceOrientations: UIInterfaceOrientationMask { .portrait }

    func makeSurface(_ bounds: CGRect) -> UIView { fatalError("game must provide a surface") }

    override func viewDidLoad() {
        super.viewDidLoad()
        let center = NotificationCenter.default
        for event in [Notification.Name.GCControllerDidConnect, .GCControllerDidDisconnect] {
            center.addObserver(self, selector: #selector(controllersChanged), name: event, object: nil)
        }
        controllersChanged()
    }

    @objc private func controllersChanged() {
        pad?.buttonA.pressedChangedHandler = nil
        pad?.valueChangedHandler = nil
        game.change { $0.stick = .zero; $0.button = false }
        pad = GCController.controllers().compactMap(\.extendedGamepad).first
        pad?.valueChangedHandler = { [weak game] pad, _ in
            let x = pad.leftThumbstick.xAxis.value, y = pad.leftThumbstick.yAxis.value
            let dx = pad.dpad.xAxis.value, dy = pad.dpad.yAxis.value
            game?.change { $0.stick = SIMD2(abs(x) > 0.1 ? x : dx, abs(y) > 0.1 ? y : dy) }
        }
        pad?.buttonA.pressedChangedHandler = { [weak game] _, _, pressed in
            game?.change { $0.button = pressed }
            if pressed { game?.press() }
        }
    }

    override func viewDidLayoutSubviews() {
        super.viewDidLayoutSubviews()
        let bounds = view.bounds
        guard !bounds.isEmpty else { return }
        game.change { $0.size = bounds.size; $0.safe = view.safeAreaInsets }
        if surface == nil {
            let target = makeSurface(bounds)
            target.isUserInteractionEnabled = false
            surface = target
            view.addSubview(target)
        }
        surface?.frame = bounds
    }

    override func touchesBegan(_ touches: Set<UITouch>, with event: UIEvent?) {
        touchesMoved(touches, with: event)
        game.press()
    }
    override func touchesMoved(_ touches: Set<UITouch>, with event: UIEvent?) {
        game.change { $0.finger = touches.first?.location(in: view) }
    }
    override func touchesEnded(_ touches: Set<UITouch>, with event: UIEvent?) {
        game.change { $0.finger = nil }
    }
    override func touchesCancelled(_ touches: Set<UITouch>, with event: UIEvent?) {
        game.change { $0.finger = nil }
    }
}
