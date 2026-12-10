import UIKit

/// Thin wrapper over the Taptic Engine, respecting the user's setting.
enum Haptics {
    private static var enabled: Bool { UserDefaults.standard.bool(forKey: SettingsKey.haptics) }

    private static let light = UIImpactFeedbackGenerator(style: .light)
    private static let rigid = UIImpactFeedbackGenerator(style: .rigid)
    private static let heavy = UIImpactFeedbackGenerator(style: .heavy)
    private static let soft = UIImpactFeedbackGenerator(style: .soft)
    private static let notification = UINotificationFeedbackGenerator()
    private static let selection = UISelectionFeedbackGenerator()

    static func prepare() {
        guard enabled else { return }
        light.prepare(); rigid.prepare(); heavy.prepare(); notification.prepare()
    }

    static func tap() { guard enabled else { return }; selection.selectionChanged() }
    static func diceTick() { guard enabled else { return }; soft.impactOccurred(intensity: 0.5) }
    static func diceLand() { guard enabled else { return }; rigid.impactOccurred(intensity: 0.9) }
    static func step() { guard enabled else { return }; light.impactOccurred(intensity: 0.6) }
    static func ladder() { guard enabled else { return }; notification.notificationOccurred(.success) }
    static func blocked() { guard enabled else { return }; notification.notificationOccurred(.warning) }
    static func win() { guard enabled else { return }; notification.notificationOccurred(.success) }

    /// A three-beat rumble for a snake bite.
    static func snake() {
        guard enabled else { return }
        heavy.impactOccurred(intensity: 1)
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.12) { heavy.impactOccurred(intensity: 0.7) }
        DispatchQueue.main.asyncAfter(deadline: .now() + 0.26) { heavy.impactOccurred(intensity: 0.4) }
    }
}
