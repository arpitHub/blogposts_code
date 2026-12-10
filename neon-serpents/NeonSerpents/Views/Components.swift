import SwiftUI

extension Font {
    static func display(_ size: CGFloat, weight: Font.Weight = .heavy) -> Font {
        .system(size: size, weight: weight, design: .rounded)
    }
}

/// Deep gradient with slow drifting light orbs.
struct AmbientBackground: View {
    var theme: BoardTheme = .neonNoir

    var body: some View {
        TimelineView(.animation(minimumInterval: 1 / 30)) { timeline in
            let t = timeline.date.timeIntervalSinceReferenceDate
            GeometryReader { geo in
                ZStack {
                    theme.backgroundGradient
                    orb(color: Color(theme.accent), size: geo.size.width * 0.9,
                        x: geo.size.width * (0.2 + 0.1 * sin(t / 7)),
                        y: geo.size.height * (0.18 + 0.05 * cos(t / 9)))
                    orb(color: Color(theme.finish), size: geo.size.width * 0.8,
                        x: geo.size.width * (0.85 + 0.08 * cos(t / 8)),
                        y: geo.size.height * (0.75 + 0.06 * sin(t / 6)))
                    orb(color: Color(theme.snakes[min(2, theme.snakes.count - 1)].head), size: geo.size.width * 0.6,
                        x: geo.size.width * (0.5 + 0.2 * sin(t / 11)),
                        y: geo.size.height * (0.5 + 0.1 * cos(t / 10)))
                }
            }
        }
        .ignoresSafeArea()
    }

    private func orb(color: Color, size: CGFloat, x: CGFloat, y: CGFloat) -> some View {
        Circle()
            .fill(RadialGradient(colors: [color.opacity(0.28), color.opacity(0)],
                                 center: .center, startRadius: 0, endRadius: size / 2))
            .frame(width: size, height: size)
            .position(x: x, y: y)
            .blendMode(.screen)
    }
}

/// Frosted panel with a hairline edge.
struct GlassCard<Content: View>: View {
    var padding: CGFloat = 18
    @ViewBuilder var content: Content

    var body: some View {
        content
            .padding(padding)
            .frame(maxWidth: .infinity, alignment: .leading)
            .background(.ultraThinMaterial.opacity(0.55), in: RoundedRectangle(cornerRadius: 24, style: .continuous))
            .background(Color.white.opacity(0.03), in: RoundedRectangle(cornerRadius: 24, style: .continuous))
            .overlay(
                RoundedRectangle(cornerRadius: 24, style: .continuous)
                    .strokeBorder(LinearGradient(colors: [.white.opacity(0.22), .white.opacity(0.04)],
                                                 startPoint: .top, endPoint: .bottom), lineWidth: 1)
            )
    }
}

struct SectionLabel: View {
    let text: String
    var body: some View {
        Text(text.uppercased())
            .font(.system(size: 12, weight: .bold, design: .rounded))
            .kerning(2)
            .foregroundStyle(.white.opacity(0.5))
    }
}

/// Primary call to action: a glowing gradient capsule.
struct NeonButtonStyle: ButtonStyle {
    var colors: [Color] = [Color(hex: 0x00F0FF), Color(hex: 0x7A1FFF)]

    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.display(20, weight: .bold))
            .foregroundStyle(.white)
            .padding(.vertical, 18)
            .frame(maxWidth: .infinity)
            .background(
                Capsule().fill(LinearGradient(colors: colors, startPoint: .leading, endPoint: .trailing))
            )
            .overlay(Capsule().strokeBorder(.white.opacity(0.35), lineWidth: 1))
            .shadow(color: colors[0].opacity(configuration.isPressed ? 0.3 : 0.6), radius: 18, y: 6)
            .scaleEffect(configuration.isPressed ? 0.97 : 1)
            .animation(.spring(response: 0.25, dampingFraction: 0.7), value: configuration.isPressed)
    }
}

/// Quiet secondary button.
struct GhostButtonStyle: ButtonStyle {
    func makeBody(configuration: Configuration) -> some View {
        configuration.label
            .font(.display(17, weight: .semibold))
            .foregroundStyle(.white.opacity(0.9))
            .padding(.vertical, 15)
            .frame(maxWidth: .infinity)
            .background(Capsule().fill(.white.opacity(configuration.isPressed ? 0.14 : 0.08)))
            .overlay(Capsule().strokeBorder(.white.opacity(0.18), lineWidth: 1))
            .scaleEffect(configuration.isPressed ? 0.97 : 1)
    }
}

/// Round icon button used in bars.
struct IconButton: View {
    let systemName: String
    let action: () -> Void

    var body: some View {
        Button {
            SoundManager.shared.play(.tap)
            Haptics.tap()
            action()
        } label: {
            Image(systemName: systemName)
                .font(.system(size: 16, weight: .semibold))
                .foregroundStyle(.white.opacity(0.9))
                .frame(width: 42, height: 42)
                .background(Circle().fill(.white.opacity(0.08)))
                .overlay(Circle().strokeBorder(.white.opacity(0.15), lineWidth: 1))
        }
    }
}

/// Small glossy circle in a token color.
struct TokenDot: View {
    let color: Color
    var size: CGFloat = 22

    var body: some View {
        Circle()
            .fill(RadialGradient(colors: [color.blended(with: .white, 0.5), color, color.blended(with: .black, 0.5)],
                                 center: UnitPoint(x: 0.35, y: 0.3), startRadius: 0, endRadius: size * 0.7))
            .frame(width: size, height: size)
            .overlay(Circle().strokeBorder(.white.opacity(0.5), lineWidth: 1))
            .shadow(color: color.opacity(0.7), radius: size * 0.35)
    }
}

extension Color {
    init(hex: UInt32) { self.init(uiColor: UIColor(hex: hex)) }

    /// Blend toward another color (Color.mix needs iOS 18).
    func blended(with other: Color, _ amount: Double) -> Color {
        Color(uiColor: UIColor(self).mixed(with: UIColor(other), amount: amount))
    }
}
