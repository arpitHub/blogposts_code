import SwiftUI

/// A dark glass die with glowing pips. It tumbles while `rolling` and settles
/// square when the roll lands.
struct DiceView: View {
    let value: Int
    let rolling: Bool
    let enabled: Bool
    var accent: Color = Color(hex: 0x00F0FF)
    var size: CGFloat = 92

    @State private var spin: Double = 0
    @State private var bounce: CGFloat = 1
    @State private var breathe = false

    var body: some View {
        ZStack {
            // Halo when it's the player's turn.
            Circle()
                .fill(RadialGradient(colors: [accent.opacity(enabled ? 0.45 : 0), .clear],
                                     center: .center, startRadius: 0, endRadius: size))
                .frame(width: size * 2, height: size * 2)
                .scaleEffect(breathe ? 1.08 : 0.92)
                .opacity(enabled ? 1 : 0)

            RoundedRectangle(cornerRadius: size * 0.24, style: .continuous)
                .fill(LinearGradient(colors: [Color(hex: 0x2A2A44), Color(hex: 0x0E0E1C)],
                                     startPoint: .topLeading, endPoint: .bottomTrailing))
                .overlay(
                    RoundedRectangle(cornerRadius: size * 0.24, style: .continuous)
                        .strokeBorder(LinearGradient(colors: [.white.opacity(0.5), accent.opacity(0.35), .white.opacity(0.05)],
                                                     startPoint: .topLeading, endPoint: .bottomTrailing),
                                      lineWidth: 1.5)
                )
                .overlay(alignment: .top) {
                    // Glass sheen across the top.
                    RoundedRectangle(cornerRadius: size * 0.2, style: .continuous)
                        .fill(LinearGradient(colors: [.white.opacity(0.18), .clear], startPoint: .top, endPoint: .bottom))
                        .frame(height: size * 0.45)
                        .padding(4)
                }
                .overlay(pips)
                .frame(width: size, height: size)
                .shadow(color: accent.opacity(enabled || rolling ? 0.55 : 0.15), radius: 18)
                .shadow(color: .black.opacity(0.5), radius: 10, y: 8)
                .rotationEffect(.degrees(spin))
                .scaleEffect(bounce)
        }
        .frame(width: size * 1.6, height: size * 1.6)
        .onChange(of: value) { _, _ in
            guard rolling else { return }
            withAnimation(.spring(response: 0.18, dampingFraction: 0.6)) {
                spin += Double.random(in: 70...120)
                bounce = CGFloat.random(in: 0.88...1.08)
            }
        }
        .onChange(of: rolling) { _, isRolling in
            if !isRolling {
                // Settle on the nearest full turn so the face sits square.
                withAnimation(.spring(response: 0.35, dampingFraction: 0.55)) {
                    spin = (spin / 360).rounded(.up) * 360
                    bounce = 1
                }
            }
        }
        .onAppear {
            withAnimation(.easeInOut(duration: 1.4).repeatForever(autoreverses: true)) { breathe = true }
        }
        .accessibilityElement()
        .accessibilityLabel(rolling ? "Rolling" : "Die showing \(value)")
        .accessibilityHint(enabled ? "Double tap to roll" : "")
        .accessibilityAddTraits(enabled ? .isButton : [])
    }

    private var pips: some View {
        let spots = Self.layout[value] ?? []
        return GeometryReader { geo in
            let s = geo.size.width
            let pip = s * 0.17
            ForEach(Array(spots.enumerated()), id: \.offset) { _, spot in
                Circle()
                    .fill(RadialGradient(colors: [.white, accent], center: .center, startRadius: 0, endRadius: pip * 0.6))
                    .frame(width: pip, height: pip)
                    .shadow(color: accent, radius: 5)
                    .position(x: s * spot.x, y: s * spot.y)
            }
        }
        .padding(size * 0.04)
    }

    private static let layout: [Int: [CGPoint]] = {
        let lo = 0.26, mid = 0.5, hi = 0.74
        return [
            1: [CGPoint(x: mid, y: mid)],
            2: [CGPoint(x: lo, y: lo), CGPoint(x: hi, y: hi)],
            3: [CGPoint(x: lo, y: lo), CGPoint(x: mid, y: mid), CGPoint(x: hi, y: hi)],
            4: [CGPoint(x: lo, y: lo), CGPoint(x: hi, y: lo), CGPoint(x: lo, y: hi), CGPoint(x: hi, y: hi)],
            5: [CGPoint(x: lo, y: lo), CGPoint(x: hi, y: lo), CGPoint(x: mid, y: mid), CGPoint(x: lo, y: hi), CGPoint(x: hi, y: hi)],
            6: [CGPoint(x: lo, y: lo), CGPoint(x: hi, y: lo), CGPoint(x: lo, y: mid), CGPoint(x: hi, y: mid),
                CGPoint(x: lo, y: hi), CGPoint(x: hi, y: hi)],
        ]
    }()
}
