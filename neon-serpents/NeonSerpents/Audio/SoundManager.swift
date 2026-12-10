import AVFoundation

enum SettingsKey {
    static let sfx = "sfxEnabled"
    static let music = "musicEnabled"
    static let haptics = "hapticsEnabled"

    static func registerDefaults() {
        UserDefaults.standard.register(defaults: [sfx: true, music: true, haptics: true])
    }
}

/// Plays effects and an ambient music loop. Every sound is synthesized when
/// the app starts, so there are no audio files to ship or license.
final class SoundManager {
    static let shared = SoundManager()

    enum Effect: CaseIterable {
        case tap, diceRoll, diceLand, step, ladder, snake, bounce, blocked, win, lose
    }

    private let engine = AVAudioEngine()
    private let sampleRate = 44_100.0
    private let format: AVAudioFormat
    private var voices: [AVAudioPlayerNode] = []
    private var nextVoice = 0
    private let musicNode = AVAudioPlayerNode()
    private var buffers: [Effect: AVAudioPCMBuffer] = [:]
    private var musicBuffer: AVAudioPCMBuffer?
    private var isReady = false

    private var sfxEnabled: Bool { UserDefaults.standard.bool(forKey: SettingsKey.sfx) }
    private var musicEnabled: Bool { UserDefaults.standard.bool(forKey: SettingsKey.music) }

    private init() {
        format = AVAudioFormat(standardFormatWithSampleRate: sampleRate, channels: 1)!
        do {
            try AVAudioSession.sharedInstance().setCategory(.ambient, mode: .default)
            try AVAudioSession.sharedInstance().setActive(true)
        } catch {
            print("Audio session error: \(error)")
        }

        for _ in 0..<6 {
            let node = AVAudioPlayerNode()
            engine.attach(node)
            engine.connect(node, to: engine.mainMixerNode, format: format)
            voices.append(node)
        }
        engine.attach(musicNode)
        engine.connect(musicNode, to: engine.mainMixerNode, format: format)
        musicNode.volume = 0.5

        for effect in Effect.allCases { buffers[effect] = synthesize(effect) }

        do {
            try engine.start()
            isReady = true
        } catch {
            print("Audio engine failed to start: \(error)")
        }
    }

    func play(_ effect: Effect, volume: Float = 1) {
        guard isReady, sfxEnabled, let buffer = buffers[effect] else { return }
        if !engine.isRunning { try? engine.start() }
        let voice = voices[nextVoice]
        nextVoice = (nextVoice + 1) % voices.count
        voice.volume = volume
        voice.stop()
        voice.scheduleBuffer(buffer, at: nil, options: [], completionHandler: nil)
        voice.play()
    }

    func startMusic() {
        guard isReady, musicEnabled, !musicNode.isPlaying else { return }
        if let buffer = musicBuffer {
            loop(buffer)
            return
        }
        DispatchQueue.global(qos: .utility).async { [weak self] in
            guard let self else { return }
            let buffer = self.makeMusic()
            DispatchQueue.main.async {
                self.musicBuffer = buffer
                if self.musicEnabled { self.loop(buffer) }
            }
        }
    }

    func stopMusic() {
        musicNode.stop()
    }

    func refreshMusic() {
        musicEnabled ? startMusic() : stopMusic()
    }

    private func loop(_ buffer: AVAudioPCMBuffer) {
        guard !musicNode.isPlaying else { return }
        if !engine.isRunning { try? engine.start() }
        musicNode.scheduleBuffer(buffer, at: nil, options: [.loops], completionHandler: nil)
        musicNode.play()
    }

    // MARK: - Synthesis

    private func buffer(from samples: [Float]) -> AVAudioPCMBuffer {
        let buffer = AVAudioPCMBuffer(pcmFormat: format, frameCapacity: AVAudioFrameCount(samples.count))!
        buffer.frameLength = AVAudioFrameCount(samples.count)
        let channel = buffer.floatChannelData![0]
        for (i, s) in samples.enumerated() { channel[i] = s }
        return buffer
    }

    private func frames(_ seconds: Double) -> Int { Int(seconds * sampleRate) }

    /// Adds a decaying tone to `samples` starting at `start` seconds.
    private func addTone(_ samples: inout [Float], start: Double, duration: Double, frequency: Double,
                         endFrequency: Double? = nil, volume: Float, decay: Double = 6,
                         attack: Double = 0.005, harmonics: [Double] = [1], vibrato: Double = 0) {
        let first = frames(start)
        let count = frames(duration)
        var phase = 0.0
        for i in 0..<count {
            let index = first + i
            guard index < samples.count else { break }
            let t = Double(i) / sampleRate
            let progress = t / duration
            var f = frequency + ((endFrequency ?? frequency) - frequency) * progress
            if vibrato > 0 { f *= 1 + 0.03 * sin(2 * .pi * vibrato * t) }
            phase += 2 * .pi * f / sampleRate
            var value = 0.0
            for (n, weight) in harmonics.enumerated() { value += weight * sin(phase * Double(n + 1)) }
            let env = min(1, t / attack) * exp(-decay * t)
            samples[index] += Float(value * env) * volume
        }
    }

    private func addNoiseClick(_ samples: inout [Float], at start: Double, volume: Float, length: Double = 0.012) {
        let first = frames(start)
        var last: Float = 0
        for i in 0..<frames(length) {
            let index = first + i
            guard index < samples.count else { break }
            let t = Double(i) / sampleRate
            // A one-pole filter softens raw noise into a wooden click.
            let noise = Float.random(in: -1...1)
            last = last * 0.55 + noise * 0.45
            samples[index] += last * volume * Float(exp(-t * 320))
        }
    }

    private func synthesize(_ effect: Effect) -> AVAudioPCMBuffer {
        switch effect {
        case .tap:
            var s = [Float](repeating: 0, count: frames(0.06))
            addTone(&s, start: 0, duration: 0.06, frequency: 1400, volume: 0.25, decay: 70)
            return buffer(from: s)

        case .diceRoll:
            var s = [Float](repeating: 0, count: frames(0.6))
            var t = 0.0
            while t < 0.52 {
                addNoiseClick(&s, at: t, volume: Float.random(in: 0.25...0.6))
                t += Double.random(in: 0.025...0.06)
            }
            return buffer(from: s)

        case .diceLand:
            var s = [Float](repeating: 0, count: frames(0.25))
            addTone(&s, start: 0, duration: 0.25, frequency: 150, endFrequency: 90, volume: 0.6, decay: 22)
            addNoiseClick(&s, at: 0, volume: 0.7, length: 0.02)
            return buffer(from: s)

        case .step:
            var s = [Float](repeating: 0, count: frames(0.09))
            addTone(&s, start: 0, duration: 0.09, frequency: 720, endFrequency: 980, volume: 0.22,
                    decay: 45, harmonics: [1, 0.3])
            return buffer(from: s)

        case .ladder:
            var s = [Float](repeating: 0, count: frames(0.9))
            let notes = [523.25, 659.25, 783.99, 1046.5, 1318.5]
            for (i, f) in notes.enumerated() {
                addTone(&s, start: Double(i) * 0.08, duration: 0.5, frequency: f, volume: 0.22,
                        decay: 7, harmonics: [1, 0.25, 0.1])
            }
            return buffer(from: s)

        case .snake:
            var s = [Float](repeating: 0, count: frames(0.9))
            addTone(&s, start: 0, duration: 0.85, frequency: 620, endFrequency: 110, volume: 0.32,
                    decay: 2.5, attack: 0.01, harmonics: [1, 0.5, 0.33, 0.2], vibrato: 11)
            addTone(&s, start: 0, duration: 0.3, frequency: 90, volume: 0.4, decay: 12)
            return buffer(from: s)

        case .bounce:
            var s = [Float](repeating: 0, count: frames(0.3))
            addTone(&s, start: 0, duration: 0.3, frequency: 300, endFrequency: 520, volume: 0.3,
                    decay: 10, harmonics: [1, 0.4])
            return buffer(from: s)

        case .blocked:
            var s = [Float](repeating: 0, count: frames(0.35))
            addTone(&s, start: 0, duration: 0.12, frequency: 220, volume: 0.3, decay: 18, harmonics: [1, 0.5])
            addTone(&s, start: 0.15, duration: 0.15, frequency: 185, volume: 0.3, decay: 16, harmonics: [1, 0.5])
            return buffer(from: s)

        case .win:
            var s = [Float](repeating: 0, count: frames(2.2))
            let run = [523.25, 659.25, 783.99]
            for (i, f) in run.enumerated() {
                addTone(&s, start: Double(i) * 0.12, duration: 0.4, frequency: f, volume: 0.22,
                        decay: 5, harmonics: [1, 0.3, 0.15])
            }
            for f in [523.25, 659.25, 783.99, 1046.5] {
                addTone(&s, start: 0.4, duration: 1.8, frequency: f, volume: 0.16, decay: 1.6,
                        attack: 0.02, harmonics: [1, 0.3, 0.1])
            }
            return buffer(from: s)

        case .lose:
            var s = [Float](repeating: 0, count: frames(1.4))
            for (i, f) in [392.0, 349.23, 311.13].enumerated() {
                addTone(&s, start: Double(i) * 0.22, duration: 0.8, frequency: f, volume: 0.2,
                        decay: 3, harmonics: [1, 0.3])
            }
            return buffer(from: s)
        }
    }

    /// A 16-second ambient pad: Am9, Fmaj7, Cmaj7, G6, with a soft pulse.
    private func makeMusic() -> AVAudioPCMBuffer {
        let barLength = 4.0
        let chords: [[Double]] = [
            [110.0, 220.0, 261.63, 329.63, 493.88],
            [87.31, 174.61, 220.0, 261.63, 329.63],
            [65.41, 130.81, 196.0, 246.94, 329.63],
            [98.0, 196.0, 246.94, 293.66, 329.63],
        ]
        let total = frames(barLength * Double(chords.count))
        var s = [Float](repeating: 0, count: total)

        for (bar, chord) in chords.enumerated() {
            let start = frames(Double(bar) * barLength)
            let length = frames(barLength)
            for (n, f) in chord.enumerated() {
                let volume: Float = n == 0 ? 0.07 : 0.035
                let detune = 1 + Double(n) * 0.0007
                for i in 0..<length {
                    let t = Double(i) / sampleRate
                    // Slow swell in and out so bars blend into each other.
                    let env = sin(.pi * t / barLength)
                    let tremolo = 0.85 + 0.15 * sin(2 * .pi * 0.5 * (t + Double(bar) * barLength))
                    let value = sin(2 * .pi * f * t) + 0.3 * sin(2 * .pi * f * detune * 2 * t)
                    s[start + i] += Float(value * env * tremolo) * volume
                }
            }
            // Soft plucked pulse on each beat.
            for beat in 0..<8 {
                let note = chord[1 + (beat % (chord.count - 1))] * 2
                addTone(&s, start: Double(bar) * barLength + Double(beat) * 0.5, duration: 0.45,
                        frequency: note, volume: 0.025, decay: 8, harmonics: [1, 0.2])
            }
        }
        return buffer(from: s)
    }
}
