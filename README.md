# HOW GOOD ARE YOU AT LYING?

A local desktop app that looks like a digital polygraph but is honest about what it measures.
It runs pretrained models on your webcam and microphone and shows a
**Behavioral Signal Activity Index (0-100)**: how far your current face, voice and body
behaviour has moved away from *your own baseline* measured in the first 15 seconds.

**It does not detect lies.** No model here recognises deception, and the index is not a probability
of lying. Nervousness, caffeine, a noisy room or a bad camera angle all move it.

I just build this for **shits and giggles** So don't take it too seriously, I'm planning to add a actual pulse monitor as an imput so that it could be more accurate.

## Install (Windows 10/11, Python 3.10-3.12, CPU is enough)
1. Double-click **install.bat** (needs internet once; downloads about 1.5 GB: PyTorch CPU, wav2vec2, Whisper, MediaPipe models).
2. Double-click **run.bat**.
3. Press **START ANALYSIS**, allow camera/microphone, and speak normally for ~15 s (calibration). Then act or talk as you like.

After install the app forces offline mode for all ML libraries. No telemetry, no uploads, no recordings
are saved; audio lives in a 12-second in-memory buffer and the camera/mic are released on STOP.
The camera stays off until you press START (set `"preview_on_launch": true` in `config.json` for a live preview at launch).

Check your hardware any time: `.venv\Scripts\python -m app.selftest`  
Run the scoring tests: `.venv\Scripts\python -m tests.test_engine`

## Suggested Questions
1. Do you like feet pics ( ͡° ͜ʖ ͡°)? 
2. Did you lie about not liking feet pics ( ͠° ͟ʖ ͡°)?
3. Good Boy/girl, is you password **Password.123**? Why??

## Models (all pretrained, none trained or fine-tuned)
| Job | Model |
|---|---|
| Face: 478 landmarks, 52 blendshapes, head pose | MediaPipe Face Landmarker |
| Body: posture, shoulders, head/torso, wrists | MediaPipe Pose Landmarker (lite) |
| Speech vs silence | Silero VAD (energy fallback if missing) |
| Vocal emotion (neutral/angry/happy/sad) | SpeechBrain `emotion-recognition-wav2vec2-IEMOCAP` (Apache-2.0) |
| Speech timing + language ID | Faster-Whisper multilingual (text is discarded, never shown or stored) |
| Pitch, loudness, pauses, rate | Librosa pYIN, NumPy, SciPy |

**Language limit:** the emotion model was trained and evaluated on English IEMOCAP. Whisper identifies the language;
if speech is not English (e.g. Hindi), vocal emotion is switched **off** and the UI says so. If language cannot be verified it is also off,
unless you set `"assume_english": true` in `config.json`. Pitch, pauses, loudness and face/body signals still work in any language.

## Exactly how the index is computed (`app/engine.py`)
1. Every 0.5 s each channel summarises its last 6 s into features:
   - **Face:** expression movement (all and while speaking), mouth movement, head speed (deg/s), gaze shifts, blink rate, smile level.
   - **Voice:** pitch median / variation / micro-variation, loudness and its variation, pause rate and length, speech ratio, syllable-rate proxy, word rate and hesitation gaps (Whisper), non-neutral emotion probability (English only).
   - **Body** (only if shoulders are visible): upper-body speed, hand speed, shoulder tilt, leaning.
2. For 15 s the engine only records each feature's median and robust spread (MAD) - your baseline. This is a statistic, not training.
3. Afterwards, `z = |x - median| / sigma`, feature score `s = clip((z - 0.5) / 3.5, 0, 1)`.
4. A feature counts at most 0.8; a channel needs 2+ features; channel score = mean.
5. Index = 100 x weighted mean of available channels (face 0.4, voice 0.4, body 0.2; missing ones are dropped and weights renormalised), then smoothed.
6. No face, no speech, noisy/clipped audio or too little data -> **INCONCLUSIVE**, never a made-up number.

Needle colours: green = close to your baseline, red = far from it. The text under the meter names the top contributing signals.

## Troubleshooting
- *No face detected:* face the camera, add front light. *Body off:* normal if only your face is in frame.
- *Voice off / noise warning:* move closer to the mic or reduce background noise.
- Optional module failed during install: connect to the internet and run install.bat again; the app works without it.
- Slow PC: set `"whisper_model": "tiny"` in `config.json`.
