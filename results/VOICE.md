# Voice evaluation (spoken test pairs)

40 test pairs spoken with macOS text-to-speech (say), 16 kHz and transcribed with `openai/whisper-small.en`. All values survived transcription in 67.5% of pairs.

| Method | Mismatch recall | Alert precision |
|---|---|---|
| Deterministic rules | 75.0% | 62.5% |
| TF-IDF + Logistic Regression | 80.0% | 51.6% |
| DistilBERT + rule verification | 100.0% | 69.0% |
