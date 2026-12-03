# Manual Speech Reference

`manual_speech_reference_Test.csv` is intentionally empty apart from its header.
It is a reference annotation, not a detector output, so its intervals should be
entered only after listening to the original `Test.wav`.

Add one row per approximate speech interval with:

- `recording`: `Test.wav`
- `start_seconds`: approximate speech onset in the original recording
- `end_seconds`: approximate speech offset in the original recording
- `notes`: optional listening notes or boundary uncertainty

Keep pauses out of speech intervals. Do not copy the detector's regions or use
Allosaurus phone timestamps to create these boundaries. The evaluator reports
duration overlap, missed reference duration, and detected duration outside the
manual intervals; those measurements depend on the quality of this annotation.