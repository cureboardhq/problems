# Notes

What this does: Baseline: find the heartbeats, describe how regular they are (RR intervals) and how the signal looks, then a gradient-boosted tree model. AF shows as an irregularly irregular rhythm.

Score when the problem opened: F1 0.776.

Ideas left for the next person:
- Beat-shape features: average the beats of a recording and describe the template (P wave present or not).
- A convolutional network on the raw signal, or on a spectrogram.
- The Noisy class is small: class weights or a separate noise detector.
