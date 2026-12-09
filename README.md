# Robust Voice Activity Detection for Distant and Noisy Speech

**A Comparative Study of Classical and Neural Methods on the VOiCES Corpus**

**Student:** Abdulameer Farhan Aljmmali  
**Student ID:** 404131110  
**Course:** Speech and Audio Processing

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/amiralgmaly-glitch/vad-voices-research/blob/main/VAD_VOiCES_Comparison_Abdulameer_Aljmmali.ipynb)

## Overview

Voice Activity Detection (VAD) decides, frame by frame, whether a recording contains speech. Most VAD methods are tuned for close-talk audio. When the microphone is across the room, reverberation and background noise make the task harder. This project compares five VAD systems on distant, noisy speech from the VOiCES corpus:

| # | System | Type | Setting used |
|---|--------|------|--------------|
| 1 | Energy detector | Classical, adaptive threshold on log energy | threshold α = 0.2, tuned on training speakers |
| 2 | WebRTC VAD | Classical, GMM-based | aggressiveness mode 2, tuned on training speakers |
| 3 | Silero VAD | Pre-trained neural model | probability threshold 0.5 |
| 4 | MFCC + gradient boosting | Trained on VOiCES | 13 MFCC + Δ + ΔΔ + log energy, ±2 frames of context (200 features) |
| 5 | Spectrogram CNN | Trained on VOiCES | 40-band log-mel patches of 15 frames (450 ms), 2 conv layers, 5 epochs |

All outputs are smoothed with the same 150 ms median filter.

## Data

A balanced subset of the VOiCES devkit (16 kHz release) is streamed from the public AWS bucket `lab41openaudiocorpus`:

- **Rooms:** rm1, rm2
- **Distractors:** none, babble, music, television
- **Microphones:** mc01 (near) and mc05 (across the room). The third studio microphone on that line, mc03, is not in the devkit.
- **Size:** 8 recordings per room × distractor × microphone cell → **128 recordings from 55 speakers**

The recordings are split by speaker, so no speaker appears in both sets:

| Split | Speakers | Recordings |
|-------|----------|------------|
| Train | 38 | 88 |
| Test | 17 | 40 |

## Evaluation setup

- **Frames:** 30 ms (480 samples), no overlap.
- **Reference labels:** an energy detector is run on the clean LibriSpeech source. The labels are then shifted onto each distant recording using the delay found by cross-correlation (median delay ≈ 12 ms). About 77 % of reference frames are speech.
- **Distractor speech:** in the babble and television conditions, frames where only the distractor is talking count as non-speech.
- **Metrics:** frame-level precision, recall and F1 (speech = positive class), computed on the test speakers only.
- **Tuning:** the energy threshold and WebRTC mode are chosen by F1 on the training speakers. The two trained models are fitted on the training speakers.

## Results

**Overall (test speakers)**

| System | Precision | Recall | F1 |
|--------|-----------|--------|----|
| Energy | 0.922 | 0.972 | 0.946 |
| WebRTC VAD (mode 2) | 0.874 | 0.981 | 0.924 |
| Silero VAD | 0.911 | 0.978 | 0.944 |
| MFCC + boosting | 0.914 | 0.984 | 0.948 |
| **Spectrogram CNN** | **0.931** | 0.977 | **0.953** |

**F1 by distractor**

| System | None | Babble | Music | Television |
|--------|------|--------|-------|------------|
| Energy | 0.932 | 0.950 | 0.964 | 0.947 |
| WebRTC VAD | 0.914 | 0.925 | 0.946 | 0.922 |
| Silero VAD | 0.925 | 0.939 | 0.955 | 0.956 |
| MFCC + boosting | 0.932 | 0.938 | 0.953 | 0.963 |
| Spectrogram CNN | 0.928 | 0.955 | 0.961 | 0.967 |

**F1 by microphone distance and room**

| System | Near (mc01) | Across room (mc05) | Room 1 | Room 2 |
|--------|-------------|--------------------|--------|--------|
| Energy | 0.950 | 0.943 | 0.942 | 0.951 |
| WebRTC VAD | 0.928 | 0.921 | 0.923 | 0.926 |
| Silero VAD | 0.947 | 0.941 | 0.936 | 0.951 |
| MFCC + boosting | 0.956 | 0.939 | 0.934 | 0.960 |
| Spectrogram CNN | 0.957 | 0.950 | 0.941 | 0.965 |

**Key findings**

- The spectrogram CNN has the best overall F1 (0.953), mainly because it has the highest precision. It is also best under babble and television.
- WebRTC VAD scores lowest (0.924). Its recall is high, but its precision (0.874) shows that it often marks noise as speech.
- The simple energy detector is about as good as Silero VAD (0.946 vs 0.944). This is partly because the reference labels also come from an energy detector, which favours systems that behave like one.
- Moving the microphone across the room lowers F1 by only 0.006–0.017. The trained MFCC model drops the most.
- All five systems fall within 0.03 F1 of each other, and the test set has only 17 speakers. Small differences between systems should not be read as significant.

## How to run

1. Open the notebook in Google Colab with the badge above.
2. Optional: choose **Runtime → Change runtime type → T4 GPU**. A GPU only speeds up the CNN.
3. Choose **Runtime → Run all**.

Notes:

- The notebook mounts **Google Drive** and keeps the data and cached predictions in `MyDrive/voices_vad`, so a disconnected session can resume. Set `USE_DRIVE = False` in Section 2 to work in temporary Colab storage instead.
- The devkit is a single 27.5 GB archive. The notebook streams it and stops as soon as the subset is complete, so it does not save the whole archive.
- Each system's predictions are cached. To re-run a system from scratch, delete its `.pkl` file in `voices_vad/cache`.
- Increase `PER_CELL` in Section 1 to use more recordings (the download takes longer).

Results are written to `results/`: `table3_overall.csv`, `table4_distractor.csv`, `table5_distance.csv`, `table6_room.csv`, `fig1_distractor.png` and `fig2_distance.png`.

## Repository structure

```
.
├── VAD_VOiCES_Comparison_Abdulameer_Aljmmali.ipynb   # full pipeline: data, labels, five systems, evaluation
├── VAD_VOiCES_Code_Abdulameer_Aljmmali.ipynb         # code notebook
├── VAD_VOiCES_Paper_Abdulameer_Aljmmali.pdf          # research paper
├── VAD_VOiCES_Presentation_Abdulameer_Aljmmali.pptx  # presentation slides
├── requirements.txt                                   # Python dependencies for running outside Colab
└── README.md
```

The full write-up is in the [paper](VAD_VOiCES_Paper_Abdulameer_Aljmmali.pdf) and the [presentation](VAD_VOiCES_Presentation_Abdulameer_Aljmmali.pptx).

## Requirements

Python 3 with numpy, pandas, scipy, matplotlib, soundfile, librosa, scikit-learn, PyTorch, webrtcvad (`webrtcvad-wheels`) and silero-vad. On Colab, the first cell installs what is missing without replacing Colab's own PyTorch. For a local install, use `requirements.txt`.

## Dataset and citation

This project uses the VOiCES corpus, released under the Creative Commons Attribution 4.0 (CC BY 4.0) licence.

> C. Richey et al., "Voices Obscured in Complex Environmental Settings (VOiCES) corpus," *Proc. Interspeech*, 2018.

## License

The code in this repository is released under the MIT License. Copyright (c) 2026 Abdulameer Farhan Aljmmali.
