# Music Genre Identification from Five-Second Clips

Project Laboratory (6 credits), Computer Science Engineering MSc, University of Pannonia.
Supervisor: Dr. Attila Magyar, Department of Electrical Engineering and Information Systems.

Goal: identify the genre (and, as a warm-up, the artist) of a music excerpt from a
five-second clip, using classical signal processing and data analysis in MATLAB, and
compare it with a ready-made AI reference.

## Team

| Student | Planned part | Status |
|---|---|---|
| Zbaira Mohamed Ali (H594PN) | SVD/PCA "eigen-spectrogram" pipeline with LDA/kNN | Common pipeline done; SVD pipeline done on the warm-up stage, genre stage next |
| Sanjida Mafuza Khanom (PC9YNV) | Spectral and cepstral features with kNN/LDA/SVM | To be filled in by Sanjida |

The division of work above is a proposal and will be confirmed with the supervisor.
Shared work: data pipeline and clip table, grouped splits and evaluation framework,
reference AI solution (YAMNet/VGGish), final comparison, introduction and conclusions.

## Current status (updated 1 November 2026)

Overall progress: about 25 %.

### Done

- [x] Shared Git repository and folder layout
- [x] MATLAB R2026b with Signal Processing, Audio, Statistics and Machine Learning, and Deep Learning Toolboxes
- [x] FMA metadata downloaded, `tracks.csv` parsed (`data/read_metadata.m`)
- [x] FMA-small downloaded (8000 tracks, 30 s each, 8 genres); fma_small is sufficient, fma_medium is not needed
- [x] Warm-up artists selected: Kellee Maize (Hip-Hop), Derek Clegg (Folk), Phemale (Pop), SPCZ (Electronic), 30 random tracks each (`data/warmup_tracks.csv`, seed 42)
- [x] Clip table for the warm-up stage: 120 tracks, 708 five-second clips (`data/warmup_clips.csv`)
- [x] Grouped, stratified split by track (`common/grouped_split.m`), with a test that no track is shared between folds
- [x] Evaluation framework: accuracy and macro-F1 (mean and std over folds), confusion matrix (`common/evaluate_predictions.m`, `common/plot_confusion.m`), checked with perfect and random predictions
- [x] SVD/PCA + LDA/kNN on the warm-up stage, comparing the raw log-mel spectrogram with a time-pooled version (mean and std per mel band)

### Next

- [ ] Grouped split by artist and the genre stage on FMA-small (at least 6 genres)
- [ ] Features + kNN/LDA/SVM (Sanjida)
- [ ] Reference AI solution (YAMNet/VGGish embeddings + SVM/LDA)
- [ ] Experiments: leaky vs. grouped split, number of SVD modes, clip length (1 to 10 s), clip position, GTZAN comparison
- [ ] Report (LaTeX, Overleaf) and Beamer presentation

### Schedule

| Week | Milestone | State |
|---|---|---|
| 1 | Repository, MATLAB set-up, data download, first spectrograms | Done |
| 2 | Clip table, grouped splits, evaluation framework, artist selection | Done |
| 3-4 | First working version of each method on band identification | SVD/PCA done; features and reference AI not started |
| 5 | All methods on genre identification | Not started |
| 6 | Tuning and additional experiments | Not started |
| 7 | Final results, report draft on Overleaf | Not started |
| 8 | Report finished, presentation rehearsed | Not started |

## Results so far (warm-up stage, 4 artists)

Protocol: 5-fold cross-validation, grouped by track, chance level 25 %.
All preprocessing (mean removal, SVD) is fitted on the training folds only.

| Method | Accuracy | Macro-F1 |
|---|---|---|
| SVD on pooled spectrogram + LDA, r = 50 | 0.776 +- 0.064 | 0.772 +- 0.069 |
| SVD on raw spectrogram + LDA, r = 120 | 0.689 +- 0.044 | 0.685 +- 0.048 |

Observations:

- The pooled representation (mean and std of each mel band over time) is better than the raw spectrogram vector, which is not shift-invariant in time.
- LDA is better than kNN for both representations.
- With pooled features the accuracy reaches a plateau of about 0.75 to 0.78 from about r = 10 modes, so the best r is not sharply defined (the std over folds is 0.02 to 0.07).
- The largest confusion is Phemale (Pop) predicted as SPCZ (Electronic).
- The best r was chosen on the same folds used for evaluation, so the best numbers are slightly optimistic.

The full table is in `results/tables/svd_warmup.csv` and the figures are in `results/figures/`.

## Repository layout

```
music-genre/
  data/         metadata reader, artist selection, clip lists (no audio in Git)
  common/       clip table, clip loading, log-mel cache, grouped splits, evaluation, plotting
  svd/          SVD/PCA + LDA/kNN classifier
  features/     spectral/cepstral features + kNN/LDA/SVM pipeline
  reference/    pretrained-network pipeline
  experiments/  one script per stage and per experiment
  results/      tables and figures (generated)
  README.md
```

## Reproducing the results

Requirements: MATLAB R2024a or newer (developed on R2026b) with Signal Processing,
Audio, Statistics and Machine Learning, and Deep Learning Toolboxes (the last one only
for the reference solution).

1. Download `fma_metadata.zip` and `fma_small.zip` from https://github.com/mdeff/fma.
2. Extract so that the following paths exist (no nested duplicate folder):
   - `data/fma_metadata/tracks.csv`
   - `data/fma_small/000/000002.mp3`, `data/fma_small/001/...`, and so on
3. In MATLAB, from the repository root:

```matlab
addpath(genpath(pwd))

T = read_metadata();                       % parses tracks.csv, caches data/tracks_table.mat
select_warmup_artists();                   % writes data/warmup_tracks.csv (seed 42)
C = make_clip_table("data/warmup_tracks.csv", "data/warmup_clips.csv");

test_grouped_split                         % checks that no track is shared between folds
test_evaluation                            % checks the metrics on perfect and random predictions
warmup_svd                                 % SVD/PCA + LDA/kNN, writes results/tables and results/figures
```

The first run of `warmup_svd` computes the log-mel spectrograms of all clips and caches
them in `results/cache/` (a few minutes). Audio files and `.mat` caches are not committed
(see `.gitignore`). Only CC-licensed FMA audio is used.

## Conventions

- Sampling rate 22050 Hz, mono, five-second clips.
- Log-mel spectrogram: 64 bands, window 2048 samples, hop 512 samples.
- Fixed random seed `rng(42)` in every script.
- All preprocessing (standardisation, SVD, feature selection) is fitted on the training fold only.
- Splits are grouped by track (band stage) and by artist (genre stage) to avoid data leakage.
- Every figure in the report is produced by a script in this repository.

## Clip table format

`data/warmup_clips.csv`: one row per clip.

| Column | Meaning |
|---|---|
| `clip_id` | `track_id * 100 + k`, where `k` is the clip index within the track |
| `track_id` | FMA track ID |
| `artist_id` | FMA artist ID |
| `label` | Artist name (warm-up stage) |
| `offset` | Clip start in the 30 s excerpt, in seconds |

Note: some tracks are shorter than 30 s, so Derek Clegg has 168 clips instead of 180.
Macro-F1 is reported next to accuracy because of this small imbalance.

## References

- J. N. Kutz, Data-Driven Modeling & Scientific Computation, Oxford University Press, 2013.
- G. Tzanetakis, P. Cook, Musical genre classification of audio signals, IEEE TSAP, 2002.
- M. Defferrard et al., FMA: A dataset for music analysis, ISMIR, 2017.
- B. L. Sturm, The GTZAN dataset: its contents, its faults, their effects on evaluation, and future use, arXiv:1306.1461, 2013.