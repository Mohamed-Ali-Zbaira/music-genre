# Music Genre Identification from Five-Second Clips

Project Laboratory (6 credits), Computer Science Engineering MSc, University of Pannonia.
Supervisor: Dr. Attila Magyar, Department of Electrical Engineering and Information Systems.

Goal: identify the genre (and, as a warm-up, the artist) of a music excerpt from a
five-second clip, using classical signal processing and data analysis in MATLAB, and
compare it with a ready-made AI reference.

## Team

| Student | Planned part | Status |
|---|---|---|
| Zbaira Mohamed Ali (H594PN) | Common pipeline, SVD/PCA classifier, feature-based classifiers, YAMNet reference | Implemented and evaluated on both stages |
| Sanjida Mafuza Khanom (PC9YNV) | Spectral and cepstral features with kNN/LDA/SVM | To be filled in by Sanjida |

## Current status (updated 26 November 2026)

Overall progress: about 80 %. A draft of the written report (Word) exists; the final
report (LaTeX, faculty template on Overleaf) and the Beamer presentation are not written yet.

### Done

- [x] Shared Git repository, MATLAB R2026b environment, FMA metadata and FMA-small
- [x] Warm-up stage data: 4 artists, 120 tracks, 708 five-second clips
- [x] Genre stage data: 8 genres, 160 artists, 480 tracks, 2 792 clips
- [x] Grouped, stratified 5-fold cross-validation (by track in the warm-up stage, by artist in the genre stage), with tests that no group is shared between folds
- [x] Evaluation framework: accuracy and macro-F1 (mean and std over folds), confusion matrices, validated with perfect and random predictions
- [x] SVD/PCA + LDA/kNN on both stages (raw and time-pooled log-mel spectrograms)
- [x] Spectral and cepstral features (72 values per clip) + kNN/LDA/SVM on both stages
- [x] Reference solution: YAMNet embeddings (1024 values per clip) + kNN/LDA/SVM on both stages
- [x] Experiments: leaky vs. grouped split, number of SVD modes, effect of the artist in the genre stage

### Not done yet

- [ ] Effect of the clip length (1 to 10 s) and of the clip position
- [ ] Comparison on GTZAN (with a discussion of its documented faults)
- [ ] Repeated cross-validation and paired comparisons per fold, wider SVM grid
- [ ] Final report in LaTeX (Overleaf) and Beamer presentation

## Results

Protocol: 5-fold cross-validation, grouped by track (warm-up) or by artist (genres),
the same folds for all methods. All preprocessing is fitted on the training folds only.
Values are mean ± standard deviation over the folds.

| Method | Warm-up accuracy (chance 0.25) | Warm-up macro-F1 | Genre accuracy (chance 0.125) | Genre macro-F1 |
|---|---|---|---|---|
| SVD (pooled spectrogram) + LDA | 0.776 ± 0.064 | 0.772 | 0.384 ± 0.041 | 0.376 |
| Features + kNN | 0.644 ± 0.045 | 0.616 | 0.310 ± 0.011 | 0.291 |
| Features + LDA | 0.816 ± 0.045 | 0.815 | 0.332 ± 0.049 | 0.323 |
| Features + SVM | 0.821 ± 0.027 | 0.821 | 0.368 ± 0.051 | 0.358 |
| YAMNet + kNN | 0.847 ± 0.024 | 0.841 | 0.490 ± 0.033 | 0.479 |
| YAMNet + LDA | 0.756 ± 0.021 | 0.748 | 0.451 ± 0.049 | 0.447 |
| **YAMNet + SVM** | **0.892 ± 0.030** | **0.892** | **0.560 ± 0.038** | **0.557** |

The SVD row is the best of its configurations (r = 50 modes in the warm-up stage, r = 30 in
the genre stage). Full tables are in `results/tables/` and figures in `results/figures/`.

Observations:

- The pretrained reference (YAMNet + SVM) is the best method on both stages. On genres it exceeds the best classical result by about 0.18.
- The two classical approaches (SVD and hand-crafted features) are close: the order changes between the stages and the differences are smaller than the standard deviation over the folds.
- The time-pooled spectrogram (mean and std of each mel band) is better than the raw spectrogram vector, and LDA is better than kNN on the SVD coordinates.
- Pop and Instrumental are the hardest genres. In the warm-up stage the main confusion is between Phemale (Pop) and SPCZ (Electronic).
- Leakage matters. With a split that ignores the track, the best SVD accuracy in the warm-up stage goes from 0.776 to 0.925 and kNN is inflated by up to 0.20. In the genre stage, a split that ignores the artist raises the best accuracy from 0.384 to 0.413.

Limitations: one partition of the data (seed 42); the number of SVD modes is selected on the
test folds, so the best SVD result is slightly optimistic; the SVM hyperparameters often lie
at the edge of the search grid; YAMNet was trained on external data (AudioSet).

## Repository layout

```
music-genre/
  data/         metadata reader, artist and genre track selection, clip lists (no audio in Git)
  common/       track paths, clip tables, log-mel / feature / embedding caches,
                grouped and leaky splits, evaluation, plotting
  svd/          SVD/PCA classifier (LDA, kNN) and cross-validation loop
  features/     feature-based classifiers (kNN, LDA, SVM) and cross-validation loop
  reference/    download script of the YAMNet model (the model is not in Git)
  experiments/  one script per stage and per experiment, and the tests
  results/      tables and figures (generated)
  README.md
```

## Reproducing the results

Requirements: MATLAB R2024a or newer (developed on R2026b) with the Signal Processing,
Audio, Statistics and Machine Learning, and Deep Learning Toolboxes.

1. Download `fma_metadata.zip` and `fma_small.zip` from https://github.com/mdeff/fma and extract
   them so that these paths exist (no nested duplicate folder):
   - `data/fma_metadata/tracks.csv`
   - `data/fma_small/000/000002.mp3`, `data/fma_small/001/...`, and so on
2. In MATLAB, from the repository root:

```matlab
addpath(genpath(pwd))
download_yamnet                            % YAMNet model, only needed for the reference solution

T = read_metadata();                       % parses tracks.csv, caches data/tracks_table.mat
select_warmup_artists();                   % writes data/warmup_tracks.csv (seed 42)
make_clip_table("data/warmup_tracks.csv", "data/warmup_clips.csv");

test_grouped_split                         % no track is shared between folds
test_evaluation                            % metrics on perfect and random predictions

warmup_svd                                 % SVD/PCA, warm-up stage
warmup_leaky                               % leaky vs. grouped split
genre_svd                                  % genre stage: creates the genre clip tables, SVD/PCA, artist effect
features_cv                                % features + kNN/LDA/SVM, both stages
yamnet_cv                                  % YAMNet + kNN/LDA/SVM, both stages
compare_methods                            % comparison table and figure
```

The first run of each experiment computes and caches the log-mel spectrograms, the feature
vectors or the embeddings in `results/cache/`, which takes several minutes (the genre stage and
the SVMs take the longest). Audio files, model files and caches are not committed (see
`.gitignore`). Only CC-licensed FMA audio is used.

## Conventions

- Sampling rate 22050 Hz, mono, five-second clips (YAMNet works at 16 kHz and the clips are resampled for it).
- Log-mel spectrogram: 64 bands, window 2048 samples, hop 512 samples.
- Fixed random seed `rng(42)` in every script.
- All preprocessing (mean removal, SVD, standardisation, SVM hyperparameter search) is fitted on the training fold only.
- Splits are grouped by track (warm-up stage) or by artist (genre stage) to avoid data leakage.
- Every figure and table of the report is produced by a script in this repository.

## Clip table format

`data/warmup_clips.csv` and `data/genre_clips.csv`: one row per clip.

| Column | Meaning |
|---|---|
| `clip_id` | `track_id * 100 + k`, where `k` is the clip index within the track |
| `track_id` | FMA track ID |
| `artist_id` | FMA artist ID |
| `label` | Class: artist name (warm-up stage) or genre (genre stage) |
| `offset` | Clip start in the 30 s excerpt, in seconds |

Tracks slightly shorter than 30 s give five clips instead of six, so some classes are
slightly unbalanced. Macro-F1 is reported next to accuracy for this reason.

## References

- J. N. Kutz, Data-Driven Modeling & Scientific Computation, Oxford University Press, 2013.
- S. L. Brunton, J. N. Kutz, Data-Driven Science and Engineering, 2nd ed., Cambridge University Press, 2022.
- G. Tzanetakis, P. Cook, Musical genre classification of audio signals, IEEE TSAP, 2002.
- M. Defferrard et al., FMA: A dataset for music analysis, ISMIR, 2017.
- S. Hershey et al., CNN architectures for large-scale audio classification, ICASSP, 2017.
- B. L. Sturm, The GTZAN dataset: its contents, its faults, their effects on evaluation, and future use, arXiv:1306.1461, 2013.
