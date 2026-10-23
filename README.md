# Music Genre Identification from Five-Second Clips

Project Laboratory (6 credits), Computer Science Engineering MSc, University of Pannonia.
Supervisor: Dr. Attila Magyar, Department of Electrical Engineering and Information Systems.

Goal: identify the genre (and, as a warm-up, the artist) of a music excerpt from a
five-second clip, using classical signal processing and data analysis in MATLAB, and
compare it with a ready-made AI reference.

## Team

| Student | Planned part | Status |
|---|---|---|
| Zbaira Mohamed Ali (H594PN) | SVD/PCA "eigen-spectrogram" pipeline with LDA/kNN | Common pipeline done, own method not started |
| Sanjida Mafuza Khanom (PC9YNV) | Spectral and cepstral features with kNN/LDA/SVM | To be filled in by Sanjida |

The division of work above is a proposal and will be confirmed with the supervisor.
Shared work: data pipeline and clip table, grouped splits and evaluation framework,
reference AI solution (YAMNet/VGGish), final comparison, introduction and conclusions.

## Current status (updated 23 October 2026, week 2 of 8)

Overall progress: about 10 %. We are on schedule for the week 2 milestone.

### Done

- [x] Shared Git repository and folder layout
- [x] MATLAB R2026b with Signal Processing, Audio, Statistics and Machine Learning, and Deep Learning Toolboxes
- [x] FMA metadata downloaded, `tracks.csv` parsed (`data/read_metadata.m`)
- [x] FMA-small downloaded (8000 tracks, 30 s each, 8 genres); fma_small is sufficient, fma_medium is not needed
- [x] Warm-up artists selected: Kellee Maize (Hip-Hop), Derek Clegg (Folk), Phemale (Pop), SPCZ (Electronic), 30 random tracks each (`data/warmup_tracks.csv`, seed 42)
- [x] First clip loaded, spectrogram plotted and checked by listening
- [x] Clip table for the warm-up stage: 120 tracks, 708 five-second clips (`data/warmup_clips.csv`)

### In progress / next

- [ ] Grouped split by track (band stage) and by artist (genre stage), `common/grouped_split.m`
- [ ] Evaluation framework: accuracy, confusion matrix, macro-F1, mean and std over folds
- [ ] SVD/PCA + LDA/kNN on the warm-up stage
- [ ] Features + kNN/LDA/SVM on the warm-up stage
- [ ] Reference AI solution (YAMNet/VGGish embeddings + SVM/LDA)
- [ ] Genre stage on FMA-small (at least 6 genres)
- [ ] Experiments: number of SVD modes, clip length (1 to 10 s), clip position, leaky vs. grouped split, GTZAN comparison
- [ ] Report (LaTeX, Overleaf) and Beamer presentation

### Schedule

| Week | Milestone | State |
|---|---|---|
| 1 | Repository, MATLAB set-up, data download, first spectrograms | Done |
| 2 | Clip table, grouped splits, evaluation framework, artist selection | In progress (clip table and artist selection done) |
| 3-4 | First working version of each method on band identification | Not started |
| 5 | All methods on genre identification | Not started |
| 6 | Tuning and additional experiments | Not started |
| 7 | Final results, report draft on Overleaf | Not started |
| 8 | Report finished, presentation rehearsed | Not started |

## Repository layout

```
music-genre/
  data/         metadata reader, artist selection, clip lists (no audio in Git)
  common/       clip table, clip loading, grouped splits, evaluation, plotting
  svd/          SVD/PCA + LDA/kNN pipeline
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
rng(42)

T = read_metadata();                       % parses tracks.csv, caches data/tracks_table.mat
select_warmup_artists();                   % writes data/warmup_tracks.csv
C = make_clip_table("data/warmup_tracks.csv", "data/warmup_clips.csv");
x = load_clip(C.track_id(1), C.offset(1)); % 5 s, 22050 Hz, mono
```

Audio files and `.mat` caches are not committed (see `.gitignore`). Only CC-licensed FMA
audio is used.

## Conventions

- Sampling rate 22050 Hz, mono, five-second clips.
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
