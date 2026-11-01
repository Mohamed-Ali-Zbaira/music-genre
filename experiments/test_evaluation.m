cd(fileparts(fileparts(mfilename("fullpath"))))   % always work from the repo root
addpath(genpath(pwd))
rng(42)
C = readtable("data/warmup_clips.csv");
y = string(C.label);
fold = grouped_split(C.track_id, y, 5);
classes = unique(y);

% Test 1: perfect predictions -> accuracy 1 and macro-F1 1
R = evaluate_predictions(y, y, fold);
assert(abs(R.accuracy_mean - 1) < 1e-12 && abs(R.macroF1_mean - 1) < 1e-12)
disp("OK: perfect predictions give 1")

% Test 2: random predictions -> about 0.25 for 4 classes
yRand = classes(randi(numel(classes), height(C), 1));
R = evaluate_predictions(y, yRand, fold);
fprintf("Random: accuracy %.3f +- %.3f, macro-F1 %.3f +- %.3f (expected ~0.25)\n", ...
    R.accuracy_mean, R.accuracy_std, R.macroF1_mean, R.macroF1_std)
disp(R.perClass)

plot_confusion(R, "Random baseline (sanity check)", "results/figures/test_random_confusion.pdf");