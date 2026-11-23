% Feature-based classification (kNN, LDA, SVM): warm-up and genre stages
cd(fileparts(fileparts(mfilename("fullpath"))))   % always work from the repo root
addpath(genpath(pwd))
rng(42)
if ~isfolder("results/figures"), mkdir("results/figures"); end
if ~isfolder("results/tables"),  mkdir("results/tables");  end

K = 5;
methods = ["knn", "lda", "svm"];
cfg = [ struct("name", "warmup", "clips", "data/warmup_clips.csv", "group", "track_id"), ...
        struct("name", "genre",  "clips", "data/genre_clips.csv",  "group", "artist_id") ];

for s = cfg
    fprintf("\n===== %s =====\n", s.name)
    C = readtable(s.clips);
    y = string(C.label);
    group = C.(s.group);

    F = build_feature_cache(C, "results/cache/" + s.name + "_features.mat");
    fprintf("%d clips x %d features, %d non-finite, %d constant features\n", ...
        size(F.X, 1), size(F.X, 2), nnz(~isfinite(F.X)), nnz(std(F.X, 0, 1) == 0))

    fold = grouped_split(group, y, K);               % same folds as the SVD experiments
    fprintf("Clips whose group also appears in other folds: 0 expected -> %.1f %%\n", ...
        100 * mean(arrayfun(@(i) any(group(fold ~= fold(i)) == group(i)), (1:numel(y))')))

    [rows, store] = run_feature_cv(F.X, y, group, fold, methods);
    writetable(rows, "results/tables/features_" + s.name + ".csv");
    disp(rows)

    [~, ib] = max(rows.f1_mean);
    best = rows.method(ib);
    R = evaluate_predictions(y, store.(best), fold);
    plot_confusion(R, sprintf("%s: features + %s", s.name, upper(best)), ...
        "results/figures/features_" + s.name + "_confusion.pdf");
    disp(R.perClass)
end