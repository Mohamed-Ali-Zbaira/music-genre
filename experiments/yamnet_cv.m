% Reference solution: YAMNet embeddings + kNN/LDA/SVM, same protocol as the other methods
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

    E = build_yamnet_cache(C, "results/cache/" + s.name + "_yamnet.mat");
    fprintf("%d clips x %d embedding values, %d non-finite\n", size(E.X, 1), size(E.X, 2), nnz(~isfinite(E.X)))

    fold = grouped_split(group, y, K);               % same folds as the other experiments
    [rows, store] = run_feature_cv(E.X, y, group, fold, methods);
    writetable(rows, "results/tables/yamnet_" + s.name + ".csv");
    disp(rows)

    [~, ib] = max(rows.f1_mean);
    best = rows.method(ib);
    R = evaluate_predictions(y, store.(best), fold);
    plot_confusion(R, sprintf("%s: YAMNet + %s", s.name, upper(best)), ...
        "results/figures/yamnet_" + s.name + "_confusion.pdf");
    disp(R.perClass)
end