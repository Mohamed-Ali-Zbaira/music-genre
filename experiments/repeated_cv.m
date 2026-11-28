% Repeated grouped cross-validation (5 fold assignments x 5 folds) with paired comparisons
cd(fileparts(fileparts(mfilename("fullpath"))))   % always work from the repo root
addpath(genpath(pwd))
if ~isfolder("results/figures"), mkdir("results/figures"); end
if ~isfolder("results/tables"),  mkdir("results/tables");  end

K = 5;
seeds = [42 1 2 3 4];                      % one fold assignment per seed
cfg = [ struct("name","warmup","clips","data/warmup_clips.csv","group","track_id", "r",50,"chance",1/4), ...
        struct("name","genre", "clips","data/genre_clips.csv", "group","artist_id","r",30,"chance",1/8), ...
        struct("name","gtzan", "clips","data/gtzan_clips.csv", "group","track_id", "r",80,"chance",1/10) ];
names = ["SVD (pooled + LDA)", "Features + SVM", "YAMNet + SVM"];
pl = [1 2; 3 2; 3 1];                      % pairs: SVD-Features, YAMNet-Features, YAMNet-SVD
pn = ["SVD - Features", "YAMNet - Features", "YAMNet - SVD"];
summary = table();  pairs = table();  fig = figure; tiledlayout(1, 3);

for s = cfg
    fprintf("\n===== %s =====\n", s.name)
    C = readtable(s.clips);  y = string(C.label);  group = C.(s.group);
    M = build_logmel_cache(C,  "results/cache/" + s.name + "_logmel.mat");
    F = build_feature_cache(C, "results/cache/" + s.name + "_features.mat");
    E = build_yamnet_cache(C,  "results/cache/" + s.name + "_yamnet.mat");

    acc = zeros(K * numel(seeds), 3);      % accuracy of each test fold and method
    for k = 1:numel(seeds)
        fold = grouped_split(group, y, K, seeds(k));
        [~, st1] = run_svd_cv(struct("pool", M.pool), y, fold, s.r, "pool", "lda");
        [~, st2] = run_feature_cv(F.X, y, group, fold, "svmfixed");
        [~, st3] = run_feature_cv(E.X, y, group, fold, "svmfixed");
        idx = (k-1)*K + (1:K);
        acc(idx, 1) = foldacc(y, st1.pool_lda, fold);
        acc(idx, 2) = foldacc(y, st2.svmfixed, fold);
        acc(idx, 3) = foldacc(y, st3.svmfixed, fold);
    end
    fprintf("Check, seed 42 only: SVD %.3f | Features %.3f | YAMNet %.3f\n", mean(acc(1:K, :)))

    for m = 1:3
        summary = [summary; table(string(s.name), names(m), mean(acc(:, m)), std(acc(:, m)), ...
            VariableNames=["stage","method","acc_mean","acc_std_folds"])]; %#ok<AGROW>
    end
    for p = 1:3
        d = acc(:, pl(p, 1)) - acc(:, pl(p, 2));
        pairs = [pairs; table(string(s.name), pn(p), mean(d), std(d), min(d), max(d), sum(d > 0), numel(d), ...
            VariableNames=["stage","pair","mean_diff","std_diff","min_diff","max_diff","folds_first_better","n_folds"])]; %#ok<AGROW>
    end

    nexttile; boxplot(acc, Labels=["SVD", "Features", "YAMNet"]); hold on
    yline(s.chance, "--"); grid on
    title(s.name); ylabel("accuracy per test fold")
end
writetable(summary, "results/tables/repeated_cv_summary.csv");
writetable(pairs,   "results/tables/repeated_cv_pairs.csv");
exportgraphics(fig, "results/figures/repeated_cv.pdf", ContentType="vector");
disp(summary); disp(pairs)

function a = foldacc(y, yPred, fold)
    R = evaluate_predictions(y, yPred(:, 1), fold);
    a = R.accuracy_folds;
end