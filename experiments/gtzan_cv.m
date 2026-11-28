% GTZAN: 10 genres, 100 tracks each, five-second clips, 5-fold CV grouped by track
% (GTZAN has no artist labels, so an artist-grouped split is impossible).
cd(fileparts(fileparts(mfilename("fullpath"))))   % always work from the repo root
addpath(genpath(pwd))
rng(42)
if ~isfolder("results/figures"), mkdir("results/figures"); end
if ~isfolder("results/tables"),  mkdir("results/tables");  end

if ~isfile("data/gtzan_clips.csv"), prepare_gtzan(); end
C = readtable("data/gtzan_clips.csv");
y = string(C.label);
fprintf("%d clips, %d tracks, %d genres\n", height(C), numel(unique(C.track_id)), numel(unique(y)))

K = 5;
fold = grouped_split(C.track_id, y, K);

M = build_logmel_cache(C,   "results/cache/gtzan_logmel.mat");
F = build_feature_cache(C,  "results/cache/gtzan_features.mat");
E = build_yamnet_cache(C,   "results/cache/gtzan_yamnet.mat");

methods = ["knn", "lda", "svmfixed"];            % SVM: C = 1, KernelScale = 2*sqrt(d), no tuning
[rS, ~]   = run_svd_cv(M, y, fold, [10 20 30 50 80], "pool", "lda");
[~, ib]   = max(rS.f1_mean);  s = rS(ib, :);
[rF, ~]   = run_feature_cv(F.X, y, C.track_id, fold, methods);
[rY, stY] = run_feature_cv(E.X, y, C.track_id, fold, methods);

meth = replace(upper(string(rF.method)), "SVMFIXED", "SVM");
name = [string(sprintf("SVD (pooled + LDA, r=%d)", s.r)); "Features + " + meth; "YAMNet + " + meth];
acc  = [s.acc_mean; rF.acc_mean; rY.acc_mean];
sd   = [s.acc_std;  rF.acc_std;  rY.acc_std];
f1   = [s.f1_mean;  rF.f1_mean;  rY.f1_mean];
T = table(name, acc, sd, f1, VariableNames=["method","accuracy","acc_std","macro_f1"]);
writetable(T, "results/tables/gtzan.csv");
fprintf("\nGTZAN (chance %.2f)\n", 1/numel(unique(y))); disp(T)

R = evaluate_predictions(y, stY.svmfixed, fold);
plot_confusion(R, "GTZAN: YAMNet + SVM", "results/figures/gtzan_confusion.pdf");
disp(R.perClass)