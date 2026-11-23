% Leaky vs grouped split on the warm-up stage (SVD/PCA + LDA/kNN)
cd(fileparts(fileparts(mfilename("fullpath"))))   % always work from the repo root
addpath(genpath(pwd))
rng(42)
if ~isfolder("results/figures"), mkdir("results/figures"); end
if ~isfolder("results/tables"),  mkdir("results/tables");  end

C = readtable("data/warmup_clips.csv");
y = string(C.label);
M = build_logmel_cache(C, "results/cache/warmup_logmel.mat");

K       = 5;
rList   = [5 10 20 50 120];
reps    = ["raw", "pool"];
methods = ["lda", "knn"];

foldG = grouped_split(C.track_id, y, K);   % correct: a track stays in one fold
foldL = leaky_split(y, K);                 % leaky: clips of a track spread over folds

% Proof of the leakage: share of clips whose track also has clips in the other folds
fprintf("Clips whose track also appears in the training folds: grouped %.1f %%, leaky %.1f %%\n", ...
    100*leaky_share(C.track_id, foldG), 100*leaky_share(C.track_id, foldL))

rowsG = run_svd_cv(M, y, foldG, rList, reps, methods);
rowsL = run_svd_cv(M, y, foldL, rList, reps, methods);

cmp = rowsG(:, ["rep","method","r"]);
cmp.acc_grouped = rowsG.acc_mean;   cmp.acc_leaky = rowsL.acc_mean;
cmp.inflation   = cmp.acc_leaky - cmp.acc_grouped;
cmp.f1_grouped  = rowsG.f1_mean;    cmp.f1_leaky  = rowsL.f1_mean;
writetable(cmp, "results/tables/leaky_vs_grouped.csv");
disp(cmp)

[~, ig] = max(cmp.acc_grouped);  [~, il] = max(cmp.acc_leaky);
fprintf("Best grouped: %.3f (%s + %s, r = %d)\n", cmp.acc_grouped(ig), cmp.rep(ig), upper(cmp.method(ig)), cmp.r(ig))
fprintf("Best leaky:   %.3f (%s + %s, r = %d)\n", cmp.acc_leaky(il),   cmp.rep(il), upper(cmp.method(il)), cmp.r(il))

% ---- Figure: grouped vs leaky for the four combinations
fig = figure; tiledlayout(2, 2);
for rep = reps
    for method = methods
        nexttile; hold on
        g = rowsG(rowsG.rep == rep & rowsG.method == method, :);
        l = rowsL(rowsL.rep == rep & rowsL.method == method, :);
        errorbar(g.r, g.acc_mean, g.acc_std, "-o", DisplayName="grouped by track")
        errorbar(l.r, l.acc_mean, l.acc_std, "--s", DisplayName="leaky (random clips)")
        yline(1/numel(unique(y)), ":", HandleVisibility="off")
        set(gca, XScale="log"); grid on; ylim([0.2 1.02])
        title(rep + " + " + upper(method))
        xlabel("number of modes r"); ylabel("accuracy")
        legend(Location="southeast")
    end
end
exportgraphics(fig, "results/figures/leaky_vs_grouped.pdf", ContentType="vector")

function s = leaky_share(trackId, fold)
    % share of clips whose track also has clips in other folds (= in the training set)
    n = numel(trackId);  s = 0;
    for i = 1:n
        s = s + any(trackId(fold ~= fold(i)) == trackId(i));
    end
    s = s / n;
end