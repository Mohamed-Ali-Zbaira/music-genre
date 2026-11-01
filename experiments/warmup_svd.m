% Warm-up stage (band identification): SVD/PCA + LDA/kNN
cd(fileparts(fileparts(mfilename("fullpath"))))   % always work from the repo root
addpath(genpath(pwd))
rng(42)
if ~isfolder("results/figures"), mkdir("results/figures"); end
if ~isfolder("results/tables"),  mkdir("results/tables");  end

C = readtable("data/warmup_clips.csv");
y = string(C.label);
M = build_logmel_cache(C, "results/cache/warmup_logmel.mat");

K       = 5;
fold    = grouped_split(C.track_id, y, K);      % grouped by track
rList   = [2 3 5 8 10 15 20 30 50 80 120];
reps    = ["raw", "pool"];                      % full spectrogram vs time-pooled
methods = ["lda", "knn"];

rows  = table();
store = struct();
for rep = reps
    A = M.(rep);
    for method = methods
        yPred = strings(height(C), numel(rList));
        for k = 1:K
            te = fold == k;  tr = ~te;
            yPred(te, :) = svd_classify(A(:, tr), y(tr), A(:, te), rList, method);
        end
        for j = 1:numel(rList)
            R = evaluate_predictions(y, yPred(:, j), fold);
            rows = [rows; table(rep, method, rList(j), ...
                R.accuracy_mean, R.accuracy_std, R.macroF1_mean, R.macroF1_std, ...
                VariableNames=["rep","method","r","acc_mean","acc_std","f1_mean","f1_std"])]; %#ok<AGROW>
        end
        store.(rep + "_" + method) = yPred;
        fprintf("done: %s + %s\n", rep, method)
    end
end
writetable(rows, "results/tables/svd_warmup.csv");
disp(head(sortrows(rows, "f1_mean", "descend"), 10))

% ---- Figure 1: accuracy vs number of modes
fig = figure; hold on
for rep = reps
    for method = methods
        t = rows(rows.rep == rep & rows.method == method, :);
        if method == "lda", ls = "-o"; else, ls = "--s"; end
        errorbar(t.r, t.acc_mean, t.acc_std, ls, DisplayName=rep + " + " + upper(method))
    end
end
yline(1/numel(unique(y)), "--", "chance", HandleVisibility="off")
set(gca, XScale="log"); grid on
xlim([1.5 150]); ylim([0.2 0.9])
xlabel("number of modes r"); ylabel("accuracy (5-fold, grouped by track)")
legend(Location="southeast")
exportgraphics(fig, "results/figures/svd_warmup_accuracy_vs_r.pdf", ContentType="vector")

% ---- Figure 2: singular values (exploration on all clips, labels not used)
A  = double(M.raw);
[U, S, ~] = svd(A - mean(A, 2), "econ");
s  = diag(S);
fig = figure; tiledlayout(1, 2);
nexttile; semilogy(s(1:end-1), ".-"); grid on
xlabel("mode"); ylabel("singular value")
nexttile; plot(cumsum(s.^2)/sum(s.^2), "-"); grid on; ylim([0 1])
xlabel("mode"); ylabel("cumulative energy")
exportgraphics(fig, "results/figures/svd_warmup_singular_values.pdf", ContentType="vector")

% ---- Figure 3: the first four eigen-spectrograms
fs = 22050;
fig = figure; tiledlayout(2, 2);
for i = 1:4
    nexttile
    imagesc((0:M.nFrames-1)*512/fs, 1:M.nBands, reshape(U(:, i), M.nBands, M.nFrames))
    axis xy; colorbar; title("mode " + i)
    xlabel("time (s)"); ylabel("mel band")
end
exportgraphics(fig, "results/figures/svd_warmup_modes.pdf", ContentType="vector")

% ---- Figure 4: confusion matrix of the best configuration
[~, ib] = max(rows.f1_mean);  best = rows(ib, :);
yBest = store.(best.rep + "_" + best.method)(:, rList == best.r);
R = evaluate_predictions(y, yBest, fold);
plot_confusion(R, sprintf("SVD (%s) + %s, r = %d", best.rep, upper(best.method), best.r), ...
    "results/figures/svd_warmup_confusion.pdf");

% ---- Paired comparison per fold: pool+LDA vs raw+LDA
for r0 = [10 50]
    j  = find(rList == r0);
    Ra = evaluate_predictions(y, store.pool_lda(:, j), fold);
    Rb = evaluate_predictions(y, store.raw_lda(:, j), fold);
    d  = Ra.accuracy_folds - Rb.accuracy_folds;
    fprintf("pool+LDA minus raw+LDA (r=%d): %.3f +- %.3f, better in %d of %d folds\n", ...
        r0, mean(d), std(d), sum(d > 0), numel(d));
end