% Genre stage: SVD/PCA + LDA/kNN, split grouped by artist
cd(fileparts(fileparts(mfilename("fullpath"))))   % always work from the repo root
addpath(genpath(pwd))
rng(42)
if ~isfolder("results/figures"), mkdir("results/figures"); end
if ~isfolder("results/tables"),  mkdir("results/tables");  end

compareTrackSplit = true;      % also run a split grouped by track only (artists shared)

if ~isfile("data/genre_tracks.csv"), select_genre_tracks(); end
if ~isfile("data/genre_clips.csv")
    make_clip_table("data/genre_tracks.csv", "data/genre_clips.csv", "genre");
end
C = readtable("data/genre_clips.csv");
y = string(C.label);
fprintf("%d clips, %d tracks, %d artists, %d genres\n", height(C), ...
    numel(unique(C.track_id)), numel(unique(C.artist_id)), numel(unique(y)))
M = build_logmel_cache(C, "results/cache/genre_logmel.mat");

K       = 5;
rList   = [5 10 20 30 50 80 120];
reps    = ["raw", "pool"];
methods = ["lda", "knn"];
chance  = 1/numel(unique(y));

% ---- main experiment: grouped by artist
foldA = grouped_split(C.artist_id, y, K);
fprintf("Clips whose artist also appears in other folds: %.1f %%\n", 100*shared_share(C.artist_id, foldA))
[rowsA, storeA] = run_svd_cv(M, y, foldA, rList, reps, methods);
writetable(rowsA, "results/tables/svd_genre.csv");
disp(head(sortrows(rowsA, "f1_mean", "descend"), 10))

% accuracy vs number of modes
fig = figure; hold on
for rep = reps
    for method = methods
        t = rowsA(rowsA.rep == rep & rowsA.method == method, :);
        if method == "lda", ls = "-o"; else, ls = "--s"; end
        errorbar(t.r, t.acc_mean, t.acc_std, ls, DisplayName=rep + " + " + upper(method))
    end
end
yline(chance, "--", "chance", HandleVisibility="off")
set(gca, XScale="log"); grid on
xlabel("number of modes r"); ylabel("accuracy (5-fold, grouped by artist)")
legend(Location="southeast")
exportgraphics(fig, "results/figures/svd_genre_accuracy_vs_r.pdf", ContentType="vector")

% confusion matrix of the best configuration
[~, ib] = max(rowsA.f1_mean);  best = rowsA(ib, :);
yBest = storeA.(best.rep + "_" + best.method)(:, rList == best.r);
R = evaluate_predictions(y, yBest, foldA);
plot_confusion(R, sprintf("Genres: SVD (%s) + %s, r = %d", best.rep, upper(best.method), best.r), ...
    "results/figures/svd_genre_confusion.pdf");
disp(R.perClass)

% ---- artist effect: split grouped by track only (the same artist can be in train and test)
if compareTrackSplit
    foldT = grouped_split(C.track_id, y, K);
    fprintf("Clips whose artist also appears in other folds (track split): %.1f %%\n", ...
        100*shared_share(C.artist_id, foldT))
    rowsT = run_svd_cv(M, y, foldT, rList, reps, methods);
    cmp = rowsA(:, ["rep","method","r"]);
    cmp.acc_artist_split = rowsA.acc_mean;  cmp.acc_track_split = rowsT.acc_mean;
    cmp.inflation = cmp.acc_track_split - cmp.acc_artist_split;
    writetable(cmp, "results/tables/svd_genre_artist_effect.csv");
    disp(cmp)
    [~, ia] = max(cmp.acc_artist_split);  [~, it] = max(cmp.acc_track_split);
    fprintf("Best artist split: %.3f (%s + %s, r = %d)\n", cmp.acc_artist_split(ia), cmp.rep(ia), upper(cmp.method(ia)), cmp.r(ia))
    fprintf("Best track split:  %.3f (%s + %s, r = %d)\n", cmp.acc_track_split(it), cmp.rep(it), upper(cmp.method(it)), cmp.r(it))

    fig = figure; tiledlayout(2, 2);
    for rep = reps
        for method = methods
            nexttile; hold on
            a = rowsA(rowsA.rep == rep & rowsA.method == method, :);
            t = rowsT(rowsT.rep == rep & rowsT.method == method, :);
            errorbar(a.r, a.acc_mean, a.acc_std, "-o", DisplayName="grouped by artist")
            errorbar(t.r, t.acc_mean, t.acc_std, "--s", DisplayName="grouped by track only")
            yline(chance, ":", HandleVisibility="off")
            set(gca, XScale="log"); grid on
            title(rep + " + " + upper(method)); xlabel("number of modes r"); ylabel("accuracy")
            legend(Location="southeast")
        end
    end
    exportgraphics(fig, "results/figures/svd_genre_artist_effect.pdf", ContentType="vector")
end

function s = shared_share(groupId, fold)
    % share of clips whose group also has clips in other folds (= in the training set)
    s = 0;
    for i = 1:numel(groupId)
        s = s + any(groupId(fold ~= fold(i)) == groupId(i));
    end
    s = s / numel(groupId);
end