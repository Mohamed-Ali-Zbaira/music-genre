% Effect of the clip length and of the clip position (genre stage)
cd(fileparts(fileparts(mfilename("fullpath"))))   % always work from the repo root
addpath(genpath(pwd))
rng(42)
if ~isfolder("results/figures"), mkdir("results/figures"); end
if ~isfolder("results/tables"),  mkdir("results/tables");  end

lengths = [1 2 3 5 10];          % clip lengths (s), cut at the offsets 0, 5, ..., 25 s
K = 5;
C0 = readtable("data/genre_clips.csv");
y0 = string(C0.label);
fold0 = grouped_split(C0.artist_id, y0, K);        % same folds as the other genre experiments
[ua, ia] = unique(C0.artist_id);
artistFold = fold0(ia);
chance = 1/numel(unique(y0));

names = ["SVD (pooled + LDA, r=30)", "Features + SVM", "YAMNet + SVM"];
rows = table();  pred5 = struct();
for L = lengths
    fprintf("\n===== clip length %g s =====\n", L)
    Z = build_length_cache(C0, L, sprintf("results/cache/genre_len%g.mat", L));
    keep = Z.valid;
    C = C0(keep, :);  y = string(C.label);
    [~, loc] = ismember(C.artist_id, ua);
    fold = artistFold(loc);
    fprintf("%d clips of %g s from %d tracks\n", height(C), L, numel(unique(C.track_id)))

    [rS, stS] = run_svd_cv(struct("pool", Z.pool(:, keep)), y, fold, 30, "pool", "lda");
    [rF, stF] = run_feature_cv(Z.X(keep, :), y, C.artist_id, fold, "svmfixed");
    [rY, stY] = run_feature_cv(Z.E(keep, :), y, C.artist_id, fold, "svmfixed");

    res = {rS, rF, rY};
    for m = 1:3
        rows = [rows; table(L, names(m), height(C), res{m}.acc_mean, res{m}.acc_std, ...
            res{m}.f1_mean, res{m}.f1_std, ...
            VariableNames=["length_s","method","n_clips","acc_mean","acc_std","f1_mean","f1_std"])]; %#ok<AGROW>
    end
    writetable(rows, "results/tables/clip_length.csv");
    if L == 5
        pred5.C = C;  pred5.y = y;  pred5.pred = [stS.pool_lda, stF.svmfixed, stY.svmfixed];
    end
end
disp(rows)

r5 = rows(rows.length_s == 5, :);
fprintf("Check at 5 s: SVD %.3f (before: 0.384), features SVM %.3f (before: 0.368), YAMNet SVM %.3f (before: 0.560)\n", ...
    r5.acc_mean(1), r5.acc_mean(2), r5.acc_mean(3))

% ---- figure: accuracy vs clip length
fig = figure; hold on
mk = ["-o", "-s", "-^"];
for m = 1:3
    t = rows(rows.method == names(m), :);
    errorbar(t.length_s, t.acc_mean, t.acc_std, mk(m), DisplayName=names(m))
end
yline(chance, "--", "chance", HandleVisibility="off")
set(gca, XScale="log"); xticks(lengths); xticklabels(string(lengths)); grid on
xlabel("clip length (s)"); ylabel("accuracy (5-fold, grouped by artist)")
legend(Location="southeast")
exportgraphics(fig, "results/figures/clip_length.pdf", ContentType="vector")

% ---- clip position (5-s clips): accuracy of the test clips according to their position
if isfield(pred5, "C")
    C5 = pred5.C;  offs = unique(C5.offset);
    pos = zeros(numel(offs), 3);  nPos = zeros(numel(offs), 1);
    for j = 1:numel(offs)
        mj = C5.offset == offs(j);
        nPos(j) = nnz(mj);
        for m = 1:3, pos(j, m) = mean(pred5.pred(mj, m) == pred5.y(mj)); end
    end
    se = sqrt(pos .* (1 - pos) ./ nPos);          % binomial standard error
    T = table(offs, nPos, pos(:, 1), pos(:, 2), pos(:, 3), se(:, 1), se(:, 2), se(:, 3), ...
        VariableNames=["start_s","n_clips","acc_svd","acc_features","acc_yamnet","se_svd","se_features","se_yamnet"]);
    writetable(T, "results/tables/clip_position.csv");
    disp(T)

    fig = figure;
    bar(pos); grid on
    xticklabels(offs + "-" + (offs + 5) + " s"); xlabel("position of the clip in the 30-s excerpt")
    ylabel("accuracy"); legend(names, Location="southoutside", Orientation="horizontal")
    yline(chance, "--", HandleVisibility="off")
    exportgraphics(fig, "results/figures/clip_position.pdf", ContentType="vector")
end