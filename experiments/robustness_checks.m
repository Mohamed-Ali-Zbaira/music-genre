% (1) Nested choice of r for the SVD classifier (r chosen inside the training folds)
% (2) Wider SVM grid (warm-up and genre stages)
cd(fileparts(fileparts(mfilename("fullpath"))))   % always work from the repo root
addpath(genpath(pwd))
rng(42)
if ~isfolder("results/tables"), mkdir("results/tables"); end

K = 5;  rList = [5 10 20 30 50 80 120];
cfg = [ struct("name","warmup","clips","data/warmup_clips.csv","group","track_id"), ...
        struct("name","genre", "clips","data/genre_clips.csv", "group","artist_id"), ...
        struct("name","gtzan", "clips","data/gtzan_clips.csv", "group","track_id") ];

% ---------- (1) nested r ----------
nest = table();
for s = cfg
    C = readtable(s.clips);  y = string(C.label);  group = C.(s.group);
    M = build_logmel_cache(C, "results/cache/" + s.name + "_logmel.mat");
    P = double(M.pool);
    fold = grouped_split(group, y, K);                 % same folds as before (seed 42)
    yPred = strings(numel(y), 1);  chosen = zeros(K, 1);
    for k = 1:K
        te = find(fold == k);  tr = find(fold ~= k);
        inner = grouped_split(group(tr), y(tr), 3, 7);
        accIn = zeros(3, numel(rList));
        for j = 1:3
            a = tr(inner ~= j);  b = tr(inner == j);
            p = svd_classify(P(:, a), y(a), P(:, b), rList, "lda");
            accIn(j, :) = mean(p == y(b), 1);
        end
        [~, ir] = max(mean(accIn, 1));  chosen(k) = rList(ir);
        p = svd_classify(P(:, tr), y(tr), P(:, te), rList, "lda");
        yPred(te) = p(:, ir);
    end
    R = evaluate_predictions(y, yPred, fold);
    fprintf("%s: nested SVD accuracy %.3f +- %.3f, chosen r = %s\n", s.name, R.accuracy_mean, R.accuracy_std, mat2str(chosen'))
    nest = [nest; table(string(s.name), R.accuracy_mean, R.accuracy_std, R.macroF1_mean, string(mat2str(chosen')), ...
        VariableNames=["stage","acc_mean","acc_std","f1_mean","chosen_r"])]; %#ok<AGROW>
end
writetable(nest, "results/tables/nested_r.csv");  disp(nest)

% ---------- (2) wider SVM grid ----------
wide = table();
for s = cfg(1:2)
    C = readtable(s.clips);  y = string(C.label);  group = C.(s.group);
    F = build_feature_cache(C, "results/cache/" + s.name + "_features.mat");
    E = build_yamnet_cache(C,  "results/cache/" + s.name + "_yamnet.mat");
    fold = grouped_split(group, y, K);
    [rF, ~] = run_feature_cv(F.X, y, group, fold, "svmwide");
    [rY, ~] = run_feature_cv(E.X, y, group, fold, "svmwide");
    oF = readtable("results/tables/features_" + s.name + ".csv");  oY = readtable("results/tables/yamnet_" + s.name + ".csv");
    oF = oF(string(oF.method) == "svm", :);  oY = oY(string(oY.method) == "svm", :);
    wide = [wide; table(repmat(string(s.name), 2, 1), ["Features + SVM"; "YAMNet + SVM"], [oF.acc_mean; oY.acc_mean], [rF.acc_mean; rY.acc_mean], ...
        VariableNames=["stage","method","acc_small_grid","acc_wide_grid"])]; %#ok<AGROW>
end
writetable(wide, "results/tables/svm_wide_grid.csv");  disp(wide)