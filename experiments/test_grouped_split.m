cd(fileparts(fileparts(mfilename("fullpath"))))   % always work from the repo root
addpath(genpath(pwd))
C = readtable("data/warmup_clips.csv");
K = 5;
fold = grouped_split(C.track_id, string(C.label), K);

% Test 1: no track appears in two folds
nf = splitapply(@(f) numel(unique(f)), fold, findgroups(C.track_id));
assert(all(nf == 1), "LEAK: a track appears in several folds")
disp("OK: no track is shared between folds")

% Test 2: balance (clips per artist per fold)
disp(array2table(crosstab(fold, string(C.label)), ...
    RowNames="fold " + (1:K)', VariableNames=unique(string(C.label))'))

% Test 3: tracks per fold
[~, first] = unique(C.track_id);
disp(table((1:K)', histcounts(fold(first), 0.5:1:K+0.5)', VariableNames=["fold","tracks"]))