% Demo: classify the clips of one track with the three methods (genre stage).
% The artist of the chosen track is removed from the training set, so the models have
% never heard this artist. Uses the caches already computed (about 1 minute).
cd(fileparts(fileparts(mfilename("fullpath"))))   % always work from the repo root
addpath(genpath(pwd))
rng(42)

demoGenre = "Hip-Hop";     % Electronic, Experimental, Folk, Hip-Hop, Instrumental, International, Pop or Rock

C = readtable("data/genre_clips.csv");
y = string(C.label);
M = build_logmel_cache(C, "results/cache/genre_logmel.mat");
F = build_feature_cache(C, "results/cache/genre_features.mat");
E = build_yamnet_cache(C, "results/cache/genre_yamnet.mat");

% a random track of the chosen genre; its artist is removed from the training set
cand = unique(C.track_id(y == demoGenre));
tid  = cand(randi(numel(cand)));
art  = C.artist_id(find(C.track_id == tid, 1));
te   = find(C.track_id == tid);            % clips of the chosen track
tr   = find(C.artist_id ~= art);           % training: clips of all the other artists
fprintf("Track %d, artist %d, true genre: %s (%d clips of 5 s)\n", tid, art, demoGenre, numel(te))
fprintf("Training on %d clips of %d other artists...\n", numel(tr), numel(unique(C.artist_id(tr))))

p1 = svd_classify(double(M.pool(:, tr)), y(tr), double(M.pool(:, te)), 30, "lda");
p2 = feature_classify(F.X(tr, :), y(tr), C.artist_id(tr), F.X(te, :), "svmfixed");
p3 = feature_classify(E.X(tr, :), y(tr), C.artist_id(tr), E.X(te, :), "svmfixed");

T = table(C.offset(te), p1, p2, p3, VariableNames=["start_s", "SVD_LDA", "Features_SVM", "YAMNet_SVM"]);
disp(T)
fprintf("Majority vote over the clips:  SVD = %s | Features = %s | YAMNet = %s   (true: %s)\n", ...
    vote(p1), vote(p2), vote(p3), demoGenre)

x = load_clip(tid, C.offset(te(1)));       % listen to the first clip
sound(x, 22050)

function s = vote(p)
    [u, ~, k] = unique(p);
    [~, i] = max(accumarray(k, 1));
    s = u(i);
end
