function fold = grouped_split(groupId, label, K, seed)
    % fold = grouped_split(groupId, label, K)
    %   groupId : group of each clip (track_id for the band stage, artist_id for the genre stage)
    %   label   : class of each clip (artist for the band stage, genre for the genre stage)
    %   K       : number of folds
    % Returns fold(i) in 1..K for each clip. All clips of one group get the same fold,
    % and groups are spread evenly over the folds within each class (stratified).
    if nargin < 4, seed = 42; end
    s = RandStream("mt19937ar", Seed=seed);   % local stream, global rng untouched

    groupId = groupId(:);
    label   = string(label(:));

    [g, ia] = unique(groupId, "stable");      % one row per group
    gl = label(ia);                           % class of each group

    % a group must belong to one class only
    chk = splitapply(@(l) numel(unique(l)), label, findgroups(groupId));
    assert(all(chk == 1), "A group contains several classes");

    [cls, ~, ci] = unique(gl);
    gfold = zeros(numel(g), 1);
    for c = 1:numel(cls)
        idx = find(ci == c);
        idx = idx(randperm(s, numel(idx)));
        gfold(idx) = mod((0:numel(idx)-1) + c, K)' + 1;
    end

    [~, loc] = ismember(groupId, g);          % map back to the clips
    fold = gfold(loc);
end