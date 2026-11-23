function fold = leaky_split(label, K, seed)
    % Deliberately LEAKY split: clips are assigned to folds at random (stratified
    % by class) and the track is ignored. Only used to measure how much leakage
    % inflates the results. Never use it for real results.
    if nargin < 3, seed = 42; end
    s = RandStream("mt19937ar", Seed=seed);
    label = string(label(:));
    fold  = zeros(numel(label), 1);
    [cls, ~, ci] = unique(label);
    for c = 1:numel(cls)
        idx = find(ci == c);
        idx = idx(randperm(s, numel(idx)));
        fold(idx) = mod((0:numel(idx)-1) + c, K)' + 1;
    end
end