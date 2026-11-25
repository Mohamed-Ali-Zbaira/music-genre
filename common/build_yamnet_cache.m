function E = build_yamnet_cache(C, cacheFile)
    % Clip-level YAMNet embeddings: 1024 values per 0.96 s patch, averaged over the clip.
    % E.X : nClips x 1024
    if isfile(cacheFile)
        s = load(cacheFile);
        if isequal(s.clip_id, C.clip_id), E = s.E; return, end
    end
    fs  = 16000;  len = 5*fs;                      % YAMNet works at 16 kHz
    net = yamnet;
    isGap = arrayfun(@(l) isa(l, "nnet.cnn.layer.GlobalAveragePooling2DLayer"), net.Layers);
    if any(isGap), layer = net.Layers(find(isGap, 1, "last")).Name;
    else,          layer = net.Layers(end-3).Name; end
    fprintf("YAMNet embedding layer: %s\n", layer)

    n = height(C);  X = [];
    tids = unique(C.track_id, "stable");
    for t = 1:numel(tids)
        tid = tids(t);
        [x, fs0] = audioread(track_path(tid));
        x = resample(mean(x, 2), fs, fs0);
        for i = find(C.track_id == tid)'
            idx = round(C.offset(i)*fs) + (1:len);
            if max(idx) > numel(x), x(end+1:max(idx)) = 0; end   % short track
            S = yamnetPreprocess(x(idx), fs);                    % 96 x 64 x 1 x patches
            e = activations(net, S, layer, OutputAs="rows", MiniBatchSize=32);
            if isempty(X), X = zeros(n, size(e, 2)); end
            X(i, :) = mean(e, 1);
        end
        if mod(t, 10) == 0, fprintf("tracks %d/%d\n", t, numel(tids)); end
    end
    E.X = X;
    clip_id = C.clip_id;
    if ~isfolder(fileparts(cacheFile)), mkdir(fileparts(cacheFile)); end
    save(cacheFile, "E", "clip_id", "-v7.3");
end