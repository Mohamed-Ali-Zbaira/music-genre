function M = build_logmel_cache(C, cacheFile, nBands)
    % Log-mel spectrograms of all clips in table C, cached on disk.
    % M.raw  : (nBands*nFrames) x nClips  (full spectrogram as one vector)
    % M.pool : (2*nBands) x nClips        (mean and std over time per band)
    if nargin < 3, nBands = 64; end
    if isfile(cacheFile)
        s = load(cacheFile);
        if isequal(s.clip_id, C.clip_id) && s.nBands == nBands
            M = s.M; return
        end
    end
    fs  = 22050;
    len = 5*fs;
    win = hann(2048, "periodic");
    n   = height(C);
    tids = unique(C.track_id, "stable");
    first = true;
    for t = 1:numel(tids)
        tid = tids(t);
        [x, fs0] = audioread(track_path(tid));
        x = resample(mean(x, 2), fs, fs0);
        for i = find(C.track_id == tid)'
            idx = round(C.offset(i)*fs) + (1:len);
            if max(idx) > numel(x), x(end+1:max(idx)) = 0; end   % short track
            S = melSpectrogram(x(idx), fs, Window=win, ...
                OverlapLength=2048-512, FFTLength=2048, NumBands=nBands);
            if size(S, 1) ~= nBands, S = S'; end
            L = single(10*log10(S + eps));
            if first
                [nb, nf] = size(L);
                M.raw  = zeros(nb*nf, n, "single");
                M.pool = zeros(2*nb, n, "single");
                M.nBands = nb; M.nFrames = nf;
                first = false;
            end
            M.raw(:, i)  = L(:);
            M.pool(:, i) = [mean(L, 2); std(L, 0, 2)];
        end
        if mod(t, 10) == 0, fprintf("tracks %d/%d\n", t, numel(tids)); end
    end
    clip_id = C.clip_id;
    if ~isfolder(fileparts(cacheFile)), mkdir(fileparts(cacheFile)); end
    save(cacheFile, "M", "clip_id", "nBands", "-v7.3");
end