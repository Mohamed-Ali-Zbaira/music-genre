function Z = build_length_cache(C, L, cacheFile)
    % Representations of clips of L seconds starting at C.offset (read each track once):
    %   Z.pool : 128 x nClips  mean and std of each log-mel band (SVD pipeline)
    %   Z.X    : nClips x 72   spectral and cepstral features
    %   Z.E    : nClips x 1024 YAMNet embeddings (averaged over the clip)
    %   Z.valid: clips that fit in the 30-s excerpt
    if isfile(cacheFile)
        s = load(cacheFile);
        if isequal(s.clip_id, C.clip_id) && s.L == L, Z = s.Z; return, end
    end
    fs = 22050;  fy = 16000;  N = 2048;  H = 512;
    win = hann(N, "periodic");
    afe = audioFeatureExtractor(SampleRate=fs, Window=win, OverlapLength=N-H, FFTLength=N, ...
        mfcc=true, spectralCentroid=true, spectralRolloffPoint=true, spectralFlux=true, zerocrossrate=true);
    setExtractorParameters(afe, "mfcc", NumCoeffs=20);
    net = yamnet;
    isGap = arrayfun(@(l) isa(l, "nnet.cnn.layer.GlobalAveragePooling2DLayer"), net.Layers);
    if any(isGap), layer = net.Layers(find(isGap, 1, "last")).Name;
    else,          layer = net.Layers(end-3).Name; end

    n = height(C);
    P = zeros(128, n);  X = zeros(n, 72);  E = zeros(n, 1024);  valid = false(n, 1);
    tids = unique(C.track_id, "stable");
    for t = 1:numel(tids)
        tid = tids(t);
        [x0, fs0] = audioread(track_path(tid));
        x0 = mean(x0, 2);
        x  = resample(x0, fs, fs0);
        xy = resample(x0, fy, fs0);
        for i = find(C.track_id == tid)'
            idx  = round(C.offset(i)*fs) + (1:round(L*fs));
            idxy = round(C.offset(i)*fy) + (1:round(L*fy));
            if max(idx) > numel(x) + round(0.1*fs), continue, end    % clip does not fit
            if max(idx)  > numel(x),  x(end+1:max(idx))   = 0; end
            if max(idxy) > numel(xy), xy(end+1:max(idxy)) = 0; end
            xi = x(idx);

            S = melSpectrogram(xi, fs, Window=win, OverlapLength=N-H, FFTLength=N, NumBands=64);
            if size(S, 1) ~= 64, S = S'; end
            Lg = 10*log10(S + eps);
            P(:, i) = [mean(Lg, 2); std(Lg, 0, 2)];

            A = extract(afe, xi);
            X(i, :) = [mean(A, 1, "omitnan"), std(A, 0, 1, "omitnan"), chroma_stats(xi, fs, N, H)'];

            Sy = yamnetPreprocess(xy(idxy), fy);
            e  = activations(net, Sy, layer, OutputAs="rows", MiniBatchSize=32);
            E(i, :) = mean(e, 1);
            valid(i) = true;
        end
        if mod(t, 20) == 0, fprintf("L = %g s: tracks %d/%d\n", L, t, numel(tids)); end
    end
    X(~isfinite(X)) = 0;
    Z.valid = valid;  Z.pool = P;  Z.X = X;  Z.E = E;  Z.L = L;
    clip_id = C.clip_id;
    if ~isfolder(fileparts(cacheFile)), mkdir(fileparts(cacheFile)); end
    save(cacheFile, "Z", "clip_id", "L", "-v7.3");
end

function c = chroma_stats(x, fs, N, H)
    % 12-bin chroma (pitch class profile) from the power spectrum, mean and std over time
    S = stft(x, fs, Window=hann(N, "periodic"), OverlapLength=N-H, FFTLength=N, FrequencyRange="onesided");
    P = abs(S).^2;
    f = (0:N/2)' * fs / N;
    ok = f >= 60 & f <= 5000;
    pc = mod(round(12*log2(f(ok)/440)) + 9, 12) + 1;
    Mc = sparse(pc, 1:numel(pc), 1, 12, numel(pc));
    Ch = Mc * P(ok, :);
    Ch = Ch ./ (sum(Ch, 1) + eps);
    c  = [mean(Ch, 2); std(Ch, 0, 2)];
end