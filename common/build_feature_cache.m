function F = build_feature_cache(C, cacheFile)
    % Clip-level feature vectors: mean and std over time of the short-time features
    % (MFCC, spectral centroid, rolloff, flux, zero-crossing rate, chroma).
    % F.X : nClips x d,  F.names : 1 x d
    if isfile(cacheFile)
        s = load(cacheFile);
        if isequal(s.clip_id, C.clip_id), F = s.F; return, end
    end
    fs = 22050;  len = 5*fs;  N = 2048;  H = 512;
    afe = audioFeatureExtractor(SampleRate=fs, Window=hann(N, "periodic"), ...
        OverlapLength=N-H, FFTLength=N, mfcc=true, spectralCentroid=true, ...
        spectralRolloffPoint=true, spectralFlux=true, zerocrossrate=true);
    setExtractorParameters(afe, "mfcc", NumCoeffs=20);

    n = height(C);  X = [];  d1 = 0;
    tids = unique(C.track_id, "stable");
    for t = 1:numel(tids)
        tid = tids(t);
        [x, fs0] = audioread(track_path(tid));
        x = resample(mean(x, 2), fs, fs0);
        for i = find(C.track_id == tid)'
            idx = round(C.offset(i)*fs) + (1:len);
            if max(idx) > numel(x), x(end+1:max(idx)) = 0; end   % short track
            xi = x(idx);
            A  = extract(afe, xi);                                 % frames x features
            f  = [mean(A, 1, "omitnan"), std(A, 0, 1, "omitnan"), chroma_stats(xi, fs, N, H)'];
            if isempty(X), X = zeros(n, numel(f)); d1 = size(A, 2); end
            X(i, :) = f;
        end
        if mod(t, 10) == 0, fprintf("tracks %d/%d\n", t, numel(tids)); end
    end
    X(~isfinite(X)) = 0;
    F.X = X;
    F.names = [ "afe_mean_" + (1:d1), "afe_std_" + (1:d1), "chroma_mean_" + (1:12), "chroma_std_" + (1:12) ];

    clip_id = C.clip_id;
    if ~isfolder(fileparts(cacheFile)), mkdir(fileparts(cacheFile)); end
    save(cacheFile, "F", "clip_id", "-v7.3");
end

function c = chroma_stats(x, fs, N, H)
    % 12-bin chroma (pitch class profile) from the power spectrum, mean and std over time
    S = stft(x, fs, Window=hann(N, "periodic"), OverlapLength=N-H, FFTLength=N, FrequencyRange="onesided");
    P = abs(S).^2;                                   % (N/2+1) x frames
    f = (0:N/2)' * fs / N;
    ok = f >= 60 & f <= 5000;
    pc = mod(round(12*log2(f(ok)/440)) + 9, 12) + 1; % pitch class 1..12 (C = 1)
    Mc = sparse(pc, 1:numel(pc), 1, 12, numel(pc));
    Ch = Mc * P(ok, :);
    Ch = Ch ./ (sum(Ch, 1) + eps);
    c  = [mean(Ch, 2); std(Ch, 0, 2)];
end