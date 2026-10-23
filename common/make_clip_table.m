function C = make_clip_table(tracksCsv, outCsv)
    % 5-s non-overlapping clips from each 30-s track
    clipLen = 5; maxClips = 6;
    W = readtable(tracksCsv);
    parts = cell(height(W), 1);
    for i = 1:height(W)
        info = audioinfo(track_path(W.track_id(i)));
        n = min(maxClips, floor(info.Duration / clipLen));
        k = (1:n)';
        parts{i} = table( ...
            W.track_id(i) * 100 + k, ...                 % clip_id
            repmat(W.track_id(i), n, 1), ...             % track_id
            repmat(W.artist_id(i), n, 1), ...            % artist_id
            repmat(string(W.artist_name(i)), n, 1), ...  % label
            (k - 1) * clipLen, ...                       % offset (s)
            VariableNames=["clip_id","track_id","artist_id","label","offset"]);
    end
    C = vertcat(parts{:});
    writetable(C, outCsv);
end