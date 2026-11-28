function p = track_path(tid)
    % Path of the audio file of a track. FMA-small tracks are in data/fma_small/XXX/XXXXXX.mp3;
    % GTZAN tracks have identifiers above 9000000 and are listed in data/gtzan_tracks.csv.
    persistent G
    if tid > 9000000
        if isempty(G), G = readtable("data/gtzan_tracks.csv", "Delimiter", ","); end
        k = find(G.track_id == tid, 1);
        assert(~isempty(k), "Unknown GTZAN track %d", tid)
        p = string(G.path(k));
        return
    end
    s = sprintf("%06d", tid);
    p = fullfile("data", "fma_small", extractBefore(s, 4), s + ".mp3");
end