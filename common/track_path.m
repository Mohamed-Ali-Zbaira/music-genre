function p = track_path(tid)
    s = sprintf("%06d", tid);
    p = fullfile("data", "fma_small", extractBefore(s, 4), s + ".mp3");
end