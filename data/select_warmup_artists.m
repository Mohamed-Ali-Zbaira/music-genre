function W = select_warmup_artists()
    % Select 30 random tracks for each warm-up artist from fma_small.
    % Artists: Kellee Maize (12271), Derek Clegg (9765), Phemale (9454), SPCZ (20146)
    cache = "data/tracks_table.mat";
    if isfile(cache)
        load(cache, "T");
    else
        T = read_metadata();
    end
    S = T(string(T.set_subset) == "small", :);

    ids = [12271 9765 9454 20146];
    rng(42)
    W = table();
    for a = ids
        Ta = S(S.artist_id == a, ["track_id","artist_id","artist_name","track_genre_top"]);
        Ta = Ta(randperm(height(Ta), 30), :);
        W = [W; Ta]; %#ok<AGROW>
    end
    writetable(W, "data/warmup_tracks.csv");
end