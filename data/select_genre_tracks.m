function G = select_genre_tracks(nArtists, perArtist)
    % Genre stage: for each genre of fma_small, nArtists random artists (that appear
    % in one genre only) and perArtist random tracks of each. Seed 42.
    if nargin < 1, nArtists = 20; end
    if nargin < 2, perArtist = 3; end
    cache = "data/tracks_table.mat";
    if isfile(cache), load(cache, "T"); else, T = read_metadata(); end
    S = T(string(T.set_subset) == "small", :);
    S.genre = string(S.track_genre_top);

    % keep artists that appear in one genre only (an artist = a group of one class)
    [ua, ~, ia] = unique(S.artist_id);
    nG = accumarray(ia, findgroups(S.genre), [], @(g) numel(unique(g)));
    S = S(ismember(S.artist_id, ua(nG == 1)), :);

    rng(42)
    G = table();
    for g = unique(S.genre)'
        Sg = S(S.genre == g, :);
        [ug, ~, ib] = unique(Sg.artist_id);
        cand = ug(accumarray(ib, 1) >= perArtist);
        assert(numel(cand) >= nArtists, "Not enough artists with %d tracks in %s", perArtist, g)
        for a = cand(randperm(numel(cand), nArtists))'
            Ta = Sg(Sg.artist_id == a, ["track_id","artist_id","artist_name","genre"]);
            G = [G; Ta(randperm(height(Ta), perArtist), :)]; %#ok<AGROW>
        end
    end
    writetable(G, "data/genre_tracks.csv");
    disp(groupsummary(G, "genre"))
end