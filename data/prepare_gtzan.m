function G = prepare_gtzan()
    % List the GTZAN tracks and build the clip table (six 5-s clips per track).
    % GTZAN has no artist information: every track is its own group.
    root   = fullfile("data", "gtzan", "genres");
    genres = ["blues","classical","country","disco","hiphop","jazz","metal","pop","reggae","rock"];
    G = table();  tid = 9000000;
    for g = genres
        d = dir(fullfile(root, g, "*.wav"));
        d = d(~startsWith({d.name}, "._"));                 % macOS resource-fork files
        for i = 1:numel(d)
            f = fullfile(d(i).folder, d(i).name);
            if string(d(i).name) == "jazz.00054.wav", continue, end   % known corrupted file
            try
                info = audioinfo(f);
            catch
                fprintf("skipped (unreadable): %s\n", f);  continue
            end
            if info.Duration < 29, fprintf("skipped (short): %s\n", f);  continue, end
            tid = tid + 1;
            G = [G; table(tid, tid, g, strrep(string(f), "\", "/"), VariableNames=["track_id","artist_id","genre","path"])]; %#ok<AGROW>
        end
    end
    writetable(G, "data/gtzan_tracks.csv");
    disp(groupsummary(G, "genre"))
    clear track_path                                         % reload the list
    make_clip_table("data/gtzan_tracks.csv", "data/gtzan_clips.csv", "genre");
end