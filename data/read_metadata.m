function T = read_metadata()
    f = "data/fma_metadata/tracks.csv";
    fid = fopen(f, "r");
    h1 = strsplit(fgetl(fid), ",", CollapseDelimiters=false);
    h2 = strsplit(fgetl(fid), ",", CollapseDelimiters=false);
    fclose(fid);

    names = matlab.lang.makeValidName(strtrim(string(h1) + "_" + string(h2)));
    names(1) = "track_id";
    names = matlab.lang.makeUniqueStrings(names);

    opts = detectImportOptions(f, NumHeaderLines=3);
    opts.VariableNames = names;
    T = readtable(f, opts);

    save("data/tracks_table.mat", "T");
end