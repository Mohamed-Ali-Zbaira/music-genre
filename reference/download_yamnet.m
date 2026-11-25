function download_yamnet()
    % Downloads the Audio Toolbox YAMNet model into reference/models (not committed to Git).
    root = fullfile(fileparts(fileparts(mfilename("fullpath"))), "reference", "models");
    if isfile(fullfile(root, "yamnet", "YAMNetWeights.mat")), disp("YAMNet already installed"), return, end
    if ~isfolder(root), mkdir(root); end
    zipFile = websave(fullfile(root, "yamnet.zip"), "https://ssd.mathworks.com/supportfiles/audio/yamnet.zip");
    unzip(zipFile, root);
    addpath(genpath(root));
end