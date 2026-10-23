function x = load_clip(tid, offset, len)
    if nargin < 3, len = 5; end
    fs = 22050;
    [x, fs0] = audioread(track_path(tid));
    x = resample(mean(x, 2), fs, fs0);
    idx = round(offset*fs) + (1:round(len*fs));
    x(end+1:max(idx)) = 0;          % padding si le track est un peu court
    x = x(idx);
end