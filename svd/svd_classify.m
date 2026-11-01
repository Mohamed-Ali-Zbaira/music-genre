function [yPred, s] = svd_classify(Atr, ytr, Ate, rList, method)
    % SVD/PCA ("eigen-spectrogram") + LDA or kNN.
    % Everything is fitted on the training columns only.
    %   Atr, Ate : p x n matrices, one clip per column
    %   ytr      : training labels
    %   rList    : numbers of modes to try
    %   method   : "lda" or "knn"
    % yPred: nTest x numel(rList); s: singular values of the training matrix
    if nargin < 5, method = "lda"; end
    ytr = categorical(string(ytr(:)));
    mu  = mean(double(Atr), 2);
    A0  = double(Atr) - mu;
    [U, Sig, V] = svd(A0, "econ");
    s = diag(Sig);
    assert(max(rList) <= size(U, 2), "r is larger than the number of modes")

    Ztr = Sig * V';                          % coordinates of the training clips
    Zte = U' * (double(Ate) - mu);           % test clips projected on the same basis

    yPred = strings(size(Ate, 2), numel(rList));
    for j = 1:numel(rList)
        r = rList(j);
        a = Ztr(1:r, :)';
        b = Zte(1:r, :)';
        switch lower(method)
            case "lda", mdl = fitcdiscr(a, ytr, DiscrimType="pseudoLinear");
            case "knn", mdl = fitcknn(a, ytr, NumNeighbors=5);
            otherwise,  error("Unknown method: %s", method)
        end
        yPred(:, j) = string(predict(mdl, b));
    end
end