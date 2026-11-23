function [yPred, s] = svd_classify(Atr, ytr, Ate, rList, methods)
    % SVD/PCA ("eigen-spectrogram") + LDA and/or kNN.
    % Everything is fitted on the training columns only. The SVD is computed once
    % and shared by all classifiers.
    %   Atr, Ate : p x n matrices, one clip per column
    %   ytr      : training labels
    %   rList    : numbers of modes to try
    %   methods  : "lda", "knn", or a string array of both
    % yPred: nTest x numel(rList) (x numel(methods) if several); s: singular values
    if nargin < 5, methods = "lda"; end
    methods = string(methods(:))';
    ytr = categorical(string(ytr(:)));
    mu  = mean(double(Atr), 2);
    A0  = double(Atr) - mu;
    [U, Sig, V] = svd(A0, "econ");
    s = diag(Sig);
    assert(max(rList) <= size(U, 2), "r is larger than the number of modes")

    Ztr = Sig * V';                          % coordinates of the training clips
    Zte = U' * (double(Ate) - mu);           % test clips projected on the same basis

    yPred = strings(size(Ate, 2), numel(rList), numel(methods));
    for mi = 1:numel(methods)
        for j = 1:numel(rList)
            r = rList(j);
            a = Ztr(1:r, :)';
            b = Zte(1:r, :)';
            switch lower(methods(mi))
                case "lda", mdl = fitcdiscr(a, ytr, DiscrimType="pseudoLinear");
                case "knn", mdl = fitcknn(a, ytr, NumNeighbors=5);
                otherwise,  error("Unknown method: %s", methods(mi))
            end
            yPred(:, j, mi) = string(predict(mdl, b));
        end
    end
end