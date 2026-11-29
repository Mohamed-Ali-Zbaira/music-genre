function yPred = feature_classify(Xtr, ytr, gtr, Xte, method)
    % method: "knn", "lda", "svm" (small grid), "svmwide" (wider grid), "svmfixed" (no tuning)
    ytr = string(ytr(:));
    switch lower(method)
        case "svm"
            [C, ks] = tune_svm(Xtr, ytr, gtr, [1 10], [0.5 1 2]);
            fprintf("   SVM: C = %g, KernelScale = %.1f\n", C, ks)
            yPred = fit_predict(Xtr, ytr, Xte, "svm", [C ks]);
        case "svmwide"
            [C, ks] = tune_svm(Xtr, ytr, gtr, [1 10 100], [0.5 1 2 4]);
            fprintf("   SVM (wide grid): C = %g, KernelScale = %.1f\n", C, ks)
            yPred = fit_predict(Xtr, ytr, Xte, "svm", [C ks]);
        case "svmfixed"
            yPred = fit_predict(Xtr, ytr, Xte, "svm", [1 2*sqrt(size(Xtr, 2))]);
        otherwise
            yPred = fit_predict(Xtr, ytr, Xte, lower(method), []);
    end
end

function yPred = fit_predict(Xtr, ytr, Xte, method, p)
    mu = mean(Xtr, 1);  sg = std(Xtr, 0, 1);  sg(sg == 0) = 1;
    A = (Xtr - mu) ./ sg;
    B = (Xte - mu) ./ sg;
    y = categorical(ytr);
    switch method
        case "knn", mdl = fitcknn(A, y, NumNeighbors=5);
        case "lda", mdl = fitcdiscr(A, y, DiscrimType="pseudoLinear");
        case "svm"
            t   = templateSVM(KernelFunction="rbf", BoxConstraint=p(1), KernelScale=p(2), Standardize=false);
            mdl = fitcecoc(A, y, Learners=t, Coding="onevsone");
        otherwise, error("Unknown method: %s", method)
    end
    yPred = string(predict(mdl, B));
end

function [bestC, bestKs] = tune_svm(X, y, g, Cs, Kf)
    Ks = sqrt(size(X, 2)) * Kf;
    f  = grouped_split(g, y, 3, 7);          % inner folds, grouped like the outer split
    best = -inf;  bestC = Cs(1);  bestKs = Ks(1);
    for C = Cs
        for ks = Ks
            acc = zeros(3, 1);
            for k = 1:3
                te = f == k;
                p  = fit_predict(X(~te, :), y(~te), X(te, :), "svm", [C ks]);
                acc(k) = mean(p == y(te));
            end
            if mean(acc) > best, best = mean(acc);  bestC = C;  bestKs = ks; end
        end
    end
end