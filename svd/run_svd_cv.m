function [rows, store] = run_svd_cv(M, y, fold, rList, reps, methods)
    % Cross-validated SVD/PCA + LDA/kNN for the given fold assignment.
    % rows : one row per (representation, classifier, r)
    % store: predictions, store.<rep>_<method> is nClips x numel(rList)
    K = max(fold);
    rows = table();  store = struct();
    for rep = reps
        A = M.(rep);
        yPred = strings(numel(y), numel(rList), numel(methods));
        for k = 1:K
            te = fold == k;  tr = ~te;
            yPred(te, :, :) = svd_classify(A(:, tr), y(tr), A(:, te), rList, methods);
            fprintf("%s: fold %d/%d\n", rep, k, K)
        end
        for mi = 1:numel(methods)
            for j = 1:numel(rList)
                R = evaluate_predictions(y, yPred(:, j, mi), fold);
                rows = [rows; table(rep, methods(mi), rList(j), ...
                    R.accuracy_mean, R.accuracy_std, R.macroF1_mean, R.macroF1_std, ...
                    VariableNames=["rep","method","r","acc_mean","acc_std","f1_mean","f1_std"])]; %#ok<AGROW>
            end
            store.(rep + "_" + methods(mi)) = yPred(:, :, mi);
        end
    end
end