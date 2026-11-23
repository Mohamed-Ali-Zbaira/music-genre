function rows = run_svd_cv(M, y, fold, rList, reps, methods)
    % Cross-validated SVD/PCA + LDA/kNN for the given fold assignment.
    % Returns one row per (representation, classifier, r).
    K = max(fold);
    rows = table();
    for rep = reps
        A = M.(rep);
        for method = methods
            yPred = strings(numel(y), numel(rList));
            for k = 1:K
                te = fold == k;  tr = ~te;
                yPred(te, :) = svd_classify(A(:, tr), y(tr), A(:, te), rList, method);
            end
            for j = 1:numel(rList)
                R = evaluate_predictions(y, yPred(:, j), fold);
                rows = [rows; table(rep, method, rList(j), ...
                    R.accuracy_mean, R.accuracy_std, R.macroF1_mean, R.macroF1_std, ...
                    VariableNames=["rep","method","r","acc_mean","acc_std","f1_mean","f1_std"])]; %#ok<AGROW>
            end
            fprintf("done: %s + %s\n", rep, method)
        end
    end
end