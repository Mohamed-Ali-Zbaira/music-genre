function [rows, store] = run_feature_cv(X, y, group, fold, methods)
    % Cross-validated feature-based classification with the given folds.
    K = max(fold);
    rows = table();  store = struct();
    for method = methods
        yPred = strings(numel(y), 1);
        for k = 1:K
            te = fold == k;
            yPred(te) = feature_classify(X(~te, :), y(~te), group(~te), X(te, :), method);
            fprintf("%s: fold %d/%d\n", method, k, K)
        end
        R = evaluate_predictions(y, yPred, fold);
        rows = [rows; table(method, R.accuracy_mean, R.accuracy_std, R.macroF1_mean, R.macroF1_std, ...
            VariableNames=["method","acc_mean","acc_std","f1_mean","f1_std"])]; %#ok<AGROW>
        store.(method) = yPred;
    end
end