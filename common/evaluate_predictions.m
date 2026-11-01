function R = evaluate_predictions(yTrue, yPred, fold, classes)
    % R = evaluate_predictions(yTrue, yPred, fold)
    %   yTrue, yPred : true and predicted labels, one per clip
    %   fold         : fold of each clip (from grouped_split)
    % Returns accuracy and macro-F1 (mean and std over folds), the summed
    % confusion matrix, and per-class precision/recall/F1.
    yTrue = string(yTrue(:));
    yPred = string(yPred(:));
    fold  = fold(:);
    if nargin < 4, classes = unique(yTrue); end
    classes = string(classes(:));
    nC = numel(classes);
    folds = unique(fold);
    K = numel(folds);

    acc = zeros(K, 1);
    f1  = zeros(K, 1);
    CM  = zeros(nC);
    for k = 1:K
        m  = fold == folds(k);
        cm = confusionmat(yTrue(m), yPred(m), Order=classes);
        CM = CM + cm;
        acc(k) = sum(diag(cm)) / sum(cm, "all");
        f1(k)  = macro_f1(cm);
    end

    [prec, rec, f1c] = class_scores(CM);

    R.accuracy_folds = acc;
    R.accuracy_mean  = mean(acc);
    R.accuracy_std   = std(acc);
    R.macroF1_folds  = f1;
    R.macroF1_mean   = mean(f1);
    R.macroF1_std    = std(f1);
    R.confusion      = CM;
    R.classes        = classes;
    R.perClass = table(classes, prec, rec, f1c, ...
        VariableNames=["class","precision","recall","f1"]);
end

function f = macro_f1(cm)
    [~, ~, f1c] = class_scores(cm);
    f = mean(f1c);
end

function [prec, rec, f1c] = class_scores(cm)
    tp   = diag(cm);
    prec = tp ./ sum(cm, 1)';
    rec  = tp ./ sum(cm, 2);
    f1c  = 2 * prec .* rec ./ (prec + rec);
    prec(isnan(prec)) = 0;
    rec(isnan(rec))   = 0;
    f1c(isnan(f1c))   = 0;
end