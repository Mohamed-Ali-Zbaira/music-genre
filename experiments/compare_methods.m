% Compare the best SVD/PCA configuration with the feature-based and YAMNet methods
cd(fileparts(fileparts(mfilename("fullpath"))))   % always work from the repo root
stages = ["warmup", "genre"];
chance = [1/4, 1/8];
fig = figure; tiledlayout(1, 2);
for i = 1:2
    st = stages(i);
    A = sortrows(readtable("results/tables/svd_" + st + ".csv"), "f1_mean", "descend");
    B = readtable("results/tables/features_" + st + ".csv");
    a = A(1, :);
    name = [sprintf("SVD (%s + %s, r=%d)", string(a.rep), upper(string(a.method)), a.r); ...
            "Features + " + upper(string(B.method))];
    acc = [a.acc_mean; B.acc_mean];  sd = [a.acc_std; B.acc_std];  f1 = [a.f1_mean; B.f1_mean];
    if isfile("results/tables/yamnet_" + st + ".csv")
        Y = readtable("results/tables/yamnet_" + st + ".csv");
        name = [name; "YAMNet + " + upper(string(Y.method))];
        acc  = [acc; Y.acc_mean];  sd = [sd; Y.acc_std];  f1 = [f1; Y.f1_mean];
    end
    T = table(name, acc, sd, f1, VariableNames=["method","accuracy","acc_std","macro_f1"]);
    writetable(T, "results/tables/comparison_" + st + ".csv");
    fprintf("\n%s (chance %.3f)\n", st, chance(i)); disp(T)

    nexttile; bar(acc); hold on
    errorbar(1:numel(acc), acc, sd, "k.", LineWidth=1)
    yline(chance(i), "--", "chance"); grid on
    xticks(1:numel(acc)); xticklabels(name); xtickangle(30)
    ylabel("accuracy (5-fold, grouped)"); title(st)
end
exportgraphics(fig, "results/figures/comparison_methods.pdf", ContentType="vector")