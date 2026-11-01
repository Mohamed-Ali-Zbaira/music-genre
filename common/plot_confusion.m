function plot_confusion(R, plotTitle, outFile)
    fig = figure;
    cc = confusionchart(R.confusion, cellstr(R.classes), ...
        RowSummary="row-normalized", Title=plotTitle);
    if nargin > 2
        mkdir(fileparts(outFile));
        exportgraphics(fig, outFile, ContentType="vector");
    end
end