function plot_confusion(R, plotTitle, outFile)
    fig = figure;
    confusionchart(R.confusion, cellstr(R.classes), ...
        RowSummary="row-normalized", Title=plotTitle);
    if nargin > 2
        d = fileparts(outFile);
        if ~isempty(d) && ~isfolder(d), mkdir(d); end
        exportgraphics(fig, outFile, ContentType="vector");
    end
end