%% ========================================================================
%  Facial Expression Recognition Using Classical Computer Vision (MATLAB)
%  ========================================================================
%  Dataset : FER-2013 (Kaggle) - 48x48 grayscale faces, 7 emotions
%  Methods :
%    (1) Gray-level Histogram + Nearest Neighbor        (baseline, Lab 3)
%    (2) Bag-of-Features (SURF) + SVM                    (Lab 3)
%    (3) HOG features + multi-class SVM                  (proposed)
%  Preprocessing : resizing, median filter, histogram equalization,
%                  normalization, data augmentation (flip + rotation)
%  Evaluation : accuracy, precision, recall, F1-score, confusion matrix
%
%  Required toolboxes: Image Processing, Computer Vision,
%                      Statistics and Machine Learning
%
%  Folder layout expected (unzipped Kaggle "msambare/fer2013"):
%     fer2013/train/angry ... surprise
%     fer2013/test/angry  ... surprise
%  ========================================================================
clc; clear; close all;
rng(42);                                   % reproducible results

%% Settings
dataDir      = 'fer2013';
IMG          = 48;                         % working size for methods 1 and 3
BOF_SIZE     = 128;                        % SURF needs larger images
MAX_PER_CLASS_BOF = 1000;                  % BoF is slow -> balanced subset
CELL_SIZE    = [6 6];                      % HOG cell size

%% ========================================================================
%  1. DATASET
%  ========================================================================
imdsTrain = imageDatastore(fullfile(dataDir,'train'), ...
    'IncludeSubfolders', true, 'LabelSource', 'foldernames');
imdsTest  = imageDatastore(fullfile(dataDir,'test'), ...
    'IncludeSubfolders', true, 'LabelSource', 'foldernames');

classes = categories(imdsTrain.Labels);
disp('Training set:'); disp(countEachLabel(imdsTrain));
disp('Test set:');     disp(countEachLabel(imdsTest));

% Class distribution
tblTrain = countEachLabel(imdsTrain);
figure('Name','Class distribution');
bar(categorical(tblTrain.Label), tblTrain.Count);
title('Training images per class (note: "disgust" is rare)'); ylabel('Images');

% Sample images
figure('Name','Samples');
for c = 1:numel(classes)
    idx = find(imdsTrain.Labels == classes{c}, 5);
    for j = 1:5
        subplot(numel(classes), 5, (c-1)*5 + j);
        imshow(readimage(imdsTrain, idx(j)));
        if j == 1, title(classes{c}); end
    end
end

%% ========================================================================
%  2. PREPROCESSING
%  ========================================================================
% Visualize every step on one image
raw = readimage(imdsTrain, find(imdsTrain.Labels == 'happy', 1));
s1  = imresize(raw, [IMG IMG]);
s2  = medfilt2(s1, [3 3]);
s3  = histeq(s2);
figure('Name','Preprocessing steps');
subplot(1,4,1); imshow(raw); title('Original');
subplot(1,4,2); imshow(s1);  title('Resized');
subplot(1,4,3); imshow(s2);  title('Median filter 3x3');
subplot(1,4,4); imshow(s3);  title('Histogram equalized');

fprintf('Loading and preprocessing images...\n');
tic;
XtrainEq   = loadImages(imdsTrain, IMG, true);    % with histeq (methods 3)
XtestEq    = loadImages(imdsTest,  IMG, true);
XtrainNoEq = loadImages(imdsTrain, IMG, false);   % without histeq (method 1)
XtestNoEq  = loadImages(imdsTest,  IMG, false);
ytrain = imdsTrain.Labels;
ytest  = imdsTest.Labels;
fprintf('Done in %.1f s\n', toc);

% Data augmentation (training set only): random horizontal flip + rotation
[XtrainAug, ytrainAug] = augmentData(XtrainEq, ytrain);
fprintf('Training images after augmentation: %d\n', size(XtrainAug,3));

figure('Name','Augmentation examples');
subplot(1,4,1); imshow(XtrainEq(:,:,1)); title('Original');
for k = 2:4
    A = XtrainEq(:,:,1);
    if rand > 0.5, A = fliplr(A); end
    A = imrotate(A, randi([-10 10]), 'bilinear', 'crop');
    subplot(1,4,k); imshow(A); title('Augmented');
end

results = [];

%% ========================================================================
%  3. METHOD 1 - Gray-level Histogram + Nearest Neighbor (baseline)
%  ========================================================================
% Note: histeq makes every histogram almost flat, so this baseline uses the
% images BEFORE equalization.
fprintf('\n=== Method 1: Histogram + Nearest Neighbor ===\n');
tic;
Htrain = histFeatures(XtrainNoEq);          % normalized 256-bin histograms
tTrain = toc;
tic;
Htest  = histFeatures(XtestNoEq);
nnIdx  = knnsearch(Htrain, Htest);           % Euclidean 1-NN (as in Lab 3)
pred1  = ytrain(nnIdx);
tTest  = toc;
results = [results; evaluateModel(ytest, pred1, 'Histogram + 1-NN', classes, tTrain, tTest)];

%% ========================================================================
%  4. METHOD 2 - Bag-of-Features (SURF) + SVM
%  ========================================================================
fprintf('\n=== Method 2: Bag-of-Features (SURF) + SVM ===\n');
readFcnBoF = @(f) preprocessFace(imread(f), BOF_SIZE, true);
imdsTrainBoF = imageDatastore(fullfile(dataDir,'train'), 'IncludeSubfolders', true, ...
    'LabelSource', 'foldernames', 'ReadFcn', readFcnBoF);
imdsTestBoF  = imageDatastore(fullfile(dataDir,'test'),  'IncludeSubfolders', true, ...
    'LabelSource', 'foldernames', 'ReadFcn', readFcnBoF);

% Balanced subset (same number of images per class)
nPerClass = min(min(tblTrain.Count), MAX_PER_CLASS_BOF);
imdsTrainBoFSub = splitEachLabel(imdsTrainBoF, nPerClass, 'randomized');
fprintf('BoF training subset: %d images per class\n', nPerClass);

tic;
% Dense SURF on a grid (faces have few natural keypoints at low resolution)
bag = bagOfFeatures(imdsTrainBoFSub, 'PointSelection', 'Grid', ...
    'GridStep', [8 8], 'BlockWidth', [32 64], 'VocabularySize', 500);
classifierBoF = trainImageCategoryClassifier(imdsTrainBoFSub, bag);
tTrain = toc;

% Visual-word histogram of one image
figure('Name','Visual word histogram');
bar(encode(bag, readimage(imdsTrainBoFSub, 1)));
title('Visual-word histogram of one training image'); xlabel('Visual word'); ylabel('Frequency');

tic;
labelIdx = predict(classifierBoF, imdsTestBoF);
pred2 = categorical(reshape(classifierBoF.Labels(labelIdx), [], 1));
tTest = toc;
results = [results; evaluateModel(ytest, pred2, 'BoF (SURF) + SVM', classes, tTrain, tTest)];

%% ========================================================================
%  5. METHOD 3 - HOG + multi-class linear SVM
%  ========================================================================
fprintf('\n=== Method 3: HOG + SVM ===\n');
[hogVis1, vis] = extractHOGFeatures(XtrainEq(:,:,1), 'CellSize', CELL_SIZE); %#ok<ASGLU>
figure('Name','HOG');
subplot(1,2,1); imshow(XtrainEq(:,:,1)); title('Face');
subplot(1,2,2); imshow(XtrainEq(:,:,1)); hold on; plot(vis); title('HOG descriptor');

tic;
Ftrain = hogFeatures(XtrainAug, CELL_SIZE);
% Feature normalization (z-score) using training statistics only
mu = mean(Ftrain, 1);
sigma = std(Ftrain, 0, 1); sigma(sigma == 0) = 1;
Ftrain = (Ftrain - mu) ./ sigma;

t = templateLinear('Learner', 'svm');
svmHOG = fitcecoc(Ftrain, ytrainAug, 'Learners', t, 'Coding', 'onevsone', ...
    'Prior', 'uniform');                    % uniform prior -> handles class imbalance
tTrain = toc;

tic;
Ftest = (hogFeatures(XtestEq, CELL_SIZE) - mu) ./ sigma;
pred3 = predict(svmHOG, Ftest);
tTest = toc;
results = [results; evaluateModel(ytest, pred3, 'HOG + SVM', classes, tTrain, tTest)];

%% ========================================================================
%  6. COMPARISON OF METHODS
%  ========================================================================
resultsTable = struct2table(results);
disp(resultsTable);
writetable(resultsTable, 'results.csv');

figure('Name','Comparison');
bar(categorical(resultsTable.Method), ...
    [resultsTable.Accuracy, resultsTable.MacroPrecision, resultsTable.MacroRecall, resultsTable.MacroF1]);
legend('Accuracy','Precision','Recall','F1','Location','northwest');
ylabel('Score'); ylim([0 1]); title('Comparison of the three methods');

%% Error analysis: misclassified examples of HOG + SVM
wrong = find(pred3 ~= ytest);
figure('Name','Misclassified (HOG + SVM)');
for k = 1:min(12, numel(wrong))
    i = wrong(k);
    subplot(2, 6, k); imshow(XtestEq(:,:,i));
    title(sprintf('T: %s\nP: %s', char(ytest(i)), char(pred3(i))), 'FontSize', 8);
end

%% Save model for the demo
save('fer_model.mat', 'svmHOG', 'mu', 'sigma', 'CELL_SIZE', 'IMG', 'classes');
fprintf('\nModel saved to fer_model.mat\n');

%% ========================================================================
%  7. DEMO - detect faces in a new photo and predict the emotion
%  ========================================================================
photo = 'myPhoto.jpg';                     % put your own photo here
if isfile(photo)
    I = imread(photo);
    if size(I,3) == 3, G = rgb2gray(I); else, G = I; end
    detector = vision.CascadeObjectDetector();      % Viola-Jones face detector
    bboxes = detector(G);
    labels = cell(size(bboxes,1), 1);
    for k = 1:size(bboxes,1)
        f = preprocessFace(imcrop(G, bboxes(k,:)), IMG, true);
        h = (extractHOGFeatures(f, 'CellSize', CELL_SIZE) - mu) ./ sigma;
        labels{k} = char(predict(svmHOG, h));
    end
    if ~isempty(bboxes)
        I = insertObjectAnnotation(I, 'rectangle', bboxes, labels, 'FontSize', 18);
    end
    figure('Name','Demo'); imshow(I);
    title(sprintf('%d face(s) detected', size(bboxes,1)));
else
    fprintf('Add a photo named %s to run the demo.\n', photo);
end

%% ========================================================================
%  LOCAL FUNCTIONS
%  ========================================================================
function I = preprocessFace(I, sz, doEq)
    if size(I,3) == 3, I = rgb2gray(I); end
    I = imresize(I, [sz sz]);              % resizing
    I = medfilt2(I, [3 3]);                % noise reduction
    if doEq
        I = histeq(I);                     % contrast enhancement
    end
end

function X = loadImages(imds, sz, doEq)
    imgs = readall(imds);
    X = zeros(sz, sz, numel(imgs), 'uint8');
    for i = 1:numel(imgs)
        X(:,:,i) = preprocessFace(imgs{i}, sz, doEq);
    end
end

function [Xa, ya] = augmentData(X, y)
    Xnew = X;
    for i = 1:size(X,3)
        A = X(:,:,i);
        if rand > 0.5, A = fliplr(A); end                     % horizontal flip
        A = imrotate(A, randi([-10 10]), 'bilinear', 'crop');  % small rotation
        Xnew(:,:,i) = A;
    end
    Xa = cat(3, X, Xnew);
    ya = [y; y];
end

function H = histFeatures(X)
    n = size(X,3);
    H = zeros(n, 256);
    for i = 1:n
        h = imhist(X(:,:,i));
        H(i,:) = h' / sum(h);              % normalization
    end
end

function F = hogFeatures(X, cellSize)
    n = size(X,3);
    len = numel(extractHOGFeatures(X(:,:,1), 'CellSize', cellSize));
    F = zeros(n, len, 'single');
    for i = 1:n
        F(i,:) = extractHOGFeatures(X(:,:,i), 'CellSize', cellSize);
    end
end

function R = evaluateModel(yTrue, yPred, name, classes, tTrain, tTest)
    yTrue = categorical(cellstr(yTrue), classes);
    yPred = categorical(cellstr(yPred), classes);
    k = numel(classes);
    C = accumarray([double(yTrue) double(yPred)], 1, [k k]);   % rows = true

    precision = diag(C) ./ sum(C,1)';
    recall    = diag(C) ./ sum(C,2);
    f1        = 2 * precision .* recall ./ (precision + recall);
    precision(isnan(precision)) = 0; recall(isnan(recall)) = 0; f1(isnan(f1)) = 0;

    fprintf('\n----- %s -----\n', name);
    disp(table(classes, precision, recall, f1, sum(C,2), ...
        'VariableNames', {'Class','Precision','Recall','F1','Support'}));

    figure('Name', name);
    confusionchart(yTrue, yPred, 'RowSummary', 'row-normalized', 'Title', name);

    R.Method         = string(name);
    R.Accuracy       = trace(C) / sum(C(:));
    R.MacroPrecision = mean(precision);
    R.MacroRecall    = mean(recall);
    R.MacroF1        = mean(f1);
    R.TrainTime_s    = tTrain;
    R.TestTime_ms_per_image = tTest / numel(yTrue) * 1000;
    fprintf('Accuracy = %.2f %%\n', 100 * R.Accuracy);
end
