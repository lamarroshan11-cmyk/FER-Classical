%% Live webcam facial expression recognition
% Run FER_Project.m first (it creates fer_model.mat).
% Needs the "MATLAB Support Package for USB Webcams" (works in MATLAB Online too).
% Close the figure window to stop.
clc; clear; close all;

load('fer_model.mat', 'svmHOG', 'mu', 'sigma', 'CELL_SIZE', 'IMG');
cam = webcam;
detector = vision.CascadeObjectDetector();      % Viola-Jones face detector
fig = figure('Name', 'Live demo - close window to stop');

while ishandle(fig)
    frame = snapshot(cam);
    G = rgb2gray(frame);
    bboxes = detector(G);
    labels = cell(size(bboxes,1), 1);
    for k = 1:size(bboxes,1)
        f = preprocessFace(imcrop(G, bboxes(k,:)), IMG);
        h = (extractHOGFeatures(f, 'CellSize', CELL_SIZE) - mu) ./ sigma;
        labels{k} = char(predict(svmHOG, h));
    end
    if ~isempty(bboxes)
        frame = insertObjectAnnotation(frame, 'rectangle', bboxes, labels, 'FontSize', 18);
    end
    if ishandle(fig)
        figure(fig); imshow(frame); drawnow;
    end
end
clear cam

function I = preprocessFace(I, sz)
    I = imresize(I, [sz sz]);
    I = medfilt2(I, [3 3]);
    I = histeq(I);
end
