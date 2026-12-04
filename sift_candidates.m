function matches = sift_candidates(data, cfg)
% Native MATLAB preprocessing. The reported Octave run uses the Python adapter.
n = numel(data.frames);
matches = cell(n, 1);
center = cfg.principal_point_px(:)' + 1;  % MATLAB image coordinates are one-based.
for i = 1:n
    left = im2gray(imread(data.left{i}));
    right = im2gray(imread(data.right{i}));
    [d1, p1] = extractFeatures(left, selectStrongest(detectSIFTFeatures(left), cfg.features_per_view));
    [d2, p2] = extractFeatures(right, selectStrongest(detectSIFTFeatures(right), cfg.features_per_view));
    matches{i} = zeros(0, 4);
    if isempty(d1) || isempty(d2)
        continue
    end
    d1 = double(d1) ./ max(vecnorm(double(d1), 2, 2), eps);
    d2 = double(d2) ./ max(vecnorm(double(d2), 2, 2), eps);
    similarity = d1 * d2';
    [~, nearestRight] = sort(similarity, 2, 'descend');
    [~, nearestLeft] = sort(similarity, 1, 'descend');
    nearestRight = nearestRight(:, 1:min(cfg.descriptor_neighbors, size(d2, 1)));
    nearestLeft = nearestLeft(1:min(cfg.descriptor_neighbors, size(d1, 1)), :);
    forwardLeft = repmat((1:size(d1, 1))', size(nearestRight, 2), 1);
    backwardRight = repelem((1:size(d2, 1))', size(nearestLeft, 1));
    leftIds = [forwardLeft; nearestLeft(:)];
    rightIds = [nearestRight(:); backwardRight];
    x1 = (double(p1.Location(leftIds, :)) - center) / cfg.focal_length_px;
    x2 = (double(p2.Location(rightIds, :)) - center) / cfg.focal_length_px;
    matches{i} = [x1, x2];
end
end
