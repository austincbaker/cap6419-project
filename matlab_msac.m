function out = matlab_msac(matches, missing, cfg)
% Calibrated five-point sample consensus with the Computer Vision Toolbox.
n = numel(matches);
out.rotations = repmat(eye(3), 1, 1, n);
out.angles = zeros(n, 3);
out.updated = false(n, 1);
R = eye(3);
lastMissing = 0;
f = cfg.focal_length_px;
center = cfg.principal_point_px(:)' + 1;
intrinsics = cameraIntrinsics([f, f], center, cfg.image_size_hw(:)');
for i = 1:n
    if missing(i)
        lastMissing = i;
    elseif ~isempty(matches{i})
        first = max(lastMissing + 1, i - cfg.window_frames + 1);
        candidates = unique(vertcat(matches{first:i}), 'rows', 'stable');
        if size(candidates, 1) >= 5
            p1 = candidates(:, 1:2) * f + center;
            p2 = candidates(:, 3:4) * f + center;
            rng(cfg.random_seed + i - 1, 'twister');
            [E, inliers, status] = estimateEssentialMatrix(p1, p2, intrinsics, ...
                'Confidence', 100 * cfg.baseline_confidence, ...
                'MaxNumTrials', cfg.baseline_iterations, 'MaxDistance', cfg.baseline_threshold_px^2);
            if status == 0 && nnz(inliers) >= 5
                [pose, positiveDepthFraction] = estrelpose(E, intrinsics, p1(inliers, :), p2(inliers, :));
                if positiveDepthFraction > 0.5
                    % Convert the orientation of camera 2 into a left-to-right coordinate map.
                    R = pose.R';
                    out.updated(i) = true;
                end
            end
        end
    end
    out.rotations(:, :, i) = R;
    out.angles(i, :) = rotation_to_angles(R);
end
end
