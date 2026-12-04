function [angles, estimates] = track_rotations(matches, missing, cfg, useKernel)
% Track rotation using normalized tentative matches and fixed translation.
% Each match row stores [x1, y1, x2, y2], in normalized camera coordinates.
n = numel(matches);
angles = zeros(n, 3);
estimates = repmat(eye(3), 1, 1, n);
R = eye(3);
t = cfg.translation_left_to_right_m(:);
t = t / norm(t);
crossT = [0, -t(3), t(2); t(3), 0, -t(1); -t(2), t(1), 0];
options = optimset('Display', 'off', 'MaxFunEvals', cfg.optimizer_max_evaluations, ...
    'TolX', cfg.optimizer_parameter_tolerance, 'TolFun', cfg.optimizer_loss_tolerance);
lastMissing = 0;
% Centering the start at one gives fminsearch an initial simplex step of 0.05.
start = ones(1, 3);
for frame = 1:n
    if missing(frame)
        lastMissing = frame;
    elseif ~isempty(matches{frame})
        first = max(lastMissing + 1, frame - cfg.window_frames + 1);
        batch = vertcat(matches{first:frame});
        if size(batch, 1) >= 5
            left = [batch(:, 1:2), ones(size(batch, 1), 1)]';
            right = [batch(:, 3:4), ones(size(batch, 1), 1)]';
            objective = @(p) epipolar_loss(right, left, ...
                crossT * angles_to_rotation((p - start) * cfg.optimizer_angle_scale_deg) * R, ...
                cfg.sigma, useKernel);
            step = fminsearch(objective, start, options);
            R = angles_to_rotation((step - start) * cfg.optimizer_angle_scale_deg) * R;
        end
    end
    estimates(:, :, frame) = R;
    angles(frame, :) = rotation_to_angles(R);
end
end

function loss = epipolar_loss(right, left, E, sigma, useKernel)
residual = sum(right .* (E * left), 1);
scaledSquared = 0.5 * (residual / sigma).^2;
if useKernel
    % This is Eq. 4 after an additive constant and positive scaling.
    loss = mean(-expm1(-scaledSquared));
else
    loss = mean(scaledSquared);
end
end
