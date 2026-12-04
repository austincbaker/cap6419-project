function verify_geometry(cfg)
% A small exact synthetic stereo case guards the rotation sign and update rules.
previousRng = rng;
cleanup = onCleanup(@() rng(previousRng));
rng(cfg.random_seed, 'twister');
X = [5 * rand(1, 100) - 2.5; 4 * rand(1, 100) - 2; 2 + 8 * rand(1, 100)];
trueAngles = [0.14, -0.11, 0.08];
R = angles_to_rotation(trueAngles);
t = cfg.translation_left_to_right_m(:);
Y = R * X + t;
x = X(1:2, :) ./ X(3, :);
y = Y(1:2, :) ./ Y(3, :);
pairs = [x; y]';
[x1, x2] = deal([x; ones(1, size(x, 2))], [y; ones(1, size(y, 2))]);
crossT = [0, -t(3), t(2); t(3), 0, -t(1); -t(2), t(1), 0];
assert(max(abs(sum(x2 .* (crossT * R * x1), 1))) < 1e-12, 'Incorrect epipolar convention.');
assert(max(abs(rotation_to_angles(R) - trueAngles)) < 1e-12, 'Incorrect Euler convention.');
[angles, rotations] = track_rotations({pairs, pairs, pairs}, [false, true, false], cfg, true);
assert(max(abs(angles(1, :) - trueAngles)) < 0.005, 'Synthetic rotation was not recovered.');
assert(isequal(rotations(:, :, 1), rotations(:, :, 2)), 'Tracker updated during a dropout.');
assert(norm(rotations(:, :, 3)' * rotations(:, :, 3) - eye(3), 'fro') < 1e-12);
assert(abs(det(rotations(:, :, 3)) - 1) < 1e-12, 'Tracker left the rotation group.');
end
