function make_figures(outputDir, data, matches, clean, dropout, cfg)
% Plot the rotation reproduction, baseline comparison, and dropout response.
if exist('OCTAVE_VERSION', 'builtin')
    warning('off', 'Octave:gnuplot-graphics');
    graphics_toolkit('gnuplot');
end
navy = [0.11, 0.24, 0.42];
teal = [0.04, 0.52, 0.48];
rust = [0.74, 0.32, 0.18];
gray = [0.47, 0.49, 0.52];
frames = data.frames;
fig = new_figure(790, 650);
axisNames = {'X rotation (deg)', 'Y rotation (deg)', 'Z rotation (deg)'};
for k = 1:3
    ax = subplot(3, 1, k, 'Parent', fig);
    hold(ax, 'on');
    plot(ax, frames, data.labels(:, k), 'k--', 'LineWidth', 1.3);
    plot(ax, frames, clean(3).angles(:, k), '-', 'Color', teal, 'LineWidth', 1.55);
    plot(ax, frames, clean(1).angles(:, k), ':', 'Color', gray, 'LineWidth', 1.35);
    grid(ax, 'on');
    xlim(ax, [frames(1), frames(end)]);
    ylabel(ax, axisNames{k});
    if k == 1
        legend(ax, {'Ground truth', 'TESO kernel', 'Fixed calibration'}, 'Location', 'northwest');
    end
end
xlabel(ax, 'Frame');
print(fig, fullfile(outputDir, 'rotation_reproduction.png'), '-dpng', '-r150');
close(fig);

fig = new_figure(790, 350);
ax = axes('Parent', fig);
hold(ax, 'on');
semilogy(ax, frames, max(clean(2).error, 1e-4), '-', 'Color', navy, 'LineWidth', 0.95);
semilogy(ax, frames, max(clean(3).error, 1e-4), '-', 'Color', teal, 'LineWidth', 1.1);
semilogy(ax, frames, max(clean(4).error, 1e-4), '-', 'Color', rust, 'LineWidth', 0.9);
set(ax, 'YScale', 'log');
grid(ax, 'on');
xlim(ax, [frames(1), frames(end)]);
xlabel(ax, 'Frame');
ylabel(ax, 'Rotation error (deg, log scale)');
legend(ax, {'Five-point MSAC', 'TESO kernel', 'Squared loss'}, 'Location', 'northeast');
print(fig, fullfile(outputDir, 'baseline_comparison.png'), '-dpng', '-r150');
close(fig);

fig = new_figure(790, 380);
ax = axes('Parent', fig);
hold(ax, 'on');
for g = 1:numel(cfg.dropout_lengths)
    b = cfg.dropout_starts_zero_based(g) + 1;
    e = b + cfg.dropout_lengths(g) - 1;
    patch(ax, [frames(b)-0.5, frames(e)+0.5, frames(e)+0.5, frames(b)-0.5], ...
        [1e-4, 1e-4, 360, 360], [0.87, 0.89, 0.91], ...
        'EdgeColor', 'none', 'HandleVisibility', 'off');
end
semilogy(ax, frames, max(dropout(1).error, 1e-4), '-', 'Color', teal, 'LineWidth', 1.25);
semilogy(ax, frames, max(dropout(2).error, 1e-4), '-', 'Color', navy, 'LineWidth', 1);
set(ax, 'YScale', 'log', 'Layer', 'top');
grid(ax, 'on');
xlim(ax, [frames(1), frames(end)]);
upperLimit = 10^ceil(log10(max(1e-3, max(vertcat(dropout.error)))));
ylim(ax, [1e-4, upperLimit]);
xlabel(ax, 'Frame');
ylabel(ax, 'Rotation error (deg, log scale)');
legend(ax, {'TESO kernel', 'Five-point MSAC'}, 'Location', 'northeast');
title(ax, 'Shading marks the 5-, 15-, and 30-frame gaps');
print(fig, fullfile(outputDir, 'dropout.png'), '-dpng', '-r150');
close(fig);

% Pick the worst kernel frame automatically and use the same verified subset
% to visualize what the recovered rotation does to its epipolar lines.
[~, i] = max(clean(3).error);
matches = unique(matches{i}, 'rows', 'stable');
left = [matches(:, 1:2), ones(size(matches, 1), 1)]';
right = [matches(:, 3:4), ones(size(matches, 1), 1)]';
R = angles_to_rotation(data.labels(i, :));
t = cfg.translation_left_to_right_m(:);
t = t / norm(t);
crossT = [0, -t(3), t(2); t(3), 0, -t(1); -t(2), t(1), 0];
truthLines = crossT * R * left;
knownResidual = abs(sum(truthLines .* right, 1)) ./ hypot(truthLines(1, :), truthLines(2, :));
good = find(knownResidual * cfg.focal_length_px < cfg.baseline_threshold_px);
[~, sorted] = sort(right(2, good));
chosen = good(sorted(unique(round(linspace(1, numel(good), min(9, numel(good)))))));
fitLines = crossT * clean(3).rotations(:, :, i) * left(:, chosen);
F = fopen(fullfile(outputDir, 'diagnostic.txt'), 'w');
if F < 0
    error('Cannot write figure diagnostics.');
end
fileCleanup = onCleanup(@() fclose(F));
fprintf(F, 'Drive %s, frame %d, kernel rotation error %.8f deg, %d/%d unique tentative pairs within %.2f px of the ground-truth epipolar line under the fixed-translation model.\n', ...
    data.drive, frames(i), clean(3).error(i), numel(good), size(matches, 1), cfg.baseline_threshold_px);
clear fileCleanup

overlay = imread(data.right{i});
if size(overlay, 3) == 1
    overlay = repmat(overlay, [1, 1, 3]);
end
[height, width, ~] = size(overlay);
[u, v] = meshgrid(1:width, 1:height);
cx = cfg.principal_point_px(1) + 1;
cy = cfg.principal_point_px(2) + 1;
f = cfg.focal_length_px;
lineMask = false(height, width);
pointMask = false(height, width);
for j = 1:numel(chosen)
    line = fitLines(:, j);
    distance = abs(line(1) * (u - cx) + line(2) * (v - cy) + f * line(3)) / ...
        hypot(line(1), line(2));
    lineMask = lineMask | distance < 0.85;
    distance = hypot(u - (right(1, chosen(j)) * f + cx), v - (right(2, chosen(j)) * f + cy));
    pointMask = pointMask | (distance >= 4 & distance < 6.5);
end
colors = uint8([255, 195, 46; 0, 240, 255]);
for channel = 1:3
    band = overlay(:, :, channel);
    band(lineMask) = colors(1, channel);
    band(pointMask) = colors(2, channel);
    overlay(:, :, channel) = band;
end
imwrite(overlay, fullfile(outputDir, 'failure_case.png'));
end

function fig = new_figure(w, h)
fig = figure('Visible', 'off', 'Color', 'white', 'Position', [100, 100, w, h]);
set(fig, 'PaperPositionMode', 'auto');
end
