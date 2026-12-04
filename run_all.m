function run_all(dataRoot, outputRoot, octaveCache)
%RUN_ALL Reproduce the experiments after extracting the two CARLA-Drift clips.
root = fileparts(mfilename('fullpath'));
if nargin < 1 || isempty(dataRoot)
    dataRoot = fullfile(root, 'data');
end
if nargin < 2 || isempty(outputRoot)
    outputRoot = fullfile(root, 'results');
end
if nargin < 3
    octaveCache = '';
end
cfg = jsondecode(fileread(fullfile(root, 'config.json')));
verify_geometry(cfg);
dev = load_carla_split(fullfile(dataRoot, 'dev'));
test = load_carla_split(fullfile(dataRoot, 'test'));
if strcmp(dev.drive, test.drive)
    error('Development and test clips must come from different drives.');
end
missing = dropout_mask(numel(test.frames), cfg);
if isempty(octaveCache)
    backend = 'MATLAB Computer Vision Toolbox SIFT and five-point MSAC';
    devMatches = cached_matlab_matches(dev, cfg, outputRoot);
    testMatches = cached_matlab_matches(test, cfg, outputRoot);
    devMsac = matlab_msac(devMatches, false(size(dev.frames)), cfg);
    testMsac = matlab_msac(testMatches, false(size(test.frames)), cfg);
    dropoutMsac = matlab_msac(testMatches, missing, cfg);
else
    cache = load(octaveCache);
    if ~isequal(orderfields(jsondecode(cache.config_json)), orderfields(cfg)) || ...
            ~isequal(dev.frames, cache.dev_frames) || ~isequal(test.frames, cache.test_frames) || ...
            ~strcmp(dev.drive, cache.dev_drive) || ~strcmp(test.drive, cache.test_drive)
        error('Rebuild the OpenCV cache for these clips and the current config.json.');
    end
    backend = cache.backend;
    devMatches = cache.dev_matches;
    testMatches = cache.test_matches;
    devMsac = cache.dev_msac;
    testMsac = cache.test_msac;
    dropoutMsac = cache.dropout_msac;
end

if ~exist(outputRoot, 'dir')
    mkdir(outputRoot);
end
devResult = run_clean(dev, devMatches, devMsac, cfg);
testResult = run_clean(test, testMatches, testMsac, cfg);
[dropAngles, dropRotations] = track_rotations(testMatches, missing, cfg, true);
dropoutResult = evaluate(test, {'TESO kernel', 'Five-point MSAC'}, ...
    {dropAngles, dropoutMsac.angles}, {dropRotations, dropoutMsac.rotations});
write_summary(fullfile(outputRoot, 'summary.csv'), devResult, testResult);
write_curves(fullfile(outputRoot, 'test_frames.csv'), test, testResult, false(size(missing)));
write_curves(fullfile(outputRoot, 'dropout_frames.csv'), test, dropoutResult, missing);
write_dropout(fullfile(outputRoot, 'dropout_summary.csv'), test, dropoutResult, cfg);
write_run_info(fullfile(outputRoot, 'run_info.txt'), dev, test, backend, devMsac, testMsac);
make_figures(outputRoot, test, testMatches, testResult, dropoutResult, cfg);
fprintf('Finished. See %s\n', outputRoot);
end

function matches = cached_matlab_matches(data, cfg, outputRoot)
% Cache descriptors' resulting matches without mixing distinct clips or settings.
cacheDir = fullfile(outputRoot, 'cache');
if ~exist(cacheDir, 'dir')
    mkdir(cacheDir);
end
cacheFile = fullfile(cacheDir, sprintf('%s_%03d_%03d.mat', data.drive, data.frames(1), data.frames(end)));
featureSettings = [cfg.focal_length_px, cfg.principal_point_px(:)', ...
    cfg.features_per_view, cfg.descriptor_neighbors];
if exist(cacheFile, 'file') == 2
    prior = load(cacheFile);
    if isequal(prior.featureSettings, featureSettings)
        matches = prior.matches;
        return
    end
end
matches = sift_candidates(data, cfg);
save(cacheFile, 'matches', 'featureSettings');
end

function result = run_clean(data, matches, msac, cfg)
n = numel(data.frames);
missing = false(n, 1);
[kernelAngles, kernelRotations] = track_rotations(matches, missing, cfg, true);
[squaredAngles, squaredRotations] = track_rotations(matches, missing, cfg, false);
result = evaluate(data, {'Fixed calibration', 'Five-point MSAC', 'TESO kernel', 'Squared loss'}, ...
    {zeros(n, 3), msac.angles, kernelAngles, squaredAngles}, ...
    {repmat(eye(3), 1, 1, n), msac.rotations, kernelRotations, squaredRotations});
end

function result = evaluate(data, names, angles, rotations)
n = numel(data.frames);
for m = 1:numel(names)
    result(m).name = names{m}; %#ok<AGROW>
    result(m).angles = angles{m};
    result(m).rotations = rotations{m};
    result(m).axisMAE = mean(abs(data.labels - angles{m}), 1);
    errorDeg = zeros(n, 1);
    for i = 1:n
        relative = angles_to_rotation(data.labels(i, :))' * rotations{m}(:, :, i);
        cosAngle = (trace(relative) - 1) / 2;
        errorDeg(i) = acosd(max(-1, min(1, cosAngle)));
    end
    result(m).error = errorDeg;
end
end

function write_summary(path, dev, test)
file = open_csv(path, 'split,method,mae_x_deg,mae_y_deg,mae_z_deg,mean_geodesic_deg,median_geodesic_deg');
cleanup = onCleanup(@() fclose(file));
parts = {'dev', 'test'};
rows = {dev, test};
for s = 1:numel(parts)
    for m = 1:numel(rows{s})
        row = rows{s}(m);
        fprintf(file, '%s,%s,%.8f,%.8f,%.8f,%.8f,%.8f\n', ...
            parts{s}, row.name, row.axisMAE, mean(row.error), median(row.error));
    end
end
end

function write_curves(path, data, methods, missing)
file = open_csv(path, 'frame,missing,method,gt_x_deg,gt_y_deg,gt_z_deg,x_deg,y_deg,z_deg,geodesic_deg');
cleanup = onCleanup(@() fclose(file));
for i = 1:numel(data.frames)
    for m = 1:numel(methods)
        fprintf(file, '%d,%d,%s,%.8f,%.8f,%.8f,%.8f,%.8f,%.8f,%.8f\n', ...
            data.frames(i), missing(i), methods(m).name, data.labels(i, :), ...
            methods(m).angles(i, :), methods(m).error(i));
    end
end
end

function write_dropout(path, data, methods, cfg)
file = open_csv(path, 'first_missing_frame,duration_frames,method,peak_gap_error_deg,mean_recovery_error_deg');
cleanup = onCleanup(@() fclose(file));
for g = 1:numel(cfg.dropout_lengths)
    start = cfg.dropout_starts_zero_based(g) + 1;
    length = cfg.dropout_lengths(g);
    stop = start + length - 1;
    recovery = stop + (1:cfg.recovery_frames);
    for m = 1:numel(methods)
        fprintf(file, '%d,%d,%s,%.8f,%.8f\n', data.frames(start), length, ...
            methods(m).name, max(methods(m).error(start:stop)), mean(methods(m).error(recovery)));
    end
end
end

function write_run_info(path, dev, test, backend, devMsac, testMsac)
file = open_csv(path, 'CARLA-Drift stereo calibration experiment');
cleanup = onCleanup(@() fclose(file));
fprintf(file, 'Runtime: %s\nFeature and classical baseline backend: %s\n', version, backend);
fprintf(file, 'Development drive: %s, frames %03d–%03d, MSAC updates %d/%d\n', ...
    dev.drive, dev.frames(1), dev.frames(end), nnz(devMsac.updated), numel(dev.frames));
fprintf(file, 'Test drive: %s, frames %03d–%03d, MSAC updates %d/%d\n', ...
    test.drive, test.frames(1), test.frames(end), nnz(testMsac.updated), numel(test.frames));
end

function file = open_csv(path, header)
file = fopen(path, 'w');
if file < 0
    error('Cannot write %s.', path);
end
fprintf(file, '%s\n', header);
end
