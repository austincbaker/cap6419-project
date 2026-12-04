function data = load_carla_split(directory)
% Read file names and released XYZ labels in ascending frame order.
left = dir(fullfile(directory, '*_left.jpg'));
names = {left.name};
ids = cellfun(@(name) sscanf(name, '%d_left.jpg'), names);
[ids, order] = sort(ids(:));
if isempty(ids) || any(diff(ids) ~= 1)
    error('Expected a contiguous CARLA-Drift clip in %s.', directory);
end
left = left(order);
labels = dlmread(fullfile(directory, 'drift.txt'));
if size(labels, 2) ~= 3 || max(ids) >= size(labels, 1)
    error('Expected one XYZ rotation label for every extracted frame in %s.', directory);
end
data.drive = strtrim(fileread(fullfile(directory, 'drive.txt')));
data.frames = ids;
data.left = arrayfun(@(entry) fullfile(directory, entry.name), left, 'UniformOutput', false);
data.right = arrayfun(@(id) fullfile(directory, sprintf('%03d_right_drift.jpg', id)), ...
    ids, 'UniformOutput', false);
for i = 1:numel(data.right)
    if exist(data.right{i}, 'file') ~= 2
        error('Missing right image %s.', data.right{i});
    end
end
% The released labels describe camera orientation. The tracker uses the inverse map.
data.labels = -labels(ids + 1, :);
end
