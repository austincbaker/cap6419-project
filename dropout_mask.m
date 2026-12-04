function missing = dropout_mask(n, cfg)
missing = false(n, 1);
starts = cfg.dropout_starts_zero_based(:) + 1;
lengths = cfg.dropout_lengths(:);
if numel(starts) ~= numel(lengths) || any(starts < 2) || any(lengths < 1) || ...
        any(diff(starts) < lengths(1:end-1) + cfg.recovery_frames) || ...
        any(starts + lengths + cfg.recovery_frames - 1 > n)
    error('Each dropout must fit in the clip and leave a separate recovery interval.');
end
for g = 1:numel(starts)
    missing(starts(g):starts(g) + lengths(g) - 1) = true;
end
end
