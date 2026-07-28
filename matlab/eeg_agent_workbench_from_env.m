function eeg_agent_workbench_from_env
% Audited, non-interactive EEGLAB workbench entrypoint.
action = string(getenv('EEG_AGENT_WORKBENCH_ACTION'));
configPath = getenv('EEG_AGENT_WORKBENCH_CONFIG');
stagingPath = getenv('EEG_AGENT_WORKBENCH_STAGING');
resultPath = getenv('EEG_AGENT_WORKBENCH_RESULT');
eeglabRoot = getenv('EEG_AGENT_EEGLAB_ROOT');
cleanRoot = getenv('EEG_AGENT_CLEANRAWDATA_ROOT');
must_file(configPath, 'configuration');
must_dir(stagingPath, 'staging directory');
must_dir(eeglabRoot, 'EEGLAB root');
config = jsondecode(fileread(configPath));

addpath(eeglabRoot);
if ~isempty(cleanRoot) && isfolder(cleanRoot)
    addpath(genpath(cleanRoot));
end
eeglab('nogui');

switch action
    case "recording_probe"
        result = recording_probe(config, stagingPath);
    case "recording_apply"
        result = recording_apply(config, stagingPath);
    case "continuous_qc"
        result = continuous_qc(config, stagingPath);
    case "continuous_apply"
        result = continuous_apply(config, stagingPath);
    case "ica_fit"
        result = ica_fit(config, stagingPath);
    case "ica_apply"
        result = ica_apply(config, stagingPath);
    case "epoch_propose"
        result = epoch_propose(config, stagingPath);
    case "epoch_apply"
        result = epoch_apply(config, stagingPath);
    case "tfr_analyze"
        result = tfr_analyze(config, stagingPath);
    otherwise
        error('EEGAgent:UnknownAction', 'Unknown workbench action: %s', action);
end
result.action = char(action);
result.matlab_version = version;
result.eeglab_version = eeg_getversion;
result.output_manifest = output_manifest(stagingPath);
write_json(resultPath, result);
end

function result = recording_probe(config, staging) %#ok<INUSD>
paths = string_list(config.paths);
if isempty(paths)
    error('EEGAgent:NoRecordings', 'At least one recording is required.');
end
sets = cell(1, numel(paths));
recordings = repmat(struct('path', '', 'sampling_rate', 0, 'channel_count', 0, ...
    'point_count', 0, 'event_count', 0, 'event_types', {{}}, ...
    'suggested_crop_end_sample', 0, 'interruption_gap_samples', 0), numel(paths), 1);
for i = 1:numel(paths)
    sets{i} = load_continuous(paths(i));
    types = event_types(sets{i});
    latencies = double([sets{i}.event.latency]);
    suggested = 0;
    gapSize = 0;
    uiCodes = ["21", "22", "23", "24", "25"];
    counts = zeros(1, numel(uiCodes));
    pendingUi = "";
    for eventIndex = 1:numel(types)
        if ismember(types(eventIndex), uiCodes)
            pendingUi = types(eventIndex);
        elseif ismember(types(eventIndex), ["201", "202"]) && strlength(pendingUi) > 0
            counts(uiCodes == pendingUi) = counts(uiCodes == pendingUi) + 1;
            if all(counts > 0) && isscalar(unique(counts))
                nextPrompt = find(types == "11" & ...
                    (1:numel(types)) > eventIndex, 1);
                if ~isempty(nextPrompt)
                    suggested = floor( ...
                        (latencies(eventIndex) + latencies(nextPrompt)) / 2);
                    gapSize = latencies(nextPrompt) - latencies(eventIndex);
                end
            end
            pendingUi = "";
        end
    end
    recordings(i) = struct( ...
        'path', char(paths(i)), ...
        'sampling_rate', double(sets{i}.srate), ...
        'channel_count', double(sets{i}.nbchan), ...
        'point_count', double(sets{i}.pnts), ...
        'event_count', double(numel(sets{i}.event)), ...
        'event_types', {cellstr(unique(types, 'stable'))}, ...
        'suggested_crop_end_sample', double(suggested), ...
        'interruption_gap_samples', double(gapSize));
end
for i = 2:numel(sets)
    assert_compatible(sets{1}, sets{i});
end
cropEnds = zeros(1, numel(recordings));
if ~isempty(recordings)
    cropEnds(1) = recordings(1).suggested_crop_end_sample;
end
result = struct( ...
    'recordings', recordings, ...
    'compatible', true, ...
    'suggested_crop_end_samples', cropEnds, ...
    'report_validation_sample', 422628, ...
    'report_sample_delta', ...
        double(cropEnds(1) - 422628));
end

function result = recording_apply(config, staging)
paths = string_list(config.paths);
if isempty(paths)
    error('EEGAgent:NoRecordings', 'At least one recording is required.');
end
cropEnds = [];
if isfield(config, 'crop_end_samples')
    cropEnds = double(config.crop_end_samples);
end
sets = cell(1, numel(paths));
for i = 1:numel(paths)
    sets{i} = load_continuous(paths(i));
    if i <= numel(cropEnds) && cropEnds(i) > 0 && cropEnds(i) < sets{i}.pnts
        sets{i} = pop_select(sets{i}, 'point', [1 floor(cropEnds(i))]);
    end
    sets{i} = eeg_checkset(sets{i}, 'eventconsistency');
end
for i = 2:numel(sets)
    assert_compatible(sets{1}, sets{i});
end
EEG = sets{1};
for i = 2:numel(sets)
    EEG = pop_mergeset(EEG, sets{i}, 0);
end
EEG.setname = 'recording_merged';
EEG = eeg_checkset(EEG, 'eventconsistency');
save_pair(EEG, staging, 'recording_merged');
result = struct( ...
    'sampling_rate', double(EEG.srate), ...
    'channel_count', double(EEG.nbchan), ...
    'point_count', double(EEG.pnts), ...
    'duration_seconds', double(EEG.pnts / EEG.srate), ...
    'event_count', double(numel(EEG.event)), ...
    'boundary_count', double(sum(event_types(EEG) == "boundary")), ...
    'crop_end_samples', cropEnds);
end

function result = continuous_qc(config, staging)
EEG = load_continuous(string(config.path));
[EEG, auxiliary] = remove_auxiliary(EEG, string_list(config.auxiliary_channels));
[EEG, coordStatus, missing] = ensure_coordinates(EEG);
[frequency, powerValue] = median_psd(EEG.data, EEG.srate);
line50 = band_peak(frequency, powerValue, 49, 51);
line60 = band_peak(frequency, powerValue, 59, 61);
save_psd(frequency, powerValue, fullfile(staging, 'continuous_qc_psd.png'), 'Raw median PSD');

removed = strings(0);
if exist('pop_clean_rawdata', 'file') == 2
    probe_clean_rawdata();
    candidate = pop_clean_rawdata(EEG, ...
        'FlatlineCriterion', double(config.flatline_max_seconds), ...
        'ChannelCriterion', double(config.channel_correlation_min), ...
        'LineNoiseCriterion', double(config.line_noise_criterion), ...
        'Highpass', 'off', 'BurstCriterion', 'off', 'WindowCriterion', 'off');
    removed = setdiff(channel_labels(EEG), channel_labels(candidate), 'stable');
end
result = struct( ...
    'sampling_rate', double(EEG.srate), ...
    'eeg_channels', {cellstr(channel_labels(EEG))}, ...
    'auxiliary_channels', {cellstr(auxiliary)}, ...
    'channel_location_status', char(coordStatus), ...
    'channels_without_locations', {cellstr(missing)}, ...
    'bad_channel_candidates', {cellstr(removed)}, ...
    'line_50_db', line50, ...
    'line_60_db', line60, ...
    'recommended_line_hz', double(50 + 10 * (line60 > line50)), ...
    'numerical_rank', double(rank(double(EEG.data(:, 1:min(EEG.pnts, 100000)))')));
end

function result = continuous_apply(config, staging)
EEG = load_continuous(string(config.path));
[EEG, auxiliary] = remove_auxiliary(EEG, string_list(config.auxiliary_channels));
[EEG, coordStatus, missing] = ensure_coordinates(EEG);
bad = string_list(config.bad_channels);
if coordStatus ~= "complete" && ~isempty(bad)
    error('EEGAgent:MissingCoordinates', ...
        'Complete coordinates are required for interpolation/topography: %s', ...
        strjoin(missing, ', '));
end
originalLocs = EEG.chanlocs;
if ~isempty(bad)
    missingBad = setdiff(bad, channel_labels(EEG));
    if ~isempty(missingBad)
        error('EEGAgent:UnknownBadChannel', 'Unknown bad channels: %s', strjoin(missingBad, ', '));
    end
    EEG = pop_select(EEG, 'nochannel', cellstr(bad));
    EEG = eeg_interp(EEG, originalLocs, 'spherical');
end
EEG = apply_reference(EEG, string(config.reference_mode), string_list(config.reference_channels));
analysis = pop_eegfiltnew(EEG, ...
    'locutoff', double(config.analysis_highpass_hz), ...
    'hicutoff', double(config.analysis_lowpass_hz), 'plotfreqz', 0);
icaCopy = pop_eegfiltnew(EEG, ...
    'locutoff', double(config.ica_highpass_hz), ...
    'hicutoff', double(config.ica_lowpass_hz), 'plotfreqz', 0);
if logical(config.asr_enabled)
    if exist('pop_clean_rawdata', 'file') ~= 2
        error('EEGAgent:MissingCleanRawdata', 'ASR requested but Clean Rawdata is unavailable.');
    end
    probe_clean_rawdata();
    analysis = pop_clean_rawdata(analysis, ...
        'FlatlineCriterion', 'off', 'ChannelCriterion', 'off', ...
        'LineNoiseCriterion', 'off', 'Highpass', 'off', ...
        'BurstCriterion', double(config.asr_burst_criterion), ...
        'WindowCriterion', 'off', 'BurstRejection', 'off');
    icaCopy = pop_clean_rawdata(icaCopy, ...
        'FlatlineCriterion', 'off', 'ChannelCriterion', 'off', ...
        'LineNoiseCriterion', 'off', 'Highpass', 'off', ...
        'BurstCriterion', double(config.asr_burst_criterion), ...
        'WindowCriterion', 'off', 'BurstRejection', 'off');
end
analysis.setname = 'continuous_analysis';
icaCopy.setname = 'continuous_ica';
save_pair(analysis, staging, 'continuous_analysis');
save_pair(icaCopy, staging, 'continuous_ica');
[fa, pa] = median_psd(analysis.data, analysis.srate);
save_psd(fa, pa, fullfile(staging, 'continuous_analysis_psd.png'), 'Analysis-band median PSD');
save_bad_channels(originalLocs, bad, coordStatus, ...
    fullfile(staging, 'continuous_bad_channels.png'));
result = struct( ...
    'sampling_rate', double(analysis.srate), ...
    'channel_count', double(analysis.nbchan), ...
    'auxiliary_channels', {cellstr(auxiliary)}, ...
    'interpolated_channels', {cellstr(bad)}, ...
    'reference', char(string(config.reference_mode)), ...
    'numerical_rank', double(rank(double(icaCopy.data(:, 1:min(icaCopy.pnts, 100000)))')), ...
    'asr_enabled', logical(config.asr_enabled));
end

function result = ica_fit(config, staging)
analysis = load_continuous(string(config.analysis_path));
icaCopy = load_continuous(string(config.ica_path));
assert_compatible(analysis, icaCopy);
seed = double(config.random_seed);
rng(seed, 'twister');
dataRank = double(rank(double(icaCopy.data(:, 1:min(icaCopy.pnts, 200000)))'));
if isfield(config, 'rank') && double(config.rank) > 0
    dataRank = min(dataRank, double(config.rank));
end
icaCopy = pop_runica(icaCopy, 'icatype', 'runica', 'extended', 1, ...
    'pca', dataRank, 'interrupt', 'off');
analysis.icaweights = icaCopy.icaweights;
analysis.icasphere = icaCopy.icasphere;
analysis.icawinv = pinv(analysis.icaweights * analysis.icasphere);
analysis.icachansind = icaCopy.icachansind;
analysis = eeg_checkset(analysis);
if exist('iclabel', 'file') ~= 2
    error('EEGAgent:MissingICLabel', 'ICLabel is required.');
end
analysis = iclabel(analysis, 'default');
classes = string(analysis.etc.ic_classification.ICLabel.classes);
prob = double(analysis.etc.ic_classification.ICLabel.classifications);
artifactClasses = ["Eye", "Muscle", "Heart", "Line Noise", "Channel Noise"];
candidate = false(size(prob, 1), 1);
for i = 1:numel(artifactClasses)
    idx = find(strcmpi(classes, artifactClasses(i)), 1);
    if ~isempty(idx)
        candidate = candidate | prob(:, idx) >= double(config.probability_threshold);
    end
end
candidateIds = find(candidate);
save_component_grid(analysis, candidateIds, fullfile(staging, 'ica_candidates.png'));
for componentIndex = reshape(candidateIds, 1, [])
    name = sprintf('ica_IC%02d_review.png', componentIndex);
    save_component_review(analysis, componentIndex, prob(componentIndex, :), ...
        classes, fullfile(staging, name));
end
analysis.setname = 'ica_fitted';
save_pair(analysis, staging, 'ica_fitted');
result = struct( ...
    'component_count', double(size(prob, 1)), ...
    'numerical_rank', dataRank, ...
    'random_seed', seed, ...
    'classes', {cellstr(classes)}, ...
    'probabilities', prob, ...
    'candidate_components', candidateIds(:)');
end

function result = ica_apply(config, staging)
EEG = load_continuous(string(config.path));
selected = unique(double(config.selected_components(:)'));
if any(selected < 1) || any(selected > size(EEG.icaweights, 1))
    error('EEGAgent:InvalidComponent', 'Selected ICA component is out of range.');
end
if ~isempty(selected)
    EEG = pop_subcomp(EEG, selected, 0);
end
EEG.setname = 'ica_clean';
save_pair(EEG, staging, 'ica_clean');
result = struct( ...
    'removed_components', selected, ...
    'remaining_components', double(size(EEG.icaweights, 1)));
end

function result = epoch_propose(config, staging)
EEG = load_continuous(string(config.path));
[epochs, metrics, candidates] = make_epochs(EEG, config);
save_epoch_qc(metrics, candidates, fullfile(staging, 'epoch_candidates.png'));
result = struct( ...
    'epoch_count', double(epochs.trials), ...
    'candidate_epochs', candidates(:)', ...
    'max_abs_uv', metrics.max_abs_uv(:)', ...
    'joint_probability_z', metrics.joint_z(:)', ...
    'abnormal_channel_fraction', metrics.abnormal_fraction(:)');
end

function result = epoch_apply(config, staging)
EEG = load_continuous(string(config.path));
[epochs, metrics, candidates] = make_epochs(EEG, config); %#ok<ASGLU>
selected = unique(double(config.selected_epochs(:)'));
if any(selected < 1) || any(selected > epochs.trials)
    error('EEGAgent:InvalidEpoch', 'Selected epoch is out of range.');
end
if ~isempty(selected)
    reject = false(1, epochs.trials);
    reject(selected) = true;
    epochs = pop_rejepoch(epochs, reject, 0);
end
suffix = "";
if isfield(config, 'output_suffix'), suffix = string(config.output_suffix); end
erpStem = "epochs_erp_clean" + suffix;
epochs.setname = char(erpStem);
save_pair(epochs, staging, char(erpStem));
tfr = pop_epoch(EEG, cellstr(string_list(config.event_types)), ...
    double(config.tfr_window_seconds), 'epochinfo', 'yes');
tfr = eeg_checkset(tfr);
if ~isempty(selected)
    rejectTfr = false(1, tfr.trials);
    rejectTfr(selected) = true;
    tfr = pop_rejepoch(tfr, rejectTfr, 0);
end
tfrStem = "epochs_tfr_clean" + suffix;
tfr.setname = char(tfrStem);
save_pair(tfr, staging, char(tfrStem));
result = struct( ...
    'initial_epoch_count', double(numel(metrics.max_abs_uv)), ...
    'removed_epochs', selected, ...
    'accepted_epoch_count', double(epochs.trials), ...
    'tfr_epoch_count', double(tfr.trials));
end

function result = tfr_analyze(config, staging)
pathValue = string(config.path);
[folder, name, ext] = fileparts(pathValue);
EEG = pop_loadset('filename', char(name + ext), 'filepath', char(folder));
channels = string_list(config.channels);
conditions = string_list(config.event_types);
summary = repmat(struct('channel', '', 'condition', '', 'theta_db', 0, 'alpha_db', 0), ...
    numel(channels) * numel(conditions), 1);
summaryCount = 0;
for c = 1:numel(channels)
    chan = find(strcmpi(channel_labels(EEG), channels(c)), 1);
    if isempty(chan), continue; end
    for k = 1:numel(conditions)
        indices = find(epoch_event_matches(EEG, conditions(k)));
        if isempty(indices), continue; end
        data = reshape(EEG.data(chan, :, indices), 1, []);
        [ersp, itc, powbase, times, freqs] = newtimef(data, EEG.pnts, ...
            [EEG.xmin EEG.xmax] * 1000, EEG.srate, [3 0.5], ...
            'freqs', double(config.frequency_hz), ...
            'baseline', double(config.baseline_ms), ...
            'plotersp', 'off', 'plotitc', 'off', 'verbose', 'off');
        theta = mean(ersp(freqs >= 4 & freqs <= 7, times >= 0 & times <= 800), 'all');
        alpha = mean(ersp(freqs >= 8 & freqs <= 12, times >= 0 & times <= 800), 'all');
        summaryCount = summaryCount + 1;
        summary(summaryCount) = struct('channel', char(channels(c)), ...
            'condition', char(conditions(k)), 'theta_db', double(theta), ...
            'alpha_db', double(alpha));
        name = sprintf('tfr_%s_%s.png', safe_name(channels(c)), safe_name(conditions(k)));
        save_tfr(ersp, abs(itc), times, freqs, fullfile(staging, name), ...
            channels(c) + " " + conditions(k));
        save(fullfile(staging, replace(name, '.png', '.mat')), ...
            'ersp', 'itc', 'powbase', 'times', 'freqs', '-v7');
    end
end
summary = summary(1:summaryCount);
result = struct('summary', summary, 'channels', {cellstr(channels)}, ...
    'conditions', {cellstr(conditions)});
end

function [epochs, metrics, candidates] = make_epochs(EEG, config)
epochs = pop_epoch(EEG, cellstr(string_list(config.event_types)), ...
    double(config.epoch_window_seconds), 'epochinfo', 'yes');
epochs = pop_rmbase(epochs, double(config.baseline_ms));
dataUv = double(epochs.data) * unit_scale_uv(epochs);
maxAbs = squeeze(max(max(abs(dataUv), [], 1), [], 2));
channelMax = squeeze(max(abs(dataUv), [], 2));
abnormal = squeeze(mean(channelMax > double(config.amplitude_threshold_uv), 1));
trialPower = squeeze(mean(mean(dataUv.^2, 1), 2));
maxAbs = maxAbs(:);
abnormal = abnormal(:);
trialPower = trialPower(:);
jointZ = abs((trialPower - median(trialPower)) ./ ...
    max(1e-12, 1.4826 * median(abs(trialPower - median(trialPower)))));
candidates = find(maxAbs > double(config.amplitude_threshold_uv) | ...
    jointZ > double(config.joint_probability_z) | abnormal > 0.2);
metrics = struct('max_abs_uv', maxAbs, 'joint_z', jointZ, ...
    'abnormal_fraction', abnormal);
end

function EEG = load_continuous(pathValue)
[folder, name, ext] = fileparts(pathValue);
switch lower(ext)
    case '.set'
        EEG = pop_loadset('filename', char(name + ext), 'filepath', char(folder));
    case '.vhdr'
        EEG = pop_loadbv(char(folder), char(name + ext), [], []);
    otherwise
        error('EEGAgent:UnsupportedFormat', 'Only SET and BrainVision VHDR are mutable.');
end
if EEG.trials ~= 1
    error('EEGAgent:NotContinuous', 'Expected a continuous dataset.');
end
end

function [EEG, removed] = remove_auxiliary(EEG, requested)
labels = channel_labels(EEG);
if isempty(requested)
    mask = startsWith(lower(labels), ["x_dir", "y_dir", "z_dir"]);
    requested = labels(mask);
end
removed = intersect(requested, labels, 'stable');
if ~isempty(removed)
    EEG = pop_select(EEG, 'nochannel', cellstr(removed));
end
end

function [EEG, status, missing] = ensure_coordinates(EEG)
labels = channel_labels(EEG);
valid = valid_coordinates(EEG);
if ~all(valid)
    lookup = which('standard_1005.elc');
    if ~isempty(lookup)
        EEG = pop_chanedit(EEG, 'lookup', lookup);
    end
end
valid = valid_coordinates(EEG);
missing = labels(~valid);
if all(valid), status = "complete";
elseif any(valid), status = "partial";
else, status = "missing";
end
end

function valid = valid_coordinates(EEG)
valid = false(1, EEG.nbchan);
for i = 1:EEG.nbchan
    loc = EEG.chanlocs(i);
    valid(i) = isfield(loc, 'X') && isfield(loc, 'Y') && isfield(loc, 'Z') && ...
        ~isempty(loc.X) && ~isempty(loc.Y) && ~isempty(loc.Z) && ...
        all(isfinite([double(loc.X) double(loc.Y) double(loc.Z)]));
end
end

function EEG = apply_reference(EEG, mode, channels)
if mode == "channels"
    indices = find(ismember(lower(channel_labels(EEG)), lower(channels)));
    if numel(indices) ~= numel(channels)
        error('EEGAgent:MissingReference', 'Requested reference channel is missing.');
    end
    EEG = pop_reref(EEG, indices, 'keepref', 'on');
elseif mode == "average"
    EEG = pop_reref(EEG, []);
elseif mode ~= "keep_existing"
    error('EEGAgent:InvalidReference', 'Unsupported reference mode.');
end
end

function probe_clean_rawdata
required = {'FlatlineCriterion', 'ChannelCriterion', 'LineNoiseCriterion', ...
    'BurstCriterion', 'WindowCriterion'};
text = fileread(which('pop_clean_rawdata'));
for i = 1:numel(required)
    if ~contains(text, required{i})
        error('EEGAgent:UnsupportedCleanRawdata', ...
            'Clean Rawdata lacks parameter %s.', required{i});
    end
end
end

function assert_compatible(a, b)
if a.srate ~= b.srate || a.nbchan ~= b.nbchan || ...
        ~all(strcmpi(channel_labels(a), channel_labels(b)))
    error('EEGAgent:IncompatibleRecordings', ...
        'Recordings must have identical sample rates and channel labels.');
end
end

function save_pair(EEG, folder, stem)
pop_saveset(EEG, 'filename', [stem '.set'], 'filepath', folder, 'savemode', 'twofiles');
if ~isfile(fullfile(folder, [stem '.set'])) || ~isfile(fullfile(folder, [stem '.fdt']))
    error('EEGAgent:MissingOutput', 'Expected SET/FDT pair was not produced.');
end
end

function labels = channel_labels(EEG)
labels = strings(1, EEG.nbchan);
for i = 1:EEG.nbchan
    labels(i) = string(EEG.chanlocs(i).labels);
end
end

function types = event_types(EEG)
types = strings(1, numel(EEG.event));
for i = 1:numel(EEG.event)
    types(i) = normalize_event(EEG.event(i).type);
end
end

function value = normalize_event(raw)
value = strtrim(string(raw));
value = regexprep(value, '^S\s*', '');
end

function match = epoch_event_matches(EEG, condition)
match = false(1, EEG.trials);
for i = 1:EEG.trials
    values = string(EEG.epoch(i).eventtype);
    match(i) = any(normalize_event(values) == normalize_event(condition));
end
end

function [f, p] = median_psd(data, srate)
nfft = max(256, 2^nextpow2(min(size(data, 2), round(srate * 4))));
[pxx, f] = pwelch(double(data'), [], [], nfft, srate);
p = median(10 * log10(max(pxx, realmin)), 2);
end

function value = band_peak(f, p, lo, hi)
mask = f >= lo & f <= hi;
if any(mask), value = double(max(p(mask))); else, value = -Inf; end
end

function save_psd(f, p, pathValue, titleValue)
fig = figure('Visible', 'off', 'Color', 'w');
plot(f, p, 'LineWidth', 1.2); xlim([0 min(100, max(f))]); grid on;
xlabel('Frequency (Hz)'); ylabel('Median PSD (dB)'); title(titleValue);
saveas(fig, pathValue); close(fig);
end

function save_bad_channels(locs, bad, coordStatus, pathValue)
fig = figure('Visible', 'off', 'Color', 'w');
if coordStatus ~= "complete"
    axis off;
    text(0.5, 0.5, ...
        "Topography unavailable: channel coordinates are incomplete.", ...
        'HorizontalAlignment', 'center');
elseif isempty(bad)
    topoplot(zeros(1, numel(locs)), locs, 'electrodes', 'labelpoint');
else
    values = zeros(1, numel(locs));
    labels = string({locs.labels});
    values(ismember(labels, bad)) = 1;
    topoplot(values, locs, 'electrodes', 'labelpoint', 'maplimits', [0 1]);
end
title('Approved bad/interpolated channels'); saveas(fig, pathValue); close(fig);
end

function save_component_grid(EEG, ids, pathValue)
if isempty(ids), ids = 1:min(20, size(EEG.icaweights, 1)); end
ids = ids(1:min(numel(ids), 20));
fig = figure('Visible', 'off', 'Color', 'w', 'Position', [0 0 1400 900]);
if ~all(valid_coordinates(EEG))
    axis off;
    text(0.5, 0.5, ...
        "ICA topographies unavailable: channel coordinates are incomplete.", ...
        'HorizontalAlignment', 'center');
    saveas(fig, pathValue); close(fig); return;
end
cols = 5; rows = ceil(numel(ids) / cols);
for i = 1:numel(ids)
    subplot(rows, cols, i);
    topoplot(EEG.icawinv(:, ids(i)), EEG.chanlocs, 'electrodes', 'off');
    title(sprintf('IC%d', ids(i)));
end
saveas(fig, pathValue); close(fig);
end

function save_component_review(EEG, id, probability, classes, pathValue)
weights = double(EEG.icaweights(id, :) * EEG.icasphere);
activation = weights * double(EEG.data(EEG.icachansind, :));
seconds = (0:numel(activation)-1) / EEG.srate;
windowPoints = min(numel(activation), max(1, round(2 * EEG.srate)));
[~, peak] = max(abs(activation));
startPoint = max(1, min(numel(activation) - windowPoints + 1, ...
    peak - floor(windowPoints / 2)));
segment = startPoint:(startPoint + windowPoints - 1);
fig = figure('Visible', 'off', 'Color', 'w', 'Position', [0 0 1400 850]);
subplot(2,3,1);
if all(valid_coordinates(EEG))
    topoplot(EEG.icawinv(:, id), EEG.chanlocs, 'electrodes', 'off');
    title(sprintf('IC%d topography', id));
else
    axis off; text(0.5, 0.5, 'Topography unavailable', ...
        'HorizontalAlignment', 'center');
end
subplot(2,3,2);
bar(probability); xticks(1:numel(classes)); xticklabels(classes);
xtickangle(35); ylim([0 1]); title('ICLabel probabilities');
subplot(2,3,3);
[powerValue, frequency] = pwelch(activation', [], [], [], EEG.srate);
plot(frequency, 10 * log10(max(powerValue, realmin))); xlim([0 60]); grid on;
xlabel('Hz'); ylabel('dB'); title('Component spectrum');
subplot(2,3,[4 5]);
overview = 1:min(numel(activation), round(10 * EEG.srate));
plot(seconds(overview), activation(overview)); grid on;
xlabel('Seconds'); title('First 10 s activation');
subplot(2,3,6);
plot(seconds(segment) - seconds(segment(1)), activation(segment)); grid on;
xlabel('Seconds'); title('Representative peak-centered 2 s');
sgtitle(sprintf('ICA component %d review evidence', id));
saveas(fig, pathValue); close(fig);
end

function save_epoch_qc(metrics, candidates, pathValue)
fig = figure('Visible', 'off', 'Color', 'w', 'Position', [0 0 1200 700]);
subplot(2,1,1); plot(metrics.max_abs_uv); hold on;
scatter(candidates, metrics.max_abs_uv(candidates), 20, 'r', 'filled');
ylabel('Max |amplitude| (uV)'); grid on;
subplot(2,1,2); plot(metrics.joint_z); hold on;
scatter(candidates, metrics.joint_z(candidates), 20, 'r', 'filled');
ylabel('Robust joint z'); xlabel('Epoch'); grid on;
saveas(fig, pathValue); close(fig);
end

function save_tfr(ersp, itc, times, freqs, pathValue, titleValue)
fig = figure('Visible', 'off', 'Color', 'w', 'Position', [0 0 1200 500]);
subplot(1,2,1); imagesc(times, freqs, ersp); axis xy; colorbar;
xlabel('Time (ms)'); ylabel('Hz'); title(titleValue + " ERSP");
subplot(1,2,2); imagesc(times, freqs, itc); axis xy; colorbar;
xlabel('Time (ms)'); ylabel('Hz'); title(titleValue + " ITC");
saveas(fig, pathValue); close(fig);
end

function factor = unit_scale_uv(EEG)
% EEGLAB convention is microvolts for imported EEG. Keep the explicit hook
% for future unit metadata without silently rescaling current data.
factor = 1;
if isfield(EEG.etc, 'data_unit') && strcmpi(string(EEG.etc.data_unit), 'V')
    factor = 1e6;
end
end

function manifest = output_manifest(folder)
listing = dir(folder);
manifest = repmat(struct('name', '', 'sha256', '', 'size_bytes', 0), numel(listing), 1);
manifestCount = 0;
for i = 1:numel(listing)
    if listing(i).isdir || startsWith(listing(i).name, '.'), continue; end
    pathValue = fullfile(folder, listing(i).name);
    manifestCount = manifestCount + 1;
    manifest(manifestCount) = struct('name', listing(i).name, ...
        'sha256', sha256_file(pathValue), 'size_bytes', double(listing(i).bytes));
end
manifest = manifest(1:manifestCount);
end

function digest = sha256_file(pathValue)
stream = java.io.FileInputStream(java.io.File(pathValue));
cleanup = onCleanup(@() stream.close());
algorithm = java.security.MessageDigest.getInstance('SHA-256');
buffer = zeros(8192, 1, 'int8');
while true
    count = stream.read(buffer);
    if count == -1, break; end
    algorithm.update(buffer(1:count));
end
bytes = typecast(algorithm.digest(), 'uint8');
digest = lower(reshape(dec2hex(bytes, 2).', 1, []));
end

function write_json(pathValue, payload)
text = jsonencode(payload, 'PrettyPrint', true);
fileId = fopen(pathValue, 'w', 'n', 'UTF-8');
if fileId < 0, error('EEGAgent:WriteFailed', 'Unable to write result JSON.'); end
cleanup = onCleanup(@() fclose(fileId));
fprintf(fileId, '%s', text);
end

function values = string_list(raw)
if isempty(raw), values = strings(0); return; end
values = string(raw);
values = reshape(values, 1, []);
end

function must_file(pathValue, label)
if isempty(pathValue) || ~isfile(pathValue)
    error('EEGAgent:MissingInput', '%s is missing.', label);
end
end

function must_dir(pathValue, label)
if isempty(pathValue) || ~isfolder(pathValue)
    error('EEGAgent:MissingInput', '%s is missing.', label);
end
end

function value = safe_name(raw)
value = regexprep(char(raw), '[^A-Za-z0-9_-]', '_');
end
