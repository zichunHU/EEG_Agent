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
% EEGLAB 2019.1 may not scan BVA-io plugins in nogui mode.  The
% inspection entrypoint already guards this; keep the staged workbench
% BrainVision loader path consistent for recording/continuous actions.
ensure_brainvision_loader(eeglabRoot);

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
    uiCodes = string_list(config.event_types);
    responseCodes = string_list(config.response_events);
    blockBoundaries = string_list(config.block_boundary_events);
    cropBalanced = isfield(config, 'crop_after_balanced_block') && ...
        logical(config.crop_after_balanced_block);
    counts = zeros(1, numel(uiCodes));
    pendingUi = "";
    for eventIndex = 1:numel(types)
        if ismember(types(eventIndex), uiCodes)
            pendingUi = types(eventIndex);
        elseif ismember(types(eventIndex), responseCodes) && strlength(pendingUi) > 0
            counts(uiCodes == pendingUi) = counts(uiCodes == pendingUi) + 1;
            if cropBalanced && ~isempty(blockBoundaries) && ...
                    all(counts > 0) && isscalar(unique(counts))
                nextPrompt = find(ismember(types, blockBoundaries) & ...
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
    'recordings', {num2cell(recordings)}, ...
    'compatible', true, ...
    'suggested_crop_end_samples', {num2cell(cropEnds)});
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
    'crop_end_samples', {num2cell(cropEnds)});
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
originalSamplingRate = double(icaCopy.srate);
originalLabels = channel_labels(icaCopy);
excludedRequested = string_list(config.excluded_channels);
excludedMask = ismember(lower(originalLabels), lower(excludedRequested));
retainedAnalysisIndices = find(~excludedMask);
excludedChannels = originalLabels(excludedMask);
if numel(retainedAnalysisIndices) < 2
    error('EEGAgent:InsufficientIcaChannels', ...
        'At least two EEG channels must remain for ICA.');
end
if any(excludedMask)
    icaCopy = pop_select(icaCopy, 'channel', retainedAnalysisIndices);
end
requestedResampleRate = double(config.resample_rate_hz);
if ~isscalar(requestedResampleRate) || ~isfinite(requestedResampleRate) || ...
        requestedResampleRate <= 0
    error('EEGAgent:InvalidIcaResampleRate', ...
        'ICA resample rate must be a positive finite scalar.');
end
if requestedResampleRate < double(icaCopy.srate)
    if exist('pop_resample', 'file') ~= 2
        error('EEGAgent:MissingResample', 'EEGLAB pop_resample is required.');
    end
    icaCopy = pop_resample(icaCopy, requestedResampleRate);
end
seed = double(config.random_seed);
rng(seed, 'twister');
dataRank = double(rank(double(icaCopy.data(:, 1:min(icaCopy.pnts, 200000)))'));
if isfield(config, 'rank') && double(config.rank) > 0
    dataRank = min(dataRank, double(config.rank));
end
icaStartedAt = now;
icaMaxIterations = 512; % EEGLAB 2019.1 runica DEFAULT_MAXSTEPS; telemetry only.
icaPointCount = double(icaCopy.pnts) * double(icaCopy.trials);
fprintf(1, '[ICA] started_at=%s\n', datestr(icaStartedAt, 'yyyy-mm-ddTHH:MM:SS.FFF'));
fprintf(1, '[ICA] input channels=%d points=%d sampling_rate_hz=%.12g max_iterations=%d\n', ...
    double(icaCopy.nbchan), icaPointCount, double(icaCopy.srate), icaMaxIterations);
drawnow;
icaCopy = pop_runica(icaCopy, 'icatype', 'runica', 'extended', 1, ...
    'pca', dataRank, 'interrupt', 'off');
icaElapsedSeconds = (now - icaStartedAt) * 24 * 60 * 60;
fprintf(1, '[ICA] completed status=completed elapsed_seconds=%.3f max_iterations=%d\n', ...
    icaElapsedSeconds, icaMaxIterations);
drawnow;
analysis.icaweights = icaCopy.icaweights;
analysis.icasphere = icaCopy.icasphere;
analysis.icawinv = pinv(analysis.icaweights * analysis.icasphere);
analysis.icachansind = retainedAnalysisIndices;
analysis = eeg_checkset(analysis);
if exist('iclabel', 'file') ~= 2
    error('EEGAgent:MissingICLabel', 'ICLabel is required.');
end
% The default ICLabel mode computes a long-recording autocorrelation feature.
% On multi-hour BrainVision recordings this can dominate the run and leave the
% staged tool waiting for hours.  The lite classifier uses the same ICA
% decomposition/topography/PSD inputs, still returns component probabilities
% for review, and avoids that unbounded autocorrelation pass.
analysis = iclabel(analysis, 'lite');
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
    'analysis_sampling_rate', double(analysis.srate), ...
    'ica_sampling_rate', double(icaCopy.srate), ...
    'requested_ica_sampling_rate', requestedResampleRate, ...
    'analysis_channel_count', double(analysis.nbchan), ...
    'ica_channel_count', double(icaCopy.nbchan), ...
    'excluded_ica_channels', {cellstr(excludedChannels)}, ...
    'original_ica_sampling_rate', originalSamplingRate, ...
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
[epochs, metrics, candidates, trials] = make_epochs(EEG, config);
if response_metadata_enabled(config)
    save_trial_table(trials, fullfile(staging, 'trial_table.csv'));
end
save_epoch_qc(metrics, candidates, fullfile(staging, 'epoch_candidates.png'));
result = struct( ...
    'epoch_count', double(epochs.trials), ...
    'paired_response_count', double(sum(strlength(string({trials.response_code})) > 0)), ...
    'candidate_epochs', candidates(:)', ...
    'max_abs_uv', metrics.max_abs_uv(:)', ...
    'joint_probability_z', metrics.joint_z(:)', ...
    'abnormal_channel_fraction', metrics.abnormal_fraction(:)');
end

function result = epoch_apply(config, staging)
EEG = load_continuous(string(config.path));
[epochs, metrics, candidates, trials] = make_epochs(EEG, config); %#ok<ASGLU>
if response_metadata_enabled(config)
    save_trial_table(trials, fullfile(staging, 'trial_table.csv'));
end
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
if response_metadata_enabled(config), tfr = attach_trial_metadata(tfr, trials); end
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
    'paired_response_count', double(sum(strlength(string({trials.response_code})) > 0)), ...
    'tfr_epoch_count', double(tfr.trials));
end

function result = tfr_analyze(config, staging)
pathValue = string(config.path);
[folder, name, ext] = fileparts(pathValue);
EEG = pop_loadset('filename', char(name + ext), 'filepath', char(folder));
channels = string_list(config.channels);
conditions = string_list(config.event_types);
summary = struct('channel', {}, 'condition', {}, 'band_power_db', {}, ...
    'theta_db', {}, 'alpha_db', {});
summaryCount = 0;
bandNames = {};
if isfield(config, 'bands') && isstruct(config.bands)
    bandNames = fieldnames(config.bands);
end
for c = 1:numel(channels)
    chan = find(strcmpi(channel_labels(EEG), channels(c)), 1);
    if isempty(chan), continue; end
    for k = 1:numel(conditions)
        indices = find(epoch_event_matches(EEG, conditions(k)));
        if isempty(indices), continue; end
        data = reshape(EEG.data(chan, :, indices), 1, []);
        configuredWindow = double(config.time_window_ms);
        actualWindow = [EEG.xmin EEG.xmax] * 1000;
        if actualWindow(1) > configuredWindow(1) + 1 || actualWindow(2) < configuredWindow(2) - 1
            error('EEGAgent:TfrWindowMismatch', ...
                'Epoch data do not cover the configured TFR time window.');
        end
        [ersp, itc, powbase, times, freqs] = newtimef(data, EEG.pnts, ...
            actualWindow, EEG.srate, double(config.cycles), ...
            'freqs', double(config.frequency_hz), ...
            'baseline', double(config.baseline_ms), ...
            'plotersp', 'off', 'plotitc', 'off', 'verbose', 'off');
        bandPower = struct();
        for b = 1:numel(bandNames)
            bandConfig = config.bands.(bandNames{b});
            range = double(bandConfig.frequency_hz);
            bandPower.(bandNames{b}) = double(mean(ersp( ...
                freqs >= range(1) & freqs <= range(2), ...
                times >= double(config.summary_window_ms(1)) & ...
                times <= double(config.summary_window_ms(2))), 'all'));
        end
        theta = NaN;
        alpha = NaN;
        if isfield(bandPower, 'theta'), theta = bandPower.theta; end
        if isfield(bandPower, 'alpha'), alpha = bandPower.alpha; end
        summaryCount = summaryCount + 1;
        summary(summaryCount) = struct('channel', char(channels(c)), ...
            'condition', char(conditions(k)), 'theta_db', double(theta), ...
            'alpha_db', double(alpha), 'band_power_db', bandPower);
        name = sprintf('tfr_%s_%s.png', safe_name(channels(c)), safe_name(conditions(k)));
        save_tfr(ersp, abs(itc), times, freqs, fullfile(staging, name), ...
            channels(c) + " " + conditions(k));
        save(fullfile(staging, replace(name, '.png', '.mat')), ...
            'ersp', 'itc', 'powbase', 'times', 'freqs', '-v7');
    end
end
result = struct('summary', summary, 'channels', {cellstr(channels)}, ...
    'conditions', {cellstr(conditions)}, 'bands', config.bands, ...
    'paradigm_id', config.paradigm_id);
end

function [epochs, metrics, candidates, trials] = make_epochs(EEG, config)
trials = struct('condition_code', {}, 'condition_event_index', {}, ...
    'condition_latency', {}, 'response_code', {}, 'response_label', {}, ...
    'response_event_index', {}, 'response_latency', {}, 'rt_ms', {});
if response_metadata_enabled(config), trials = build_trial_table(EEG, config); end
epochs = pop_epoch(EEG, cellstr(string_list(config.event_types)), ...
    double(config.epoch_window_seconds), 'epochinfo', 'yes');
if response_metadata_enabled(config), epochs = attach_trial_metadata(epochs, trials); end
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

function enabled = response_metadata_enabled(config)
enabled = isfield(config, 'attach_response_metadata') && ...
    logical(config.attach_response_metadata);
if ~enabled
    return;
end
required = {'correct_response_events', 'incorrect_response_events', ...
    'trial_boundary_events'};
for index = 1:numel(required)
    if ~isfield(config, required{index})
        error('EEGAgent:MissingResponseMetadataConfig', ...
            'Response metadata requires configuration field %s.', required{index});
    end
end
end

function trials = build_trial_table(EEG, config)
% Pair each condition marker with its next response marker.  A following
% condition or trial boundary closes an unanswered trial.
types = event_types(EEG);
conditionCodes = string_list(config.event_types);
correctCodes = string_list(config.correct_response_events);
incorrectCodes = string_list(config.incorrect_response_events);
responseCodes = [correctCodes incorrectCodes];
boundaryCodes = string_list(config.trial_boundary_events);
latencies = double([EEG.event.latency]);
emptyTrial = struct('condition_code', '', 'condition_event_index', 0, ...
    'condition_latency', 0, 'response_code', '', 'response_label', '', ...
    'response_event_index', 0, 'response_latency', NaN, 'rt_ms', NaN);
trials = repmat(emptyTrial, 0, 1);
for index = 1:numel(types)
    if ~ismember(types(index), conditionCodes)
        continue;
    end
    stopIndex = numel(types) + 1;
    laterStop = find(ismember(types, [conditionCodes boundaryCodes]) & ...
        (1:numel(types)) > index, 1);
    if ~isempty(laterStop), stopIndex = laterStop; end
    responseIndex = find(ismember(types, responseCodes) & ...
        (1:numel(types)) > index & (1:numel(types)) < stopIndex, 1);
    trial = emptyTrial;
    trial.condition_code = char(types(index));
    trial.condition_event_index = double(index);
    trial.condition_latency = latencies(index);
    if ~isempty(responseIndex)
        trial.response_code = char(types(responseIndex));
        if ismember(types(responseIndex), correctCodes)
            trial.response_label = 'correct_response';
        else
            trial.response_label = 'incorrect_response';
        end
        trial.response_event_index = double(responseIndex);
        trial.response_latency = latencies(responseIndex);
        trial.rt_ms = (latencies(responseIndex) - latencies(index)) / EEG.srate * 1000;
    end
    trials(end + 1, 1) = trial; %#ok<AGROW>
end
end

function epochs = attach_trial_metadata(epochs, trials)
% pop_epoch preserves source-event indices in EEG.epoch.eventurevent.  Use
% that provenance link so response and RT stay attached after epoching.
for epochIndex = 1:epochs.trials
    eventTypes = string(epochs.epoch(epochIndex).eventtype);
    eventLatencies = numeric_event_latencies( ...
        epochs.epoch(epochIndex).eventlatency, numel(eventTypes));
    center = find(abs(eventLatencies) < 1e-6, 1);
    if isempty(center), center = find(ismember(eventTypes, string({trials.condition_code})), 1); end
    epochs.epoch(epochIndex).condition_code = '';
    epochs.epoch(epochIndex).response_code = '';
    epochs.epoch(epochIndex).response = '';
    epochs.epoch(epochIndex).rt_ms = NaN;
    if isempty(center), continue; end
    conditionCode = normalize_event(eventTypes(center));
    candidates = find(string({trials.condition_code}) == conditionCode);
    if isempty(candidates), continue; end
    % Epoch order and trial-table order are stable for a given condition.
    previous = 0;
    for priorEpoch = 1:epochIndex - 1
        if isfield(epochs.epoch(priorEpoch), 'condition_code') && ...
                strcmp(epochs.epoch(priorEpoch).condition_code, char(conditionCode))
            previous = previous + 1;
        end
    end
    trialIndex = candidates(min(previous + 1, numel(candidates)));
    trial = trials(trialIndex);
    epochs.epoch(epochIndex).condition_code = trial.condition_code;
    epochs.epoch(epochIndex).response_code = trial.response_code;
    epochs.epoch(epochIndex).response = trial.response_label;
    epochs.epoch(epochIndex).rt_ms = trial.rt_ms;
end
epochs = eeg_checkset(epochs);
end

function values = numeric_event_latencies(raw, expectedCount)
% EEGLAB represents epoch eventlatency as either a numeric array or a cell
% array of numeric scalars.  Some imported datasets also contain numeric
% text, so convert each entry explicitly instead of casting the cell array.
if iscell(raw)
    values = NaN(size(raw));
    for index = 1:numel(raw)
        item = raw{index};
        if isnumeric(item) || islogical(item)
            if ~isscalar(item)
                error('EEGAgent:InvalidEpochEventLatency', ...
                    'Epoch eventlatency cell entries must be scalar.');
            end
            values(index) = double(item);
        elseif ischar(item) || (isstring(item) && isscalar(item))
            values(index) = str2double(string(item));
        else
            error('EEGAgent:InvalidEpochEventLatency', ...
                'Epoch eventlatency contains an unsupported cell entry.');
        end
    end
elseif isnumeric(raw) || islogical(raw)
    values = double(raw);
elseif ischar(raw) || isstring(raw)
    values = str2double(string(raw));
else
    error('EEGAgent:InvalidEpochEventLatency', ...
        'Epoch eventlatency must be numeric, text, or a cell array.');
end
values = reshape(values, 1, []);
if numel(values) ~= expectedCount || any(~isfinite(values)) || ~isreal(values)
    error('EEGAgent:InvalidEpochEventLatency', ...
        'Epoch eventlatency must contain one finite numeric value per event.');
end
end

function save_trial_table(trials, pathValue)
fileId = fopen(pathValue, 'w');
if fileId < 0
    error('EEGAgent:TrialTableWriteFailed', 'Could not create trial table.');
end
cleanup = onCleanup(@() fclose(fileId)); %#ok<NASGU>
fprintf(fileId, ['condition_code,condition_event_index,condition_latency,' ...
    'response_code,response,response_event_index,response_latency,rt_ms\n']);
for index = 1:numel(trials)
    trial = trials(index);
    fprintf(fileId, '%s,%d,%.10g,%s,%s,%d,%.10g,%.10g\n', ...
        trial.condition_code, trial.condition_event_index, trial.condition_latency, ...
        trial.response_code, trial.response_label, trial.response_event_index, ...
        trial.response_latency, trial.rt_ms);
end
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
% BrainVision imports may retain labels such as "S 21" or
% "Stimulus/S 21".  The paradigm configuration stores their canonical
% event codes ("21"), so normalize the imported event labels before any
% staged epoch/TFR operation.  This does not alter the signal data.
EEG = normalize_event_types(EEG);
end

function EEG = normalize_event_types(EEG)
%NORMALIZE_EVENT_TYPES Canonicalize common BrainVision marker spellings.
if ~isfield(EEG, 'event') || isempty(EEG.event)
    return;
end
for index = 1:numel(EEG.event)
    value = EEG.event(index).type;
    if isnumeric(value)
        continue;
    end
    EEG.event(index).type = char(normalize_event(string(value)));
end
EEG = eeg_checkset(EEG, 'eventconsistency');
end

function ensure_brainvision_loader(eeglabRoot)
%ENSURE_BRAINVISION_LOADER Add BVA-io when EEGLAB nogui did not scan plugins.
if exist('pop_loadbv', 'file') == 2
    return;
end
pluginCandidates = dir(fullfile(eeglabRoot, 'plugins', 'bva*'));
for index = 1:numel(pluginCandidates)
    candidate = pluginCandidates(index);
    if ~candidate.isdir || strcmp(candidate.name, '.') || strcmp(candidate.name, '..')
        continue;
    end
    candidatePath = fullfile(candidate.folder, candidate.name);
    if isfile(fullfile(candidatePath, 'pop_loadbv.m'))
        addpath(candidatePath);
        break;
    end
end
if exist('pop_loadbv', 'file') ~= 2
    error('EEGAgent:MissingBrainVisionLoader', ...
        'BrainVision processing requires the EEGLAB BVA-io plugin.');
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
% Allocate from the converted string array rather than the raw MATLAB value.
% A char event such as 'S 21' has size 1x4, while string('S 21') is scalar;
% allocating from size(raw) therefore made normalize_event return 1x4 and
% caused event_types to fail when assigning it to one output element.
rawValues = string(raw);
value = strings(size(rawValues));
for index = 1:numel(rawValues)
    text = strtrim(char(rawValues(index)));
    text = regexprep(text, '^(Stimulus|Response)/\s*', '', 'ignorecase');
    % Only BrainVision stimulus markers consisting of S plus digits are
    % canonicalized. Named events such as square and rt stay unchanged.
    token = regexp(text, '^S\s*(\d+)$', 'tokens', 'once', 'ignorecase');
    if ~isempty(token), text = token{1}; end
    value(index) = string(text);
end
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
text = eeg_agent_jsonencode(payload);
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
