function eeg_agent_preprocess_continuous_from_env
%EEG_AGENT_PREPROCESS_CONTINUOUS_FROM_ENV Audited continuous EEG preprocessing.
% This project-owned entrypoint accepts only a validated JSON configuration
% supplied by the Python harness. It never writes to the uploaded source bundle.

inputPath = getenv('EEG_AGENT_EEG_INPUT');
configPath = getenv('EEG_AGENT_PREPROCESS_CONFIG');
stagingPath = getenv('EEG_AGENT_PREPROCESS_STAGING');
resultPath = getenv('EEG_AGENT_PREPROCESS_RESULT');
eeglabRoot = getenv('EEG_AGENT_EEGLAB_ROOT');
cleanRawdataRoot = getenv('EEG_AGENT_CLEANRAWDATA_ROOT');

must_be_file(inputPath, 'EEGAgent:MissingInput', 'EEG input');
must_be_file(configPath, 'EEGAgent:MissingConfig', 'preprocessing configuration');
must_be_dir(stagingPath, 'EEGAgent:MissingStaging', 'staging directory');
must_be_dir(eeglabRoot, 'EEGAgent:MissingEEGLAB', 'EEGLAB root');
must_be_dir(cleanRawdataRoot, 'EEGAgent:MissingCleanRawdata', 'Clean Rawdata root');
if ~isfile(fullfile(eeglabRoot, 'eeglab.m'))
    error('EEGAgent:InvalidEEGLAB', 'EEGLAB root does not contain eeglab.m.');
end
if ~isfile(fullfile(cleanRawdataRoot, 'pop_clean_rawdata.m'))
    error('EEGAgent:InvalidCleanRawdata', ...
        'Clean Rawdata root does not contain pop_clean_rawdata.m.');
end

config = jsondecode(fileread(configPath));
validate_config(config);

addpath(eeglabRoot);
addpath(genpath(cleanRawdataRoot));
eeglab('nogui');
if exist('pop_eegfiltnew', 'file') ~= 2
    error('EEGAgent:MissingFirFilt', 'EEGLAB FIRfilt function pop_eegfiltnew is required.');
end
if exist('pop_clean_rawdata', 'file') ~= 2
    error('EEGAgent:MissingCleanRawdata', 'EEGLAB Clean Rawdata plugin is unavailable.');
end
if exist('pwelch', 'file') ~= 2
    error('EEGAgent:MissingSignalProcessingToolbox', ...
        'Signal Processing Toolbox with pwelch is required.');
end
cleanRawdataVersion = clean_rawdata_version(cleanRawdataRoot);

[inputDir, inputName, extension] = fileparts(inputPath);
switch lower(extension)
    case '.set'
        EEG = pop_loadset('filename', [inputName extension], 'filepath', inputDir);
        verify_set_companion(EEG, inputDir, inputName);
    case '.vhdr'
        EEG = pop_loadbv(inputDir, [inputName extension], [], []);
    otherwise
        error('EEGAgent:UnsupportedFormat', 'Only EEGLAB SET and BrainVision VHDR are supported.');
end
if EEG.trials ~= 1
    error('EEGAgent:NotContinuous', 'continuous-qc-v1 only accepts continuous single-trial EEG.');
end

originalChanlocs = EEG.chanlocs;
originalLabels = channel_labels(EEG);
[locationStatus, missingLocations] = channel_location_status(EEG, originalLabels);
if locationStatus ~= "complete"
    error('EEGAgent:InvalidChannelLocations', ...
        'Complete valid channel locations are required; invalid or missing: %s', ...
        strjoin(missingLocations, ', '));
end
if config.lowpass_hz >= EEG.srate / 2
    error('EEGAgent:InvalidNyquist', 'Configured lowpass must be below the Nyquist frequency.');
end

[beforeFrequency, beforePower] = median_channel_psd(EEG.data, EEG.srate);
EEG = pop_eegfiltnew(EEG, 'locutoff', config.highpass_hz, ...
    'hicutoff', config.lowpass_hz, 'plotfreqz', 0);

% Explicitly disable ASR and contaminated-window rejection. This profile only
% removes bad channels according to the selected Clean Rawdata criteria.
EEG = pop_clean_rawdata(EEG, ...
    'FlatlineCriterion', config.flatline_max_seconds, ...
    'ChannelCriterion', config.channel_correlation_min, ...
    'LineNoiseCriterion', config.line_noise_criterion, ...
    'Highpass', 'off', ...
    'BurstCriterion', 'off', ...
    'WindowCriterion', 'off');

remainingLabels = channel_labels(EEG);
removedChannels = setdiff(originalLabels, remainingLabels, 'stable');
if numel(remainingLabels) < 4
    error('EEGAgent:InsufficientChannels', ...
        'Fewer than four channels remained after automatic quality control.');
end
referenceMode = string(config.reference_mode);
referenceChannels = string_list(config.reference_channels);
if referenceMode == "channels" && any(ismember(referenceChannels, removedChannels))
    error('EEGAgent:RejectedReferenceChannel', ...
        'A requested reference channel was rejected by automatic quality control.');
end

if ~isempty(removedChannels)
    EEG = eeg_interp(EEG, originalChanlocs, 'spherical');
end
EEG = apply_reference(EEG, referenceMode, referenceChannels);
EEG = eeg_checkset(EEG);
[afterFrequency, afterPower] = median_channel_psd(EEG.data, EEG.srate);

save_psd_figure(beforeFrequency, beforePower, afterFrequency, afterPower, ...
    fullfile(stagingPath, 'pre_post_psd.png'));
save_channel_qc_figure(originalChanlocs, originalLabels, removedChannels, ...
    fullfile(stagingPath, 'bad_channels_topography.png'));
EEG = pop_saveset(EEG, 'filename', 'continuous_preprocessed.set', ...
    'filepath', stagingPath, 'savemode', 'twofiles');
if ~isfile(fullfile(stagingPath, 'continuous_preprocessed.set')) || ...
        ~isfile(fullfile(stagingPath, 'continuous_preprocessed.fdt'))
    error('EEGAgent:MissingDerivedDataset', 'Expected SET/FDT output pair was not produced.');
end

% Flush EEGLAB output handles before hashing files for the immutable manifest.
fclose('all');
pause(0.1);

result = struct( ...
    'source_format', erase(lower(extension), '.'), ...
    'sampling_rate', double(EEG.srate), ...
    'before_channel_count', double(numel(originalLabels)), ...
    'after_cleaning_channel_count', double(numel(remainingLabels)), ...
    'removed_channels', {cellstr(removedChannels)}, ...
    'interpolated_channels', {cellstr(removedChannels)}, ...
    'reference', reference_description(referenceMode, referenceChannels), ...
    'channel_location_status', char(locationStatus), ...
    'matlab_version', version, ...
    'eeglab_version', eeg_getversion, ...
    'clean_rawdata_version', cleanRawdataVersion, ...
    'output_manifest', output_manifest(stagingPath));
write_json(resultPath, result);
end

function must_be_file(pathValue, identifier, name)
if isempty(pathValue) || ~isfile(pathValue)
    error(identifier, '%s is required and must be a file.', name);
end
end

function must_be_dir(pathValue, identifier, name)
if isempty(pathValue) || ~isfolder(pathValue)
    error(identifier, '%s is required and must be a directory.', name);
end
end

function validate_config(config)
required = {'profile', 'highpass_hz', 'lowpass_hz', 'reference_mode', ...
    'reference_channels', 'flatline_max_seconds', 'channel_correlation_min', ...
    'line_noise_criterion'};
for index = 1:numel(required)
    if ~isfield(config, required{index})
        error('EEGAgent:InvalidConfig', 'Preprocessing configuration is missing %s.', required{index});
    end
end
if ~strcmp(string(config.profile), "continuous-qc-v1") || ...
        config.highpass_hz < 0.5 || config.lowpass_hz > 45 || ...
        config.highpass_hz >= config.lowpass_hz
    error('EEGAgent:InvalidConfig', 'Unsupported continuous-qc-v1 filter configuration.');
end
if ~ismember(string(config.reference_mode), ["average", "keep_existing", "channels"])
    error('EEGAgent:InvalidConfig', 'Unsupported reference mode.');
end
if config.flatline_max_seconds <= 0 || config.channel_correlation_min <= 0 || ...
        config.channel_correlation_min > 1 || config.line_noise_criterion <= 0
    error('EEGAgent:InvalidConfig', 'Invalid quality-control thresholds.');
end
referenceChannels = string_list(config.reference_channels);
if string(config.reference_mode) == "channels" && isempty(referenceChannels)
    error('EEGAgent:InvalidConfig', 'Named reference mode requires at least one channel.');
end
if string(config.reference_mode) ~= "channels" && ~isempty(referenceChannels)
    error('EEGAgent:InvalidConfig', 'Reference channels require named reference mode.');
end
end

function verify_set_companion(EEG, inputDir, inputName)
expectedName = [inputName '.fdt'];
if ~isfield(EEG, 'datfile') || isempty(EEG.datfile)
    error('EEGAgent:MissingFDT', 'continuous-qc-v1 requires an FDT companion.');
end
dataName = char(string(EEG.datfile));
if ~strcmp(dataName, expectedName) || ~isfile(fullfile(inputDir, expectedName))
    error('EEGAgent:UnsafeFDT', ...
        'SET data companion must be the local same-basename FDT file.');
end
end

function manifest = output_manifest(stagingPath)
names = {'continuous_preprocessed.set', 'continuous_preprocessed.fdt', ...
    'pre_post_psd.png', 'bad_channels_topography.png'};
manifest = repmat(struct('name', '', 'sha256', '', 'size_bytes', 0), 1, numel(names));
for index = 1:numel(names)
    pathValue = fullfile(stagingPath, names{index});
    info = dir(pathValue);
    if numel(info) ~= 1 || info.isdir
        error('EEGAgent:MissingManifestOutput', 'Expected output is missing: %s', names{index});
    end
    manifest(index) = struct( ...
        'name', names{index}, ...
        'sha256', sha256_file(pathValue), ...
        'size_bytes', double(info.bytes));
end
end

function digest = sha256_file(pathValue)
algorithm = java.security.MessageDigest.getInstance('SHA-256');
% Read exact file bytes through MATLAB's binary I/O, then pass an int8 vector
% to the Java MessageDigest overload. This avoids Java-array construction and
% MATLAB overload ambiguity across MATLAB releases.
handle = fopen(pathValue, 'rb');
if handle < 0
    error('EEGAgent:ManifestRead', 'Unable to read manifest file: %s', pathValue);
end
cleanup = onCleanup(@() fclose(handle)); %#ok<NASGU>
raw = fread(handle, Inf, '*int8');
algorithm.update(raw);
bytes = typecast(algorithm.digest(), 'uint8');
digest = lower(reshape(dec2hex(bytes, 2).', 1, []));
end

function versionValue = clean_rawdata_version(cleanRawdataRoot)
pluginEntry = fullfile(cleanRawdataRoot, 'eegplugin_clean_rawdata.m');
if ~isfile(pluginEntry)
    error('EEGAgent:UnknownCleanRawdataVersion', ...
        'Clean Rawdata version metadata is required for reproducibility.');
end
contents = fileread(pluginEntry);
tokens = regexp(contents, '(?m)^\s*vers\s*=\s*[''"]v?([0-9]+(?:\.[0-9]+){1,2})[''"]', ...
    'tokens', 'once');
if isempty(tokens)
    error('EEGAgent:UnknownCleanRawdataVersion', ...
        'Unable to determine the Clean Rawdata version.');
end
versionValue = tokens{1};
if ~clean_rawdata_version_at_least(versionValue)
    error('EEGAgent:UnsupportedCleanRawdataVersion', ...
        'Clean Rawdata 2.91 or later is required; found %s.', versionValue);
end
end

function passed = clean_rawdata_version_at_least(versionValue)
% EEGLAB documents v2.91 as the 2.9.1 maintenance release, while newer
% plugin sources use labels such as 2.10 and 2.11.
parts = regexp(versionValue, '\d+', 'match');
if numel(parts) < 2 || numel(parts) > 3
    passed = false;
    return;
end
numbers = str2double(parts);
if numel(numbers) == 2 && isequal(numbers, [2 91])
    numbers = [2 9 1];
elseif numel(numbers) == 2
    numbers = [numbers 0];
end
target = [2 9 1];
passed = numbers(1) > target(1) || ...
    (numbers(1) == target(1) && (numbers(2) > target(2) || ...
    (numbers(2) == target(2) && numbers(3) >= target(3))));
end

function labels = channel_labels(EEG)
labels = strings(1, EEG.nbchan);
for index = 1:EEG.nbchan
    if isfield(EEG.chanlocs(index), 'labels') && ~isempty(EEG.chanlocs(index).labels)
        labels(index) = string(EEG.chanlocs(index).labels);
    else
        labels(index) = "channel_" + index;
    end
end
end

function [status, missingLabels] = channel_location_status(EEG, labels)
valid = false(1, EEG.nbchan);
for index = 1:EEG.nbchan
    location = EEG.chanlocs(index);
    if ~isfield(location, 'X') || ~isfield(location, 'Y') || ~isfield(location, 'Z')
        continue;
    end
    coordinates = [location.X, location.Y, location.Z];
    valid(index) = isnumeric(coordinates) && numel(coordinates) == 3 && ...
        all(isfinite(double(coordinates)));
end
missingLabels = labels(~valid);
if all(valid)
    status = "complete";
elseif any(valid)
    status = "partial";
else
    status = "missing";
end
end

function values = string_list(value)
if isempty(value)
    values = strings(1, 0);
elseif iscell(value)
    values = string(value);
else
    values = string(value);
end
values = reshape(values, 1, []);
end

function EEG = apply_reference(EEG, mode, labels)
switch mode
    case "average"
        EEG = pop_reref(EEG, []);
    case "keep_existing"
        return;
    case "channels"
        available = channel_labels(EEG);
        indices = find(ismember(available, labels));
        if numel(indices) ~= numel(labels)
            error('EEGAgent:MissingReferenceChannel', ...
                'One or more named reference channels are absent after interpolation.');
        end
        EEG = pop_reref(EEG, indices);
end
end

function description = reference_description(mode, labels)
if mode == "channels"
    description = char(strjoin(labels, ', '));
else
    description = char(mode);
end
end

function [frequency, power] = median_channel_psd(data, samplingRate)
continuous = reshape(double(data), size(data, 1), []);
channelCount = min(size(continuous, 1), 32);
for index = 1:channelCount
    [spectrum, frequency] = pwelch(continuous(index, :)', [], [], [], samplingRate);
    if index == 1
        allPower = zeros(numel(spectrum), channelCount);
    end
    allPower(:, index) = spectrum;
end
power = median(allPower, 2);
end

function save_psd_figure(beforeFrequency, beforePower, afterFrequency, afterPower, outputPath)
figureHandle = figure('Visible', 'off');
cleanup = onCleanup(@() close(figureHandle)); %#ok<NASGU>
plot(beforeFrequency, 10 * log10(beforePower), 'LineWidth', 1.2);
hold on;
plot(afterFrequency, 10 * log10(afterPower), 'LineWidth', 1.2);
xlim([0 45]);
xlabel('Frequency (Hz)');
ylabel('Median channel power (dB/Hz)');
legend({'Before preprocessing', 'After preprocessing'}, 'Location', 'best');
title('Continuous EEG preprocessing QC: power spectrum');
grid on;
exportgraphics(figureHandle, outputPath, 'Resolution', 150);
end

function save_channel_qc_figure(chanlocs, labels, removedChannels, outputPath)
figureHandle = figure('Visible', 'off');
cleanup = onCleanup(@() close(figureHandle)); %#ok<NASGU>
removed = double(ismember(labels, removedChannels));
topoplot(removed, chanlocs, 'electrodes', 'labelpoint');
colormap(figureHandle, [0.86 0.93 1.00; 0.82 0.16 0.16]);
caxis([0 1]);
colorbar('Ticks', [0 1], 'TickLabels', {'retained', 'auto processed'});
title('Automatic bad-channel QC map');
exportgraphics(figureHandle, outputPath, 'Resolution', 150);
end

function write_json(pathValue, payload)
fileId = fopen(pathValue, 'w', 'n', 'UTF-8');
if fileId < 0
    error('EEGAgent:OutputOpenFailed', 'Unable to write preprocessing result: %s', pathValue);
end
cleanup = onCleanup(@() fclose(fileId)); %#ok<NASGU>
fwrite(fileId, eeg_agent_jsonencode(payload), 'char');
end
