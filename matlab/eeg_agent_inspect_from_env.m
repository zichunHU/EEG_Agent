function eeg_agent_inspect_from_env
%EEG_AGENT_INSPECT_FROM_ENV Audited, non-interactive EEGLAB dataset inspection.
% Paths are supplied by the Python harness through environment variables. This
% entrypoint never modifies the source dataset and writes one JSON summary.

inputPath = getenv('EEG_AGENT_EEG_INPUT');
outputPath = getenv('EEG_AGENT_EEG_OUTPUT');
eeglabRoot = getenv('EEG_AGENT_EEGLAB_ROOT');

if isempty(inputPath) || isempty(outputPath) || isempty(eeglabRoot)
    error('EEGAgent:MissingEnvironment', ...
        'EEG input, output, and EEGLAB root environment variables are required.');
end
if ~isfile(inputPath)
    error('EEGAgent:MissingInput', 'EEG input does not exist: %s', inputPath);
end
if ~isfile(fullfile(eeglabRoot, 'eeglab.m'))
    error('EEGAgent:MissingEEGLAB', 'EEGLAB root is invalid: %s', eeglabRoot);
end

addpath(eeglabRoot);
eeglab('nogui');
[inputDir, inputName, extension] = fileparts(inputPath);

switch lower(extension)
    case '.set'
        EEG = pop_loadset('filename', [inputName extension], ...
            'filepath', inputDir, 'loadmode', 'info');
    case '.vhdr'
        ensure_brainvision_loader(eeglabRoot);
        EEG = pop_loadbv(inputDir, [inputName extension], [], []);
    otherwise
        error('EEGAgent:UnsupportedFormat', ...
            'Only EEGLAB SET and BrainVision VHDR are supported.');
end

channelNames = strings(1, EEG.nbchan);
for index = 1:EEG.nbchan
    if isfield(EEG.chanlocs(index), 'labels')
        channelNames(index) = string(EEG.chanlocs(index).labels);
    else
        channelNames(index) = "channel_" + index;
    end
end
[channelLocationStatus, channelsWithoutValidLocations] = channel_location_status(EEG, channelNames);

eventTypes = strings(1, numel(EEG.event));
for index = 1:numel(EEG.event)
    value = EEG.event(index).type;
    if isnumeric(value)
        eventTypes(index) = string(value);
    else
        eventTypes(index) = normalize_event_type(value);
    end
end
eventTypes = unique(eventTypes, 'stable');

reference = "unknown";
if isfield(EEG, 'ref') && ~isempty(EEG.ref)
    if ischar(EEG.ref) || isstring(EEG.ref)
        reference = string(EEG.ref);
    elseif isnumeric(EEG.ref)
        reference = strjoin(string(EEG.ref), ',');
    end
end

datasetName = string(EEG.setname);
if strlength(datasetName) == 0
    datasetName = string(inputName);
end

summary = struct( ...
    'dataset_name', datasetName, ...
    'file_format', erase(lower(extension), '.'), ...
    'sampling_rate', double(EEG.srate), ...
    'channel_count', double(EEG.nbchan), ...
    'channel_names', {cellstr(channelNames)}, ...
    'point_count', double(EEG.pnts), ...
    'trial_count', double(EEG.trials), ...
    'time_min_seconds', double(EEG.xmin), ...
    'time_max_seconds', double(EEG.xmax), ...
    'duration_seconds', double(EEG.pnts * max(EEG.trials, 1) / EEG.srate), ...
    'event_count', double(numel(EEG.event)), ...
    'event_types', {cellstr(eventTypes)}, ...
    'declared_bad_channels', {{}}, ...
    'channel_location_status', channelLocationStatus, ...
    'channels_without_valid_locations', {cellstr(channelsWithoutValidLocations)}, ...
    'reference', reference, ...
    'eeglab_version', string(eeg_getversion), ...
    'matlab_version', string(version), ...
    'warnings', {{}});

encoded = eeg_agent_jsonencode(summary);
fileId = fopen(outputPath, 'w', 'n', 'UTF-8');
if fileId < 0
    error('EEGAgent:OutputOpenFailed', 'Unable to open output: %s', outputPath);
end
cleanup = onCleanup(@() fclose(fileId)); %#ok<NASGU>
fwrite(fileId, encoded, 'char');
end

function value = normalize_event_type(raw)
text = strtrim(char(string(raw)));
text = regexprep(text, '^(Stimulus|Response)/\s*', '', 'ignorecase');
token = regexp(text, '^S\s*(\d+)$', 'tokens', 'once', 'ignorecase');
if ~isempty(token), text = token{1}; end
value = string(text);
end

function ensure_brainvision_loader(eeglabRoot)
%ENSURE_BRAINVISION_LOADER Add the installed BVA-io plugin in no-GUI mode.
%
% EEGLAB 2019.1 returns before scanning plugins when started with
% eeglab('nogui'), so BrainVision's pop_loadbv must be added explicitly.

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
        ['BrainVision inspection requires the EEGLAB BVA-io plugin. ' ...
         'Install it under the EEGLAB plugins directory.']);
end
end

function [status, missingLabels] = channel_location_status(EEG, channelNames)
%CHANNEL_LOCATION_STATUS Report whether spherical interpolation is safely available.

valid = false(1, EEG.nbchan);
invalid = false(1, EEG.nbchan);
for index = 1:EEG.nbchan
    location = EEG.chanlocs(index);
    hasCoordinates = isfield(location, 'X') && isfield(location, 'Y') && isfield(location, 'Z');
    if ~hasCoordinates || isempty(location.X) || isempty(location.Y) || isempty(location.Z)
        continue;
    end
    coordinates = [location.X, location.Y, location.Z];
    if isnumeric(coordinates) && all(isfinite(double(coordinates)))
        valid(index) = true;
    else
        invalid(index) = true;
    end
end

missingLabels = channelNames(~valid);
if all(valid)
    status = "complete";
elseif any(invalid)
    status = "invalid";
elseif any(valid)
    status = "partial";
else
    status = "missing";
end
end
