function text = eeg_agent_jsonencode(payload)
%EEG_AGENT_JSONENCODE Encode audited output with finite JSON number semantics.
% MATLAB R2018b supports ConvertInfAndNaN but not the newer PrettyPrint
% option. Normalize every non-finite numeric value recursively, then let
% jsonencode emit those values as JSON null.

sanitized = sanitize_json_value(payload);
text = jsonencode(sanitized, 'ConvertInfAndNaN', true);
end

function value = sanitize_json_value(value)
if isstruct(value)
    names = fieldnames(value);
    for elementIndex = 1:numel(value)
        for fieldIndex = 1:numel(names)
            name = names{fieldIndex};
            value(elementIndex).(name) = sanitize_json_value(value(elementIndex).(name));
        end
    end
elseif iscell(value)
    for elementIndex = 1:numel(value)
        value{elementIndex} = sanitize_json_value(value{elementIndex});
    end
elseif isnumeric(value)
    value(~isfinite(value)) = NaN;
end
end
