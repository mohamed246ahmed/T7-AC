function mohamed_ssb_reception(varargin)
% MOHAMED_SSB_RECEPTION SSB noise and envelope detection
%   Call with no arguments for default audio, or pass a local audio path.

[message, settings] = assignment_setup(varargin{:});
fprintf('Loaded %d samples at %g kHz.\n', ...
    numel(message), settings.audioSampleRate / 1000);

m = double(message(:));
if max(abs(m)) > 0
    m = m / max(abs(m));
end

fs_msg = settings.audioSampleRate;
fs     = get_opt(settings, {'passSampleRate', 'fs', 'sampleRate'}, max(5 * fs_msg, 100e3));
fc     = get_opt(settings, {'carrierFreq', 'fc', 'fCarrier'}, min(20e3, 0.35 * fs));
W      = get_opt(settings, {'messageBandwidth', 'bandwidth', 'W', 'maxFreq'}, min(4e3, fs_msg / 2));
Ac     = get_opt(settings, {'carrierAmplitude', 'Ac', 'carrierAmp'}, 1.0);
bias   = get_opt(settings, {'carrierBias', 'tcBias', 'dcOffset', 'a'}, 1.25);

if fs ~= fs_msg
    [p, q] = rat(fs / fs_msg);
    m = resample(m, p, q);
end

N = numel(m);
t = (0:N-1).' / fs;
% FFT frequency vector (0..fs/2, -fs/2..-df)
f = ((0:N-1).' - floor(N/2) * ((0:N-1).' >= N/2)) * (fs / N);

lp_mask  = abs(f) <= W;
lsb_mask = ((f >= fc - W) & (f <= fc)) | ((f <= -(fc - W)) & (f >= -fc));

% Band-limit message once
m_bl = real(ifft(fft(m) .* lp_mask));
m_bl = m_bl / max(max(abs(m_bl)), eps);

% 1. Ideal LSB SSB-SC
s_dsb    = Ac * m_bl .* cos(2 * pi * fc * t);
S_ssb_sc = fft(s_dsb) .* lsb_mask;
s_ssb_sc = real(ifft(S_ssb_sc));
plot_pair(t, s_ssb_sc, f, S_ssb_sc, 'SSB-SC (LSB)');

% 2. Coherent recovery at 0, 10, and 30 dB SNR
for snr_db = [0, 10, 30]
    sig_pow   = mean(abs(s_ssb_sc).^2);
    noise_pow = sig_pow / (10^(snr_db / 10));
    r_noisy   = s_ssb_sc + sqrt(noise_pow) * randn(size(s_ssb_sc));

    M_rec     = fft(2 * r_noisy .* cos(2 * pi * fc * t)) .* lp_mask;
    m_rec     = real(ifft(M_rec));

    plot_pair(t, m_rec, f, M_rec, sprintf('Coherent SSB-SC (%d dB)', snr_db));
    play_norm(m_rec, fs);
end

% 3. Ideal LSB SSB-TC + noiseless envelope detection
s_dsb_tc = Ac * (bias + m_bl) .* cos(2 * pi * fc * t);
tc_mask  = lsb_mask | (abs(abs(f) - fc) <= (fs / N));
S_ssb_tc = fft(s_dsb_tc) .* tc_mask;
s_ssb_tc = real(ifft(S_ssb_tc));
plot_pair(t, s_ssb_tc, f, S_ssb_tc, 'SSB-TC (LSB + Carrier)');

env_ac   = abs(hilbert(s_ssb_tc));
env_ac   = env_ac - mean(env_ac);
M_env    = fft(env_ac) .* lp_mask;
m_env    = real(ifft(M_env));

plot_pair(t, m_env, f, M_env, 'SSB-TC Envelope Recovered');
play_norm(m_env, fs);
end

function plot_pair(t, x, f, X_f, ttl)
figure('Name', ttl, 'NumberTitle', 'off');
subplot(2, 1, 1), plot(t, x), grid on, xlabel('Time (s)'), ylabel('Amp'), title([ttl ' - Time']);
mag_db = 20 * log10(abs(X_f) / max(max(abs(X_f)), eps) + eps);
subplot(2, 1, 2), plot(f / 1e3, mag_db), grid on, xlabel('Freq (kHz)'), ylabel('dB'), title([ttl ' - Spectrum']);
end

function play_norm(x, fs)
pk = max(abs(x));
if pk > 0, x = 0.9 * x / pk; end
playblocking(audioplayer(x, fs));
end

function v = get_opt(s, keys, default_v)
v = default_v;
if ~isstruct(s), return; end
for k = keys
    if isfield(s, k{1}) && ~isempty(s.(k{1}))
        v = s.(k{1});
        return;
    end
end
end
