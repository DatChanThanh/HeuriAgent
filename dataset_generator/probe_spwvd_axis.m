% Diagnostic only. Does not generate or alter the benchmark images.
% Run in the MATLAB release used for data generation; confirm real inputs
% match the complex/real type of the received waveform before interpreting.
clear;
filter = kaiser(101,20);
for fs = [200e3, 1e8]
    t = (0:1023)'/fs;
    x = exp(1j*2*pi*(fs/8)*t);
    [d,f,tt] = wvd(x,fs,'smoothedPseudo',filter,filter, ...
        'NumFrequencyPoints',224,'NumTimePoints',224);
    assert(isequal(size(d),[224 224]));
    fprintf('fs=%g, first f=%g, last f=%g, min f=%g, max f=%g\n',fs,f(1),f(end),min(f),max(f));
    writematrix(f(:),sprintf('spwvd_frequency_axis_%g.csv',fs));
end
