
# Format: (label, color, linestyle, marker, lw, tau_type, s, "N_k")
SVRG_VARIANTS = [
    ('SVRG-RFU (ours) N=5', 'red',  '-',   '',  2.5,  'constant',   0.5, "constant"),
    # ('SVRG-RFU (ours) N_k=5', 'black',  '-',   '',  2.5,  'constant',   0.5, "sqrt"),
]


# Format: (label, color, linestyle, marker, lw, alpha_type, avg_type, N_schedule)
VARIANTS_KORPELEVICH = [
    ('Modified Korpelevich 3.1: alpha_i=min(0.3, 0.3_over_sqrt(k)), inv_alpha, N_k=⌈sqrt(k)⌉', 'blue', '-.', '', 2.5, 'decaying', 'inv_alpha', 'sqrt'),
    ('Modified Korpelevich 3.1: alpha_i=min(0.3, 0.3_over_sqrt(K)), alpha, N_k=⌈sqrt(k)⌉ ', 'steelblue', '-.', '', 2.5, 'decaying', 'alpha', 'sqrt'),
    # ('Modified Korpelevich 3.1: alpha_i=min(0.3, 0.3_over_sqrt(K)), alpha, N_k=5 ', 'cyan', '-.', '', 2.5, 'decaying', 'inv_alpha', 'constant'),
]

VARIANTS_POPOV = [
    ('Modified Popov 6.1: alpha_i=min(0.3, 0.3_over_sqrt(k)), inv_alpha, N_k=⌈sqrt(k)⌉', 'darkorange', '-', '', 2.5, 'decaying', 'inv_alpha', 'sqrt'),
    ('Modified Popov 6.1: alpha_i=min(0.3, 0.3_over_sqrt(K)), alpha, N_k=⌈sqrt(k)⌉ ', 'yellowgreen', '-', '', 2.5, 'decaying', 'alpha', 'sqrt'),
    # ('Modified Popov 6.1: alpha_i=min(0.3, 0.3_over_sqrt(K)), alpha, N_k=5 ', 'yellow', '-', '', 2.5, 'decaying', 'inv_alpha', 'constant'),
]
