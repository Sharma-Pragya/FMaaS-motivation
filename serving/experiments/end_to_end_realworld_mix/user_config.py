"""End-to-end real-world (mix) experiment — config.

Same setup as end_to_end_realworld, but each scenario draws a *mix* of owners
across regimes instead of a single regime. Define each scenario in
`mix_sweep` as a dict mapping regime → count, e.g. {'low': 8, 'medium': 8,
'high': 8}. Scenario directory name is derived as mix_L{low}_M{medium}_H{high}.
"""

devices = {
    'device1': {'type': 'TESLA T4', 'mem': 15360, 'ip': '172.31.47.203',  'site_manager': 'site1', 'cuda': 'cuda:0', 'tpcs': 20},
    'device2': {'type': 'TESLA T4', 'mem': 15360, 'ip': '172.31.32.138', 'site_manager': 'site1', 'cuda': 'cuda:0', 'tpcs': 20},
    'device3': {'type': 'TESLA T4', 'mem': 15360, 'ip': '172.31.38.27',  'site_manager': 'site1', 'cuda': 'cuda:0', 'tpcs': 20},
    'device4': {'type': 'TESLA T4', 'mem': 15360, 'ip': '172.31.33.90',  'site_manager': 'site1', 'cuda': 'cuda:0', 'tpcs': 20},
    'device5': {'type': 'TESLA T4', 'mem': 15360, 'ip': '172.31.46.139',  'site_manager': 'site1', 'cuda': 'cuda:0', 'tpcs': 20},
    'device6': {'type': 'TESLA T4', 'mem': 15360, 'ip': '172.31.42.138',  'site_manager': 'site1', 'cuda': 'cuda:0', 'tpcs': 20},
    'device7': {'type': 'TESLA T4', 'mem': 15360, 'ip': '172.31.41.139', 'site_manager': 'site1', 'cuda': 'cuda:0', 'tpcs': 20},
    'device8': {'type': 'TESLA T4', 'mem': 15360, 'ip': '172.31.35.157', 'site_manager': 'site1', 'cuda': 'cuda:0', 'tpcs': 20},
    'device9': {'type': 'TESLA T4', 'mem': 15360, 'ip': '172.31.32.167',  'site_manager': 'site1', 'cuda': 'cuda:0', 'tpcs': 20},
    'device10': {'type': 'TESLA T4', 'mem': 15360, 'ip': '172.31.34.37', 'site_manager': 'site1', 'cuda': 'cuda:0', 'tpcs': 20},
    'device11': {'type': 'TESLA T4', 'mem': 15360, 'ip': '172.31.35.150',  'site_manager': 'site1', 'cuda': 'cuda:0', 'tpcs': 20},
    'device12': {'type': 'TESLA T4', 'mem': 15360, 'ip': '172.31.40.85',  'site_manager': 'site1', 'cuda': 'cuda:0', 'tpcs': 20},
    'device13': {'type': 'TESLA T4', 'mem': 15360, 'ip': '172.31.40.127',  'site_manager': 'site1', 'cuda': 'cuda:0', 'tpcs': 20},
    'device14': {'type': 'TESLA T4', 'mem': 15360, 'ip': '172.31.44.91',  'site_manager': 'site1', 'cuda': 'cuda:0', 'tpcs': 20},
    'device15': {'type': 'TESLA T4', 'mem': 15360, 'ip': '172.31.34.181', 'site_manager': 'site1', 'cuda': 'cuda:0', 'tpcs': 20},
    'device16': {'type': 'TESLA T4', 'mem': 15360, 'ip': '172.31.35.73', 'site_manager': 'site1', 'cuda': 'cuda:0', 'tpcs': 20},
}

tasks = {
    'ecgclass':     {'type': 'classification',        'peak_workload': 10, 'latency': 50,  'metric': 'accuracy', 'value': 0.7,  'seed': 100},
    'heartrate':    {'type': 'regression',            'peak_workload': 10, 'latency': 50,  'metric': 'mae',      'value': 100,  'seed': 200},
    'gestureclass': {'type': 'classification',        'peak_workload': 10, 'latency': 50,  'metric': 'accuracy', 'value': 0.6,  'seed': 300},
    'sysbp':        {'type': 'regression',            'peak_workload': 10, 'latency': 50,  'metric': 'mae',      'value': 100,  'seed': 400},
    'diasbp':       {'type': 'regression',            'peak_workload': 10, 'latency': 50,  'metric': 'mae',      'value': 100,  'seed': 500},
    'etth1fore':    {'type': 'forecasting',           'peak_workload': 10, 'latency': 50,  'metric': 'mae',      'value': 5.0,  'seed': 600},
    'imgclass10':   {'type': 'linear_classification', 'peak_workload': 10, 'latency': 50,  'metric': 'accuracy', 'value': 0.5,  'seed': 700},
    'eurosatclass': {'type': 'linear_classification', 'peak_workload': 10, 'latency': 50,  'metric': 'accuracy', 'value': 0.5,  'seed': 800},
    'vocseg':       {'type': 'linear_seg',            'peak_workload': 10, 'latency': 100, 'metric': 'miou',     'value': 0.3,  'seed': 900},
    'nyudepth':     {'type': 'monocular',             'peak_workload': 10, 'latency': 100, 'metric': 'rmse',     'value': 0.5,  'seed': 1000},
}

# # Original uniform task_pool — every backbone exactly once. With 60 owners
# # this gives ~5 tasks per backbone, diluting the FMaaS sharing benefit
# # across 13 small co-tenant sets. Kept here for ablations; swap with the
# # heavy-biased pool below by commenting/uncommenting.
# task_pool = [
#     {'task': 'ecgclass',     'backbone': 'momentlarge',    'tier': 'large',  'decoder_path': 'ecgclass_momentlarge_mlp'},
#     {'task': 'heartrate',    'backbone': 'momentbase',     'tier': 'large',  'decoder_path': 'heartrate_momentbase_mlp'},
#     {'task': 'gestureclass', 'backbone': 'momentsmall',    'tier': 'medium', 'decoder_path': 'gestureclass_momentsmall_mlp'},
#     {'task': 'sysbp',        'backbone': 'papageip',       'tier': 'small',  'decoder_path': 'sysbp_papageip_mlp'},
#     {'task': 'diasbp',       'backbone': 'papageis',       'tier': 'small',  'decoder_path': 'diasbp_papageis_mlp'},
#     {'task': 'etth1fore',    'backbone': 'papageissvri',   'tier': 'small',  'decoder_path': 'etth1fore_papageissvri_mlp'},
#     {'task': 'imgclass10',   'backbone': 'swintiny',       'tier': 'small',  'decoder_path': None},
#     {'task': 'imgclass10',   'backbone': 'swinsmall',      'tier': 'small',  'decoder_path': None},
#     {'task': 'eurosatclass', 'backbone': 'swinbase',       'tier': 'medium', 'decoder_path': None},
#     {'task': 'eurosatclass', 'backbone': 'swinlarge',      'tier': 'medium', 'decoder_path': None},
#     {'task': 'vocseg',       'backbone': 'dinosmall','tier': 'medium', 'decoder_path': None},
#     {'task': 'vocseg',       'backbone': 'dinobase', 'tier': 'medium', 'decoder_path': None},
#     {'task': 'nyudepth',     'backbone': 'dinolarge','tier': 'large',  'decoder_path': None},
# ]

# Heavy-biased task_pool: full coverage but heavy backbones duplicated so
# more owners hash onto them. Hash assignment in generate.py makes
# P(owner → backbone) proportional to that backbone's count below.
#
#   dinolarge   ×4   ≈ 18%   (heaviest vision — biggest mem/process win)
#   momentlarge ×3   ≈ 14%   (heaviest tsfm)
#   swinlarge   ×3   ≈ 14%
#   dinobase    ×2   ≈  9%
#   momentbase  ×2   ≈  9%
#   swinbase    ×2   ≈  9%
#   dinosmall, momentsmall, swinsmall, swintiny,
#   papageip, papageis, papageissvri    ×1 each  (~4.5%)
#
# Mixed-regime workloads still work: regime decides which owners are
# picked; this pool decides which backbone each runs on. Orthogonal.
task_pool = [
    # dinolarge ×4
    {'task': 'nyudepth',     'backbone': 'dinolarge',      'tier': 'large',  'decoder_path': None},
    {'task': 'nyudepth',     'backbone': 'dinolarge',      'tier': 'large',  'decoder_path': None},
    {'task': 'nyudepth',     'backbone': 'dinolarge',      'tier': 'large',  'decoder_path': None},
    {'task': 'nyudepth',     'backbone': 'dinolarge',      'tier': 'large',  'decoder_path': None},
    # momentlarge ×3
    {'task': 'ecgclass',     'backbone': 'momentlarge',    'tier': 'large',  'decoder_path': 'ecgclass_momentlarge_mlp'},
    {'task': 'ecgclass',     'backbone': 'momentlarge',    'tier': 'large',  'decoder_path': 'ecgclass_momentlarge_mlp'},
    {'task': 'ecgclass',     'backbone': 'momentlarge',    'tier': 'large',  'decoder_path': 'ecgclass_momentlarge_mlp'},
    # swinlarge ×3
    {'task': 'eurosatclass', 'backbone': 'swinlarge',      'tier': 'medium', 'decoder_path': None},
    {'task': 'eurosatclass', 'backbone': 'swinlarge',      'tier': 'medium', 'decoder_path': None},
    {'task': 'eurosatclass', 'backbone': 'swinlarge',      'tier': 'medium', 'decoder_path': None},
    # dinobase ×2
    {'task': 'vocseg',       'backbone': 'dinobase',       'tier': 'medium', 'decoder_path': None},
    {'task': 'vocseg',       'backbone': 'dinobase',       'tier': 'medium', 'decoder_path': None},
    # momentbase ×2
    {'task': 'heartrate',    'backbone': 'momentbase',     'tier': 'large',  'decoder_path': 'heartrate_momentbase_mlp'},
    {'task': 'heartrate',    'backbone': 'momentbase',     'tier': 'large',  'decoder_path': 'heartrate_momentbase_mlp'},
    # swinbase ×2
    {'task': 'eurosatclass', 'backbone': 'swinbase',       'tier': 'medium', 'decoder_path': None},
    {'task': 'eurosatclass', 'backbone': 'swinbase',       'tier': 'medium', 'decoder_path': None},
    # cheap backbones — singletons (low mem/process pressure; sharing
    # benefit here is small, but coverage matters for realism)
    {'task': 'vocseg',       'backbone': 'dinosmall',      'tier': 'medium', 'decoder_path': None},
    {'task': 'gestureclass', 'backbone': 'momentsmall',    'tier': 'medium', 'decoder_path': 'gestureclass_momentsmall_mlp'},
    {'task': 'imgclass10',   'backbone': 'swinsmall',      'tier': 'small',  'decoder_path': None},
    {'task': 'imgclass10',   'backbone': 'swintiny',       'tier': 'small',  'decoder_path': None},
    {'task': 'sysbp',        'backbone': 'papageip',       'tier': 'small',  'decoder_path': 'sysbp_papageip_mlp'},
    {'task': 'diasbp',       'backbone': 'papageis',       'tier': 'small',  'decoder_path': 'diasbp_papageis_mlp'},
    {'task': 'etth1fore',    'backbone': 'papageissvri',   'tier': 'small',  'decoder_path': 'etth1fore_papageissvri_mlp'},
]

experiment = {
    'trace':                 'maf_lh',
    'group_by':              'HashOwner',
    'maf_n_days':            14,
    'duration':              600,
    'trace_duration':        600,

    'load_regimes':          ['low', 'medium', 'high'],
    'rate_bands_req_per_s':  {
        'low':    (0.1,  1),
        'medium': (1.0,  10.0),
        'high':   (10.0, 30.0),
    },

    # Each entry is a dict mapping regime → count. Scenario directory name
    # is mix_L{low}_M{medium}_H{high}. Missing regimes default to 0.
    'mix_sweep': [
        # {'low': 20,  'medium': 20,  'high': 20},
        # {'low': 40,  'medium': 40,  'high': 40},
        {'low': 35, 'medium': 30, 'high': 20}
        # {'low': 20,  'medium': 0,  'high': 0},
        # {'low': 60,  'medium': 0,  'high': 0},
        # {'low': 100,  'medium': 0,  'high': 0},
        # {'low': 20, 'medium': 20,  'high': 20},
    ],

    'maf_min_invocations':   10,
    'window_cv_max':         1.0,   # owners with within-600s CV >= this are excluded
    'max_batch_wait_ms':     0,
    'max_batch_size':        32,
    'isolation_mode':        'shared',
    'warmup_gap':            2.0,
    # Closed-loop burst on every (task, device) before the trace starts, to
    # heat GPU clocks and caches; sharing_benefit runs the same 15 s.
    'warmup_burst_secs':     15.0,
    # Run every batch size 1..max_batch_size once per device before the trace,
    # so cudnn.benchmark autotuning of each new shape happens outside it.
    'warmup_batch_sizes':    True,
    'max_model_len':         256,
    'batch_mode':            'fixedpoint',

    # Workload-to-backbone mapping policy used by deployments/generate.py.
    #
    # "latency_benefit" is the response-time experiment: medium-rate owners
    # can map to heavier shared backbones so FMaaS can batch and amortize the
    # expensive backbone work, similar to the TPC experiment as RPS increases.
    #
    # "fit_benefit" is the older placement/capacity stress mapping: low-rate
    # owners go to heavy backbones and high-rate owners go to cheap backbones.
    # That is useful for showing consolidation/fit, but it tends to hide the
    # runtime latency win because the expensive models see only low RPS.
    'mapping_policy':        'latency_benefit',

    # TPC-aware placement (plans 'fmvisor' and 'sp', planner/schedulers/tpc_place.py).
    # tpc_profile: None = planner/profiler/combined_metrics_t4_tpc_bs_sweep.csv;
    # also BFQ's cost profile. A deployment's k_min is the fewest TPCs whose
    # profiled capacity, with batches finishing within its tasks' latency
    # target (tpc_slo_aware), carries its rate at <= tpc_util_cap.
    # proc_overhead_mb: GPU memory charged per process (CUDA context);
    # unmeasured, so 0.
    'tpc_profile':           None,
    'tpc_util_cap':          0.8,
    'tpc_slo_aware':         True,
    'proc_overhead_mb':      0.0,
}

timeline = {
    'idle_timeout_real_s': 300.0,
    'initial_active_secs': 1.0,
}

# Placement plans built by deployments/generate.py: one {plan}.json and
# {plan}_slots.json per entry. These are not what run.py runs: see `arms`.
#   fmvisor  planner/schedulers/tpc_place.py, share=True: Max-Share, worst-fit,
#            deployments sized in TPCs (k_min) from the TPC x batch-size
#            profile; backbones that share a GPU get disjoint TPC ranges.
#   sp       the same placer, share=False: one deployment per task, every
#            GPU's deployments in disjoint TPC ranges.
#   fmaas / no_sharing: the older util-based placements (fmaas_place /
#            clipper_place); no arm runs them now.
# Rebuild only these plans for the existing scenarios (same owners/trace):
#   python -m experiments.end_to_end_realworld_mix.deployments.generate --plans-only fmvisor,sp
conditions = ['fmvisor', 'sp']

# Serving arms (run.py --condition). Each arm runs one placement plan from
# `conditions` and forces these device-server settings onto every deployment
# in it, as the arms of sharing_benefit/tpc/run.sh are set. TPC partitions
# come from the plan, so arms on the same plan get the same ones.
#   shared   one process per backbone with all its tasks inside, FIFO,
#            each task's head on its own thread + CUDA stream.
#   fmvisor  one backbone process, each task's decoder in its own process
#            (own CUDA context), BFQ charged with the profiled batch cost at
#            the deployment's TPC count, weights proportional to each task's
#            provisioned rate (bfq_weights='rate'), as fair_share/tsfm runs it.
#            Process mode ignores worker_mode and staging.
#   sp       one server per task on its own TPC range, FIFO; one task per
#            server has no other head to overlap, so inline.
# shared and fmvisor run the same placement and differ only in the server.
arms = {
    'shared': {
        'plan':             'fmvisor',
        'isolation_mode':   'shared',
        'scheduler_policy': 'fifo',
        'worker_mode':      'threaded',
        'staging':          'gpu',
    },
    'fmvisor': {
        'plan':             'fmvisor',
        'isolation_mode':   'process',
        'scheduler_policy': 'bfq',
        'worker_mode':      'inline',
        'staging':          'gpu',
        'bfq_weights':      'rate',
    },
    'sp': {
        'plan':             'sp',
        'isolation_mode':   'shared',
        'scheduler_policy': 'fifo',
        'worker_mode':      'inline',
        'staging':          'gpu',
    },
}


def mix_label(mix: dict) -> str:
    """Canonical scenario directory name for a mix dict."""
    parts = []
    for r in experiment['load_regimes']:
        parts.append(f"{r[0].upper()}{int(mix.get(r, 0))}")
    return "mix_" + "_".join(parts)
