"""Case 6 — three-arm adaptation comparison (shared / fmvisor / no_sharing_tpc).

Same workload as case1 (T4, momentlarge, trafficfore spikes 5 → 50 RPS on
device1 at t = bump_at) run under three serving arms. Each arm adapts the way
it natively can, starting at t = attach_at, and routing splits onto device2
only once the action returns:

  shared          sharing plan, --isolation-mode shared, fifo, threaded heads.
                  Adaptation: add_decoder → decoder loaded as a thread in the
                  running device2 server.
  fmvisor         sharing plan, --isolation-mode process, stfq.
                  Adaptation: add_decoder → a new task process (own CUDA
                  context) is started on device2 and loads the decoder.
  no_sharing_tpc  one backbone per app, TPC-pinned, fifo.
                  Adaptation: cold-start a new momentlarge server on
                  device2:offload_target_port pinned to the free TPCs, loaded
                  with the victim decoder.

Generate both base plans:
    python -m experiments.workload_adaptation.deployments.generate --case case6
Run all three arms:
    bash experiments/workload_adaptation/run_case6.sh
"""

# ── Runtime knobs ────────────────────────────────────────────────────
experiment = {
    'trace':                 'poisson_per_task',
    'duration':              420,
    'max_batch_wait_ms':     0,
    'max_batch_size':        32,
    'isolation_mode':        'shared',   # overridden per arm by run.py --condition
    'warmup_gap':            2.0,
    'pretrace_warmup_secs':  15.0,
    'max_model_len':         256,
    'batch_mode':            'fixedpoint',
}

# ── Hardware inventory ───────────────────────────────────────────────
devices = {
    'device1': {'type': 'NVIDIA T4', 'mem': 15360, 'ip': '172.31.47.203',
                'site_manager': 'site2', 'cuda': 'cuda:0', 'tpcs': 20},
    'device2': {'type': 'NVIDIA T4', 'mem': 15360, 'ip': '172.31.32.138',
                'site_manager': 'site2', 'cuda': 'cuda:0', 'tpcs': 20},
}

# ── Canonical task metadata ──────────────────────────────────────────
factor = 1.5
tasks = {
    'trafficfore':  {'type': 'forecasting', 'peak_workload': 50, 'latency': 5.58*factor, 'metric': 'mae', 'value': 5.0, 'backbone': 'momentlarge', 'seed': 1000},
    'exchangefore': {'type': 'forecasting', 'peak_workload': 50, 'latency': 5.58*factor, 'metric': 'mae', 'value': 5.0, 'backbone': 'momentlarge', 'seed': 800},
    'heartrate':    {'type': 'regression',  'peak_workload': 50, 'latency': 5.58*factor, 'metric': 'mae', 'value': 100, 'backbone': 'momentlarge', 'seed': 100},
}

# ── Sweep parameters ─────────────────────────────────────────────────
gpus = ['device1', 'device2']
n_apps_list = [3]

# device1: trafficfore + exchangefore, device2: heartrate.
task_pool = [
    {"task": "trafficfore",  "backbone": "momentlarge"},
    {"task": "exchangefore", "backbone": "momentlarge"},
    {"task": "heartrate",    "backbone": "momentlarge"},
]

per_app_rps = 5.0

assignment = "custom"
custom_assignment = {3: [[0, 1], [2]]}

# no_sharing_tpc: device1 splits 10/10 between its two apps; device2's
# heartrate takes TPCs 0..9 and 10..19 stay free for the cold-started backbone.
tpc_per_app = {}
tpc_per_app_split = {
    3: {
        "device1": [10, 10],
        "device2": [10],
    },
}
# sharing: one backbone per GPU → full GPU, no TPC split.
sharing_tpc_split = {}

conditions = ["sharing", "no_sharing_tpc"]

# Per-arm server settings (run.py --condition).
#   plan:  which generated base plan to load
#   adapt: "attach" (add_decoder on existing backbone) | "cold_start"
arms = {
    "shared": {
        "plan": "sharing", "adapt": "attach",
        "isolation_mode": "shared", "scheduler_policy": "fifo",
        "worker_mode": "threaded", "staging": "gpu",
    },
    "fmvisor": {
        "plan": "sharing", "adapt": "attach",
        "isolation_mode": "process", "scheduler_policy": "stfq",
        "worker_mode": "inline",   # ignored in process mode
    },
    "no_sharing_tpc": {
        "plan": "no_sharing_tpc", "adapt": "cold_start",
        "isolation_mode": "shared", "scheduler_policy": "fifo",
        "worker_mode": "inline", "staging": "gpu",
    },
}

# ── Workload-adaptation specific ─────────────────────────────────────
adaptation = {
    "victim_task": "trafficfore",
    "victim_base_task": "trafficfore",
    "victim_decoder_path": "trafficfore_momentlarge_mlp",
    "victim_decoder_type": "forecasting",
    "victim_origin_device": "device1",
    "offload_target_device": "device2",
    "offload_target_backbone": "momentlarge",
    # attach arms: device2's existing momentlarge server.
    "offload_target_port": 8000,
    # cold_start arm: new server on this port, pinned to the free TPCs.
    "cold_start_port": 8010,
    "cold_start_tpc_partition": list(range(10, 20)),
    "mirror_task_name": "trafficfore",

    # Timeline
    "bump_at_s":      30.0,
    "attach_at_s":    30.0,     # adaptation action starts here for every arm
    "stop_at_s":      120.0,

    # RPS profile
    "baseline_rps":   5.0,
    "bumped_rps":     50.0,
    "mirror_share_post_attach": 0.50,
}

active_tasks = sorted({e["task"] for e in task_pool})
