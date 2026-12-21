# Contains definitions for AWS instance families.
# These are _relative_ IPC values with Skylake as a baseline.
# They are not targeted to a specific workload, but instead an average
# typical value across a broad range of tests such as those used
# in common online benchmarks.
#
from typing import Any
from typing import Dict

# Intel
HASWELL_IPC = 0.85
BROADWELL_IPC = (
    HASWELL_IPC * 1.05
)  # ~5% IPC uplift over Haswell (Intel tick refinement)
SKYLAKE_IPC = 1.0
CASCADE_LAKE_IPC = SKYLAKE_IPC
ICELAKE_IPC = SKYLAKE_IPC * 1.15
SAPPHIRE_RAPIDS_IPC = ICELAKE_IPC * 1.12
EMERALD_RAPIDS_IPC = SAPPHIRE_RAPIDS_IPC * 1.03
GRANITE_RAPIDS_IPC = SAPPHIRE_RAPIDS_IPC * 1.10

# AMD
ROME_IPC = 1.03
MILAN_IPC = SKYLAKE_IPC * 1.15
GENOA_IPC = MILAN_IPC * 1.13
# AWS's 4.5/3.7 GHz *8a/*7a ratio matches the ~21% clock gain observed in
# matched multithreaded benchmarks; generated shapes use the AWS clocks.
TURIN_IPC = 1.325  # GENOA_IPC * ~1.02 — frequency-driven gains, minimal IPC uplift

# Graviton4 delivers ~5% higher average performance than Genoa on
# multithreaded CPU benchmarks.
GRAVITON4_IPC = GENOA_IPC * 1.05 * (3.7 / 2.8)
# Graviton5's 3.3 GHz clock accounts for part of its modeled 20% gain over Genoa.
GRAVITON5_IPC = GRAVITON4_IPC * (1.20 / 1.05) * (2.8 / 3.3)

# Schema for each entry in INSTANCE_TYPES, keyed by AWS instance family
# (e.g. "m7a"). All fields are optional; auto_shape.py falls back to
# per-family defaults (e.g. aws_iops_per_gib, AWS-reported clock speeds) for
# any field that is omitted or None.
#
#   iops_per_gib: Optional[str]
#       4k random (read, write) IOPS per GiB of ephemeral storage, formatted
#       as "<read>/<write>" (e.g. "268.4/214.7"). Only meaningful for
#       instance-store families; None for EBS-only families.
#   io_latency_curve: Optional[str]
#       Key into auto_shape.py's latency_curve_ms table (e.g. "6th-gen-ssd",
#       "7th-gen-ephemeral", "ssd", "hdd"). None for EBS-only families.
#   cpu_ipc_scale: Optional[float]
#       Relative IPC vs. the Skylake baseline (SKYLAKE_IPC = 1.0). Usually one
#       of the named *_IPC constants above. None lets auto_shape.py deduce it
#       from vCPU/core counts instead (see deduce_cpu_ipc_scale).
#   cpu_turbo_single_ghz: Optional[float]
#       AWS-published single-core turbo clock speed in GHz, used when
#       --cpu-freq-from nflx overrides AWS's reported sustained clock speed.
#   cpu_turbo_all_ghz: Optional[float]
#       AWS-published all-core turbo clock speed in GHz.
#   lifecycle: Optional[str]
#       One of "alpha", "beta", "stable", "deprecated", "end-of-life" (see
#       Lifecycle in interface.py). Set to "alpha" for families whose
#       hardware parameters above are still provisional/unbenchmarked.
INSTANCE_TYPES: Dict[str, Dict[str, Any]] = {
    "c5": {
        "iops_per_gib": None,
        "io_latency_curve": None,
        "cpu_ipc_scale": SKYLAKE_IPC,
        "cpu_turbo_single_ghz": 3.9,
        "cpu_turbo_all_ghz": 3.6,
    },
    "c5a": {
        "iops_per_gib": None,
        "io_latency_curve": None,
        "cpu_ipc_scale": ROME_IPC,
    },  # no spinnaker
    "c5d": {
        "iops_per_gib": None,
        "io_latency_curve": "5th-gen-ssd",
        "cpu_ipc_scale": SKYLAKE_IPC,
    },  # no spinnaker
    "c5n": {
        "iops_per_gib": None,
        "io_latency_curve": None,
        "cpu_ipc_scale": SKYLAKE_IPC,
        "cpu_turbo_single_ghz": 3.5,
        "cpu_turbo_all_ghz": 3.4,
    },  # no spinnaker
    "c6a": {
        "iops_per_gib": None,
        "io_latency_curve": None,
        "cpu_ipc_scale": MILAN_IPC,
    },  # no spinnaker
    "c6i": {
        "iops_per_gib": None,
        "io_latency_curve": None,
        "cpu_ipc_scale": ICELAKE_IPC,
        "cpu_turbo_single_ghz": 3.5,
        "cpu_turbo_all_ghz": 3.5,
    },
    "c6id": {
        "iops_per_gib": None,
        "io_latency_curve": "6th-gen-ssd",
        "cpu_ipc_scale": ICELAKE_IPC,
    },  # no spinnaker
    "c7a": {
        "iops_per_gib": None,
        "io_latency_curve": None,
        "cpu_ipc_scale": GENOA_IPC,
        "cpu_turbo_single_ghz": 3.7,
        "cpu_turbo_all_ghz": 3.7,
    },
    "c7i": {
        "iops_per_gib": None,
        "io_latency_curve": None,
        "cpu_ipc_scale": SAPPHIRE_RAPIDS_IPC,
        "cpu_turbo_single_ghz": 3.8,
        "cpu_turbo_all_ghz": 3.2,
    },
    "c8a": {
        "iops_per_gib": None,
        "io_latency_curve": None,
        "cpu_ipc_scale": TURIN_IPC,
        "cpu_turbo_single_ghz": 4.5,
        "cpu_turbo_all_ghz": 4.0,
    },
    "c8g": {
        "iops_per_gib": None,
        "io_latency_curve": None,
        "cpu_ipc_scale": GRAVITON4_IPC,
        "lifecycle": "alpha",
    },
    "c8gd": {
        "iops_per_gib": None,
        "io_latency_curve": "8th-gen-graviton-ssd",
        "cpu_ipc_scale": GRAVITON4_IPC,
        "lifecycle": "alpha",
    },
    "c8gb": {
        "iops_per_gib": None,
        "io_latency_curve": None,
        "cpu_ipc_scale": GRAVITON4_IPC,
        "lifecycle": "alpha",
    },
    "c8gn": {
        "iops_per_gib": None,
        "io_latency_curve": None,
        "cpu_ipc_scale": GRAVITON4_IPC,
        "lifecycle": "alpha",
    },
    "c8i": {
        "iops_per_gib": None,
        "io_latency_curve": None,
        "cpu_ipc_scale": GRANITE_RAPIDS_IPC,
        "cpu_turbo_single_ghz": 3.9,
        "cpu_turbo_all_ghz": 3.9,
    },
    "c9g": {
        "iops_per_gib": None,
        "io_latency_curve": None,
        "cpu_ipc_scale": GRAVITON5_IPC,
        "lifecycle": "alpha",
    },
    "c9gd": {
        "iops_per_gib": None,
        "io_latency_curve": "9th-gen-graviton-ssd",
        "cpu_ipc_scale": GRAVITON5_IPC,
        "lifecycle": "alpha",
    },
    # "g4ad": {'iops_per_gib': None, 'io_latency_curve': 'ssd', 'cpu_ipc_scale': None},
    # "g4dn": {'iops_per_gib': None, 'io_latency_curve': 'ssd', 'cpu_ipc_scale': None},
    # "g5": {
    #     'iops_per_gib': None,
    #     'io_latency_curve': '5th-gen-ssd',
    #     'cpu_ipc_scale': None
    # },
    # "g6": {
    #     'iops_per_gib': None,
    #     'io_latency_curve': '6th-gen-ssd',
    #     'cpu_ipc_scale': None
    # },
    # "g6e": {
    #     'iops_per_gib': None,
    #     'io_latency_curve': '6th-gen-ssd',
    #     'cpu_ipc_scale': None
    # },
    # "hpc7g": {
    #     'iops_per_gib': None,
    #     'io_latency_curve': '6th-gen-ssd',
    #     'cpu_ipc_scale': None
    # },
    # "i3": {'iops_per_gib': None, 'io_latency_curve': 'ssd', 'cpu_ipc_scale': None},
    "i7i": {
        "iops_per_gib": None,  # falls back to aws_iops_per_gib["i7i"] defaults
        "io_latency_curve": "7th-gen-ephemeral",
        "cpu_ipc_scale": EMERALD_RAPIDS_IPC,
        "cpu_turbo_single_ghz": 4.0,
        "cpu_turbo_all_ghz": 3.2,
    },
    "i7ie": {
        "iops_per_gib": None,  # falls back to aws_iops_per_gib["i7ie"] defaults
        "io_latency_curve": "7th-gen-ephemeral",
        "cpu_ipc_scale": EMERALD_RAPIDS_IPC,
        "cpu_turbo_single_ghz": 4.0,
        "cpu_turbo_all_ghz": 3.2,
    },
    "i8g": {
        "iops_per_gib": None,
        "io_latency_curve": "8th-gen-i8g-ssd",
        "cpu_ipc_scale": GRAVITON4_IPC,
        "lifecycle": "alpha",
    },
    "i8ge": {
        "iops_per_gib": None,
        "io_latency_curve": "8th-gen-i8ge-ssd",
        "cpu_ipc_scale": GRAVITON4_IPC,
        "lifecycle": "alpha",
    },
    "i3en": {
        "iops_per_gib": None,
        "io_latency_curve": "ssd",
        "cpu_ipc_scale": SKYLAKE_IPC,
        "cpu_turbo_single_ghz": 3.1,
        "cpu_turbo_all_ghz": 3.1,
    },
    "i4i": {
        "iops_per_gib": None,
        "io_latency_curve": "ssd",
        "cpu_ipc_scale": ICELAKE_IPC,
        "cpu_turbo_single_ghz": 3.5,
        "cpu_turbo_all_ghz": 3.5,
    },
    "m4": {
        "iops_per_gib": None,
        "io_latency_curve": None,
        "cpu_ipc_scale": HASWELL_IPC,
        "cpu_turbo_single_ghz": 3.0,
        "cpu_turbo_all_ghz": 2.6,
    },  # all-core is a guess
    "m5": {
        "iops_per_gib": None,
        "io_latency_curve": None,
        "cpu_ipc_scale": SKYLAKE_IPC,
        "cpu_turbo_single_ghz": 3.5,
        "cpu_turbo_all_ghz": 3.1,
    },
    # exclude m5d and m5dn because they are in the manual list
    # "m5d": {
    #     'iops_per_gib': None,
    #     'io_latency_curve': '5th-gen-ssd',
    #     'cpu_ipc_scale': SKYLAKE_IPC,
    #     'cpu_turbo_single_ghz': 3.5,
    #     'cpu_turbo_all_ghz': 3.1
    # },
    # "m5dn": {
    #     'iops_per_gib': None,
    #     'io_latency_curve': '5th-gen-ssd',
    #     'cpu_ipc_scale': SKYLAKE_IPC,
    #     'cpu_turbo_single_ghz': 3.5,
    #     'cpu_turbo_all_ghz': 3.1
    # },
    "m5n": {
        "iops_per_gib": None,
        "io_latency_curve": None,
        "cpu_ipc_scale": SKYLAKE_IPC,
        "cpu_turbo_single_ghz": 3.5,
        "cpu_turbo_all_ghz": 3.1,
    },
    "m6a": {
        "iops_per_gib": None,
        "io_latency_curve": None,
        "cpu_ipc_scale": MILAN_IPC,
        "cpu_turbo_single_ghz": 3.6,
        "cpu_turbo_all_ghz": 3.6,
    },
    # "m6gd": {
    #     'iops_per_gib': None,
    #     'io_latency_curve': '6th-gen-ssd',
    #     'cpu_ipc_scale': None
    # },
    "m6i": {
        "iops_per_gib": None,
        "io_latency_curve": None,
        "cpu_ipc_scale": ICELAKE_IPC,
        "cpu_turbo_single_ghz": 3.5,
        "cpu_turbo_all_ghz": 3.5,
    },
    "m6id": {
        "iops_per_gib": None,
        "io_latency_curve": "6th-gen-ssd",
        "cpu_ipc_scale": ICELAKE_IPC,
        "cpu_turbo_single_ghz": 3.5,
        "cpu_turbo_all_ghz": 3.5,
    },
    "m6idn": {
        "iops_per_gib": None,
        "io_latency_curve": "6th-gen-ssd",
        "cpu_ipc_scale": ICELAKE_IPC,
        "cpu_turbo_single_ghz": 3.5,
        "cpu_turbo_all_ghz": 3.5,
    },
    "m7a": {
        "iops_per_gib": None,
        "io_latency_curve": None,
        "cpu_ipc_scale": GENOA_IPC,
        "cpu_turbo_single_ghz": 3.7,
        "cpu_turbo_all_ghz": 3.7,
    },  # is this turbo speed correct?
    "m7i": {
        "iops_per_gib": None,
        "io_latency_curve": None,
        "cpu_ipc_scale": SAPPHIRE_RAPIDS_IPC,
        "cpu_turbo_single_ghz": 3.8,
        "cpu_turbo_all_ghz": 3.2,
    },
    "m8a": {
        "iops_per_gib": None,
        "io_latency_curve": None,
        "cpu_ipc_scale": TURIN_IPC,
        "cpu_turbo_single_ghz": 4.5,
        "cpu_turbo_all_ghz": 4.0,
    },
    "m8g": {
        "iops_per_gib": None,
        "io_latency_curve": None,
        "cpu_ipc_scale": GRAVITON4_IPC,
        "lifecycle": "alpha",
    },
    "m8gd": {
        "iops_per_gib": None,
        "io_latency_curve": "8th-gen-graviton-ssd",
        "cpu_ipc_scale": GRAVITON4_IPC,
        "lifecycle": "alpha",
    },
    "m8gb": {
        "iops_per_gib": None,
        "io_latency_curve": None,
        "cpu_ipc_scale": GRAVITON4_IPC,
        "lifecycle": "alpha",
    },
    "m8gn": {
        "iops_per_gib": None,
        "io_latency_curve": None,
        "cpu_ipc_scale": GRAVITON4_IPC,
        "lifecycle": "alpha",
    },
    "m8i": {
        "iops_per_gib": None,
        "io_latency_curve": None,
        "cpu_ipc_scale": GRANITE_RAPIDS_IPC,
        "cpu_turbo_single_ghz": 3.9,
        "cpu_turbo_all_ghz": 3.9,
    },
    "m9g": {
        "iops_per_gib": None,
        "io_latency_curve": None,
        "cpu_ipc_scale": GRAVITON5_IPC,
        "lifecycle": "alpha",
    },
    "m9gd": {
        "iops_per_gib": None,
        "io_latency_curve": "9th-gen-graviton-ssd",
        "cpu_ipc_scale": GRAVITON5_IPC,
        "lifecycle": "alpha",
    },
    # m8id = m8i + local NVMe: same Granite Rapids CPU (GRANITE_RAPIDS_IPC, 3.9
    # GHz), plus the 8th-gen-ssd ephemeral io-latency curve measured via fio.
    "m8id": {
        "iops_per_gib": None,
        "io_latency_curve": "8th-gen-ssd",
        "cpu_ipc_scale": GRANITE_RAPIDS_IPC,
        "cpu_turbo_single_ghz": 3.9,
        "cpu_turbo_all_ghz": 3.9,
        # Keep this family opt-in while availability remains limited.
        "lifecycle": "alpha",
    },
    # "mac2-m2pro": {
    #     'iops_per_gib': None,
    #     'io_latency_curve': 'ssd',
    #     'cpu_ipc_scale': None
    # },
    # Keep P-family shapes at lifecycle "alpha" while they remain experimental
    # for planner use. p4d/p4de run on Cascade Lake, which we currently model
    # the same as Skylake.
    "p4d": {
        "iops_per_gib": "268.4/214.7",
        "io_latency_curve": "5th-gen-ssd",
        "cpu_ipc_scale": CASCADE_LAKE_IPC,
        "lifecycle": "alpha",
    },
    "p4de": {
        "iops_per_gib": "268.4/214.7",
        "io_latency_curve": "5th-gen-ssd",
        "cpu_ipc_scale": CASCADE_LAKE_IPC,
        "lifecycle": "alpha",
    },
    "p5": {
        "iops_per_gib": "155.4/77.7",
        "io_latency_curve": "6th-gen-ssd",
        "cpu_ipc_scale": None,
        "lifecycle": "alpha",
    },
    "p5en": {
        "iops_per_gib": "155.4/77.7",
        "io_latency_curve": "6th-gen-ssd",
        "cpu_ipc_scale": None,
        "lifecycle": "alpha",
    },
    "p6-b200": {
        "iops_per_gib": "155.4/77.7",
        "io_latency_curve": "6th-gen-ssd",
        # p6-b200 (Blackwell) hosts run 5th Gen Intel Xeon (Emerald Rapids); AWS
        # reports a low sustained clock so use the curated turbo + IPC instead.
        "cpu_ipc_scale": EMERALD_RAPIDS_IPC,
        "cpu_turbo_single_ghz": 4.0,
        "cpu_turbo_all_ghz": 3.2,
        "lifecycle": "alpha",
    },
    "r4": {
        "iops_per_gib": None,
        "io_latency_curve": None,
        "cpu_ipc_scale": HASWELL_IPC,
        "cpu_turbo_single_ghz": 3.0,
        "cpu_turbo_all_ghz": 2.6,
    },  # all-core is a guess
    "r5": {
        "iops_per_gib": None,
        "io_latency_curve": None,
        "cpu_ipc_scale": SKYLAKE_IPC,
        "cpu_turbo_single_ghz": 3.5,
        "cpu_turbo_all_ghz": 3.1,
    },
    # exclude r5d and r5dn because they are in the manual list
    # "r5d": {
    #     "iops_per_gib": None,
    #     "io_latency_curve": "5th-gen-ssd",
    #     "cpu_ipc_scale": SKYLAKE_IPC,
    #     "cpu_turbo_single_ghz": 3.5,
    #     "cpu_turbo_all_ghz": 3.1,
    # },
    # "r5dn": {
    #     "iops_per_gib": None,
    #     "io_latency_curve": "5th-gen-ssd",
    #     "cpu_ipc_scale": SKYLAKE_IPC,
    #     "cpu_turbo_single_ghz": 3.5,
    #     "cpu_turbo_all_ghz": 3.1,
    # },
    "r5n": {
        "iops_per_gib": None,
        "io_latency_curve": None,
        "cpu_ipc_scale": SKYLAKE_IPC,
        "cpu_turbo_single_ghz": 3.5,
        "cpu_turbo_all_ghz": 3.1,
    },
    "r6a": {
        "iops_per_gib": None,
        "io_latency_curve": None,
        "cpu_ipc_scale": MILAN_IPC,
        "cpu_turbo_single_ghz": 3.6,
        "cpu_turbo_all_ghz": 3.6,
    },
    "r6i": {
        "iops_per_gib": None,
        "io_latency_curve": None,
        "cpu_ipc_scale": ICELAKE_IPC,
        "cpu_turbo_single_ghz": 3.5,
        "cpu_turbo_all_ghz": 3.5,
    },
    "r6id": {
        "iops_per_gib": None,
        "io_latency_curve": "6th-gen-ssd",
        "cpu_ipc_scale": ICELAKE_IPC,
        "cpu_turbo_single_ghz": 3.5,
        "cpu_turbo_all_ghz": 3.5,
    },
    "r7a": {
        "iops_per_gib": None,
        "io_latency_curve": None,
        "cpu_ipc_scale": GENOA_IPC,
        "cpu_turbo_single_ghz": 3.7,
        "cpu_turbo_all_ghz": 3.7,
    },
    "r7i": {
        "iops_per_gib": None,
        "io_latency_curve": None,
        "cpu_ipc_scale": SAPPHIRE_RAPIDS_IPC,
        "cpu_turbo_single_ghz": 3.8,
        "cpu_turbo_all_ghz": 3.2,
    },
    "r8a": {
        "iops_per_gib": None,
        "io_latency_curve": None,
        "cpu_ipc_scale": TURIN_IPC,
        "cpu_turbo_single_ghz": 4.5,
        "cpu_turbo_all_ghz": 4.0,
    },
    "r8g": {
        "iops_per_gib": None,
        "io_latency_curve": None,
        "cpu_ipc_scale": GRAVITON4_IPC,
        "lifecycle": "alpha",
    },
    "r8gd": {
        "iops_per_gib": None,
        "io_latency_curve": "8th-gen-graviton-ssd",
        "cpu_ipc_scale": GRAVITON4_IPC,
        "lifecycle": "alpha",
    },
    "r8gb": {
        "iops_per_gib": None,
        "io_latency_curve": None,
        "cpu_ipc_scale": GRAVITON4_IPC,
        "lifecycle": "alpha",
    },
    "r8gn": {
        "iops_per_gib": None,
        "io_latency_curve": None,
        "cpu_ipc_scale": GRAVITON4_IPC,
        "lifecycle": "alpha",
    },
    "r8i": {
        "iops_per_gib": None,
        "io_latency_curve": None,
        "cpu_ipc_scale": GRANITE_RAPIDS_IPC,
        "cpu_turbo_single_ghz": 3.9,
        "cpu_turbo_all_ghz": 3.9,
    },
    "r9g": {
        "iops_per_gib": None,
        "io_latency_curve": None,
        "cpu_ipc_scale": GRAVITON5_IPC,
        "lifecycle": "alpha",
    },
    "r9gd": {
        "iops_per_gib": None,
        "io_latency_curve": "9th-gen-graviton-ssd",
        "cpu_ipc_scale": GRAVITON5_IPC,
        "lifecycle": "alpha",
    },
    # "t3": {'iops_per_gib': None, 'io_latency_curve': 'ssd', 'cpu_ipc_scale': None},
    # "z1d": {'iops_per_gib': None, 'io_latency_curve': 'ssd', 'cpu_ipc_scale': None}
}
