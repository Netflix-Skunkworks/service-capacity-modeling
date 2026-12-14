# Add an AWS instance family

Use this guide to add an EC2 instance family to the Service Capacity Model.
The guide covers EC2 shapes. It does not cover RDS or ElastiCache shapes.

The shape generator reads most data from the AWS EC2 API. You must add the
family-specific CPU and local storage data.

## Before you start

You need:

- AWS credentials that can call `DescribeInstanceTypes`,
  `DescribeInstanceTypeOfferings`, and `DescribeOrderableDBInstanceOptions`.
- Python 3.10, 3.11, or 3.12.
- `tox`.
- The CPU clock and IPC data for the family.
- AWS instance-store IOPS data if the family has local storage.
- An fio latency sample if the family has a new local drive generation
(instructions provided below).

Install the development environment:

```bash
tox -e dev -- python --version
```

## Understand the generated data

The generator writes one file for each family:

```text
service_capacity_modeling/hardware/profiles/shapes/aws/auto_<family>.json
```

Each instance shape can contain:

- CPU count, core count, clock speed, and IPC scale.
- Memory and network capacity.
- EBS baseline and maximum limits.
- Local instance-store capacity, IOPS, and read latency.
- The supported CPU platform, such as `amd64` or `arm64`.
- A lifecycle state.

Do not edit a generated shape file by hand. Change the source data, and run the
generator again.

### How the planner uses the storage data

The hardware loader keeps the generated drive values without a change.

The planners use local storage data as follows:

- Drive capacity and IOPS can increase the required node count.
- Cassandra, Elasticsearch, and EVCache use read latency to estimate the data
  that must stay in memory.
- The `single_tenant` field records a full-size drive. The loader does not use
  this field to select a different latency curve.

One latency curve applies to all sizes in a family. For this reason, the fio
sample must come from one full-size drive.

## Step 1: Select the storage path

Use `InstanceStorageSupported` from the EC2 API.

### EBS-only families

An EBS-only family does not need an SCM fio test. Examples include `m8g`,
`c8g`, and `r8g`.

`auto_shape.py` reads these instance EBS limits from the EC2 API:

- Baseline IOPS.
- Maximum IOPS.
- Baseline throughput.
- Maximum throughput.

An EBS fio result depends on the volume type and its provisioned limits. It is
not a family drive measurement.

### Families with local instance-store SSDs

A local SSD family needs:

- Read IOPS per GiB.
- Write IOPS per GiB.
- A family read-latency curve.

Use AWS-published data for maximum read and write IOPS. Use fio to measure the
read-latency curve.

### Families with local instance-store HDDs

Do not use an SSD latency curve for an HDD. Add or select an HDD curve that
matches the device.

## Step 2: Collect the CPU data

Collect these values:

- The CPU vendor and generation.
- The peak single-core turbo clock.
- The sustained all-core turbo clock.
- The IPC scale relative to the Skylake baseline.
- The CPU architecture.

Add a named IPC constant to
`service_capacity_modeling/tools/instance_families.py` when the CPU generation
is new.

Set the family lifecycle to `alpha` if the CPU data is provisional. Change it
to `beta` after the team validates the data.

## Step 3: Select the fio instance type

> [!WARNING]
> Test the non-metal instance that exposes one full-size drive. Do not test a
> fractional-drive size or a multi-drive size. The generator uses one latency
> curve for every size in the family. The inference engine will do scaling
> based on single drive sizing.

Use `InstanceStorageInfo.Disks` to select the instance:

1. Exclude metal instances.
2. Find the largest individual `SizeInGB` in the family.
3. Find the instance where `Count` is `1`.
4. Confirm that its `SizeInGB` equals the family maximum.

Examples from AWS specifications:

| Family | Test size | Local storage |
| --- | --- | --- |
| `m6gd`, `m7gd`, `c7gd`, `r7gd` | `8xlarge` | 1 × 1,900 GB |
| `m8id` | `16xlarge` | 1 × 3,800 GB |
| `i4g`, `i4i`, `i8g` | `4xlarge` | 1 × 3,750 GB |

Smaller sizes can expose a fraction of the backing drive. Larger sizes can
expose more than one drive. Both layouts can change the measured latency.

After launch, run these commands:

```bash
lsblk
sudo nvme list
findmnt /mnt
```

Confirm that `/mnt` uses one local instance-store device. Do not run the test
against the root disk or an EBS volume.

> [!TIP]
> If AWS cannot launch the selected size, try another Availability Zone or
> another launch time. Do not replace it with a fractional-drive or multi-drive
> size.

## Step 4: Run fio

Use at least 10 hosts. A 20-host sample is preferred. Repeat the sample at a
different time if the results form separate latency groups.

Run this command on each host:

```bash
fio \
  --name=randread \
  --filename=/mnt/testfile \
  --size=4G \
  --rw=randread \
  --bs=4k \
  --iodepth=1 \
  --numjobs=1 \
  --runtime=60 \
  --time_based \
  --ioengine=libaio \
  --direct=1 \
  --group_reporting
```

This command measures 4 KiB random-read latency with one job at queue depth
one. It does not measure maximum read or write IOPS.

For each host, record these completion-latency values:

- Minimum.
- 5th percentile.
- 50th percentile.
- 95th percentile.
- Maximum.

Calculate the median host value for each field. Convert the values to
milliseconds.

Map the values to a `FixedInterval`:

| fio value | `FixedInterval` field |
| --- | --- |
| Minimum | `minimum_value` |
| 5th percentile | `low` |
| 50th percentile | `mid` |
| 95th percentile | `high` |
| Maximum | `maximum_value` |
| 5th through 95th percentile range | `confidence=0.9` |

For example, convert 93 microseconds to 0.093 milliseconds.

Add a new entry to `latency_curve_ms` in
`service_capacity_modeling/tools/auto_shape.py` if no existing curve matches
the drive generation.

## Step 5: Calculate local IOPS per GiB

Prefer the AWS-published 4 KiB random-read and random-write IOPS values.

The generator stores instance-store capacity in GiB. Convert the AWS capacity
from decimal GB before you calculate the rate:

```text
total_gib = round(total_gb × 1,000,000,000 ÷ 1,073,741,824)
read_iops_per_gib = published_read_iops ÷ total_gib
write_iops_per_gib = published_write_iops ÷ total_gib
```

Use the largest non-metal family size where the AWS rate is stable. This size
can have multiple drives. The IOPS calculation is separate from the fio test,
which must use one full-size drive.

The generated shape calculates total IOPS as follows:

```text
read_io_per_s = read_iops_per_gib × total_instance_store_gib
write_io_per_s = write_iops_per_gib × total_instance_store_gib
```

Add a reusable rate to `aws_iops_per_gib` in `auto_shape.py`. You can also set
`iops_per_gib` in the family entry when the rate is specific to one family.

## Step 6: Register the family

Edit `service_capacity_modeling/tools/instance_families.py`.

Add an `INSTANCE_TYPES` entry:

```python
"m8g": {
    "iops_per_gib": None,
    "io_latency_curve": None,
    "cpu_ipc_scale": GRAVITON4_IPC,
    "lifecycle": "alpha",
},
```

For a local SSD family, select the local latency curve:

```python
"m8id": {
    "iops_per_gib": None,
    "io_latency_curve": "8th-gen-ssd",
    "cpu_ipc_scale": GRANITE_RAPIDS_IPC,
    "cpu_turbo_single_ghz": 3.9,
    "cpu_turbo_all_ghz": 3.9,
    "lifecycle": "alpha",
},
```

`None` for `iops_per_gib` means that `auto_shape.py` must find a rate in
`aws_iops_per_gib`. The generator stops if a local storage family has no rate.

## Step 7: Generate the shapes

First, print the commands without changing files:

```bash
tox -e dev -- \
  python -m service_capacity_modeling.tools.generate_missing
```

Generate all missing family files:

```bash
tox -e dev -- \
  python -m service_capacity_modeling.tools.generate_missing --execute
```

To regenerate existing files, add `--force`:

```bash
tox -e dev -- \
  python -m service_capacity_modeling.tools.generate_missing --execute --force
```

You can generate one family directly:

```bash
tox -e dev -- \
  python -m service_capacity_modeling.tools.auto_shape \
  --output-path service_capacity_modeling/hardware/profiles/shapes/aws/ \
  m8g
```

The direct command uses the defaults in `INSTANCE_TYPES`. Explicit command-line
values override those defaults.

## Step 8: Inspect the generated file

Inspect every generated family file before you stage it.

For all families, confirm:

- The file contains all expected non-metal sizes.
- CPU, memory, and network values increase as expected.
- `platforms` is `arm64` for Graviton families.
- The lifecycle is correct.

For EBS-only families, confirm:

- `drive` is `null`.
- The EBS baseline and maximum values are present.
- The EBS values change at the expected size boundaries.

For local storage families, confirm:

- `drive.size_gib` matches total instance-store capacity.
- Read and write IOPS scale with total capacity.
- Every size uses the selected family latency curve.
- Fractional-drive sizes have `single_tenant: false`.
- Full-size drives have `single_tenant: true`.

The `single_tenant` value describes each drive in the shape. A multi-drive
instance can have `single_tenant: true` when each drive is full size.

## Step 9: Update pricing separately

Shape generation does not update pricing. Run the pricing tool only when the
pricing files need an update:

```bash
tox -e dev -- \
  python -m service_capacity_modeling.tools.fetch_pricing --region us-east-1
```

The pricing command can change many families. Inspect its full diff. Keep a
large pricing refresh separate from the shape change when possible.

## Step 10: Validate the change

Run the focused tests:

```bash
tox -e py312 -- \
  tests/tools/test_auto_shape.py \
  tests/test_hardware_shapes.py
```

Run the repository checks:

```bash
tox -e pre-commit
```

Regenerate the planner baselines when the new shapes change planner output:

```bash
tox -e capture-baseline
```

Inspect the generated baseline files. Stage them explicitly.

## Review checklist

Before you open a pull request, confirm all items:

- The family entry contains the correct CPU data.
- Provisional families use the `alpha` lifecycle.
- EBS-only families do not use an fio curve.
- Local SSD families use AWS IOPS data and an fio latency curve.
- The fio test uses one full-size drive.
- Generated shapes contain all expected sizes.
- ARM families contain `platforms: ["arm64"]`.
- Pricing changes are separate or clearly explained.
- Focused tests pass.
- Repository checks pass.
- Baseline changes are expected and reviewed.
