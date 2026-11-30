# Data status (round 2)

| File | Rows | Used in round-2 EDA? |
|---|---:|---|
| `eventflow_train.csv` (439,131,465 B) | 1,203,963 rows, 6,500 histories (120–250 events) | yes, everything |
| `eventflow_test.csv` | 138,828 rows, 900 prefixes (90–220 events) | features only, shift section (§8 of FINDINGS) |
| `eventflow_test_labels.csv` | 900 | **no** — not present in the data folder used for these runs |

- Data folder for the runs: `/workspace/eventflow-context/data-nolabels/` (symlinks to the train and test CSVs only).
  The original three files are in `/workspace/eventflow-context/data/`.
- The data stays out of git (`.gitignore`: `data/`, `eventflow_*.csv`). The pickle cache is written next to the data, not in the repo.
- Columns: ids (`sequence_id`, `event_index`, `timestamp`), event categoricals (`event_type`, `subsystem`, `severity` 0–3,
  `shift_code` 0–2, `operator_group` G1–G5), system constants (`device_family` F1–F4, `firmware_channel` FW1–FW4),
  12 sensors and 4 telemetry channels. Each sensor/telemetry column is missing in 1.2–1.6% of rows; `ambient_index` is never missing.
