# Data

Raw and processed data are **not committed** to this repository. Download each benchmark from its official source and record the version and date.

| Dataset | Official source | Put files in |
| --- | --- | --- |
| M4 (English) | https://github.com/mbzuai-nlp/M4 | `data/raw/m4/` |
| MAGE | https://github.com/yafuly/MAGE | `data/raw/mage/` |
| RAID | https://github.com/liamdugan/raid | `data/raw/raid/` |

Check each repository's LICENSE before redistributing any text.

## Unified format

Every source is converted to one table (`data/processed/<name>.parquet`) with columns:

| Column | Meaning |
| --- | --- |
| `text` | the passage |
| `label` | canonical generator name, or `human` |
| `domain` | text domain (e.g. wikipedia, reddit) |
| `doc_id` | source document id; all texts with the same id stay in the same split |
| `source` | benchmark of origin (`m4`, `mage`, `raid`, `new`) |

## Download log

| Dataset | Version / commit | Date downloaded |
| --- | --- | --- |
| M4 | | |
| MAGE | | |
| RAID | | |
