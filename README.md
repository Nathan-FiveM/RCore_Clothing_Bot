# RCore Clothing Categorizer (Local)

This helper script uses CLIP to categorize rcore_clothing items from their `image_url` and optionally updates the
MySQL database in small batches for progress tracking.

## What it does

- Reads `default_gta_clothing.sql` (or any SQL export with REPLACE INTO rows), or reads directly from the database.
- Downloads each `image_url` and predicts a `type` based on component.
- Extracts dominant colors and maps them to rcore color names.
- Updates MySQL every N rows (default 25) so you can track progress.
- Optionally writes a batched SQL file for HeidiSQL.

## Dependencies

```powershell
pip install torch torchvision open_clip_torch pillow requests pymysql
```

## Basic usage (DB updates only, SQL input)

```powershell
python "C:\Users\Administrator\Desktop\RCore_Clothing_Bot\rcore_ai_categorize.py" --input "C:\Users\Administrator\Desktop\RCore_Clothing_Bot\default_gta_clothing.sql" --only-empty-type --skip-no-image --db-host 127.0.0.1 --db-port 3306 --db-name my_clothing_db --db-user clothing_user --db-password "supersecret" --db-batch-size 25 --no-output
```

## DB read mode (no SQL input)

```powershell
python "C:\Users\Administrator\Desktop\RCore_Clothing_Bot\rcore_ai_categorize.py" --db-read --no-output --skip-no-image --db-host 127.0.0.1 --db-port 3306 --db-name my_clothing_db --db-user clothing_user --db-password "supersecret" --db-batch-size 25 --db-read-batch-size 500
```

## Labels (empty/NULL only)

```powershell
python "C:\Users\Administrator\Desktop\RCore_Clothing_Bot\rcore_ai_categorize.py" --db-read --no-output --skip-no-image --db-host 127.0.0.1 --db-port 3306 --db-name my_clothing_db --db-user clothing_user --db-password "supersecret" --db-batch-size 25 --db-read-batch-size 500 --update-labels --label-fallback
```

## Labels (force override)

```powershell
python "C:\Users\Administrator\Desktop\RCore_Clothing_Bot\rcore_ai_categorize.py" --db-read --no-output --skip-no-image --db-host 127.0.0.1 --db-port 3306 --db-name my_clothing_db --db-user clothing_user --db-password "supersecret" --db-batch-size 25 --db-read-batch-size 500 --update-labels --force-label-update --label-fallback
```

## Force update existing types and colors

```powershell
python "C:\Users\Administrator\Desktop\RCore_Clothing_Bot\rcore_ai_categorize.py" --db-read --no-output --skip-no-image --db-host 127.0.0.1 --db-port 3306 --db-name my_clothing_db --db-user clothing_user --db-password "supersecret" --db-batch-size 25 --db-read-batch-size 500 --force-type-update --force-color-update
```

## Write a batched SQL file (1000 rows per statement)

```powershell
python "C:\Users\Administrator\Desktop\RCore_Clothing_Bot\rcore_ai_categorize.py" --input "C:\Users\Administrator\Desktop\RCore_Clothing_Bot\default_gta_clothing.sql" --output "C:\Users\Administrator\Desktop\RCore_Clothing_Bot\default_gta_clothing_batched.sql" --batch-size 1000 --only-empty-type
```

## Notes

- `--only-empty-type` updates only rows where `type = ''` (unless `--force-type-update`).
- `--force-type-update` overwrites existing `type` values.
- `--force-color-update` overwrites existing `colors` values.
- `--update-labels` enables label generation using a small fixed pattern list.
- `--force-label-update` overwrites existing `label` values.
- `--label-fallback` uses the base item label when no pattern is detected.
- `--label-threshold` controls pattern confidence (default 0.23).
- `--skip-no-image` skips rows with empty or `none` image URLs.
- Progress prints every 25 rows by default; adjust with `--db-batch-size`.
- `--db-read` reads rows directly from `rcore_clothing_items` instead of a SQL file.
- `--db-read-batch-size` controls how many DB rows are read per SELECT.
- `--no-output` is required when using `--db-read`.
