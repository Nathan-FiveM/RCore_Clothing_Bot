#!/usr/bin/env python
"""
Categorize rcore_clothing SQL rows using CLIP on image_url.
Outputs multi-row REPLACE statements in batches for HeidiSQL.

Dependencies:
  pip install torch torchvision open_clip_torch pillow requests pymysql

Example:
  python rcore_ai_categorize.py \
    --input "C:\\Users\\Administrator\\Desktop\\default_gta_clothing.sql" \
    --output "C:\\Users\\Administrator\\Desktop\\default_gta_clothing_batched.sql" \
    --batch-size 1000 \
    --only-empty-type
"""

import argparse
import io
import re
import sys
import time
from pathlib import Path

import requests
from PIL import Image
import pymysql

try:
    import torch
    import open_clip
except Exception as exc:
    print("Missing deps. Install with: pip install torch torchvision open_clip_torch pillow requests")
    raise

# Component -> list of type names
COMP_TYPES = {
    1: ["balaclava", "bandana", "full-face", "horror", "other"],
    4: ["dress-pants", "shorts", "cargo", "skirt", "sweatpants", "jeans", "other"],
    5: ["bag", "duffel-bag"],
    6: ["boots", "dress-shoe", "sandals", "slippers", "sneakers", "other"],
    7: ["tie", "necklace", "scarf", "other"],
    8: ["middle", "topshort", "fullnoshoulder", "middle_wide", "top-no-shoulder", "borders", "nobelly", "other"],
    11: ["t-shirt", "suit", "jacket", "shirt", "hoodie", "polo", "vest", "dress", "other"],
    100: ["headphones", "helmet", "hat", "cap", "beanie", "beret", "other"],
    101: ["casual", "aviator", "sports", "hipster", "other"],
    102: ["earring"],
    106: ["watch", "bracelet"],
    107: ["bracelet"],
}

# Small fixed pattern list for label hints
PATTERN_LABELS = [
    "skull",
    "camo",
    "stripes",
    "logo",
    "floral",
    "animal",
    "flame",
    "geometric",
]

# rcore color palette (approx RGB)
COLOR_PALETTE = {
    "white": (255, 255, 255),
    "beige": (233, 218, 196),
    "gray": (128, 128, 128),
    "black": (0, 0, 0),
    "brown": (106, 67, 19),
    "red": (220, 35, 35),
    "purple": (128, 0, 128),
    "pink": (255, 108, 165),
    "orange": (255, 122, 0),
    "yellow": (255, 220, 38),
    "turquoise": (35, 204, 210),
    "green": (27, 156, 50),
    "blue": (29, 78, 167),
    "camo": (92, 116, 61),
}

# Component-specific prompt templates
PROMPT_TEMPLATES = {
    1: "a photo of a {t} face mask",
    4: "a photo of {t} pants",
    5: "a photo of a {t} bag",
    6: "a photo of {t} shoes",
    7: "a photo of {t} neckwear",
    8: "a photo of an undershirt with {t} style",
    11: "a photo of a {t} top",
    100: "a photo of a {t} hat",
    101: "a photo of {t} glasses",
    102: "a photo of {t}",
    106: "a photo of a {t} accessory",
    107: "a photo of a {t} accessory",
}

LABEL_BASE_BY_TYPE = {
    "t-shirt": "T-Shirt",
    "hoodie": "Hoodie",
    "jacket": "Jacket",
    "shirt": "Shirt",
    "polo": "Polo",
    "vest": "Vest",
    "suit": "Suit",
    "dress": "Dress",
    "pants": "Pants",
    "shorts": "Shorts",
    "cargo": "Cargo Pants",
    "jeans": "Jeans",
    "sweatpants": "Sweatpants",
    "skirt": "Skirt",
    "boots": "Boots",
    "dress-shoe": "Dress Shoes",
    "sandals": "Sandals",
    "slippers": "Slippers",
    "sneakers": "Sneakers",
    "hat": "Hat",
    "cap": "Cap",
    "beanie": "Beanie",
    "beret": "Beret",
    "helmet": "Helmet",
    "headphones": "Headphones",
    "glasses": "Glasses",
    "earring": "Earring",
    "watch": "Watch",
    "bracelet": "Bracelet",
    "bag": "Bag",
    "duffel-bag": "Duffle Bag",
    "tie": "Tie",
    "necklace": "Necklace",
    "scarf": "Scarf",
    "mask": "Mask",
}

NUM_RE = re.compile(r"^-?\d+(?:\.\d+)?$")


def parse_values(sql_line):
    # Extract inside VALUES ( ... )
    start = sql_line.find("VALUES")
    if start == -1:
        raise ValueError("VALUES not found")
    lpar = sql_line.find("(", start)
    rpar = sql_line.rfind(")")
    if lpar == -1 or rpar == -1 or rpar <= lpar:
        raise ValueError("Could not locate values parentheses")
    inner = sql_line[lpar + 1 : rpar]

    values = []
    buf = []
    in_string = False
    i = 0
    while i < len(inner):
        ch = inner[i]
        if in_string:
            if ch == "\\":
                # Handle backslash-escaped quotes from some exports (e.g., \')
                if i + 1 < len(inner) and inner[i + 1] in ("'", "\\"):
                    buf.append(inner[i + 1])
                    i += 2
                    continue
            if ch == "'":
                # SQL escaped single quote ''
                if i + 1 < len(inner) and inner[i + 1] == "'":
                    buf.append("'")
                    i += 2
                    continue
                in_string = False
                i += 1
                continue
            else:
                buf.append(ch)
                i += 1
                continue
        else:
            if ch == "'":
                in_string = True
                i += 1
                continue
            if ch == ",":
                values.append("".join(buf).strip())
                buf = []
                i += 1
                continue
            buf.append(ch)
            i += 1
    values.append("".join(buf).strip())

    # Normalize NULL tokens to None
    out = []
    for v in values:
        if v.upper() == "NULL":
            out.append(None)
        else:
            out.append(v)
    return out


def sql_literal(val):
    if val is None:
        return "NULL"
    if isinstance(val, (int, float)):
        return str(val)
    if isinstance(val, str) and NUM_RE.match(val):
        return val
    if val == "":
        return "''"
    # Escape single quotes
    return "'" + val.replace("'", "''") + "'"


def load_image(url, timeout=10):
    resp = requests.get(url, timeout=timeout)
    resp.raise_for_status()
    return Image.open(io.BytesIO(resp.content)).convert("RGB")

def _closest_color_name(rgb):
    best = None
    best_dist = None
    r, g, b = rgb
    for name, (pr, pg, pb) in COLOR_PALETTE.items():
        dr = r - pr
        dg = g - pg
        db = b - pb
        dist = dr * dr + dg * dg + db * db
        if best_dist is None or dist < best_dist:
            best_dist = dist
            best = name
    return best


def extract_dominant_colors(image, max_colors=2):
    # Downscale for speed, then quantize to reduce noise
    small = image.resize((64, 64), Image.LANCZOS)
    quant = small.quantize(colors=8, method=Image.MEDIANCUT).convert("RGB")
    colors = quant.getcolors(64 * 64) or []
    if not colors:
        return []
    # Map quantized colors to palette names and aggregate counts
    counts = {}
    for count, rgb in colors:
        name = _closest_color_name(rgb)
        counts[name] = counts.get(name, 0) + count
    # Pick up to max_colors by frequency
    ranked = sorted(counts.items(), key=lambda x: x[1], reverse=True)
    if not ranked:
        return []
    top_count = ranked[0][1]
    picked = []
    for name, cnt in ranked:
        if len(picked) >= max_colors:
            break
        # keep strong secondary colors
        if cnt >= top_count * 0.25:
            picked.append(name)
    if not picked:
        picked = [ranked[0][0]]
    return picked


def build_text_embeddings(model, tokenizer, device):
    text_cache = {}
    for comp_id, types in COMP_TYPES.items():
        template = PROMPT_TEMPLATES.get(comp_id, "a photo of {t}")
        prompts = [template.format(t=t.replace("-", " ")) for t in types]
        with torch.no_grad():
            text = tokenizer(prompts).to(device)
            text_features = model.encode_text(text)
            text_features = text_features / text_features.norm(dim=-1, keepdim=True)
        text_cache[comp_id] = (types, text_features)
    return text_cache


def classify_type(image, comp_id, model, preprocess, text_cache, device):
    if comp_id not in text_cache:
        return None
    types, text_features = text_cache[comp_id]
    with torch.no_grad():
        img = preprocess(image).unsqueeze(0).to(device)
        image_features = model.encode_image(img)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        logits = (image_features @ text_features.T).squeeze(0)
        best_idx = int(logits.argmax().item())
    return types[best_idx]

def build_pattern_embeddings(model, tokenizer, device):
    prompts = [f"a photo of {p} pattern clothing" for p in PATTERN_LABELS]
    with torch.no_grad():
        text = tokenizer(prompts).to(device)
        text_features = model.encode_text(text)
        text_features = text_features / text_features.norm(dim=-1, keepdim=True)
    return text_features

def detect_pattern(image, model, preprocess, pattern_features, device, threshold=0.23):
    with torch.no_grad():
        img = preprocess(image).unsqueeze(0).to(device)
        image_features = model.encode_image(img)
        image_features = image_features / image_features.norm(dim=-1, keepdim=True)
        logits = (image_features @ pattern_features.T).squeeze(0)
        best_idx = int(logits.argmax().item())
        best_score = float(logits[best_idx].item())
    if best_score >= threshold:
        return PATTERN_LABELS[best_idx]
    return None

def base_label_from_type(comp_id, item_type):
    if item_type:
        normalized = item_type.lower()
        if normalized in LABEL_BASE_BY_TYPE:
            return LABEL_BASE_BY_TYPE[normalized]
        if normalized == "other":
            return "Clothing"
    # Component fallbacks
    if comp_id == 4:
        return "Pants"
    if comp_id == 6:
        return "Shoes"
    if comp_id == 11:
        return "Top"
    if comp_id == 100:
        return "Hat"
    if comp_id == 101:
        return "Glasses"
    if comp_id == 102:
        return "Earring"
    if comp_id == 1:
        return "Mask"
    return "Clothing"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input")
    parser.add_argument("--output")
    parser.add_argument("--no-output", action="store_true", default=False)
    parser.add_argument("--batch-size", type=int, default=1000)
    parser.add_argument("--only-empty-type", action="store_true", default=False)
    parser.add_argument("--skip-no-image", action="store_true", default=False)
    parser.add_argument("--force-color-update", action="store_true", default=False)
    parser.add_argument("--force-type-update", action="store_true", default=False)
    parser.add_argument("--update-labels", action="store_true", default=False)
    parser.add_argument("--force-label-update", action="store_true", default=False)
    parser.add_argument("--label-threshold", type=float, default=0.23)
    parser.add_argument("--label-fallback", action="store_true", default=False)
    parser.add_argument("--db-read", action="store_true", default=False)
    parser.add_argument("--db-read-batch-size", type=int, default=500)
    parser.add_argument("--sleep", type=float, default=0.0)
    parser.add_argument("--db-host", default="127.0.0.1")
    parser.add_argument("--db-port", type=int, default=3306)
    parser.add_argument("--db-name", required=True)
    parser.add_argument("--db-user", required=True)
    parser.add_argument("--db-password", default="")
    parser.add_argument("--db-batch-size", type=int, default=25)
    args = parser.parse_args()

    if not args.db_read and not args.input:
        raise ValueError("--input is required unless --db-read is set")

    if args.db_read and not args.no_output:
        raise ValueError("--no-output is required when using --db-read")

    inp = Path(args.input) if args.input else None
    outp = Path(args.output) if args.output else None

    lines = []
    cols = []
    type_idx = comp_idx = img_idx = colors_idx = None
    first = None
    if inp:
        lines = [ln.strip() for ln in inp.read_text(encoding="utf-8").splitlines() if ln.strip()]
        if not lines:
            print("No SQL lines found")
            return 1

        # Parse columns from first line
        first = lines[0]
        col_start = first.find("(")
        col_end = first.find(")", col_start)
        if col_start == -1 or col_end == -1:
            raise ValueError("Could not parse column list")
        col_list = first[col_start + 1 : col_end]
        cols = [c.strip().strip('`') for c in col_list.split(",")]

        try:
            type_idx = cols.index("type")
            comp_idx = cols.index("component_id")
            img_idx = cols.index("image_url")
            colors_idx = cols.index("colors")
            label_idx = cols.index("label")
        except ValueError as exc:
            raise ValueError("Expected columns: type, component_id, image_url, colors, label") from exc

    device = "cuda" if torch.cuda.is_available() else "cpu"
    model, _, preprocess = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
    model = model.to(device)
    model.eval()
    tokenizer = open_clip.get_tokenizer("ViT-B-32")
    text_cache = build_text_embeddings(model, tokenizer, device)
    pattern_features = build_pattern_embeddings(model, tokenizer, device)

    updated_rows = []
    pending_type_updates = []
    pending_color_updates = []
    pending_label_updates = []
    total = len(lines)
    processed = 0

    def update_db_batch(conn):
        nonlocal pending_type_updates, pending_color_updates, pending_label_updates
        if not pending_type_updates and not pending_color_updates and not pending_label_updates:
            return
        with conn.cursor() as cur:
            if pending_type_updates:
                if args.force_type_update:
                    cur.executemany(
                        "UPDATE rcore_clothing_items SET type=%s WHERE id=%s",
                        pending_type_updates,
                    )
                else:
                    cur.executemany(
                        "UPDATE rcore_clothing_items SET type=%s WHERE id=%s AND type=''",
                        pending_type_updates,
                    )
            if pending_color_updates:
                if args.force_color_update:
                    cur.executemany(
                        "UPDATE rcore_clothing_items SET colors=%s WHERE id=%s",
                        pending_color_updates,
                    )
                else:
                    cur.executemany(
                        "UPDATE rcore_clothing_items SET colors=%s WHERE id=%s AND (colors='' OR colors IS NULL)",
                        pending_color_updates,
                    )
            if pending_label_updates:
                if args.force_label_update:
                    cur.executemany(
                        "UPDATE rcore_clothing_items SET label=%s WHERE id=%s",
                        pending_label_updates,
                    )
                else:
                    cur.executemany(
                        "UPDATE rcore_clothing_items SET label=%s WHERE id=%s AND (label='' OR label IS NULL OR label='NULL')",
                        pending_label_updates,
                    )
        conn.commit()
        pending_type_updates = []
        pending_color_updates = []
        pending_label_updates = []

    def handle_row(existing_type, existing_colors, existing_label, comp_id, img_url, row_id):
        nonlocal processed, pending_type_updates, pending_color_updates, pending_label_updates
        if args.only_empty_type and existing_type != "" and not args.force_type_update:
            processed += 1
            return existing_type, existing_colors, existing_label

        if not img_url or img_url.lower() == "none":
            processed += 1
            return existing_type, existing_colors, existing_label

        new_type = existing_type
        new_colors = existing_colors
        new_label = existing_label
        try:
            image = load_image(img_url)
            guessed_type = classify_type(image, comp_id, model, preprocess, text_cache, device)
            if guessed_type:
                new_type = guessed_type
            if args.force_color_update or existing_colors == "":
                colors = extract_dominant_colors(image, max_colors=2)
                if colors:
                    new_colors = ",".join(colors)
            if args.update_labels and (args.force_label_update or existing_label in ("", None, "NULL")):
                pattern = detect_pattern(
                    image,
                    model,
                    preprocess,
                    pattern_features,
                    device,
                    threshold=args.label_threshold,
                )
                base = base_label_from_type(comp_id, new_type)
                if pattern:
                    new_label = f"{pattern.title()} {base}"
                elif args.label_fallback:
                    new_label = base
        except Exception as exc:
            print(f"Image classify failed id {row_id}: {exc}")

        if new_type and new_type != existing_type:
            pending_type_updates.append((new_type, row_id))
        if new_colors and new_colors != existing_colors and (
            args.force_color_update or existing_colors == ""
        ):
            pending_color_updates.append((new_colors, row_id))
        if (
            args.update_labels
            and new_label
            and new_label != existing_label
            and (args.force_label_update or existing_label in ("", None, "NULL"))
        ):
            pending_label_updates.append((new_label, row_id))

        processed += 1
        if processed % args.db_batch_size == 0 or (total and processed == total):
            print(f"Processed {processed}/{total}" if total else f"Processed {processed}")
        return new_type, new_colors, new_label

    if args.db_read:
        conn = pymysql.connect(
            host=args.db_host,
            port=args.db_port,
            user=args.db_user,
            password=args.db_password,
            database=args.db_name,
            autocommit=False,
            cursorclass=pymysql.cursors.DictCursor,
        )
        try:
            where = ["1=1"]
            params = []
            if args.only_empty_type and not args.force_type_update:
                where.append("type = ''")
            if args.skip_no_image:
                where.append("image_url IS NOT NULL")
                where.append("image_url <> ''")
                where.append("image_url <> 'none'")
            where_sql = " AND ".join(where)

            with conn.cursor() as cur:
                cur.execute(f"SELECT COUNT(*) as cnt FROM rcore_clothing_items WHERE {where_sql}", params)
                total = cur.fetchone()["cnt"]

            last_id = 0
            while True:
                with conn.cursor() as cur:
                    cur.execute(
                        f"""
                        SELECT id, component_id, type, colors, label, image_url
                        FROM rcore_clothing_items
                        WHERE {where_sql} AND id > %s
                        ORDER BY id ASC
                        LIMIT %s
                        """,
                        params + [last_id, args.db_read_batch_size],
                    )
                    rows = cur.fetchall()
                if not rows:
                    break
                for row in rows:
                    existing_type = row.get("type") or ""
                    existing_colors = row.get("colors") or ""
                    existing_label = row.get("label") or ""
                    comp_id = int(row.get("component_id"))
                    img_url = row.get("image_url") or ""
                    row_id = row.get("id")
                    handle_row(existing_type, existing_colors, existing_label, comp_id, img_url, row_id)
                    if (
                        len(pending_type_updates) >= args.db_batch_size
                        or len(pending_color_updates) >= args.db_batch_size
                        or len(pending_label_updates) >= args.db_batch_size
                    ):
                        update_db_batch(conn)
                last_id = rows[-1]["id"]
            update_db_batch(conn)
        finally:
            conn.close()
    else:
        for idx, ln in enumerate(lines, 1):
            try:
                vals = parse_values(ln)
            except Exception as exc:
                print(f"Failed to parse line {idx}: {exc}")
                continue

            # Normalize list length
            if len(vals) != len(cols):
                print(f"Column/value mismatch on line {idx}: {len(vals)} vs {len(cols)}")
                continue

            existing_type = vals[type_idx] if vals[type_idx] is not None else ""
            existing_colors = vals[colors_idx] if vals[colors_idx] is not None else ""
            existing_label = vals[label_idx] if vals[label_idx] is not None else ""

            comp_id_raw = vals[comp_idx]
            if comp_id_raw is None:
                updated_rows.append(vals)
                continue
            try:
                comp_id = int(comp_id_raw)
            except Exception:
                updated_rows.append(vals)
                continue

            img_url = vals[img_idx] if vals[img_idx] is not None else ""
            new_type, new_colors, new_label = handle_row(
                existing_type, existing_colors, existing_label, comp_id, img_url, vals[0]
            )
            vals[type_idx] = new_type
            vals[colors_idx] = new_colors
            vals[label_idx] = new_label
            updated_rows.append(vals)

            if args.sleep:
                time.sleep(args.sleep)

    # Write batched REPLACE INTO (optional output file)
    if not args.no_output:
        if not args.output:
            raise ValueError("--output is required unless --no-output is set")
        table_prefix = first.split("VALUES")[0].strip()
        with outp.open("w", encoding="utf-8", newline="\n") as f:
            for i in range(0, len(updated_rows), args.batch_size):
                batch = updated_rows[i : i + args.batch_size]
                f.write(table_prefix + "VALUES\n")
                for j, row in enumerate(batch):
                    lit = ",".join(sql_literal(v) for v in row)
                    end = ",\n" if j < len(batch) - 1 else ";\n"
                    f.write(f"({lit}){end}")

        print(f"Wrote {len(updated_rows)} rows to {outp}")
    else:
        print("Done (no output file).")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
