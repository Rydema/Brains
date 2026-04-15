"""
Feed all Bridge vault knowledge into NeuroLinked brain.
Reads every markdown file from merged-knowledge, sparks, decisions, conflicts
and sends them to the brain via the /api/claude/observe endpoint.
"""

import os
import json
import urllib.request
import urllib.error
import time
import sys

BRAIN_URL = "http://localhost:8000"
BRIDGE_PATH = r"C:\Users\kyler\OneDrive\Desktop\The Bridge"

FOLDERS = {
    "merged-knowledge": "text",
    "sparks": "text",
    "decisions": "text",
    "conflicts": "text",
}

def send_to_brain(content, obs_type="text", source="bridge-sync"):
    """Send an observation to the brain."""
    url = f"{BRAIN_URL}/api/claude/observe"
    data = json.dumps({
        "type": obs_type,
        "content": content,
        "source": source
    }).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except Exception as e:
        return {"error": str(e)}

def read_md_file(filepath):
    """Read a markdown file and return its content."""
    try:
        with open(filepath, "r", encoding="utf-8") as f:
            return f.read()
    except Exception as e:
        return None

def chunk_text(text, max_chars=3000):
    """Split text into chunks that won't overwhelm the brain."""
    if len(text) <= max_chars:
        return [text]
    chunks = []
    lines = text.split("\n")
    current = ""
    for line in lines:
        if len(current) + len(line) + 1 > max_chars and current:
            chunks.append(current)
            current = line + "\n"
        else:
            current += line + "\n"
    if current.strip():
        chunks.append(current)
    return chunks

def main():
    total_sent = 0
    total_files = 0
    errors = 0

    # First send context about what we're doing
    send_to_brain(
        "Beginning full Bridge vault knowledge sync. This is the entire knowledge base "
        "of The Bridge - a joint intelligence system between Kyler Coder and Jonny Jennings. "
        "Categories: merged-knowledge (shared truths), sparks (cross-brain insights), "
        "decisions (joint decisions), conflicts (disagreements to resolve).",
        obs_type="context",
        source="bridge-sync"
    )
    time.sleep(0.3)

    for folder, obs_type in FOLDERS.items():
        folder_path = os.path.join(BRIDGE_PATH, folder)
        if not os.path.exists(folder_path):
            print(f"  Skipping {folder} (not found)")
            continue

        md_files = [f for f in os.listdir(folder_path) if f.endswith(".md")]
        print(f"\n[{folder}] Found {len(md_files)} files")

        for filename in sorted(md_files):
            filepath = os.path.join(folder_path, filename)
            content = read_md_file(filepath)
            if not content:
                errors += 1
                continue

            total_files += 1
            title = filename.replace(".md", "").replace("-", " ").replace("_", " ")

            # Chunk large files
            chunks = chunk_text(content)

            for i, chunk in enumerate(chunks):
                prefix = f"[BRIDGE/{folder}] {title}"
                if len(chunks) > 1:
                    prefix += f" (part {i+1}/{len(chunks)})"

                payload = f"{prefix}\n\n{chunk}"
                result = send_to_brain(payload, obs_type=obs_type, source="bridge-sync")
                total_sent += 1

                if "error" in result:
                    print(f"  ERROR: {filename} - {result['error']}")
                    errors += 1
                else:
                    status = "OK"
                    if i == 0:
                        print(f"  [{total_files}] {filename} ({len(chunks)} chunk{'s' if len(chunks)>1 else ''}) - {status}")

                # Small delay to let the brain process
                time.sleep(0.15)

    # Final context update
    send_to_brain(
        f"Bridge vault sync complete. Fed {total_files} documents in {total_sent} chunks. "
        f"The brain now contains all merged-knowledge, sparks, decisions, and conflicts from The Bridge.",
        obs_type="action",
        source="bridge-sync"
    )

    print(f"\n{'='*50}")
    print(f"SYNC COMPLETE")
    print(f"  Files processed: {total_files}")
    print(f"  Chunks sent:     {total_sent}")
    print(f"  Errors:          {errors}")
    print(f"{'='*50}")

if __name__ == "__main__":
    print("=" * 50)
    print("NEUROLINKED <-- BRIDGE VAULT SYNC")
    print("=" * 50)
    main()
