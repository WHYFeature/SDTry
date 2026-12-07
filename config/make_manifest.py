from canonical import canonical_json, sha256

def manifest_hash(manifest):
    payload = {key: value for key, value in manifest.items() if key != "cfg_hash"}
    return sha256(canonical_json(payload))[:8]
