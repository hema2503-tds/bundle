import hashlib
import json
import urllib.request


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def compact(obj):
    return json.dumps(
        obj,
        ensure_ascii=False,
        separators=(",", ":")
    )


# ---------------------------------------------------------
# Create the files that will make up our test bundle
# ---------------------------------------------------------

model = "FAKE-SAFETENSORS-CONTENT"

model_bytes = model.encode("utf-8")
model_digest = sha256_bytes(model_bytes)


evaluation = {
    "modelArtifactDigest": model_digest,
    "aggregate": 0.90,
    "slices": {
        "critical": 0.88
    }
}

evaluation_text = compact(evaluation)
evaluation_digest = sha256_bytes(
    evaluation_text.encode("utf-8")
)

base_revision = "a" * 40

manifest = {
    "baseRevision": base_revision,
    "task": "classification",
    "datasetDigest": "dataset-digest-001",
    "codeDigest": "code-digest-001",
    "trainingConfigDigest": "training-config-001",
    "modelArtifactDigest": model_digest,
    "evaluationArtifactDigest": evaluation_digest
}

manifest_text = compact(manifest)

adapter_config = {
    "r": 8,
    "target_modules": [
        "q_proj",
        "v_proj"
    ]
}

adapter_config_text = compact(adapter_config)

readme = (
    "This is a test model card.\n\n"
    '<!-- tds-model-card '
    + compact({
        "task": "classification",
        "baseRevision": base_revision,
        "datasetDigest": "dataset-digest-001",
        "modelArtifactDigest": model_digest,
        "license": "MIT",
        "intendedUse": "Testing the verifier",
        "limitations": "Synthetic test bundle"
    })
    + " -->\n"
)


# ---------------------------------------------------------
# Build files except inventory
# ---------------------------------------------------------

files = {
    "README.md": readme,
    "training_manifest.json": manifest_text,
    "evaluation.json": evaluation_text,
    "adapter_model.safetensors": model,
    "adapter_config.json": adapter_config_text
}


# ---------------------------------------------------------
# Build the exact inventory
# ---------------------------------------------------------

inventory = []

for name in sorted(
    files.keys(),
    key=lambda x: x.encode("utf-8")
):
    raw = files[name].encode("utf-8")

    inventory.append({
        "name": name,
        "bytes": len(raw),
        "sha256": sha256_bytes(raw)
    })


inventory_text = compact(inventory)

files["inventory.json"] = inventory_text


# ---------------------------------------------------------
# Build request
# ---------------------------------------------------------

payload = {
    "policy": {
        "requiredSlices": [
            "critical"
        ],
        "license": "MIT",
        "intendedUse": "Testing the verifier",
        "limitations": "Synthetic test bundle"
    },
    "files": files
}


# ---------------------------------------------------------
# Send request
# ---------------------------------------------------------

body = json.dumps(
    payload,
    ensure_ascii=False
).encode("utf-8")

request = urllib.request.Request(
    "http://localhost:8000/verify-bundle",
    data=body,
    headers={
        "Content-Type": "application/json"
    },
    method="POST"
)

with urllib.request.urlopen(request) as response:
    print("HTTP STATUS:", response.status)
    print(response.read().decode("utf-8"))