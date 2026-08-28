import hashlib
import json
import math
import re

from fastapi import FastAPI
from fastapi.responses import JSONResponse


app = FastAPI()

REQUIRED_FILES = [
    "README.md",
    "training_manifest.json",
    "evaluation.json",
    "inventory.json",
    "adapter_model.safetensors",
    "adapter_config.json",
]

UNSAFE_EXTENSIONS = {
    ".bin",
    ".pt",
    ".pth",
    ".pkl",
    ".pickle",
}

SAFE_INT_MAX = 9007199254740991


def compact_json(value):
    return json.dumps(
        value,
        ensure_ascii=False,
        separators=(",", ":"),
    )


def sha256_text(text):
    return hashlib.sha256(
        text.encode("utf-8")
    ).hexdigest()


def sha256_bytes(data):
    return hashlib.sha256(data).hexdigest()


def is_nonempty_string(value):
    return isinstance(value, str) and len(value) > 0


def is_safe_positive_int(value):
    return (
        isinstance(value, int)
        and not isinstance(value, bool)
        and 1 <= value <= SAFE_INT_MAX
    )


def is_lower_hex(value, length):
    if not isinstance(value, str):
        return False

    if len(value) != length:
        return False

    if value != value.lower():
        return False

    return bool(re.fullmatch(r"[0-9a-f]+", value))


def utf8_sorted(values):
    return sorted(
        values,
        key=lambda x: x.encode("utf-8"),
    )


def finite_number(value):
    return (
        isinstance(value, (int, float))
        and not isinstance(value, bool)
        and math.isfinite(float(value))
    )


def violation_sort_key(code):
    return code.encode("utf-8")


def dedupe_sort_violations(violations):
    return sorted(
        set(violations),
        key=violation_sort_key,
    )


def parse_json_file(files, filename, violations):
    if filename not in files:
        violations.append(f"MISSING_FILE:{filename}")
        return None

    value = files[filename]

    if not isinstance(value, str):
        violations.append(f"INVALID_FILE:{filename}")
        return None

    try:
        return json.loads(value)
    except Exception:
        violations.append(f"INVALID_JSON:{filename}")
        return None


def required_policy_valid(policy):
    if not isinstance(policy, dict):
        return False

    required_slices = policy.get("requiredSlices")

    if (
        not isinstance(required_slices, list)
        or len(required_slices) == 0
    ):
        return False

    if any(
        not is_nonempty_string(x)
        for x in required_slices
    ):
        return False

    if len(set(required_slices)) != len(required_slices):
        return False

    for field in [
        "license",
        "intendedUse",
        "limitations",
    ]:
        if not is_nonempty_string(policy.get(field)):
            return False

    return True


def verify_inventory(files, inventory, violations):
    if not isinstance(inventory, list):
        violations.append("INVALID_FILE:inventory.json")
        return None

    expected_names = [
        name
        for name in files.keys()
        if name != "inventory.json"
    ]

    expected_names = utf8_sorted(expected_names)

    # Inventory must contain exactly every other file.
    if len(inventory) != len(expected_names):
        violations.append("INVENTORY_MISMATCH")
    else:
        actual_names = []

        for entry in inventory:
            if not isinstance(entry, dict):
                violations.append("INVENTORY_MISMATCH")
                continue

            if list(entry.keys()) != [
                "name",
                "bytes",
                "sha256",
            ]:
                violations.append("INVENTORY_MISMATCH")
                continue

            name = entry["name"]

            if not is_nonempty_string(name):
                violations.append("INVENTORY_MISMATCH")
                continue

            actual_names.append(name)

        if actual_names != expected_names:
            violations.append("INVENTORY_MISMATCH")

    # Recompute exact inventory independently.
    recomputed = []

    for name in expected_names:
        raw = files[name].encode("utf-8")

        recomputed.append({
            "name": name,
            "bytes": len(raw),
            "sha256": sha256_bytes(raw),
        })

    # Compare supplied inventory against recomputed inventory.
    if inventory != recomputed:
        violations.append("INVENTORY_MISMATCH")

    # Extra files are invalid.
    for name in files.keys():
        if name not in REQUIRED_FILES:
            violations.append("UNTRACKED_FILE")

        lower = name.lower()

        for extension in UNSAFE_EXTENSIONS:
            if lower.endswith(extension):
                violations.append("UNSAFE_WEIGHTS")

    digest = sha256_text(compact_json(recomputed))

    return digest


def verify_adapter_config(config, violations):
    if not isinstance(config, dict):
        violations.append("INVALID_ADAPTER_CONFIG")
        return

    r = config.get("r")
    targets = config.get("target_modules")

    if not is_safe_positive_int(r):
        violations.append("INVALID_ADAPTER_CONFIG")

    if (
        not isinstance(targets, list)
        or len(targets) == 0
        or any(
            not is_nonempty_string(x)
            for x in targets
        )
        or len(set(targets)) != len(targets)
    ):
        violations.append("INVALID_ADAPTER_CONFIG")


def verify_training_manifest(
    manifest,
    violations,
):
    if not isinstance(manifest, dict):
        violations.append(
            "INVALID_TRAINING_MANIFEST"
        )
        return

    base = manifest.get("baseRevision")

    if not is_lower_hex(base, 40):
        violations.append(
            "MUTABLE_BASE_REVISION"
        )

    required = [
        "task",
        "datasetDigest",
        "codeDigest",
        "trainingConfigDigest",
        "modelArtifactDigest",
        "evaluationArtifactDigest",
    ]

    for field in required:
        if not is_nonempty_string(
            manifest.get(field)
        ):
            violations.append(
                f"MISSING_MANIFEST_FIELD:{field}"
            )


def verify_evaluation(
    evaluation,
    required_slices,
    expected_model_digest,
    violations,
):
    if not isinstance(evaluation, dict):
        violations.append(
            "INVALID_EVALUATION"
        )
        return

    # Bind evaluation to model artifact.
    model_digest = evaluation.get(
        "modelArtifactDigest"
    )

    if model_digest != expected_model_digest:
        violations.append(
            "EVALUATION_DIGEST_MISMATCH"
        )

    aggregate = evaluation.get("aggregate")

    if not finite_number(aggregate):
        violations.append(
            "INVALID_AGGREGATE"
        )
    elif not (0 <= float(aggregate) <= 1):
        violations.append(
            "INVALID_AGGREGATE"
        )

    slices = evaluation.get("slices")

    if not isinstance(slices, dict):
        slices = {}

    for slice_name in required_slices:

        if slice_name not in slices:
            violations.append(
                f"MISSING_SLICE:{slice_name}"
            )
            continue

        value = slices[slice_name]

        if (
            not finite_number(value)
            or not (
                0 <= float(value) <= 1
            )
        ):
            violations.append(
                f"SLICE_RANGE:{slice_name}"
            )


def find_model_card_markers(readme):
    prefix = "<!-- tds-model-card "

    markers = []

    start = 0

    while True:
        index = readme.find(prefix, start)

        if index == -1:
            break

        end = readme.find("-->", index + len(prefix))

        if end == -1:
            # Treat an unterminated marker as one malformed marker.
            markers.append(
                readme[
                    index + len(prefix):
                ]
            )
            break

        payload = readme[
            index + len(prefix):
            end
        ]

        markers.append(payload)

        start = end + 3

    return markers


def verify_model_card(
    readme,
    policy,
    manifest,
    violations,
):
    if not isinstance(readme, str):
        violations.append(
            "INVALID_FILE:README.md"
        )
        return

    markers = find_model_card_markers(readme)

    if len(markers) == 0:
        violations.append(
            "MODEL_CARD_COUNT"
        )
        violations.append(
            "MISSING_MODEL_CARD"
        )
        return

    if len(markers) > 1:
        violations.append(
            "MODEL_CARD_COUNT"
        )
        return

    payload = markers[0]

    try:
        card = json.loads(payload)
    except Exception:
        violations.append(
            "INVALID_MODEL_CARD"
        )
        return

    if not isinstance(card, dict):
        violations.append(
            "INVALID_MODEL_CARD"
        )
        return

    comparisons = {
        "task": manifest.get("task"),
        "baseRevision": manifest.get(
            "baseRevision"
        ),
        "datasetDigest": manifest.get(
            "datasetDigest"
        ),
        "modelArtifactDigest": manifest.get(
            "modelArtifactDigest"
        ),
        "license": policy.get("license"),
        "intendedUse": policy.get(
            "intendedUse"
        ),
        "limitations": policy.get(
            "limitations"
        ),
    }

    for field, expected in comparisons.items():
        if card.get(field) != expected:
            violations.append(
                "MODEL_CARD_MISMATCH"
            )
            break


@app.get("/")
async def root():
    return {
        "status": "ok",
        "endpoint": "/verify-bundle",
    }


@app.post("/verify-bundle")
async def verify_bundle(data: dict):

    # --------------------------------------------------------
    # Top-level request validation
    # --------------------------------------------------------

    if not isinstance(data, dict):
        return JSONResponse(
            status_code=400,
            content={"error": "INVALID_INPUT"},
        )

    if "policy" not in data:
        return JSONResponse(
            status_code=400,
            content={"error": "INVALID_INPUT"},
        )

    if "files" not in data:
        return JSONResponse(
            status_code=400,
            content={"error": "INVALID_INPUT"},
        )

    policy = data["policy"]
    files = data["files"]

    if not required_policy_valid(policy):
        return JSONResponse(
            status_code=400,
            content={"error": "INVALID_INPUT"},
        )

    if not isinstance(files, dict):
        return JSONResponse(
            status_code=400,
            content={"error": "INVALID_INPUT"},
        )

    violations = []

    # --------------------------------------------------------
    # Required files
    # --------------------------------------------------------

    for filename in REQUIRED_FILES:
        if filename not in files:
            violations.append(
                f"MISSING_FILE:{filename}"
            )

    # --------------------------------------------------------
    # Extra files / unsafe weights
    # --------------------------------------------------------

    for filename in files.keys():

        if filename not in REQUIRED_FILES:
            violations.append(
                "UNTRACKED_FILE"
            )

        if not isinstance(filename, str):
            violations.append(
                "UNTRACKED_FILE"
            )
            continue

        lower = filename.lower()

        for extension in UNSAFE_EXTENSIONS:
            if lower.endswith(extension):
                violations.append(
                    "UNSAFE_WEIGHTS"
                )

    # --------------------------------------------------------
    # Inventory
    # --------------------------------------------------------

    inventory = parse_json_file(
        files,
        "inventory.json",
        violations,
    )

    inventory_digest = None

    if inventory is not None:
        inventory_digest = verify_inventory(
            files,
            inventory,
            violations,
        )

    # --------------------------------------------------------
    # Adapter config
    # --------------------------------------------------------

    adapter_config = parse_json_file(
        files,
        "adapter_config.json",
        violations,
    )

    if adapter_config is not None:
        verify_adapter_config(
            adapter_config,
            violations,
        )

    # --------------------------------------------------------
    # Training manifest
    # --------------------------------------------------------

    manifest = parse_json_file(
        files,
        "training_manifest.json",
        violations,
    )

    if manifest is not None:
        verify_training_manifest(
            manifest,
            violations,
        )

    # --------------------------------------------------------
    # Model artifact digest
    # --------------------------------------------------------

    model_digest = None

    if (
        "adapter_model.safetensors"
        in files
        and isinstance(
            files["adapter_model.safetensors"],
            str,
        )
    ):
        model_digest = sha256_bytes(
            files[
                "adapter_model.safetensors"
            ].encode("utf-8")
        )

    if (
        manifest is not None
        and isinstance(manifest, dict)
        and model_digest is not None
    ):
        if (
            manifest.get(
                "modelArtifactDigest"
            )
            != model_digest
        ):
            violations.append(
                "MODEL_ARTIFACT_MISMATCH"
            )

    # --------------------------------------------------------
    # Evaluation artifact digest
    # --------------------------------------------------------

    evaluation = parse_json_file(
        files,
        "evaluation.json",
        violations,
    )

    evaluation_digest = None

    if (
        "evaluation.json" in files
        and isinstance(
            files["evaluation.json"],
            str,
        )
    ):
        evaluation_digest = sha256_bytes(
            files["evaluation.json"].encode(
                "utf-8"
            )
        )

    if (
        manifest is not None
        and isinstance(manifest, dict)
        and evaluation_digest is not None
    ):
        if (
            manifest.get(
                "evaluationArtifactDigest"
            )
            != evaluation_digest
        ):
            violations.append(
                "EVALUATION_ARTIFACT_MISMATCH"
            )

    # --------------------------------------------------------
    # Evaluation contents
    # --------------------------------------------------------

    if evaluation is not None:

        required_slices = policy[
            "requiredSlices"
        ]

        verify_evaluation(
            evaluation,
            required_slices,
            model_digest,
            violations,
        )

    # --------------------------------------------------------
    # Model card
    # --------------------------------------------------------

    if (
        "README.md" in files
        and isinstance(
            files["README.md"],
            str,
        )
    ):

        verify_model_card(
            files["README.md"],
            policy,
            manifest
            if isinstance(manifest, dict)
            else {},
            violations,
        )

    # --------------------------------------------------------
    # Final response
    # --------------------------------------------------------

    violations = dedupe_sort_violations(
        violations
    )

    decision = (
        "admit"
        if len(violations) == 0
        else "reject"
    )

    return {
        "decision": decision,
        "violations": violations,
        "inventoryDigest": inventory_digest,
    }