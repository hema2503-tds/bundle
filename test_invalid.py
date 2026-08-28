import json
import urllib.request
import urllib.error

url = "http://localhost:8000/verify-bundle"

def test(payload, name):
    body = json.dumps(payload).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=body,
        headers={"Content-Type": "application/json"},
        method="POST"
    )

    try:
        with urllib.request.urlopen(req) as r:
            print(name, r.status, r.read().decode())
    except urllib.error.HTTPError as e:
        print(name, e.code, e.read().decode())


# Test 1: invalid request
test({}, "INVALID REQUEST")


# Test 2: missing files
test({
    "policy": {
        "requiredSlices": ["critical"],
        "license": "MIT",
        "intendedUse": "Testing",
        "limitations": "None"
    },
    "files": {}
}, "MISSING FILES")


# Test 3: files is not an object
test({
    "policy": {
        "requiredSlices": ["critical"],
        "license": "MIT",
        "intendedUse": "Testing",
        "limitations": "None"
    },
    "files": []
}, "FILES ARRAY")