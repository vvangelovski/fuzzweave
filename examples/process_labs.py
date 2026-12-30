"""Fixed policies on unseen disturbances."""

import json

from fuzzweave.labs import compare

if __name__ == "__main__":
    print(
        json.dumps(
            {
                name: compare(name, (-0.6, -0.3, 0.3, 0.6))
                for name in ("thermal", "microgrid", "manufacturing")
            },
            indent=2,
        )
    )
