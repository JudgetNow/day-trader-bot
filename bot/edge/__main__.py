import traceback

from .run import main

try:
    main()
except Exception:
    traceback.print_exc()
    print("FAILED - send the lines above to Claude", flush=True)
